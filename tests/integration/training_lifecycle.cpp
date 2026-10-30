// 用确定性小型 LoRA/Adam 更新验证安全边界暂停、检查点恢复和完整状态续接；不代表目标模型训练验收。
#include "checkpoint/store.hpp"
#include "compute/mlx_runtime.hpp"
#include "compute/tensor.hpp"
#include "lab_build_info.hpp"
#include "runner/control.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
namespace compute = lab::compute;
namespace fs = std::filesystem;
using Tensors = compute::TensorMap;
using Json = nlohmann::json;

const lab::checkpoint::Identity identity{
    "d3-synthetic-lora-v1", "fixed-17-sample-sequence-v1", "none", "rank4-adam-seed42-step8-v1"};
const lab::resources::Policy policy{1024ULL * 1024 * 1024, 800ULL * 1024 * 1024, 1, {}};

Tensors initial_state() {
  Tensors state;
  state.emplace("a", compute::random_normal({256, 4}, compute::random_key(12), 0.f, 0.02f));
  state.emplace("b", compute::zeros({4, 128}, compute::DType::float32));
  for (const auto *name : {"ma", "va", "mb", "vb"}) {
    state.emplace(name,
                  compute::zeros(std::string_view(name)[1] == 'a' ? compute::Shape{256, 4}
                                                                  : compute::Shape{4, 128},
                                 compute::DType::float32));
  }
  state.emplace("rng_key", compute::random_key(42));
  state.emplace("losses", compute::zeros({0}, compute::DType::float32));
  state.emplace("sample_ids", compute::zeros({0}, compute::DType::int32));
  return state;
}

compute::QuantizedWeights frozen_weights() {
  return compute::quantize(
      compute::random_normal({128, 256}, compute::random_key(7), 0.f, 0.05f), 64, 4);
}

std::size_t element_count(const compute::Tensor &tensor) {
  std::size_t count = 1;
  for (const auto dimension : tensor.shape()) {
    count *= static_cast<std::size_t>(dimension);
  }
  return count;
}

compute::Tensor key_at(const compute::Tensor &keys, std::int32_t index) {
  const std::array<std::int32_t, 1> index_value{index};
  return compute::take(keys, compute::from_i32(index_value, {}), 0);
}

void save_state(const fs::path &file, const Tensors &state) {
  fs::create_directories(file.parent_path());
  compute::save_tensors(file.string(), state);
}

void publish_checkpoint(const fs::path &root, std::string name, const Tensors &state, int step) {
  const auto state_file = root / "runs/d3-state" / (name + ".safetensors");
  save_state(state_file, state);
  Json control{{"step", step}, {"data_position", step}, {"optimizer_step", step}};
  lab::checkpoint::Request request{name,
                                   identity,
                                   control.dump(),
                                   {{"training_state.safetensors", state_file}},
                                   16ULL * 1024 * 1024};
  const auto saved = lab::checkpoint::save(root, policy, request);
  std::error_code error;
  fs::remove(state_file, error);
  if (!saved) {
    throw std::runtime_error("checkpoint save failed: " + saved.error());
  }
}

std::pair<Tensors, int> load_checkpoint(const fs::path &root, std::string_view name) {
  const auto loaded = lab::checkpoint::verify(root, name, identity);
  if (!loaded) {
    throw std::runtime_error("checkpoint verification failed: " + loaded.error());
  }
  const auto control = Json::parse(loaded->control_json);
  const int step = control.at("step").get<int>();
  if (control.at("data_position").get<int>() != step ||
      control.at("optimizer_step").get<int>() != step) {
    throw std::runtime_error("checkpoint progress fields disagree");
  }
  auto tensors = compute::load_tensors((loaded->directory / "training_state.safetensors").string());
  for (const auto *required :
       {"a", "b", "ma", "va", "mb", "vb", "rng_key", "losses", "sample_ids"}) {
    if (!tensors.contains(required)) {
      throw std::runtime_error(std::string("checkpoint tensor missing: ") + required);
    }
  }
  if (element_count(tensors.at("sample_ids")) != static_cast<std::size_t>(step) ||
      element_count(tensors.at("losses")) != static_cast<std::size_t>(step)) {
    throw std::runtime_error("checkpoint tensor progress differs from control state");
  }
  return {std::move(tensors), step};
}

lab::runner::RunResult train(Tensors &state,
                             int &step,
                             int total_steps,
                             int pause_after,
                             const fs::path &root,
                             std::string_view checkpoint_name,
                             const fs::path &ready_file,
                             lab::runner::PauseControl &pause_control) {
  const auto weights = frozen_weights();
  auto result = lab::runner::run(
      pause_control,
      static_cast<std::uint64_t>(step),
      static_cast<std::uint64_t>(total_steps),
      [&]() -> std::expected<void, std::string> {
        const auto keys = compute::random_split(state.at("rng_key"), 3);
        state.at("rng_key") = key_at(keys, 0);
        const auto sample = compute::random_int(0, 17, {1}, key_at(keys, 1));
        const auto x = compute::random_normal({4, 256}, key_at(keys, 2)) +
                       compute::cast(sample, compute::DType::float32) * compute::scalar_f32(0.01f);
        const auto loss = [&](std::span<const compute::Tensor> parameters) {
          const auto y =
              compute::quantized_matmul(
                  x, weights.packed_weight, weights.scales, weights.biases, true, 64, 4) +
              compute::matmul(compute::matmul(x, parameters[0]), parameters[1]) *
                  compute::scalar_f32(0.25f);
          return compute::mean(compute::square(y - compute::scalar_f32(0.1f)));
        };
        const std::array<compute::Tensor, 2> parameters{state.at("a"), state.at("b")};
        const auto result = compute::value_and_grad(loss, {0, 1})(parameters);
        for (int i = 0; i < 2; ++i) {
          const std::string parameter = i == 0 ? "a" : "b";
          const std::string moment = "m" + parameter, variance = "v" + parameter;
          const auto &gradient = result.gradients[i];
          state.at(moment) =
              compute::scalar_f32(0.9f) * state.at(moment) + compute::scalar_f32(0.1f) * gradient;
          state.at(variance) = compute::scalar_f32(0.999f) * state.at(variance) +
                               compute::scalar_f32(0.001f) * compute::square(gradient);
          const auto bias1 = 1.0f - std::pow(0.9f, static_cast<float>(step + 1));
          const auto bias2 = 1.0f - std::pow(0.999f, static_cast<float>(step + 1));
          const auto corrected_m = state.at(moment) / compute::scalar_f32(bias1);
          const auto corrected_v = state.at(variance) / compute::scalar_f32(bias2);
          state.at(parameter) =
              state.at(parameter) - compute::scalar_f32(0.01f) * corrected_m /
                                        (compute::sqrt(corrected_v) + compute::scalar_f32(1e-8f));
        }
        state.at("losses") =
            compute::concatenate({state.at("losses"), compute::reshape(result.value, {1})}, 0);
        state.at("sample_ids") = compute::concatenate({state.at("sample_ids"), sample}, 0);
        std::vector<compute::Tensor> materialized;
        for (const auto &[name, value] : state) {
          (void)name;
          materialized.push_back(value);
        }
        compute::eval(materialized);
        ++step;

        if (pause_after > 0 && step == pause_after) {
          std::ofstream ready(ready_file);
          ready << "step=" << step << '\n';
          ready.close();
          const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
          while (!pause_control.requested() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
          }
          if (!pause_control.requested()) {
            return std::unexpected("pause request did not arrive at test boundary");
          }
        }
        return {};
      },
      [&](std::uint64_t completed_steps) -> std::expected<void, std::string> {
        if (checkpoint_name.empty()) {
          return std::unexpected("pause requested without checkpoint target");
        }
        try {
          publish_checkpoint(
              root, std::string(checkpoint_name), state, static_cast<int>(completed_steps));
          return {};
        } catch (const std::exception &error) {
          return std::unexpected(error.what());
        }
      });
  if (!result) {
    throw std::runtime_error(result.error());
  }
  step = static_cast<int>(result->completed_steps);
  return *result;
}

void run_worker(char **argv) {
  const std::string mode = argv[1];
  const fs::path root = fs::absolute(argv[2]);
  lab::runner::PauseControl pause_control;
  const auto control_installed = pause_control.install();
  if (!control_installed) {
    throw std::runtime_error("pause control initialization failed: " + control_installed.error());
  }
  const auto runtime = lab::compute::initialize_gpu();
  if (!runtime) {
    throw std::runtime_error("GPU initialization failed: " + runtime.error());
  }
  compute::reset_peak_memory();
  if (mode == "continuous") {
    const fs::path output = argv[3];
    const int total = std::stoi(argv[4]);
    auto state = initial_state();
    int step = 0;
    train(state, step, total, 0, root, {}, {}, pause_control);
    save_state(output, state);
    std::cout << "status: completed\nstep: " << step << "\npeak_bytes: " << compute::peak_memory()
              << '\n';
  } else if (mode == "pause") {
    const std::string checkpoint_name = argv[3];
    const int pause_after = std::stoi(argv[4]), total = std::stoi(argv[5]);
    const fs::path ready = argv[6];
    auto state = initial_state();
    int step = 0;
    const auto result =
        train(state, step, total, pause_after, root, checkpoint_name, ready, pause_control);
    if (!result.paused) {
      throw std::runtime_error("pause request did not stop the training loop");
    }
    if (step != pause_after) {
      throw std::runtime_error("paused at an unexpected optimizer step");
    }
    std::cout << "worker_exiting_after_pause=1\npeak_bytes: " << compute::peak_memory() << '\n';
  } else if (mode == "resume") {
    const std::string checkpoint_name = argv[3];
    const fs::path output = argv[4];
    const int total = std::stoi(argv[5]);
    auto [state, step] = load_checkpoint(root, checkpoint_name);
    train(state, step, total, 0, root, {}, {}, pause_control);
    save_state(output, state);
    std::cout << "status: resumed\nstep: " << step << "\npeak_bytes: " << compute::peak_memory()
              << '\n';
  } else {
    throw std::runtime_error("unknown training lifecycle mode");
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2 || argc > 7) {
      throw std::runtime_error(
          "usage: training_lifecycle continuous ROOT OUTPUT STEPS | pause ROOT CHECKPOINT STEP "
          "TOTAL READY | resume ROOT CHECKPOINT OUTPUT TOTAL");
    }
    run_worker(argv);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "training lifecycle failed: " << error.what() << '\n';
    return 1;
  }
}
