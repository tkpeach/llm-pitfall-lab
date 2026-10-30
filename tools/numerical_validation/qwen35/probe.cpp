// 独立进程数值观测工具；输入、生成长度和输出由外部调用者提供。
#include "compute/mlx_runtime.hpp"
#include "model/qwen35.hpp"
#include "resources/preflight.hpp"
#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <sys/resource.h>
namespace compute = lab::compute;
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

int main(int argc, char **argv) {
  // 输入由调用者提供 token ID、分块大小和生成上限；输出中间张量、缓存与资源/时间报告。
  try {
    if (argc != 7) {
      throw std::runtime_error(
          "usage: qwen35_probe ROOT ARTIFACT INPUT OUTPUT CHUNK GENERATION_STEPS");
    }
    const fs::path root = argv[1], artifact = argv[2], input_file = argv[3], output = argv[4];
    const int chunk = std::stoi(argv[5]), generation_steps = std::stoi(argv[6]);
    if (chunk < 0 || generation_steps < 0 || generation_steps > 16) {
      throw std::runtime_error("invalid probe work bound");
    }
    std::ifstream input(input_file);
    Json request;
    input >> request;
    const auto tokens = request.at("tokens").get<std::vector<int>>();
    if (tokens.empty() || tokens.size() > 128) {
      throw std::runtime_error("probe requires 1..128 prepared token IDs");
    }
    auto policy = lab::resources::load_policy(root / "configs/resources.toml");
    if (!policy) {
      throw std::runtime_error(policy.error());
    }
    auto snapshot = lab::resources::inspect(root, *policy);
    if (!snapshot) {
      throw std::runtime_error(snapshot.error());
    }
    auto decision = lab::resources::assess(*policy, *snapshot, 1024ULL * 1024 * 1024);
    if (!decision || !decision->allowed) {
      throw std::runtime_error("probe disk peak refused");
    }
    auto runtime = lab::compute::initialize_gpu();
    if (!runtime) {
      throw std::runtime_error(runtime.error());
    }
    compute::set_memory_limit(10ULL * 1024 * 1024 * 1024);
    compute::reset_peak_memory();
    auto started = Clock::now();
    lab::model::Qwen35 model(artifact);
    auto state = model.make_state();
    lab::model::TensorMap observations;
    const bool diagnostic = std::getenv("LAB_D4_DIAGNOSTIC") != nullptr;
    const lab::model::Observer observe = [&](std::string_view name, const compute::Tensor &value) {
      const bool layer_output =
          name.starts_with("layer.") && name.find('.', 6) == std::string_view::npos;
      if (name == "embedding" || name == "final_hidden" || layer_output ||
          (diagnostic && name.starts_with("layer.0."))) {
        observations.insert_or_assign(std::string(name), value);
      }
    };
    std::vector<compute::Tensor> parts;
    auto forward_start = Clock::now();
    const int size = static_cast<int>(tokens.size());
    for (int begin = 0; begin < size;) {
      const int end = chunk == 0 ? size : std::min(size, begin + chunk);
      parts.push_back(model.forward(std::vector<int>(tokens.begin() + begin, tokens.begin() + end),
                                    state,
                                    chunk == 0 ? observe : lab::model::Observer{}));
      // 每个分块后都显式求值 logits 和缓存，令分块执行的物化边界与参考路径一致。
      auto cache = model.state_tensors(state);
      std::vector<compute::Tensor> pending{parts.back()};
      for (auto &[name, tensor] : cache) {
        (void)name;
        pending.push_back(tensor);
      }
      compute::eval(pending);
      begin = end;
    }
    auto logits = compute::concatenate(parts, 1);
    observations.insert_or_assign("logits", logits);
    for (auto &[name, tensor] : model.state_tensors(state)) {
      observations.insert_or_assign("cache." + name, tensor);
    }
    const double prefill_seconds =
        std::chrono::duration<double>(Clock::now() - forward_start).count();
    std::vector<int> generated;
    auto next = compute::slice(logits, 1, size - 1, size);
    for (int n = 0; n < generation_steps; ++n) {
      const int id = compute::read_i32(compute::argmax(next, -1)).front();
      generated.push_back(id);
      if (id == 248044 || id == 248046) {
        break;
      }
      next = model.forward({id}, state);
      const std::array<compute::Tensor, 1> next_value{next};
      compute::eval(next_value);
    }
    if (!generated.empty()) {
      observations.insert_or_assign(
          "generated", compute::from_i32(generated, {static_cast<int>(generated.size())}));
    }
    fs::create_directories(output.parent_path());
    compute::save_tensors(output.string(), observations);
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    Json report{{"device", runtime->device_name},
                {"input_tokens", tokens.size()},
                {"chunk", chunk},
                {"prefill_seconds", prefill_seconds},
                {"total_seconds", std::chrono::duration<double>(Clock::now() - started).count()},
                {"mlx_peak_bytes", compute::peak_memory()},
                {"max_rss_bytes", usage.ru_maxrss},
                {"generated", generated},
                {"final_offset", state.offset}};
    std::cout << report.dump() << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Qwen3.5 probe failed: " << e.what() << '\n';
    return 1;
  }
}
