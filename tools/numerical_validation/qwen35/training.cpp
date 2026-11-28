// 目标训练观测/短运行 worker；通过正式 model/training/runner/checkpoint API 工作，不依赖测试。
#include "compute/mlx_runtime.hpp"
#include "runner/control.hpp"
#include "storage/files.hpp"
#include "training/qwen35.hpp"
#include <chrono>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sys/file.h>
#include <sys/resource.h>
#include <thread>

namespace c = lab::compute;
namespace t = lab::training;
namespace fs = std::filesystem;
using Json = nlohmann::json;

namespace {
std::string fingerprint(const fs::path &path) {
  auto parent = lab::storage::directory(path.parent_path());
  auto file = lab::storage::file_at(parent.get(), path.filename().string());
  return lab::storage::fingerprint(file.get()).sha256;
}

Json read(const fs::path &path) {
  if (fs::file_size(path) > 1024 * 1024) {
    throw std::runtime_error("training JSON input bound");
  }
  std::ifstream f(path);
  Json result;
  f >> result;
  return result;
}

void dump(const fs::path &path, const c::TensorMap &tensors) {
  if (fs::exists(path)) {
    throw std::runtime_error("training observation exists");
  }
  c::save_tensors(path.string(), tensors);
}

c::TensorMap observe(const lab::model::Qwen35 &model,
                     const lab::model::Qwen35Adapter &adapter,
                     const t::Sample &sample) {
  auto cache = model.make_state();
  auto logits =
      model.forward_with_adapter({sample.tokens.begin(), sample.tokens.end()}, cache, adapter);
  c::TensorMap result{{"logits", logits},
                      {"loss", c::masked_cross_entropy(logits, sample.labels, sample.mask)}};
  for (const auto &[name, value] : adapter.tensors) {
    result.emplace("adapter." + name, value);
  }
  for (const auto &[name, value] : model.state_tensors(cache)) {
    result.emplace("cache." + name, value);
  }
  return result;
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 6) {
      throw std::runtime_error("usage: training_probe ROOT ARTIFACT DATA CONFIG REQUEST");
    }
    const fs::path root = fs::canonical(argv[1]), artifact = fs::canonical(argv[2]);
    const fs::path data = fs::absolute(argv[3]), configuration = fs::absolute(argv[4]);
    const auto dataset = read(data), config = read(configuration), request = read(argv[5]);
    // 同一份运行数据目录只允许一个原生 worker；进程退出时描述符自动释放租约。
    lab::storage::Fd lease(::open((data.parent_path() / ".worker.lock").c_str(),
                                  O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC,
                                  0600));
    if (lease.get() < 0 || ::flock(lease.get(), LOCK_EX | LOCK_NB) != 0) {
      throw std::runtime_error("training worker lease busy/unavailable");
    }
    const auto action = request.at("action").get<std::string>();
    if (action != "initialize" && action != "step" && action != "train" &&
        action != "reload_adapter" && action != "restore") {
      throw std::invalid_argument("training action");
    }
    const auto steps = request.value("steps", 3);
    if (steps < 1 || steps > 8) {
      throw std::invalid_argument("short training step bound");
    }
    const fs::path output = request.at("output").get<std::string>();
    if (!output.is_absolute() ||
        !fs::weakly_canonical(output.parent_path())
             .string()
             .starts_with((root / "runs").string() + "/") ||
        fs::exists(output)) {
      throw std::invalid_argument("training output must be new path under runs");
    }
    const auto policy = lab::resources::load_policy(root / "configs/resources.toml");
    if (!policy) {
      throw std::runtime_error(policy.error());
    }
    const auto snapshot = lab::resources::inspect(root, *policy);
    if (!snapshot) {
      throw std::runtime_error(snapshot.error());
    }
    const auto allowed = lab::resources::assess(*policy, *snapshot, 1024ULL * 1024 * 1024);
    if (!allowed || !allowed->allowed) {
      throw std::runtime_error("training phase disk refused");
    }
    lab::runner::PauseControl pause;
    auto installed = pause.install();
    if (!installed) {
      throw std::runtime_error(installed.error());
    }
    const auto runtime = c::initialize_gpu();
    if (!runtime) {
      throw std::runtime_error(runtime.error());
    }
    c::set_memory_limit(10ULL * 1024 * 1024 * 1024);
    c::reset_peak_memory();
    const auto started = std::chrono::steady_clock::now();
    lab::model::Qwen35 model(artifact);
    std::vector<t::Sample> samples;
    for (const auto &s : dataset.at("samples")) {
      samples.push_back({s.at("tokens").get<std::vector<std::int32_t>>(),
                         s.at("labels").get<std::vector<std::int32_t>>(),
                         s.at("mask").get<std::vector<float>>()});
    }
    if (samples.empty() || samples.size() > 16) {
      throw std::invalid_argument("short training data count");
    }
    const auto &adam = config.at("optimizer");
    t::AdamConfig optimizer{
        adam.at("learning_rate"), adam.at("beta1"), adam.at("beta2"), adam.at("epsilon")};
    t::validate_optimizer(optimizer);
    if (adam.at("bias_correction") != false || adam.at("weight_decay") != 0) {
      throw std::invalid_argument("unsupported optimizer variant");
    }
    const auto manifest_sha = fingerprint(artifact / "artifact.json");
    if (config.at("model_artifact_sha256") != manifest_sha) {
      throw std::invalid_argument("training model identity differs");
    }
    lab::checkpoint::Identity identity{"qwen35-d5-v1:" + manifest_sha,
                                       fingerprint(data),
                                       fingerprint(artifact / "chat_template.jinja"),
                                       fingerprint(configuration) + ":" + runtime->mlx_version +
                                           ":" + runtime->device_name};
    Json result{{"action", action},
                {"device", runtime->device_name},
                {"mlx_version", runtime->mlx_version},
                {"model_artifact_sha256", manifest_sha}};
    fs::create_directories(output.parent_path());
    if (action == "reload_adapter") {
      for (const auto &sample : samples) {
        t::validate_sample(model.config(), sample);
      }
      auto adapter = t::load_adapter(
          root, request.at("adapter_checkpoint").get<std::string>(), identity, model);
      dump(output, observe(model, adapter, samples.at(0)));
      result["adapter_parameters"] = adapter.tensors.size();
    } else {
      auto initial_state =
          request.contains("resume")
              ? t::restore(root,
                           request.at("resume").get<std::string>(),
                           identity,
                           model,
                           optimizer,
                           samples.size())
              : t::initialize(model, config.at("rank"), config.at("scale"), config.at("seed"));
      const auto validation_start = std::chrono::steady_clock::now();
      t::TrainingRun training(model, std::move(initial_state), std::move(samples), optimizer);
      const auto &state = training.state();
      result["validation_seconds"] =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - validation_start)
              .count();
      result["update_seconds"] = Json::array();
      auto update = [&] {
        const auto start = std::chrono::steady_clock::now();
        training.update();
        result["update_seconds"].push_back(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
      };
      if (state.adapter.rank != config.at("rank") || state.adapter.scale != config.at("scale")) {
        throw std::invalid_argument("adapter configuration differs");
      }
      if (action == "initialize") {
        dump(output, state.adapter.tensors);
        dump(output.string() + ".state.safetensors", t::state_tensors(state));
        dump(output.string() + ".forward.safetensors",
             observe(model, state.adapter, training.samples().at(0)));
        auto no_adapter = model.make_state();
        auto normal = model.forward(
            {training.samples()[0].tokens.begin(), training.samples()[0].tokens.end()}, no_adapter);
        if (!c::equal(normal, observe(model, state.adapter, training.samples()[0]).at("logits"))) {
          throw std::runtime_error("zero adapter changed base logits");
        }
        result["zero_adapter_logits_equal"] = true;
      } else if (action == "step") {
        const auto selection = t::select_sample(state, training.samples().size());
        const auto differentiated =
            t::gradient(model, state.adapter, training.samples().at(selection.index));
        c::TensorMap gradients = differentiated.tensors;
        gradients.emplace("loss", differentiated.loss);
        dump(output.string() + ".grad.safetensors", gradients);
        update();
        dump(output, t::state_tensors(state));
        dump(output.string() + ".forward.safetensors",
             observe(model, state.adapter, training.samples().at(0)));
        result["sample_id"] = selection.index;
        result["adapter_checkpoint"] =
            t::save(
                root, *policy, identity, request.at("adapter_checkpoint"), state, optimizer, true)
                .directory.string();
      } else if (action == "train") {
        const auto run = lab::runner::run(
            pause,
            state.step,
            steps,
            [&]() -> std::expected<void, std::string> {
              try {
                update();
                if (request.value("pause_after", -1) == static_cast<int>(state.step)) {
                  std::ofstream ready(request.at("ready").get<std::string>());
                  ready << state.step;
                  ready.close();
                  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                  while (!pause.requested() && std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                  }
                  if (!pause.requested()) {
                    throw std::runtime_error("pause coordination timeout");
                  }
                }
                return {};
              } catch (const std::exception &e) {
                return std::unexpected(e.what());
              }
            },
            [&](std::uint64_t step) -> std::expected<void, std::string> {
              try {
                if (step != state.step) {
                  throw std::runtime_error("runner/state step mismatch");
                }
                t::save(root, *policy, identity, request.at("checkpoint"), state, optimizer);
                return {};
              } catch (const std::exception &e) {
                return std::unexpected(e.what());
              }
            });
        if (!run) {
          throw std::runtime_error(run.error());
        }
        result["paused"] = run->paused;
        if (!run->paused) {
          t::save(root, *policy, identity, request.at("checkpoint"), state, optimizer);
        }
        dump(output, t::state_tensors(state));
        if (request.contains("adapter_checkpoint")) {
          t::save(
              root, *policy, identity, request.at("adapter_checkpoint"), state, optimizer, true);
        }
      } else {
        dump(output, t::state_tensors(state));
      }
      result["step"] = state.step;
      result["sample_ids"] = state.sample_ids;
      result["losses"] = state.losses;
      result["adapter_parameters"] = state.adapter.tensors.size();
    }
    const auto training_peak = c::peak_memory();
    result["mlx_training_peak_bytes"] = training_peak;
    if (request.value("verify_frozen", false)) {
      lab::model::Qwen35 fresh(artifact);
      std::size_t verified = 0;
      for (const auto &[name, value] : model.base_parameters()) {
        if (!c::equal(value, fresh.base_parameters().at(name))) {
          throw std::runtime_error("frozen base parameter changed");
        }
        ++verified;
      }
      result["frozen_parameters_equal"] = verified;
    }
    result["mlx_process_peak_bytes"] = c::peak_memory();
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    result["max_rss_bytes"] = usage.ru_maxrss;
    result["seconds"] =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::cout << result.dump() << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "training probe failed: " << e.what() << '\n';
    return 1;
  }
}
