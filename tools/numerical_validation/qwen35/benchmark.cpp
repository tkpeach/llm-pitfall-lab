// 无中间张量观测或导出的有界性能 worker；每次请求使用全新混合缓存。
#include "compute/mlx_runtime.hpp"
#include "model/qwen35.hpp"
#include "resources/preflight.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <sys/resource.h>

namespace compute = lab::compute;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

// 进程 CPU 时间包含 worker 的全部线程；不是 GPU 时间，也不与墙钟时间相加。
static double process_cpu_seconds() {
  struct rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    throw std::runtime_error("cannot read process CPU time");
  }
  return usage.ru_utime.tv_sec + usage.ru_stime.tv_sec +
         (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) * 1e-6;
}

struct PhaseTiming {
  double wall = 0;
  double cpu = 0;
  int calls = 0;

  template <class Action> void measure(bool enabled, Action action) {
    if (!enabled) {
      action();
      return;
    }
    const double cpu_start = process_cpu_seconds();
    const auto wall_start = Clock::now();
    action();
    wall += seconds(wall_start);
    cpu += process_cpu_seconds() - cpu_start;
    ++calls;
  }

  Json json() const {
    return Json{{"wall_seconds", wall}, {"process_cpu_seconds", cpu}, {"calls", calls}};
  }
};

static Json request(const lab::model::Qwen35 &model,
                    const std::vector<int> &tokens,
                    int chunk,
                    int generation_steps,
                    bool timing_breakdown) {
  auto state = model.make_state();
  std::vector<compute::Tensor> parts;
  PhaseTiming forward_timing, eval_timing;
  const double cpu_start = timing_breakdown ? process_cpu_seconds() : 0;
  const auto started = Clock::now();
  const int size = static_cast<int>(tokens.size());
  for (int begin = 0; begin < size;) {
    const int end = chunk == 0 ? size : std::min(size, begin + chunk);
    forward_timing.measure(timing_breakdown, [&] {
      parts.push_back(model.forward({tokens.begin() + begin, tokens.begin() + end}, state));
    });
    // 与 D4 一致：每个分块求值 logits 及全部混合缓存，不安装 observer。
    std::vector<compute::Tensor> pending{parts.back()};
    for (const auto &[name, value] : model.state_tensors(state)) {
      (void)name;
      pending.push_back(value);
    }
    eval_timing.measure(timing_breakdown, [&] {
      compute::eval(pending);
    });
    begin = end;
  }
  auto logits = compute::concatenate(parts, 1);
  auto next = compute::slice(logits, 1, size - 1, size);
  // 将最后位置的物化划入 prefill，避免惰性操作跨计时边界。
  compute::eval(std::vector<compute::Tensor>{next});
  const double prefill_seconds = seconds(started);
  const double prefill_cpu = timing_breakdown ? process_cpu_seconds() - cpu_start : 0;
  const auto decode_start = Clock::now();
  std::vector<int> generated;
  for (int step = 0; step < generation_steps; ++step) {
    const int id = compute::read_i32(compute::argmax(next, -1)).front();
    generated.push_back(id);
    if (id == 248044 || id == 248046 || step + 1 == generation_steps) {
      break;
    }
    next = model.forward({id}, state);
    std::vector<compute::Tensor> pending{next};
    for (const auto &[name, value] : model.state_tensors(state)) {
      (void)name;
      pending.push_back(value);
    }
    compute::eval(pending);
  }
  const double decode_seconds = seconds(decode_start);
  const double request_seconds = seconds(started);
  Json result{{"prefill_seconds", prefill_seconds},
              {"decode_seconds", decode_seconds},
              {"request_seconds", request_seconds},
              {"generated", generated},
              {"final_offset", state.offset}};
  if (timing_breakdown) {
    result["timing_breakdown"] = Json{{"prefill_process_cpu_seconds", prefill_cpu},
                                      {"forward", forward_timing.json()},
                                      {"eval", eval_timing.json()}};
  }
  return result;
}

// 重复构图使用已物化且不变的 seed；计时包含状态复制、前向与图销毁，不显式求值。
static Json graph_construction(const lab::model::Qwen35 &model,
                               const std::vector<int> &tokens,
                               int chunk,
                               int repeats,
                               int samples,
                               bool phase_timing) {
  const int count = static_cast<int>(tokens.size());
  const int width = chunk == 0 ? count : std::min(chunk, count);
  const int late_prefix = chunk == 0 ? 0 : (count / width - 1) * width;
  Json cases = Json::array();
  for (const int prefix : {0, late_prefix}) {
    if (prefix == 0 && !cases.empty()) {
      continue;
    }
    auto seed = model.make_state();
    if (prefix > 0) {
      auto logits = model.forward({tokens.begin(), tokens.begin() + prefix}, seed);
      std::vector<compute::Tensor> pending{logits};
      for (const auto &[name, value] : model.state_tensors(seed)) {
        (void)name;
        pending.push_back(value);
      }
      compute::eval(pending);
    }
    const std::vector<int> piece(tokens.begin() + prefix, tokens.begin() + prefix + width);
    const auto evaluate = [&] {
      auto state = seed;
      auto logits = model.forward(piece, state);
      std::vector<compute::Tensor> pending{logits};
      for (const auto &[name, value] : model.state_tensors(state)) {
        (void)name;
        pending.push_back(value);
      }
      compute::eval(pending);
      const int size = static_cast<int>(piece.size());
      auto next = compute::slice(logits, 1, size - 1, size);
      return compute::read_i32(compute::argmax(next, -1)).front();
    };
    const int reference = evaluate();
    Json batches = Json::array();
    for (int batch = 0; batch < samples; ++batch) {
      PhaseTiming copy_timing, forward_timing, destroy_timing;
      const double cpu_start = process_cpu_seconds();
      const auto wall_start = Clock::now();
      for (int repeat = 0; repeat < repeats; ++repeat) {
        if (phase_timing) {
          std::optional<lab::model::Qwen35State> state;
          std::optional<compute::Tensor> logits;
          copy_timing.measure(true, [&] {
            state.emplace(seed);
          });
          forward_timing.measure(true, [&] {
            logits.emplace(model.forward(piece, *state));
          });
          if (state->offset != prefix + width) {
            throw std::runtime_error("graph construction changed state progress");
          }
          // 与普通循环相同，先释放 logits，再释放状态；seed 继续持有已物化前缀。
          destroy_timing.measure(true, [&] {
            logits.reset();
            state.reset();
          });
          continue;
        }
        auto state = seed;
        auto logits = model.forward(piece, state);
        (void)logits;
        if (state.offset != prefix + width) {
          throw std::runtime_error("graph construction changed state progress");
        }
      }
      const double wall = seconds(wall_start);
      const double cpu = process_cpu_seconds() - cpu_start;
      Json measurement{{"wall_seconds", wall}, {"process_cpu_seconds", cpu}};
      if (phase_timing) {
        measurement["phases"] = Json{{"state_copy", copy_timing.json()},
                                     {"forward", forward_timing.json()},
                                     {"destroy", destroy_timing.json()}};
      }
      batches.push_back(measurement);
    }
    const int verified = evaluate();
    if (seed.offset != prefix || reference != verified) {
      throw std::runtime_error("graph construction changed seed or evaluated output");
    }
    cases.push_back(Json{{"name", prefix == 0 ? "first" : "cached"},
                         {"prefix_tokens", prefix},
                         {"input_tokens", width},
                         {"final_offset", prefix + width},
                         {"seed_offset_after", seed.offset},
                         {"reference_token", reference},
                         {"verified_token", verified},
                         {"samples", batches}});
  }
  return cases;
}

int main(int argc, char **argv) {
  try {
    if (argc < 8 || argc > 11) {
      throw std::runtime_error("usage: benchmark ROOT ARTIFACT INPUT CHUNK STEPS WARMUPS SAMPLES "
                               "[--timing-breakdown | --graph-repeats N [--graph-phase-timing]]");
    }
    const bool timing_breakdown = argc == 9;
    if (timing_breakdown && std::string_view(argv[8]) != "--timing-breakdown") {
      throw std::runtime_error("unknown diagnostic option");
    }
    const std::filesystem::path root = argv[1], artifact = argv[2];
    const auto integer = [](const char *text) {
      std::size_t consumed = 0;
      const int value = std::stoi(text, &consumed);
      if (text[consumed] != '\0') {
        throw std::runtime_error("invalid integer argument");
      }
      return value;
    };
    const int graph_repeats =
        argc >= 10 && std::string_view(argv[8]) == "--graph-repeats" ? integer(argv[9]) : 0;
    const bool graph_phase_timing = argc == 11;
    if ((argc >= 10 && (graph_repeats < 10 || graph_repeats > 200)) ||
        (graph_phase_timing && std::string_view(argv[10]) != "--graph-phase-timing")) {
      throw std::runtime_error("graph repetition bound or option invalid");
    }
    const int chunk = integer(argv[4]), steps = integer(argv[5]);
    const int warmups = integer(argv[6]), samples = integer(argv[7]);
    if (chunk < 0 || chunk > 128 || steps < 1 || steps > 16 || warmups < 1 || warmups > 5 ||
        samples < 1 || samples > 20) {
      throw std::runtime_error("benchmark work bound exceeded");
    }
    Json input;
    std::ifstream file(argv[3]);
    file >> input;
    const auto tokens = input.at("tokens").get<std::vector<int>>();
    if (tokens.empty() || tokens.size() > 128) {
      throw std::runtime_error("benchmark requires 1..128 token IDs");
    }
    auto policy = lab::resources::load_policy(root / "configs/resources.toml");
    if (!policy) {
      throw std::runtime_error(policy.error());
    }
    auto snapshot = lab::resources::inspect(root, *policy);
    if (!snapshot) {
      throw std::runtime_error(snapshot.error());
    }
    auto decision = lab::resources::assess(*policy, *snapshot, 64ULL * 1024 * 1024);
    if (!decision || !decision->allowed) {
      throw std::runtime_error("benchmark disk peak refused");
    }
    auto runtime = lab::compute::initialize_gpu();
    if (!runtime) {
      throw std::runtime_error(runtime.error());
    }
    compute::set_memory_limit(10ULL * 1024 * 1024 * 1024);
    compute::reset_peak_memory();
    const auto load_start = Clock::now();
    lab::model::Qwen35 model(artifact);
    const double load_seconds = seconds(load_start);
    for (int n = 0; n < warmups; ++n) {
      (void)request(model, tokens, chunk, steps, timing_breakdown);
    }
    const auto initialization_peak = compute::peak_memory();
    // 预热结束且请求缓存已析构；峰值仍包括驻留权重和 allocator 缓存。
    compute::reset_peak_memory();
    Json measurements = Json::array();
    for (int n = 0; n < samples; ++n) {
      measurements.push_back(request(model, tokens, chunk, steps, timing_breakdown));
    }
    const auto graphs =
        graph_repeats > 0
            ? graph_construction(model, tokens, chunk, graph_repeats, samples, graph_phase_timing)
            : Json::array();
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
      throw std::runtime_error("cannot read process RSS");
    }
    std::cout << Json{{"schema_version", 1},
                      {"device", runtime->device_name},
                      {"mlx_version", runtime->mlx_version},
                      {"input_tokens", tokens.size()},
                      {"chunk", chunk},
                      {"generation_steps", steps},
                      {"warmups", warmups},
                      {"timing_breakdown_enabled", timing_breakdown},
                      {"graph_repeats", graph_repeats},
                      {"graph_phase_timing_enabled", graph_phase_timing},
                      {"graph_construction", graphs},
                      {"load_seconds", load_seconds},
                      {"initialization_mlx_peak_bytes", initialization_peak},
                      {"process_mlx_peak_bytes",
                       std::max(initialization_peak, compute::peak_memory())},
                      {"mlx_peak_bytes", compute::peak_memory()},
                      {"max_rss_bytes", usage.ru_maxrss},
                      {"samples", measurements}}
                     .dump()
              << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "benchmark failed: " << error.what() << '\n';
    return 1;
  }
}
