// 无中间张量观测或导出的有界性能 worker；每次请求使用全新混合缓存。
#include "compute/mlx_runtime.hpp"
#include "model/qwen35.hpp"
#include "resources/preflight.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <sys/resource.h>

namespace compute = lab::compute;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

static Json request(const lab::model::Qwen35 &model,
                    const std::vector<int> &tokens,
                    int chunk,
                    int generation_steps) {
  auto state = model.make_state();
  std::vector<compute::Tensor> parts;
  const auto started = Clock::now();
  const int size = static_cast<int>(tokens.size());
  for (int begin = 0; begin < size;) {
    const int end = chunk == 0 ? size : std::min(size, begin + chunk);
    parts.push_back(model.forward({tokens.begin() + begin, tokens.begin() + end}, state));
    // 与 D4 一致：每个分块求值 logits 及全部混合缓存，不安装 observer。
    std::vector<compute::Tensor> pending{parts.back()};
    for (const auto &[name, value] : model.state_tensors(state)) {
      (void)name;
      pending.push_back(value);
    }
    compute::eval(pending);
    begin = end;
  }
  auto logits = compute::concatenate(parts, 1);
  auto next = compute::slice(logits, 1, size - 1, size);
  // 将最后位置的物化划入 prefill，避免惰性操作跨计时边界。
  compute::eval(std::vector<compute::Tensor>{next});
  const double prefill_seconds = seconds(started);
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
  return Json{{"prefill_seconds", prefill_seconds},
              {"decode_seconds", decode_seconds},
              {"request_seconds", request_seconds},
              {"generated", generated},
              {"final_offset", state.offset}};
}

int main(int argc, char **argv) {
  try {
    if (argc != 8) {
      throw std::runtime_error("usage: benchmark ROOT ARTIFACT INPUT CHUNK STEPS WARMUPS SAMPLES");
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
      (void)request(model, tokens, chunk, steps);
    }
    const auto initialization_peak = compute::peak_memory();
    // 预热结束且请求缓存已析构；峰值仍包括驻留权重和 allocator 缓存。
    compute::reset_peak_memory();
    Json measurements = Json::array();
    for (int n = 0; n < samples; ++n) {
      measurements.push_back(request(model, tokens, chunk, steps));
    }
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
