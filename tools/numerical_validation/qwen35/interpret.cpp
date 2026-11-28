// 有界可解释性实验 worker；正常前向、逐层读出与显式干预分别记录。
#include "compute/mlx_runtime.hpp"
#include "model/qwen35_diagnostics.hpp"
#include "resources/preflight.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sys/resource.h>

namespace c = lab::compute;
namespace m = lab::model;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {
void require(bool ok, const char *message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

Json score(const c::Tensor &logits, int start, const std::vector<int> &answer) {
  auto values = c::read_f32(c::slice(logits, 1, start, start + answer.size()));
  const int vocab = logits.shape(2);
  double sum = 0;
  Json steps = Json::array();
  for (std::size_t i = 0; i < answer.size(); ++i) {
    require(answer[i] >= 0 && answer[i] < vocab, "candidate token out of vocabulary");
    auto begin = values.begin() + i * vocab;
    const double top = *std::max_element(begin, begin + vocab);
    double partition = 0;
    int rank = 1;
    const double target = begin[answer[i]];
    for (auto it = begin; it != begin + vocab; ++it) {
      require(std::isfinite(*it), "nonfinite logits");
      partition += std::exp(*it - top);
      rank += *it > target;
    }
    const double logp = target - top - std::log(partition);
    sum += logp;
    steps.push_back({{"token", answer[i]}, {"logit", target}, {"logp", logp}, {"rank", rank}});
  }
  return {{"logp", sum}, {"steps", steps}};
}

void materialize(const m::Qwen35 &model, const m::Qwen35State &state, const c::Tensor &logits) {
  std::vector<c::Tensor> values{logits};
  for (const auto &[name, value] : model.state_tensors(state)) {
    (void)name;
    values.push_back(value);
  }
  c::eval(values);
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 4, "usage: interpret ROOT ARTIFACT REQUEST_JSON");
    const std::filesystem::path root = argv[1], artifact = argv[2];
    std::ifstream input(argv[3]);
    Json request;
    input >> request;
    const auto tokens = request.at("tokens").get<std::vector<int>>();
    const auto candidates = request.at("candidates").get<std::vector<std::vector<int>>>();
    const bool observed = request.value("observed", true);
    const int generate = request.value("generate", 0);
    const auto generation_tokens = request.value("generation_tokens", tokens);
    require(!tokens.empty() && tokens.size() <= (candidates.empty() ? 512 : 128) &&
                (!candidates.empty() || (generate > 0 && !observed)) && candidates.size() <= 3,
            "invalid scoring work bound");
    require(generate >= 0 && generate <= 128 && !generation_tokens.empty() &&
                generation_tokens.size() <= (candidates.empty() ? 512 : 128),
            "invalid generation work bound");
    for (const auto &answer : candidates) {
      require(!answer.empty() && answer.size() <= 8 && tokens.size() + answer.size() - 1 <= 128,
              "invalid candidate work bound");
    }
    auto policy = lab::resources::load_policy(root / "configs/resources.toml");
    require(bool(policy), "resource policy failed");
    auto snapshot = lab::resources::inspect(root, *policy);
    require(bool(snapshot), "resource inspection failed");
    auto decision = lab::resources::assess(*policy, *snapshot, 128ULL * 1024 * 1024);
    require(bool(decision) && decision->allowed, "experiment disk peak refused");
    auto runtime = c::initialize_gpu();
    if (!runtime) {
      throw std::runtime_error(runtime.error());
    }
    c::set_memory_limit(8ULL * 1024 * 1024 * 1024);
    c::reset_peak_memory();
    auto started = Clock::now();
    m::Qwen35 model(artifact);
    Json report{{"device", runtime->device_name},
                {"scores", Json::array()},
                {"generated", Json::array()},
                {"observed", observed}};
    m::TensorMap donor;
    m::TensorMap source;
    const int patch_layer = request.value("patch_layer", -1);
    if (patch_layer >= 0) {
      source = c::load_tensors(request.at("donor").get<std::string>());
    }
    auto score_started = Clock::now();
    for (std::size_t candidate = 0; candidate < candidates.size(); ++candidate) {
      const auto &answer = candidates[candidate];
      auto full = tokens;
      full.insert(full.end(), answer.begin(), answer.end() - 1);
      auto state = model.make_state();
      m::TensorMap residuals;
      m::Observer observer;
      if (observed) {
        observer = [&](std::string_view name, const c::Tensor &value) {
          if (name.starts_with("layer.") && name.find('.', 6) == std::string_view::npos) {
            residuals.insert_or_assign(std::string(name), value);
          }
        };
      }
      std::optional<c::Tensor> logits;
      if (patch_layer >= 0) {
        const auto key = "c" + std::to_string(candidate) + ".layer." + std::to_string(patch_layer);
        m::ResidualPatch patch{patch_layer, static_cast<int>(tokens.size()) - 1, source.at(key)};
        logits = m::Qwen35Diagnostics::forward(model, full, state, patch, observer);
      } else {
        logits = model.forward(full, state, observer);
      }
      materialize(model, state, *logits);
      Json row = score(*logits, tokens.size() - 1, answer);
      row["layers"] = Json::array();
      if (observed) {
        for (int layer = 0; layer < model.config().layers; ++layer) {
          const auto &residual = residuals.at("layer." + std::to_string(layer));
          // 与正式全序列输出保持相同投影形状，避免另引入 BF16 形状漂移。
          auto lens = m::Qwen35Diagnostics::readout(model, residual);
          row["layers"].push_back(score(lens, tokens.size() - 1, answer));
          if (layer == model.config().layers - 1) {
            const auto a = c::read_f32(c::slice(lens, 1, tokens.size() - 1, full.size()));
            const auto b = c::read_f32(c::slice(*logits, 1, tokens.size() - 1, full.size()));
            double error = 0;
            for (std::size_t j = 0; j < a.size(); ++j) {
              error = std::max(error, std::abs(double(a[j]) - b[j]));
            }
            row["final_readout_max_error"] = error;
          }
          if (request.contains("save_donor")) {
            const auto key = "c" + std::to_string(candidate) + ".layer." + std::to_string(layer);
            auto value = c::contiguous(c::slice(residual, 1, tokens.size() - 1, tokens.size()));
            c::eval(std::vector<c::Tensor>{value});
            donor.insert_or_assign(key, value);
          }
        }
      }
      report["scores"].push_back(row);
    }
    report["scoring_seconds"] = std::chrono::duration<double>(Clock::now() - score_started).count();
    if (request.contains("save_donor")) {
      require(observed, "donor capture requires observations");
      c::save_tensors(request.at("save_donor").get<std::string>(), donor);
    }
    auto generation_started = Clock::now();
    if (generate > 0) {
      auto state = model.make_state();
      std::optional<c::Tensor> observed_generation;
      m::Observer generation_observer;
      if (observed) {
        generation_observer = [&](std::string_view name, const c::Tensor &value) {
          if (name == "layer.31") {
            observed_generation = value;
          }
        };
      }
      auto logits = model.forward(generation_tokens, state, generation_observer);
      materialize(model, state, logits);
      observed_generation.reset();
      auto next = c::slice(logits, 1, generation_tokens.size() - 1, generation_tokens.size());
      for (int step = 0; step < generate; ++step) {
        const int id = c::read_i32(c::argmax(next, -1)).front();
        report["generated"].push_back(id);
        if (id == 248044 || id == 248046) {
          report["stop"] = "eos";
          break;
        }
        next = model.forward({id}, state, generation_observer);
        materialize(model, state, next);
        observed_generation.reset();
      }
      if (!report.contains("stop")) {
        report["stop"] = "length";
      }
    }
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    report["generation_seconds"] =
        std::chrono::duration<double>(Clock::now() - generation_started).count();
    report["total_seconds"] = std::chrono::duration<double>(Clock::now() - started).count();
    report["mlx_peak_bytes"] = c::peak_memory();
    report["max_rss_bytes"] = usage.ru_maxrss;
    std::cout << report.dump() << '\n';
  } catch (const std::exception &e) {
    std::cerr << "interpretability worker failed: " << e.what() << '\n';
    return 1;
  }
}
