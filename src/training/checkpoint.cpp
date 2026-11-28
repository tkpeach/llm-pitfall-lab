// 目标训练的语义状态与 adapter 发布；复用原有资源预检、写入会话和检查点容器。
#include "storage/writer.hpp"
#include "training/checkpoint_space.hpp"
#include "training/qwen35.hpp"
#include <chrono>
#include <cmath>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <unistd.h>

namespace lab::training {
namespace c = lab::compute;
using Json = nlohmann::json;

namespace {
void require(bool v, const char *message) {
  if (!v) {
    throw std::invalid_argument(message);
  }
}

Json optimizer(const AdamConfig &o) {
  return {{"learning_rate", o.learning_rate},
          {"beta1", o.beta1},
          {"beta2", o.beta2},
          {"epsilon", o.epsilon},
          {"bias_correction", false},
          {"weight_decay", 0}};
}

Json control(const checkpoint::Verified &verified, bool adapter_only) {
  const auto value = Json::parse(verified.control_json);
  require(value.is_object() && value.size() == 6, "training control keys");
  for (const auto *key : {"kind", "version", "rank", "scale", "step", "optimizer"}) {
    require(value.contains(key), "training control missing key");
  }
  require(value.at("version") == 1 &&
              value.at("kind") == (adapter_only ? "qwen35-adapter" : "qwen35-training"),
          "training semantic version/kind");
  require(value.at("rank").is_number_integer() && value.at("scale").is_number(),
          "adapter control types");
  require(value.at("step").is_number_unsigned(), "training step type");
  std::set<std::string> files;
  for (const auto &artifact : verified.artifacts) {
    files.insert(artifact.name);
  }
  require(files ==
              std::set<std::string>{"control.json",
                                    adapter_only ? "adapter.safetensors" : "training.safetensors"},
          "training artifact layout");
  return value;
}
} // namespace

checkpoint::Verified save(const std::filesystem::path &root,
                          const resources::Policy &policy,
                          const checkpoint::Identity &identity,
                          std::string name,
                          const State &state,
                          const AdamConfig &o,
                          bool adapter_only) {
  validate_optimizer(o);
  require(state.step == state.sample_ids.size() && state.step == state.losses.size(),
          "training save progress");
  auto tensors = adapter_only ? state.adapter.tensors : state_tensors(state);
  std::vector<c::Tensor> values;
  std::uint64_t bytes = 0;
  for (const auto &[key, value] : tensors) {
    (void)key;
    values.push_back(value);
    std::uint64_t count = 1;
    for (int d : value.shape()) {
      count *= d;
    }
    bytes += count * 4;
  }
  require(c::all_finite(values), "training save nonfinite");
  const auto peak = staging_peak(bytes);
  const auto snapshot = resources::inspect(root, policy);
  if (!snapshot) {
    throw std::runtime_error(snapshot.error());
  }
  const auto decision = resources::assess(policy, *snapshot, peak);
  if (!decision || !decision->allowed) {
    throw std::runtime_error("training checkpoint peak refused");
  }
  auto begun = storage::WriteSession::begin(root);
  if (!begun) {
    throw std::runtime_error(begun.error());
  }
  auto session = std::move(*begun);
  auto ensured = session.ensure_directory("runs/training-staging");
  if (!ensured) {
    throw std::runtime_error(ensured.error());
  }
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto stage = std::filesystem::path("runs/training-staging") /
                     ("d5-" + std::to_string(::getpid()) + "-" + std::to_string(stamp));
  const auto created = session.create_directory(stage);
  if (!created) {
    throw std::runtime_error(created.error());
  }
  try {
    const std::string filename = adapter_only ? "adapter.safetensors" : "training.safetensors";
    const auto source = session.root() / stage / filename;
    c::save_tensors(source.string(), tensors);
    Json metadata{{"kind", adapter_only ? "qwen35-adapter" : "qwen35-training"},
                  {"version", 1},
                  {"rank", state.adapter.rank},
                  {"scale", state.adapter.scale},
                  {"step", state.step},
                  {"optimizer", optimizer(o)}};
    checkpoint::Request request{std::move(name),
                                identity,
                                metadata.dump(),
                                {{filename, source}},
                                publish_peak(std::filesystem::file_size(source))};
    const auto published = checkpoint::save(root, policy, request);
    session.discard_directory(stage);
    if (!published) {
      throw std::runtime_error(published.error());
    }
    return *published;
  } catch (...) {
    session.discard_directory(stage);
    throw;
  }
}

State restore(const std::filesystem::path &root,
              std::string_view name,
              const checkpoint::Identity &identity,
              const model::Qwen35 &model,
              const AdamConfig &o,
              std::size_t sample_count) {
  validate_optimizer(o);
  const auto verified = checkpoint::verify(root, name, identity);
  if (!verified) {
    throw std::runtime_error(verified.error());
  }
  const auto metadata = control(*verified, false);
  require(metadata.at("optimizer") == optimizer(o), "training optimizer configuration mismatch");
  auto tensors = c::load_tensors((verified->directory / "training.safetensors").string());
  State state{{metadata.at("rank").get<int>(), metadata.at("scale").get<float>(), {}},
              {},
              {},
              tensors.at("rng_key"),
              metadata.at("step").get<std::uint64_t>(),
              {},
              {}};
  for (const auto &[key, value] : tensors) {
    if (key.starts_with("adapter.")) {
      state.adapter.tensors.emplace(key.substr(8), value);
    } else if (key.starts_with("adam.m.")) {
      state.first_moment.emplace(key.substr(7), value);
    } else if (key.starts_with("adam.v.")) {
      state.second_moment.emplace(key.substr(7), value);
    } else {
      require(key == "rng_key" || key == "losses" || key == "sample_ids",
              "unexpected training state tensor");
    }
  }
  const auto &history = tensors.at("losses"), &sample_ids = tensors.at("sample_ids");
  require(history.dtype() == c::DType::float32 &&
              history.shape() == c::Shape{static_cast<int>(state.step)} &&
              sample_ids.dtype() == c::DType::int32 && sample_ids.shape() == history.shape(),
          "training history dtype/shape");
  state.losses = c::read_f32(history);
  state.sample_ids = c::read_i32(sample_ids);
  validate_state(model, state, sample_count);
  return state;
}

model::Qwen35Adapter load_adapter(const std::filesystem::path &root,
                                  std::string_view name,
                                  const checkpoint::Identity &identity,
                                  const model::Qwen35 &model) {
  const auto verified = checkpoint::verify(root, name, identity);
  if (!verified) {
    throw std::runtime_error(verified.error());
  }
  const auto metadata = control(*verified, true);
  model::Qwen35Adapter adapter{
      metadata.at("rank").get<int>(),
      metadata.at("scale").get<float>(),
      c::load_tensors((verified->directory / "adapter.safetensors").string())};
  model.validate_adapter(adapter);
  std::vector<c::Tensor> values;
  for (const auto &[key, value] : adapter.tensors) {
    (void)key;
    values.push_back(value);
  }
  require(c::all_finite(values), "adapter nonfinite");
  return adapter;
}
} // namespace lab::training
