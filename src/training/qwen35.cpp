// 目标模型的可训练参数梯度、有限 Adam 更新及纯样本监督；不建立第二套模型前向。
#include "training/qwen35.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace lab::training {
namespace c = lab::compute;

namespace {
std::vector<std::string> names(const c::TensorMap &tensors) {
  std::vector<std::string> result;
  for (const auto &[name, value] : tensors) {
    (void)value;
    result.push_back(name);
  }
  std::sort(result.begin(), result.end());
  return result;
}

c::Tensor take_key(const c::Tensor &keys, int index) {
  const std::array<std::int32_t, 1> value{index};
  return c::take(keys, c::from_i32(value, {}), 0);
}
} // namespace

void validate_sample(const model::Qwen35Config &config, const Sample &sample) {
  if (sample.tokens.empty() || sample.tokens.size() > 128 ||
      sample.labels.size() != sample.tokens.size() || sample.mask.size() != sample.tokens.size()) {
    throw std::invalid_argument("training sample length/labels/mask");
  }
  bool supervised = false;
  for (std::size_t i = 0; i < sample.tokens.size(); ++i) {
    if (sample.tokens[i] < 0 || sample.tokens[i] >= config.vocab || sample.labels[i] < 0 ||
        sample.labels[i] >= config.vocab || (sample.mask[i] != 0.f && sample.mask[i] != 1.f)) {
      throw std::invalid_argument("training sample token/label/mask value");
    }
    supervised |= sample.mask[i] == 1.f;
  }
  if (!supervised) {
    throw std::invalid_argument("training sample has no supervised token");
  }
}

void validate_optimizer(const AdamConfig &o) {
  if (!std::isfinite(o.learning_rate) || o.learning_rate <= 0 || !std::isfinite(o.beta1) ||
      o.beta1 < 0 || o.beta1 >= 1 || !std::isfinite(o.beta2) || o.beta2 < 0 || o.beta2 >= 1 ||
      !std::isfinite(o.epsilon) || o.epsilon <= 0) {
    throw std::invalid_argument("invalid Adam configuration");
  }
}

State initialize(const model::Qwen35 &model, int rank, float scale, std::uint64_t seed) {
  const auto keys = c::random_split(c::random_key(seed), 2);
  State state{
      model.make_adapter(rank, scale, take_key(keys, 0)), {}, {}, take_key(keys, 1), 0, {}, {}};
  for (const auto &[name, value] : state.adapter.tensors) {
    state.first_moment.emplace(name, c::zeros(value.shape(), c::DType::float32));
    state.second_moment.emplace(name, c::zeros(value.shape(), c::DType::float32));
  }
  return state;
}

void validate_state(const model::Qwen35 &model, const State &state, std::size_t sample_count) {
  model.validate_adapter(state.adapter);
  if (sample_count == 0 || state.step != state.sample_ids.size() ||
      state.step != state.losses.size() ||
      state.first_moment.size() != state.adapter.tensors.size() ||
      state.second_moment.size() != state.adapter.tensors.size() ||
      state.rng_key.shape() != c::Shape{2} || state.rng_key.dtype() != c::DType::uint32) {
    throw std::invalid_argument("training state progress/RNG/optimizer count");
  }
  std::vector<c::Tensor> finite;
  for (const auto &[name, value] : state.adapter.tensors) {
    finite.push_back(value);
    for (const auto *moments : {&state.first_moment, &state.second_moment}) {
      const auto it = moments->find(name);
      if (it == moments->end() || it->second.shape() != value.shape() ||
          it->second.dtype() != c::DType::float32) {
        throw std::invalid_argument("training optimizer name/shape/dtype");
      }
      finite.push_back(it->second);
    }
    for (float v : c::read_f32(state.second_moment.at(name))) {
      if (v < 0) {
        throw std::invalid_argument("negative Adam second moment");
      }
    }
  }
  if (!c::all_finite(finite)) {
    throw std::invalid_argument("training state nonfinite");
  }
  for (auto id : state.sample_ids) {
    if (id < 0 || static_cast<std::size_t>(id) >= sample_count) {
      throw std::invalid_argument("training data position mismatch");
    }
  }
  for (float value : state.losses) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("nonfinite loss history");
    }
  }
}

c::Tensor
loss(const model::Qwen35 &model, const model::Qwen35Adapter &adapter, const Sample &sample) {
  validate_sample(model.config(), sample);
  auto cache = model.make_state();
  return c::masked_cross_entropy(
      model.forward_with_adapter({sample.tokens.begin(), sample.tokens.end()}, cache, adapter),
      sample.labels,
      sample.mask);
}

Gradient
gradient(const model::Qwen35 &model, const model::Qwen35Adapter &adapter, const Sample &sample) {
  validate_sample(model.config(), sample);
  model.validate_adapter(adapter);
  const auto ordered = names(adapter.tensors);
  std::vector<c::Tensor> inputs;
  std::vector<std::size_t> argnums;
  for (const auto &name : ordered) {
    argnums.push_back(inputs.size());
    inputs.push_back(adapter.tensors.at(name));
  }
  const auto objective = [&](std::span<const c::Tensor> values) {
    model::Qwen35Adapter candidate{adapter.rank, adapter.scale, {}};
    for (std::size_t i = 0; i < ordered.size(); ++i) {
      candidate.tensors.emplace(ordered[i], values[i]);
    }
    return loss(model, candidate, sample);
  };
  const auto differentiated = c::value_and_grad(objective, argnums)(inputs);
  Gradient result{differentiated.value, {}};
  for (std::size_t i = 0; i < ordered.size(); ++i) {
    result.tensors.emplace(ordered[i], differentiated.gradients[i]);
  }
  return result;
}

SampleSelection select_sample(const State &state, std::size_t sample_count) {
  if (sample_count == 0 || sample_count > 1024) {
    throw std::invalid_argument("training sample selection bound");
  }
  const auto keys = c::random_split(state.rng_key, 2);
  const auto index =
      c::read_i32(c::random_int(0, static_cast<int>(sample_count), {1}, take_key(keys, 1))).front();
  return {index, take_key(keys, 0)};
}

static void validate_run(const model::Qwen35 &model,
                         const State &state,
                         std::span<const Sample> samples,
                         const AdamConfig &o) {
  validate_optimizer(o);
  if (samples.empty() || samples.size() > 1024) {
    throw std::invalid_argument("training data count");
  }
  validate_state(model, state, samples.size());
  for (const auto &s : samples) {
    validate_sample(model.config(), s);
  }
}

static void update_validated(const model::Qwen35 &model,
                             State &state,
                             std::span<const Sample> samples,
                             const AdamConfig &o) {
  const auto selection = select_sample(state, samples.size());
  // 抽样先得到候选 RNG 状态；本步成功后才随参数提交，失败重试仍从原 key 抽样。
  const auto id = selection.index;
  const auto next_key = selection.next_key;
  const auto differentiated = gradient(model, state.adapter, samples[id]);
  std::vector<c::Tensor> pending{differentiated.loss};
  for (const auto &[name, value] : differentiated.tensors) {
    (void)name;
    pending.push_back(value);
  }
  c::eval(pending);
  if (!c::all_finite(pending)) {
    throw std::runtime_error("training loss/gradient nonfinite");
  }
  State next{
      state.adapter, state.first_moment, state.second_moment, next_key, state.step + 1, {}, {}};
  for (const auto &[name, g] : differentiated.tensors) {
    auto m = c::scalar_f32(o.beta1) * state.first_moment.at(name) + c::scalar_f32(1 - o.beta1) * g;
    auto v = c::scalar_f32(o.beta2) * state.second_moment.at(name) +
             c::scalar_f32(1 - o.beta2) * c::square(g);
    auto parameter = state.adapter.tensors.at(name) -
                     c::scalar_f32(o.learning_rate) * m / (c::sqrt(v) + c::scalar_f32(o.epsilon));
    next.first_moment.at(name) = m;
    next.second_moment.at(name) = v;
    next.adapter.tensors.at(name) = parameter;
    pending.push_back(m);
    pending.push_back(v);
    pending.push_back(parameter);
  }
  pending.push_back(next_key);
  c::eval(pending);
  if (!c::all_finite(pending)) {
    throw std::runtime_error("training update nonfinite");
  }
  const float value = c::read_f32(differentiated.loss).front();
  state.sample_ids.push_back(id);
  try {
    state.losses.push_back(value);
  } catch (...) {
    state.sample_ids.pop_back();
    throw;
  }
  next.sample_ids.swap(state.sample_ids);
  next.losses.swap(state.losses);
  state = std::move(next);
}

void update(const model::Qwen35 &model,
            State &state,
            std::span<const Sample> samples,
            const AdamConfig &optimizer) {
  validate_run(model, state, samples, optimizer);
  update_validated(model, state, samples, optimizer);
}

TrainingRun::TrainingRun(const model::Qwen35 &model,
                         State state,
                         std::vector<Sample> samples,
                         AdamConfig optimizer)
    : model_(model), state_(std::move(state)), samples_(std::move(samples)), optimizer_(optimizer) {
  validate_run(model_, state_, samples_, optimizer_);
}

void TrainingRun::update() {
  update_validated(model_, state_, samples_, optimizer_);
}

c::TensorMap state_tensors(const State &state) {
  c::TensorMap result{
      {"rng_key", state.rng_key},
      {"losses", c::from_f32(state.losses, {static_cast<int>(state.losses.size())})},
      {"sample_ids", c::from_i32(state.sample_ids, {static_cast<int>(state.sample_ids.size())})}};
  for (const auto &[name, value] : state.adapter.tensors) {
    result.emplace("adapter." + name, value);
    result.emplace("adam.m." + name, state.first_moment.at(name));
    result.emplace("adam.v." + name, state.second_moment.at(name));
  }
  return result;
}
} // namespace lab::training
