// Fixed Qwen3.5-4B language model, expressed through the project compute interface.
#pragma once

#include "compute/tensor.hpp"

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace lab::model {

struct Qwen35Config {
  int hidden, intermediate, layers, heads, kv_heads, head_dim, vocab;
  int key_heads, value_heads, key_dim, value_dim, conv_kernel, attention_interval, max_positions;
  float eps, rope_base, rotary_factor;

  static Qwen35Config parse(const std::string &json);
};

struct AttentionState {
  std::optional<compute::Tensor> keys;
  std::optional<compute::Tensor> values;
};

struct DeltaState {
  std::optional<compute::Tensor> conv_history;
  std::optional<compute::Tensor> recurrent;
};

using LayerState = std::variant<AttentionState, DeltaState>;

struct Qwen35State {
  int offset = 0;
  std::vector<LayerState> layers;
};

void validate_state(const Qwen35Config &config, int offset, const std::vector<LayerState> &layers);

using TensorMap = compute::TensorMap;
using Observer = std::function<void(std::string_view, const compute::Tensor &)>;

class Qwen35 {
public:
  explicit Qwen35(const std::filesystem::path &artifact);

  const Qwen35Config &config() const noexcept {
    return config_;
  }

  Qwen35State make_state() const;
  compute::Tensor
  forward(const std::vector<int> &tokens, Qwen35State &state, const Observer &observer = {}) const;
  TensorMap state_tensors(const Qwen35State &state) const;

private:
  Qwen35Config config_;
  TensorMap weights_;

  compute::Tensor linear(const compute::Tensor &input, const std::string &name) const;
  compute::Tensor norm(const compute::Tensor &input, const std::string &name) const;
  compute::Tensor
  attention(const compute::Tensor &input, int layer, int offset, AttentionState &state) const;
  compute::Tensor
  delta(const compute::Tensor &input, int layer, DeltaState &state, const Observer &observer) const;
};

} // namespace lab::model
