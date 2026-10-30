// 检查请求缓存的分支类型、完整性、shape、dtype 与处理进度是否一致；失败时抛出异常。
#include "model/qwen35.hpp"

#include <stdexcept>

namespace lab::model {
namespace compute = lab::compute;

void validate_state(const Qwen35Config &config, int offset, const std::vector<LayerState> &layers) {
  if (offset < 0 || offset > config.max_positions ||
      layers.size() != static_cast<std::size_t>(config.layers)) {
    throw std::invalid_argument("invalid request cache progress or layer count");
  }

  for (int layer = 0; layer < config.layers; ++layer) {
    // 每个全注意力层必须有累计 K/V；其余层必须有卷积尾部与 GDN 矩阵状态。
    const bool full_attention = (layer + 1) % config.attention_interval == 0;
    const bool cache_required = offset > 0;
    if (full_attention) {
      const auto *state = std::get_if<AttentionState>(&layers[layer]);
      if (!state) {
        throw std::invalid_argument("request cache layer type mismatch");
      }
      if (state->keys.has_value() != state->values.has_value() ||
          state->keys.has_value() != cache_required) {
        throw std::invalid_argument("incomplete request attention cache");
      }
      if (!cache_required) {
        continue;
      }

      const compute::Shape expected{1, config.kv_heads, offset, config.head_dim};
      if (state->keys->shape() != expected || state->values->shape() != expected) {
        throw std::invalid_argument("request attention cache shape/progress mismatch");
      }
      if (state->keys->dtype() != compute::DType::bfloat16 ||
          state->values->dtype() != compute::DType::bfloat16) {
        throw std::invalid_argument("request attention cache dtype mismatch");
      }
      continue;
    }

    const auto *state = std::get_if<DeltaState>(&layers[layer]);
    if (!state) {
      throw std::invalid_argument("request cache layer type mismatch");
    }
    if (state->conv_history.has_value() != state->recurrent.has_value() ||
        state->conv_history.has_value() != cache_required) {
      throw std::invalid_argument("incomplete request delta cache");
    }
    if (!cache_required) {
      continue;
    }

    const int key_width = config.key_heads * config.key_dim;
    const int value_width = config.value_heads * config.value_dim;
    const compute::Shape expected_conv{1, config.conv_kernel - 1, 2 * key_width + value_width};
    const compute::Shape expected_recurrent{
        1, config.value_heads, config.value_dim, config.key_dim};
    if (state->conv_history->shape() != expected_conv ||
        state->recurrent->shape() != expected_recurrent) {
      throw std::invalid_argument("request delta cache shape/progress mismatch");
    }
    if (state->conv_history->dtype() != compute::DType::bfloat16 ||
        state->recurrent->dtype() != compute::DType::float32) {
      throw std::invalid_argument("request delta cache dtype mismatch");
    }
  }
}

} // namespace lab::model
