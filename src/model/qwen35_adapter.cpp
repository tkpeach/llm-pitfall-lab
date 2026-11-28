// Qwen 混合层输出投影的低秩参数布局、初始化和校验；前向复用原模型数学主路径。
#include "model/qwen35.hpp"
#include <array>
#include <cmath>
#include <stdexcept>

namespace lab::model {
namespace c = lab::compute;

namespace {
std::string target(int layer) {
  return "language_model.model.layers." + std::to_string(layer) +
         ((layer + 1) % 4 == 0 ? ".self_attn.o_proj" : ".linear_attn.out_proj");
}

void configuration(int rank, float scale) {
  if (rank < 1 || rank > 64 || !std::isfinite(scale) || scale <= 0 || scale > 64) {
    throw std::invalid_argument("invalid Qwen adapter rank/scale");
  }
}
} // namespace

Qwen35Adapter Qwen35::make_adapter(int rank, float scale, const c::Tensor &key) const {
  configuration(rank, scale);
  Qwen35Adapter adapter{rank, scale, {}};
  const auto keys = c::random_split(key, config_.layers);
  for (int layer = 0; layer < config_.layers; ++layer) {
    const auto name = target(layer);
    const auto &weight = weights_.at(name + ".weight");
    // 权重的第二维按 uint32 打包，每个字容纳 8 个 4-bit 值；A 使用解包后的输入宽度。
    const int input = weight.shape(1) * 8, output = weight.shape(0);
    const std::array<std::int32_t, 1> index{layer};
    auto subkey = c::take(keys, c::from_i32(index, {}), 0);
    adapter.tensors.emplace(name + ".lora_a", c::random_normal({input, rank}, subkey, 0.f, 0.02f));
    adapter.tensors.emplace(name + ".lora_b", c::zeros({rank, output}, c::DType::float32));
  }
  validate_adapter(adapter);
  return adapter;
}

void Qwen35::validate_adapter(const Qwen35Adapter &adapter) const {
  configuration(adapter.rank, adapter.scale);
  if (adapter.tensors.size() != static_cast<std::size_t>(config_.layers * 2)) {
    throw std::invalid_argument("Qwen adapter parameter count");
  }
  for (int layer = 0; layer < config_.layers; ++layer) {
    const auto name = target(layer);
    const auto &weight = weights_.at(name + ".weight");
    for (const auto &[suffix, shape] : std::array<std::pair<std::string, c::Shape>, 2>{
             std::pair{".lora_a", c::Shape{weight.shape(1) * 8, adapter.rank}},
             std::pair{".lora_b", c::Shape{adapter.rank, weight.shape(0)}}}) {
      const auto it = adapter.tensors.find(name + suffix);
      if (it == adapter.tensors.end() || it->second.shape() != shape ||
          it->second.dtype() != c::DType::float32) {
        throw std::invalid_argument("Qwen adapter name/shape/dtype mismatch");
      }
    }
  }
}

c::Tensor Qwen35::forward_with_adapter(const std::vector<int> &tokens,
                                       Qwen35State &state,
                                       const Qwen35Adapter &adapter) const {
  validate_adapter(adapter);
  return forward_impl(tokens, state, {}, nullptr, &adapter);
}
} // namespace lab::model
