// 固定 Qwen3.5-4B 文本模型；前向通过项目计算接口表达，不直接依赖 MLX 类型。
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

  // 输入：执行制品中的文本模型 JSON 配置。输出：已校验的固定 Qwen3.5-4B
  // 结构参数；不支持的结构抛出异常。
  static Qwen35Config parse(const std::string &json);
};

// 全注意力层保存累计 K/V；线性注意力层保存卷积尾部和 GDN 递推状态。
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
  // 已处理 token 数，也是后续 RoPE 和因果掩码使用的绝对位置起点。
  int offset = 0;
  std::vector<LayerState> layers;
};

// 检查层状态类型、完整性、shape、dtype 与 offset 是否彼此一致；不修改状态。
void validate_state(const Qwen35Config &config, int offset, const std::vector<LayerState> &layers);

using TensorMap = compute::TensorMap;
// 观察器收到中间张量的稳定名称和只读引用；为空时前向不报告中间值。
using Observer = std::function<void(std::string_view, const compute::Tensor &)>;

// 低秩参数只包含指定投影的 A/B；基础量化权重始终由模型只读持有。
struct Qwen35Adapter {
  int rank;
  float scale;
  TensorMap tensors;
};

struct ResidualPatch;
class Qwen35Diagnostics;

// 固定 Qwen3.5-4B 文本模型的单请求前向实现；模型计算通过项目 Tensor 接口执行。
class Qwen35 {
public:
  // 输入：已通过身份、摘要和张量校验的执行制品目录；加载配置与权重，失败时抛出异常。
  explicit Qwen35(const std::filesystem::path &artifact);

  const Qwen35Config &config() const noexcept {
    return config_;
  }

  // 创建 offset 为 0、各层缓存为空的请求状态。
  Qwen35State make_state() const;

  // 输入：一段 token ID 和可续用的请求状态；原地推进状态，返回该段每个位置的词表 logits。
  // observer 可选地接收 embedding、层中间值和最终隐状态，供独立数值观测使用。
  compute::Tensor
  forward(const std::vector<int> &tokens, Qwen35State &state, const Observer &observer = {}) const;

  // 创建/校验覆盖全部混合层输出投影的 FP32 adapter；不更改模型基础参数。
  Qwen35Adapter make_adapter(int rank, float scale, const compute::Tensor &key) const;
  void validate_adapter(const Qwen35Adapter &adapter) const;
  compute::Tensor forward_with_adapter(const std::vector<int> &tokens,
                                       Qwen35State &state,
                                       const Qwen35Adapter &adapter) const;

  const TensorMap &base_parameters() const noexcept {
    return weights_;
  }

  // 将已校验的请求缓存导出为稳定名称到 Tensor 的映射；不包含模型权重或请求 offset。
  TensorMap state_tensors(const Qwen35State &state) const;

private:
  friend class Qwen35Diagnostics;
  compute::Tensor forward_impl(const std::vector<int> &tokens,
                               Qwen35State &state,
                               const Observer &observer,
                               const ResidualPatch *patch,
                               const Qwen35Adapter *adapter = nullptr) const;
  Qwen35Config config_;
  TensorMap weights_;

  compute::Tensor linear(const compute::Tensor &input,
                         const std::string &name,
                         const Qwen35Adapter *adapter = nullptr) const;
  compute::Tensor norm(const compute::Tensor &input, const std::string &name) const;
  compute::Tensor attention(const compute::Tensor &input,
                            int layer,
                            int offset,
                            AttentionState &state,
                            const Qwen35Adapter *adapter = nullptr) const;
  compute::Tensor delta(const compute::Tensor &input,
                        int layer,
                        DeltaState &state,
                        const Observer &observer,
                        const Qwen35Adapter *adapter = nullptr) const;
};

} // namespace lab::model
