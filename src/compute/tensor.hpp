// 项目不透明张量句柄及固定模型当前需要的有限运算；模型层不依赖 MLX 原生类型。
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace lab::compute {

// shape 和轴编号描述逻辑行优先张量，与底层 strides 无关。运算默认惰性；复制句柄或读取元数据不求值。
// 逐元素运算遵循广播规则；下方归约运算默认对所有轴归约。shape/dtype
// 不合法时明确报错，不静默换设备或后端。
using Shape = std::vector<std::int32_t>;

enum class DType {
  float32,
  bfloat16,
  int32,
  uint32,
  boolean
};

class Tensor {
public:
  // 复制共享不可变计算图节点；替换某个句柄不改变其他别名。移动后的空句柄只能销毁或重新赋值。
  Tensor(const Tensor &) noexcept;
  Tensor(Tensor &&) noexcept;
  Tensor &operator=(const Tensor &) noexcept;
  Tensor &operator=(Tensor &&) noexcept;
  ~Tensor();

  Shape shape() const;
  std::int32_t shape(std::size_t axis) const;
  std::size_t ndim() const;
  DType dtype() const;

private:
  struct Impl;
  explicit Tensor(Impl &&value);
  Impl &impl() noexcept;
  const Impl &impl() const noexcept;
  // 只预留原生句柄所需的空间，不暴露其类型；实现中静态核验大小、对齐及复制语义。
  // 这里存放的是共享图节点的句柄，绝不内联张量数据或绕过原生引用计数。
  alignas(void *) std::byte storage_[2 * sizeof(void *)];

  friend class TransformAccess;
};

Tensor from_f32(std::span<const float> values, Shape shape);
Tensor from_i32(std::span<const std::int32_t> values, Shape shape);
Tensor scalar_f32(float value, DType dtype = DType::float32);
Tensor zeros(Shape shape, DType dtype);
Tensor arange(std::int32_t start, std::int32_t stop);

Tensor add(const Tensor &left, const Tensor &right);
Tensor subtract(const Tensor &left, const Tensor &right);
Tensor multiply(const Tensor &left, const Tensor &right);
Tensor divide(const Tensor &left, const Tensor &right);
Tensor operator+(const Tensor &left, const Tensor &right);
Tensor operator-(const Tensor &left, const Tensor &right);
Tensor operator*(const Tensor &left, const Tensor &right);
Tensor operator/(const Tensor &left, const Tensor &right);
Tensor matmul(const Tensor &left, const Tensor &right);
Tensor mean(const Tensor &value);
Tensor square(const Tensor &value);
Tensor sqrt(const Tensor &value);
Tensor cast(const Tensor &value, DType dtype);
Tensor mean_square(const Tensor &value);
Tensor reshape(const Tensor &value, Shape shape);
Tensor transpose(const Tensor &value, std::span<const std::int32_t> axes);
Tensor transpose(const Tensor &value, std::initializer_list<std::int32_t> axes);
std::vector<Tensor> split(const Tensor &value, std::int32_t parts, std::int32_t axis);
Tensor slice(const Tensor &value, std::int32_t axis, std::int32_t start, std::int32_t stop);
Tensor concatenate(std::span<const Tensor> values, std::int32_t axis);
Tensor concatenate(std::initializer_list<Tensor> values, std::int32_t axis);
Tensor expand_dims(const Tensor &value, std::int32_t axis);
Tensor take(const Tensor &value, const Tensor &indices, std::int32_t axis);
Tensor contiguous(const Tensor &value);

Tensor sigmoid(const Tensor &value);
Tensor exp(const Tensor &value);
Tensor logaddexp(const Tensor &left, const Tensor &right);
Tensor silu(const Tensor &value);
Tensor swiglu(const Tensor &gate, const Tensor &value);
// FP32 SiLU 门控后转回 gate dtype，与混合归一化门控的单次编译边界一致。
Tensor precise_swiglu(const Tensor &gate, const Tensor &value);
Tensor compute_decay(const Tensor &input, const Tensor &bias, const Tensor &log_rate);

// 沿最后一维分组做仿射量化：解码值 = 编码值 × scale + bias。编码存于 uint32，scale/bias 保持浮点。
// 固定模型使用 4 bit、group_size=64；打包布局是当前执行制品契约，不承诺跨后端检查点兼容。
struct QuantizedWeights {
  Tensor packed_weight;
  Tensor scales;
  Tensor biases;
};

QuantizedWeights quantize(const Tensor &input, std::int32_t group_size, std::int32_t bits);

// 输入 [...,K]；transpose_weight=true 时逻辑权重为 [N,K]，否则为 [K,N]；输出 [...,N]。
// group_size、bits、scales 和 biases 必须与权重打包格式一致。
Tensor quantized_matmul(const Tensor &input,
                        const Tensor &packed_weight,
                        const Tensor &scales,
                        const Tensor &biases,
                        bool transpose_weight,
                        std::int32_t group_size,
                        std::int32_t bits);
Tensor dequantize(const Tensor &packed_weight,
                  const Tensor &scales,
                  const Tensor &biases,
                  std::int32_t group_size,
                  std::int32_t bits);
Tensor rms_norm(const Tensor &value, const std::optional<Tensor> &weight, float epsilon);
// 在最后一轴的部分维度上应用该模型的 RoPE；offset 是本块首 token 的绝对位置。
Tensor rotary_embedding(const Tensor &value,
                        std::int32_t rotary_dimensions,
                        float base,
                        float scale,
                        std::int32_t offset);
// 输入 [B,T,C]，卷积权重 [C,K,1]；groups=C 时为模型使用的逐通道深度卷积。
Tensor depthwise_conv1d(const Tensor &input,
                        const Tensor &weights,
                        std::int32_t stride,
                        std::int32_t padding,
                        std::int32_t dilation,
                        std::int32_t groups);
// mask 形状为 [query_length, offset+query_length]，每个 query 只能看到其绝对位置及之前的 key。
Tensor causal_mask(std::int32_t offset, std::int32_t query_length);
// Q [B,Hq,T,D]、K/V [B,Hkv,S,D]；mask 沿 batch/head 广播，输出 [B,Hq,T,D]。
Tensor scaled_dot_product_attention(
    const Tensor &query, const Tensor &keys, const Tensor &values, float scale, const Tensor &mask);
Tensor argmax(const Tensor &value, std::int32_t axis);
// 单条序列的 FP32 有效 token 均值交叉熵；labels/mask 等长，mask 为 0/1 且非空。
Tensor masked_cross_entropy(const Tensor &logits,
                            std::span<const std::int32_t> labels,
                            std::span<const float> mask);
// 显式 GPU 归约后读取一个 bool；用于更新/恢复安全边界，不隐藏在普通算子中。
bool all_finite(std::span<const Tensor> values);

Tensor random_key(std::uint64_t seed);
Tensor random_split(const Tensor &key, std::int32_t count);
Tensor
random_normal(Shape shape, const Tensor &key, float mean = 0.0f, float standard_deviation = 1.0f);
Tensor random_int(std::int32_t low, std::int32_t high, Shape shape, const Tensor &key);

// GDN 对一段序列的计算结果：每个 token 的读出值，以及可供下一段继续计算的末状态。
struct GatedDeltaResult {
  Tensor output;          // [B,T,Hv,Dv]
  Tensor recurrent_state; // [B,Hv,Dv,Dk]
};

// Gated Delta Rule 的一步序列计算，输入 Q/K/V、逐 token 的 decay/beta 和可选初始递推状态。
// Q/K: [B,T,Hk,Dk]；V: [B,T,Hv,Dv]；decay/beta: [B,T,Hv]，Hv 必须是 Hk 的整数倍。
// Q/K 已做 L2 归一化，读取缩放已折入 Q；decay 是乘法衰减因子，不是 log gate。
// 初始状态为可选的 [B,Hv,Dv,Dk]；缺省视作全零。返回输出 [B,T,Hv,Dv] 和块末状态，输入状态不变。
// FP32 使用已有原生算子。
// 混合 BF16 要求 Q/K/V/beta 为 BF16、decay/状态为 FP32，Dk 为正且可被 32 整除。
// 该路径在 GPU 上执行，输出 BF16、状态 FP32；一阶 VJP 重放 FP32 递推并按输入 dtype 返回梯度。
GatedDeltaResult gated_delta(const Tensor &query,
                             const Tensor &key,
                             const Tensor &value,
                             const Tensor &decay,
                             const Tensor &beta,
                             const std::optional<Tensor> &recurrent_state = std::nullopt);

// 显式阻塞式宿主读取：转换 dtype 并按逻辑行优先顺序展平，包括转置/切片视图。
// 返回拥有数据的副本；空张量返回空向量。
std::vector<float> read_f32(const Tensor &value);
std::vector<std::int32_t> read_i32(const Tensor &value);
// equal 为返回宿主 bool 会同步；eval 等待所给计算图求值。普通运算和元数据读取不隐式同步。
bool equal(const Tensor &left, const Tensor &right);
void eval(std::span<const Tensor> values);
std::size_t peak_memory();
void reset_peak_memory();
void set_memory_limit(std::size_t bytes);

using TensorMap = std::unordered_map<std::string, Tensor>;
void save_tensors(const std::string &path, const TensorMap &tensors);
TensorMap load_tensors(const std::string &path);

using TensorCallback = std::function<Tensor(std::span<const Tensor>)>;
using Transform = std::function<std::vector<Tensor>(std::span<const Tensor>)>;
// 编译纯单输出回调，结果向量仅含该输出；跨调用变化的值必须作为显式输入，不能依赖被修改的捕获状态。
Transform compile(TensorCallback callback);

struct ValueAndGrad {
  Tensor value;
  std::vector<Tensor> gradients;
};

using GradientTransform = std::function<ValueAndGrad(std::span<const Tensor>)>;
// 对标量目标求梯度，返回顺序对应 argnums；仅支持浮点可微路径，底层原语不支持的导数会继续报错。
GradientTransform value_and_grad(TensorCallback objective, std::vector<std::size_t> argnums);

} // namespace lab::compute
