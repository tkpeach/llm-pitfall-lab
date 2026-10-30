// Opaque project tensor values and the finite operations currently used by Qwen3.5.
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

// Shapes and axis numbers describe logical row-major tensors, independent of storage
// strides. Operations are lazy: metadata/handle copies do not evaluate or read data.
// Arithmetic follows elementwise broadcasting; reductions below reduce all axes.
// Invalid shapes/dtypes are errors; no operation silently changes device or backend.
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
  // Copies share an immutable graph value; replacing a handle does not mutate aliases.
  // A moved-from handle may only be destroyed or assigned a new value.
  Tensor(const Tensor &) noexcept = default;
  Tensor(Tensor &&) noexcept = default;
  Tensor &operator=(const Tensor &) noexcept = default;
  Tensor &operator=(Tensor &&) noexcept = default;
  ~Tensor();

  Shape shape() const;
  std::int32_t shape(std::size_t axis) const;
  std::size_t ndim() const;
  DType dtype() const;

private:
  struct Impl;
  explicit Tensor(std::shared_ptr<const Impl> value);
  std::shared_ptr<const Impl> value_;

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
Tensor compute_decay(const Tensor &input, const Tensor &bias, const Tensor &log_rate);

// Affine quantization groups the last dimension: decoded = unpacked_codes * scales + biases.
// Packed weights use uint32 storage; scales/biases retain floating-point parameters.
// Current fixed model uses bits=4, group_size=64. The packed layout is an execution
// format contract, not a promise of cross-backend checkpoint compatibility.
struct QuantizedWeights {
  Tensor packed_weight;
  Tensor scales;
  Tensor biases;
};

QuantizedWeights quantize(const Tensor &input, std::int32_t group_size, std::int32_t bits);

// Input [..., K]; unpacked weights [N, K] when transpose_weight=true, otherwise [K, N].
// Output [..., N]. Group size, bits and scales/biases must match the packed format.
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
// Partial, non-traditional RoPE on the last axis; offset is the absolute token position.
Tensor rotary_embedding(const Tensor &value,
                        std::int32_t rotary_dimensions,
                        float base,
                        float scale,
                        std::int32_t offset);
// Input [B,T,C], weights [C,K,1], groups=C for the model's depthwise path.
Tensor depthwise_conv1d(const Tensor &input,
                        const Tensor &weights,
                        std::int32_t stride,
                        std::int32_t padding,
                        std::int32_t dilation,
                        std::int32_t groups);
// Mask [query_length, offset+query_length] includes keys at or before each absolute query.
Tensor causal_mask(std::int32_t offset, std::int32_t query_length);
// Q [B,Hq,T,D], K/V [B,Hkv,S,D]; mask broadcasts over B/Hq. Output [B,Hq,T,D].
Tensor scaled_dot_product_attention(
    const Tensor &query, const Tensor &keys, const Tensor &values, float scale, const Tensor &mask);
Tensor argmax(const Tensor &value, std::int32_t axis);

Tensor random_key(std::uint64_t seed);
Tensor random_split(const Tensor &key, std::int32_t count);
Tensor
random_normal(Shape shape, const Tensor &key, float mean = 0.0f, float standard_deviation = 1.0f);
Tensor random_int(std::int32_t low, std::int32_t high, Shape shape, const Tensor &key);

struct GatedDeltaResult {
  Tensor output;
  Tensor recurrent_state;
};

// Q/K [B,T,Hk,Dk], V/output [B,T,Hv,Dv], decay/beta [B,T,Hv]. Hv is a multiple
// of Hk. Q/K are already L2-normalized; the readout scale is folded into Q.
// Decay is a multiplicative factor, not a log gate. State is [B,Hv,Dv,Dk]; absent
// state means zeros, and recurrent_state is the new value (input state is unchanged).
// FP32 uses the established native primitive. Mixed BF16 requires Q/K/V/beta BF16,
// decay/state FP32 and positive Dk divisible by 32 on GPU; output BF16, new state FP32.
// BF16 supports forward only: differentiation raises an unsupported-operation error.
GatedDeltaResult gated_delta(const Tensor &query,
                             const Tensor &key,
                             const Tensor &value,
                             const Tensor &decay,
                             const Tensor &beta,
                             const std::optional<Tensor> &recurrent_state = std::nullopt);

// Explicit blocking host reads: convert dtype, flatten in logical row-major order,
// including transposed/sliced views, and return an owning copy (empty for zero size).
std::vector<float> read_f32(const Tensor &value);
std::vector<std::int32_t> read_i32(const Tensor &value);
// Equality also synchronizes to return a host bool. eval waits for the supplied graph
// values; ordinary operations and metadata queries do not implicitly synchronize.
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
// Compile a pure single-output callback; the result vector contains that one output.
// Values that vary across calls must be explicit inputs, not mutated captured state.
Transform compile(TensorCallback callback);

struct ValueAndGrad {
  Tensor value;
  std::vector<Tensor> gradients;
};

using GradientTransform = std::function<ValueAndGrad(std::span<const Tensor>)>;
// Scalar objective; gradients correspond to argnums in the requested order. Floating
// differentiable paths only; unsupported primitive derivatives propagate errors.
GradientTransform value_and_grad(TensorCallback objective, std::vector<std::size_t> argnums);

} // namespace lab::compute
