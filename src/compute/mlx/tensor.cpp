// 项目有限 Tensor 接口的 MLX 实现；模型层不直接接触本文件中的原生张量类型。
#include "compute/tensor.hpp"
#include "compute/mlx/tensor_access.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace lab::compute {
namespace mx = mlx::core;

struct Tensor::Impl {
  explicit Impl(mx::array value) : native(std::move(value)) {
  }

  mx::array native;
};

Tensor::Impl &Tensor::impl() noexcept {
  return *std::launder(reinterpret_cast<Impl *>(storage_));
}

const Tensor::Impl &Tensor::impl() const noexcept {
  return *std::launder(reinterpret_cast<const Impl *>(storage_));
}

Tensor::Tensor(Impl &&value) {
  static_assert(sizeof(Impl) <= sizeof(storage_));
  static_assert(alignof(Impl) <= alignof(Tensor));
  static_assert(std::is_nothrow_copy_constructible_v<Impl>);
  static_assert(std::is_nothrow_move_constructible_v<Impl>);
  std::construct_at(reinterpret_cast<Impl *>(storage_), std::move(value));
}

Tensor::Tensor(const Tensor &other) noexcept {
  std::construct_at(reinterpret_cast<Impl *>(storage_), other.impl());
}

Tensor::Tensor(Tensor &&other) noexcept {
  std::construct_at(reinterpret_cast<Impl *>(storage_), std::move(other.impl()));
}

Tensor &Tensor::operator=(const Tensor &other) noexcept {
  if (this != &other) {
    // 先持有新图节点，再释放旧节点，保留原生多输出节点的 sibling 生命周期。
    Impl replacement(other.impl());
    std::destroy_at(&impl());
    std::construct_at(reinterpret_cast<Impl *>(storage_), std::move(replacement));
  }
  return *this;
}

Tensor &Tensor::operator=(Tensor &&other) noexcept {
  if (this != &other) {
    Impl replacement(std::move(other.impl()));
    std::destroy_at(&impl());
    std::construct_at(reinterpret_cast<Impl *>(storage_), std::move(replacement));
  }
  return *this;
}

Tensor::~Tensor() {
  std::destroy_at(&impl());
}

Tensor TransformAccess::wrap(mx::array value) {
  return Tensor(Tensor::Impl(std::move(value)));
}

const mx::array &TransformAccess::native(const Tensor &value) {
  return value.impl().native;
}

namespace {
const mx::array &native(const Tensor &value) {
  return TransformAccess::native(value);
}

mx::Dtype native_dtype(DType dtype) {
  switch (dtype) {
  case DType::float32:
    return mx::float32;
  case DType::bfloat16:
    return mx::bfloat16;
  case DType::int32:
    return mx::int32;
  case DType::uint32:
    return mx::uint32;
  case DType::boolean:
    return mx::bool_;
  }
  throw std::invalid_argument("unsupported project tensor dtype");
}
} // namespace

Shape Tensor::shape() const {
  const auto &dimensions = native(*this).shape();
  return Shape(dimensions.begin(), dimensions.end());
}

std::int32_t Tensor::shape(std::size_t axis) const {
  const auto &dimensions = native(*this).shape();
  if (axis >= dimensions.size()) {
    throw std::out_of_range("tensor axis outside shape");
  }
  return dimensions[axis];
}

std::size_t Tensor::ndim() const {
  return native(*this).ndim();
}

DType Tensor::dtype() const {
  const auto type = native(*this).dtype();
  if (type == mx::float32) {
    return DType::float32;
  }
  if (type == mx::bfloat16) {
    return DType::bfloat16;
  }
  if (type == mx::int32) {
    return DType::int32;
  }
  if (type == mx::uint32) {
    return DType::uint32;
  }
  if (type == mx::bool_) {
    return DType::boolean;
  }
  throw std::invalid_argument("native tensor dtype is not exposed by project interface");
}

Tensor from_f32(std::span<const float> values, Shape shape) {
  std::size_t count = 1;
  for (const auto dimension : shape) {
    if (dimension < 0) {
      throw std::invalid_argument("tensor shape cannot contain a negative dimension");
    }
    count *= static_cast<std::size_t>(dimension);
  }
  if (count != values.size()) {
    throw std::invalid_argument("tensor shape does not match data length");
  }
  return TransformAccess::wrap(
      mx::array(values.data(), mx::Shape(shape.begin(), shape.end()), mx::float32));
}

Tensor from_i32(std::span<const std::int32_t> values, Shape shape) {
  std::size_t count = 1;
  for (const auto dimension : shape) {
    if (dimension < 0) {
      throw std::invalid_argument("tensor shape cannot contain a negative dimension");
    }
    count *= static_cast<std::size_t>(dimension);
  }
  if (count != values.size()) {
    throw std::invalid_argument("tensor shape does not match data length");
  }
  return TransformAccess::wrap(
      mx::array(values.data(), mx::Shape(shape.begin(), shape.end()), mx::int32));
}

Tensor scalar_f32(float value, DType dtype) {
  if (dtype != DType::float32 && dtype != DType::bfloat16) {
    throw std::invalid_argument("floating scalar requires float32 or bfloat16 dtype");
  }
  return TransformAccess::wrap(mx::array(value, native_dtype(dtype)));
}

Tensor zeros(Shape shape, DType dtype) {
  return TransformAccess::wrap(
      mx::zeros(mx::Shape(shape.begin(), shape.end()), native_dtype(dtype)));
}

Tensor arange(std::int32_t start, std::int32_t stop) {
  return TransformAccess::wrap(mx::arange(start, stop));
}

Tensor add(const Tensor &left, const Tensor &right) {
  return TransformAccess::wrap(native(left) + native(right));
}

Tensor subtract(const Tensor &left, const Tensor &right) {
  return TransformAccess::wrap(native(left) - native(right));
}

Tensor multiply(const Tensor &left, const Tensor &right) {
  return TransformAccess::wrap(native(left) * native(right));
}

Tensor divide(const Tensor &left, const Tensor &right) {
  return TransformAccess::wrap(native(left) / native(right));
}

Tensor operator+(const Tensor &left, const Tensor &right) {
  return add(left, right);
}

Tensor operator-(const Tensor &left, const Tensor &right) {
  return subtract(left, right);
}

Tensor operator*(const Tensor &left, const Tensor &right) {
  return multiply(left, right);
}

Tensor operator/(const Tensor &left, const Tensor &right) {
  return divide(left, right);
}

Tensor matmul(const Tensor &left, const Tensor &right) {
  return TransformAccess::wrap(mx::matmul(native(left), native(right)));
}

Tensor mean(const Tensor &value) {
  return TransformAccess::wrap(mx::mean(native(value)));
}

Tensor square(const Tensor &value) {
  return TransformAccess::wrap(mx::square(native(value)));
}

Tensor sqrt(const Tensor &value) {
  return TransformAccess::wrap(mx::sqrt(native(value)));
}

Tensor cast(const Tensor &value, DType dtype) {
  return TransformAccess::wrap(mx::astype(native(value), native_dtype(dtype)));
}

Tensor mean_square(const Tensor &value) {
  return TransformAccess::wrap(mx::mean(mx::square(native(value))));
}

Tensor reshape(const Tensor &value, Shape shape) {
  return TransformAccess::wrap(mx::reshape(native(value), mx::Shape(shape.begin(), shape.end())));
}

Tensor transpose(const Tensor &value, std::span<const std::int32_t> axes) {
  return TransformAccess::wrap(
      mx::transpose(native(value), std::vector<int>(axes.begin(), axes.end())));
}

Tensor transpose(const Tensor &value, std::initializer_list<std::int32_t> axes) {
  return transpose(value, std::span<const std::int32_t>(axes.begin(), axes.size()));
}

std::vector<Tensor> split(const Tensor &value, std::int32_t parts, std::int32_t axis) {
  std::vector<Tensor> result;
  for (auto &part : mx::split(native(value), parts, axis)) {
    result.push_back(TransformAccess::wrap(std::move(part)));
  }
  return result;
}

Tensor slice(const Tensor &value, std::int32_t axis, std::int32_t start, std::int32_t stop) {
  mx::Shape starts(native(value).ndim(), 0);
  mx::Shape stops = native(value).shape();
  starts[axis] = start;
  stops[axis] = stop;
  return TransformAccess::wrap(mx::slice(native(value), starts, stops));
}

Tensor concatenate(std::span<const Tensor> values, std::int32_t axis) {
  std::vector<mx::array> wrapped;
  wrapped.reserve(values.size());
  for (const auto &value : values) {
    wrapped.push_back(native(value));
  }
  return TransformAccess::wrap(mx::concatenate(wrapped, axis));
}

Tensor concatenate(std::initializer_list<Tensor> values, std::int32_t axis) {
  return concatenate(std::span<const Tensor>(values.begin(), values.size()), axis);
}

Tensor expand_dims(const Tensor &value, std::int32_t axis) {
  return TransformAccess::wrap(mx::expand_dims(native(value), axis));
}

Tensor take(const Tensor &value, const Tensor &indices, std::int32_t axis) {
  return TransformAccess::wrap(mx::take(native(value), native(indices), axis));
}

Tensor contiguous(const Tensor &value) {
  return TransformAccess::wrap(mx::contiguous(native(value)));
}

Tensor sigmoid(const Tensor &value) {
  return TransformAccess::wrap(mx::sigmoid(native(value)));
}

Tensor exp(const Tensor &value) {
  return TransformAccess::wrap(mx::exp(native(value)));
}

Tensor logaddexp(const Tensor &left, const Tensor &right) {
  return TransformAccess::wrap(mx::logaddexp(native(left), native(right)));
}

Tensor silu(const Tensor &value) {
  static auto operation = mx::compile(
      [](const std::vector<mx::array> &inputs) {
        return std::vector<mx::array>{inputs[0] * mx::sigmoid(inputs[0])};
      },
      true);
  return TransformAccess::wrap(operation({native(value)})[0]);
}

Tensor swiglu(const Tensor &gate, const Tensor &value) {
  static auto operation = mx::compile(
      [](const std::vector<mx::array> &inputs) {
        return std::vector<mx::array>{inputs[0] * mx::sigmoid(inputs[0]) * inputs[1]};
      },
      true);
  return TransformAccess::wrap(operation({native(gate), native(value)})[0]);
}

Tensor precise_swiglu(const Tensor &gate, const Tensor &value) {
  static auto operation = mx::compile(
      [](const std::vector<mx::array> &inputs) {
        auto gate = mx::astype(inputs[0], mx::float32);
        auto value = mx::astype(inputs[1], mx::float32);
        return std::vector<mx::array>{
            mx::astype((gate * mx::sigmoid(gate)) * value, inputs[0].dtype())};
      },
      true);
  return TransformAccess::wrap(operation({native(gate), native(value)})[0]);
}

Tensor compute_decay(const Tensor &input, const Tensor &bias, const Tensor &log_rate) {
  static auto operation = mx::compile(
      [](const std::vector<mx::array> &inputs) {
        auto sum = inputs[0] + inputs[1];
        return std::vector<mx::array>{mx::exp(-mx::exp(mx::astype(inputs[2], mx::float32)) *
                                              mx::logaddexp(sum, mx::array(0.f, sum.dtype())))};
      },
      true);
  return TransformAccess::wrap(operation({native(input), native(bias), native(log_rate)})[0]);
}

QuantizedWeights quantize(const Tensor &input, std::int32_t group_size, std::int32_t bits) {
  auto result = mx::quantize(native(input), group_size, bits);
  return {TransformAccess::wrap(std::move(result[0])),
          TransformAccess::wrap(std::move(result[1])),
          TransformAccess::wrap(std::move(result[2]))};
}

Tensor quantized_matmul(const Tensor &input,
                        const Tensor &packed_weight,
                        const Tensor &scales,
                        const Tensor &biases,
                        bool transpose_weight,
                        std::int32_t group_size,
                        std::int32_t bits) {
  return TransformAccess::wrap(mx::quantized_matmul(native(input),
                                                    native(packed_weight),
                                                    native(scales),
                                                    native(biases),
                                                    transpose_weight,
                                                    group_size,
                                                    bits));
}

Tensor dequantize(const Tensor &packed_weight,
                  const Tensor &scales,
                  const Tensor &biases,
                  std::int32_t group_size,
                  std::int32_t bits) {
  return TransformAccess::wrap(
      mx::dequantize(native(packed_weight), native(scales), native(biases), group_size, bits));
}

Tensor rms_norm(const Tensor &value, const std::optional<Tensor> &weight, float epsilon) {
  std::optional<mx::array> native_weight;
  if (weight) {
    native_weight = native(*weight);
  }
  return TransformAccess::wrap(mx::fast::rms_norm(native(value), native_weight, epsilon));
}

Tensor rotary_embedding(const Tensor &value,
                        std::int32_t rotary_dimensions,
                        float base,
                        float scale,
                        std::int32_t offset) {
  return TransformAccess::wrap(
      mx::fast::rope(native(value), rotary_dimensions, false, base, scale, offset));
}

Tensor depthwise_conv1d(const Tensor &input,
                        const Tensor &weights,
                        std::int32_t stride,
                        std::int32_t padding,
                        std::int32_t dilation,
                        std::int32_t groups) {
  return TransformAccess::wrap(
      mx::conv1d(native(input), native(weights), stride, padding, dilation, groups));
}

Tensor causal_mask(std::int32_t offset, std::int32_t query_length) {
  const auto query_positions = mx::expand_dims(mx::arange(offset, offset + query_length), 1);
  const auto key_positions = mx::expand_dims(mx::arange(offset + query_length), 0);
  return TransformAccess::wrap(query_positions >= key_positions);
}

Tensor scaled_dot_product_attention(const Tensor &query,
                                    const Tensor &keys,
                                    const Tensor &values,
                                    float scale,
                                    const Tensor &mask) {
  return TransformAccess::wrap(mx::fast::scaled_dot_product_attention(
      native(query), native(keys), native(values), scale, "", native(mask)));
}

Tensor argmax(const Tensor &value, std::int32_t axis) {
  return TransformAccess::wrap(mx::argmax(native(value), axis));
}

Tensor masked_cross_entropy(const Tensor &logits,
                            std::span<const std::int32_t> labels,
                            std::span<const float> mask) {
  if (logits.ndim() != 3 || logits.shape(0) != 1 ||
      labels.size() != static_cast<std::size_t>(logits.shape(1)) || labels.size() != mask.size()) {
    throw std::invalid_argument("loss token/label/mask shape mismatch");
  }
  // labels 已与预测位置对齐：logits[t] 预测下一 token。分母只计入参与监督的位置。
  float count = 0;
  for (std::size_t i = 0; i < labels.size(); ++i) {
    if (labels[i] < 0 || labels[i] >= logits.shape(2) || (mask[i] != 0.f && mask[i] != 1.f)) {
      throw std::invalid_argument("loss invalid label or mask");
    }
    count += mask[i];
  }
  if (count == 0) {
    throw std::invalid_argument("loss has no supervised token");
  }
  auto scores = mx::astype(native(logits), mx::float32);
  auto targets = mx::array(labels.data(), {1, static_cast<int>(labels.size())}, mx::int32);
  auto weights = mx::array(mask.data(), {1, static_cast<int>(mask.size())}, mx::float32);
  return TransformAccess::wrap(mx::sum(mx::fast::cross_entropy(scores, targets) * weights) /
                               mx::array(count));
}

bool all_finite(std::span<const Tensor> values) {
  auto finite = mx::array(true);
  for (const auto &value : values) {
    finite = mx::logical_and(finite, mx::all(mx::isfinite(native(value))));
  }
  return finite.item<bool>();
}

Tensor random_key(std::uint64_t seed) {
  return TransformAccess::wrap(mx::random::key(seed));
}

Tensor random_split(const Tensor &key, std::int32_t count) {
  return TransformAccess::wrap(mx::random::split(native(key), count));
}

Tensor random_normal(Shape shape, const Tensor &key, float mean, float standard_deviation) {
  return TransformAccess::wrap(mx::random::normal(
      mx::Shape(shape.begin(), shape.end()), mx::float32, mean, standard_deviation, native(key)));
}

Tensor random_int(std::int32_t low, std::int32_t high, Shape shape, const Tensor &key) {
  return TransformAccess::wrap(mx::random::randint(
      low, high, mx::Shape(shape.begin(), shape.end()), mx::int32, native(key)));
}

std::vector<float> read_f32(const Tensor &value) {
  // 同 dtype 转换可能仍是跨步视图；只在显式宿主读取边界物化逻辑行优先数据，
  // 普通张量运算不隐式读取或同步到 CPU。
  auto host = mx::contiguous(mx::astype(native(value), mx::float32), false);
  mx::eval(host);
  if (host.size() == 0) {
    return {};
  }
  return std::vector<float>(host.data<float>(), host.data<float>() + host.size());
}

std::vector<std::int32_t> read_i32(const Tensor &value) {
  auto host = mx::contiguous(mx::astype(native(value), mx::int32), false);
  mx::eval(host);
  if (host.size() == 0) {
    return {};
  }
  return std::vector<std::int32_t>(host.data<std::int32_t>(),
                                   host.data<std::int32_t>() + host.size());
}

bool equal(const Tensor &left, const Tensor &right) {
  return mx::array_equal(native(left), native(right)).item<bool>();
}

void eval(std::span<const Tensor> values) {
  std::vector<mx::array> wrapped;
  wrapped.reserve(values.size());
  for (const auto &value : values) {
    wrapped.push_back(native(value));
  }
  mx::eval(wrapped);
}

std::size_t peak_memory() {
  return mx::get_peak_memory();
}

void reset_peak_memory() {
  mx::reset_peak_memory();
}

void set_memory_limit(std::size_t bytes) {
  mx::set_memory_limit(bytes);
}

void save_tensors(const std::string &path, const TensorMap &tensors) {
  std::unordered_map<std::string, mx::array> native_tensors;
  for (const auto &[name, value] : tensors) {
    native_tensors.emplace(name, native(value));
  }
  mx::save_safetensors(path, native_tensors);
}

TensorMap load_tensors(const std::string &path) {
  TensorMap values;
  for (auto &[name, value] : mx::load_safetensors(path).first) {
    values.emplace(std::move(name), TransformAccess::wrap(std::move(value)));
  }
  return values;
}

Transform compile(TensorCallback callback) {
  auto operation = mx::compile(
      [callback = std::move(callback)](const std::vector<mx::array> &inputs) {
        std::vector<Tensor> wrapped;
        wrapped.reserve(inputs.size());
        for (const auto &input : inputs) {
          wrapped.push_back(TransformAccess::wrap(input));
        }
        const auto output = callback(wrapped);
        return std::vector<mx::array>{native(output)};
      },
      true);
  return [operation = std::move(operation)](std::span<const Tensor> inputs) {
    std::vector<mx::array> wrapped;
    wrapped.reserve(inputs.size());
    for (const auto &input : inputs) {
      wrapped.push_back(native(input));
    }
    std::vector<Tensor> outputs;
    for (auto &output : operation(wrapped)) {
      outputs.push_back(TransformAccess::wrap(std::move(output)));
    }
    return outputs;
  };
}

GradientTransform value_and_grad(TensorCallback objective, std::vector<std::size_t> argnums) {
  std::vector<int> native_argnums;
  native_argnums.reserve(argnums.size());
  for (const auto index : argnums) {
    if (index > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("gradient argument index is out of range");
    }
    native_argnums.push_back(static_cast<int>(index));
  }
  auto operation = mx::value_and_grad(
      [objective = std::move(objective)](const std::vector<mx::array> &inputs) {
        std::vector<Tensor> wrapped;
        wrapped.reserve(inputs.size());
        for (const auto &input : inputs) {
          wrapped.push_back(TransformAccess::wrap(input));
        }
        return native(objective(wrapped));
      },
      native_argnums);
  return [operation = std::move(operation)](std::span<const Tensor> inputs) {
    std::vector<mx::array> wrapped;
    wrapped.reserve(inputs.size());
    for (const auto &input : inputs) {
      wrapped.push_back(native(input));
    }
    auto [value, gradients] = operation(wrapped);
    ValueAndGrad result{TransformAccess::wrap(std::move(value)), {}};
    result.gradients.reserve(gradients.size());
    for (auto &gradient : gradients) {
      result.gradients.push_back(TransformAccess::wrap(std::move(gradient)));
    }
    return result;
  };
}

} // namespace lab::compute
