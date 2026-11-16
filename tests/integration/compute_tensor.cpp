// 验证项目 Tensor 的公开契约：逻辑 shape、惰性语义、显式宿主读取与梯度入口。
#include "compute/tensor.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <utility>

using namespace lab::compute;

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

int main() {
  // 即使底层是转置/切片视图或发生 dtype 转换，宿主读取也按逻辑行优先顺序返回。
  const std::array<float, 6> matrix_values{1, 2, 3, 4, 5, 6};
  const std::array<std::int32_t, 6> integer_values{1, 2, 3, 4, 5, 6};
  const auto matrix = from_f32(matrix_values, {2, 3});
  const auto integer_matrix = from_i32(integer_values, {2, 3});
  require(matrix.ndim() == 2 && matrix.shape(0) == 2 && matrix.shape(1) == 3,
          "axis metadata is wrong");
  auto dimensions = matrix.shape();
  dimensions[0] = 99;
  require(matrix.shape(0) == 2, "shape result must not alias native metadata");
  for (const auto axis : {std::size_t{2}, std::size_t(-1)}) {
    bool rejected = false;
    try {
      (void)matrix.shape(axis);
    } catch (const std::out_of_range &) {
      rejected = true;
    }
    require(rejected, "axis outside rank must be rejected");
  }

  // 共享图的别名、移动后重新赋值、容器搬迁与多输出 sibling 都必须保持惰性图存活。
  auto alias = matrix;
  auto replaced = alias;
  replaced = zeros({2, 3}, DType::float32);
  require(read_f32(alias) == std::vector<float>(matrix_values.begin(), matrix_values.end()),
          "replacing one alias changed another handle");
  auto moved = std::move(replaced);
  replaced = alias;
  std::vector<Tensor> relocated;
  relocated.reserve(1);
  relocated.push_back(replaced);
  relocated.push_back(std::move(moved));
  require(read_f32(relocated[0]) == read_f32(matrix) &&
              read_f32(relocated[1]) == std::vector<float>(6, 0),
          "moving or relocating handles lost their graph");
  auto surviving = [&] {
    auto outputs = split(add(matrix, matrix), 2, 0);
    auto first = outputs[0];
    outputs[0] = outputs[1];
    outputs[1] = std::move(outputs[0]);
    return first;
  }();
  require(read_f32(surviving) == std::vector<float>({2, 4, 6}),
          "destroying sibling handles lost the retained graph");
  require(read_f32(transpose(matrix, {1, 0})) == std::vector<float>({1, 4, 2, 5, 3, 6}),
          "float host read ignored transpose strides");
  require(read_i32(transpose(integer_matrix, {1, 0})) ==
              std::vector<std::int32_t>({1, 4, 2, 5, 3, 6}),
          "integer host read ignored transpose strides");
  require(read_f32(slice(matrix, 1, 1, 3)) == std::vector<float>({2, 3, 5, 6}),
          "float host read ignored slice strides");
  require(read_i32(slice(integer_matrix, 1, 1, 3)) == std::vector<std::int32_t>({2, 3, 5, 6}),
          "integer host read ignored slice strides");
  require(read_f32(transpose(cast(matrix, DType::bfloat16), {1, 0})) ==
              std::vector<float>({1, 4, 2, 5, 3, 6}),
          "float host read changed cast/view ordering");
  require(read_f32(zeros({0}, DType::float32)).empty() &&
              read_i32(zeros({0}, DType::int32)).empty(),
          "empty tensor host reads must be empty");

  const std::array<float, 2> x_values{1.0f, 2.0f};
  const std::array<float, 2> weight_values{3.0f, 4.0f};
  const std::array<float, 1> bias_values{0.5f};
  std::vector<Tensor> inputs{
      from_f32(x_values, {2}), from_f32(weight_values, {2}), from_f32(bias_values, {1})};

  const auto objective = [](std::span<const Tensor> parameters) {
    return mean_square(add(multiply(parameters[0], parameters[1]), parameters[2]));
  };
  const auto compiled = compile(objective);
  auto first = compiled(inputs).front();
  const std::array<float, 2> changed_x_values{2.0f, 1.0f};
  const std::array<float, 2> changed_weight_values{1.0f, 3.0f};
  const std::array<float, 1> changed_bias_values{-0.25f};
  std::vector<Tensor> changed{from_f32(changed_x_values, {2}),
                              from_f32(changed_weight_values, {2}),
                              from_f32(changed_bias_values, {1})};
  auto second = compiled(changed).front();
  require(std::abs(read_f32(first).front() - 42.25f) < 1e-5f,
          "compiled tensor callback returned the wrong first value");
  require(std::abs(read_f32(second).front() - 5.3125f) < 1e-5f,
          "compiled tensor callback reused values from an earlier invocation");
  require(first.shape().empty() && first.dtype() == DType::float32,
          "tensor shape or dtype metadata is wrong");
  require(cast(inputs[0], DType::bfloat16).dtype() == DType::bfloat16,
          "tensor cast returned the wrong dtype");

  const auto differentiated = value_and_grad(objective, {0, 1, 2})(inputs);
  require(differentiated.gradients.size() == 3, "gradient result count is wrong");
  for (const auto &gradient : differentiated.gradients) {
    const auto values = read_f32(gradient);
    float magnitude = 0.0f;
    for (const auto value : values) {
      magnitude += std::abs(value);
    }
    require(magnitude > 0.0f, "project Tensor callback lost a gradient");
  }
  const auto gradient = read_f32(differentiated.gradients[1]);
  auto updated_weights = std::vector<float>(weight_values.begin(), weight_values.end());
  for (std::size_t index = 0; index < updated_weights.size(); ++index) {
    updated_weights[index] -= 0.001f * gradient[index];
  }
  inputs[1] = from_f32(updated_weights, {2});
  require(read_f32(compiled(inputs).front()).front() < read_f32(differentiated.value).front(),
          "one project Tensor parameter update did not reduce the objective");

  const auto path =
      std::filesystem::temp_directory_path() / "lab-compute-tensor-contract.safetensors";
  std::filesystem::remove(path);
  save_tensors(path.string(), {{"x", inputs[0]}, {"weight", inputs[1]}});
  const auto restored = load_tensors(path.string());
  std::filesystem::remove(path);
  require(restored.size() == 2, "tensor serialization lost entries");
  require(read_f32(restored.at("x")) == std::vector<float>(x_values.begin(), x_values.end()),
          "tensor serialization changed values");

  auto copy = inputs.front();
  const auto copy_result = mean_square(multiply(copy, inputs.front()));
  require(read_f32(copy_result).front() == 8.5f,
          "copying a Tensor handle changed the underlying value");
}
