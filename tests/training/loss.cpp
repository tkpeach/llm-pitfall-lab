// 解析均匀分布与零监督位置的交叉熵/梯度契约，调用正式损失实现。
#include "compute/mlx_runtime.hpp"
#include "compute/tensor.hpp"
#include <array>
#include <cmath>
#include <stdexcept>

namespace c = lab::compute;

int main() {
  const auto runtime = c::initialize_gpu();
  if (!runtime) {
    throw std::runtime_error(runtime.error());
  }
  const auto logits = c::zeros({1, 2, 3}, c::DType::float32);
  const std::array<std::int32_t, 2> labels{1, 0};
  const std::array<float, 2> mask{1, 0};
  const std::array<c::Tensor, 1> values{logits};
  const auto result = c::value_and_grad(
      [&](std::span<const c::Tensor> x) {
        return c::masked_cross_entropy(x[0], labels, mask);
      },
      {0})(values);
  const float loss = c::read_f32(result.value).front();
  if (!std::isfinite(loss) || std::abs(loss - std::log(3.f)) > 1e-6f) {
    throw std::runtime_error("masked CE analytic loss");
  }
  const auto gradient = c::read_f32(result.gradients[0]);
  const std::array<float, 6> expected{1.f / 3, -2.f / 3, 1.f / 3, 0, 0, 0};
  for (std::size_t i = 0; i < 6; ++i) {
    if (!std::isfinite(gradient[i]) || std::abs(gradient[i] - expected[i]) > 1e-6f) {
      throw std::runtime_error("masked CE analytic gradient");
    }
  }
  for (const auto &invalid : std::array<std::array<float, 2>, 3>{{{0, 0}, {0.5f, 1}, {-1, 1}}}) {
    bool rejected = false;
    try {
      (void)c::masked_cross_entropy(logits, labels, invalid);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    if (!rejected) {
      throw std::runtime_error("invalid supervision mask accepted");
    }
  }
}
