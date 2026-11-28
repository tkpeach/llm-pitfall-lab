// 用解析算例核对 BF16 GDN 递推，并比较整段执行与分块执行的输出和末状态。
#include "compute/gated_delta.hpp"
#include "compute/mlx_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace lab::compute;

namespace {
Tensor repeated(float value, Shape shape, DType dtype) {
  std::size_t count = 1;
  for (const auto dimension : shape) {
    count *= static_cast<std::size_t>(dimension);
  }
  std::vector<float> values(count, value);
  return cast(from_f32(values, std::move(shape)), dtype);
}

float max_difference(const Tensor &left, const Tensor &right) {
  const auto a = read_f32(left);
  const auto b = read_f32(right);
  float result = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    result = std::max(result, std::abs(a[i] - b[i]));
  }
  return result;
}
} // namespace

int main() {
  try {
    const auto runtime = initialize_gpu();
    if (!runtime) {
      throw std::runtime_error(runtime.error());
    }
    std::vector<float> direction(2 * 128, 0.0f);
    direction[0] = direction[128] = 1.0f;
    const auto q = cast(from_f32(direction, {1, 2, 1, 128}), DType::bfloat16);
    const auto v = repeated(2.0f, {1, 2, 2, 128}, DType::bfloat16);
    const auto decay = repeated(0.999f, {1, 2, 2}, DType::float32);
    const auto beta = repeated(0.25f, {1, 2, 2}, DType::bfloat16);
    const auto result = gated_delta(q, q, v, decay, beta);
    const float expected = 0.5f * 0.999f + 0.25f * (2.0f - 0.5f * 0.999f);
    const auto state_values = read_f32(result.recurrent_state);
    const float analytic_error = std::abs(state_values.front() - expected);

    const auto first = gated_delta(slice(q, 1, 0, 1),
                                   slice(q, 1, 0, 1),
                                   slice(v, 1, 0, 1),
                                   slice(decay, 1, 0, 1),
                                   slice(beta, 1, 0, 1));
    const auto second = gated_delta(slice(q, 1, 1, 2),
                                    slice(q, 1, 1, 2),
                                    slice(v, 1, 1, 2),
                                    slice(decay, 1, 1, 2),
                                    slice(beta, 1, 1, 2),
                                    first.recurrent_state);
    const float chunk_error = max_difference(result.recurrent_state, second.recurrent_state);
    const auto fp32 = gated_delta(cast(q, DType::float32),
                                  cast(q, DType::float32),
                                  cast(v, DType::float32),
                                  decay,
                                  cast(beta, DType::float32));
    const auto key = cast(from_f32(direction, {1, 2, 1, 128}), DType::bfloat16);
    const auto initial = repeated(0.f, {1, 2, 128, 128}, DType::float32);
    const std::array<Tensor, 6> arguments{q, key, v, decay, beta, initial};
    const auto objective = [](std::span<const Tensor> x) {
      const auto r = gated_delta(x[0], x[1], x[2], x[3], x[4], x[5]);
      return mean(r.output) + scalar_f32(0.07f) * mean(r.recurrent_state);
    };
    const auto gradients = value_and_grad(objective, {0, 1, 2, 3, 4, 5})(arguments);
    for (std::size_t i = 0; i < 6; ++i) {
      const auto &gradient = gradients.gradients[i];
      if (gradient.shape() != arguments[i].shape() || gradient.dtype() != arguments[i].dtype()) {
        throw std::runtime_error("mixed GDN VJP shape/dtype mismatch");
      }
      float magnitude = 0;
      for (float x : read_f32(gradient)) {
        if (!std::isfinite(x)) {
          throw std::runtime_error("mixed GDN VJP nonfinite");
        }
        magnitude += std::abs(x);
      }
      if (magnitude == 0) {
        throw std::runtime_error("mixed GDN lost an input gradient");
      }
    }
    const auto q_gradient = read_f32(gradients.gradients[0]);
    if (std::abs(q_gradient[0] - 0.25f) > 0.001f ||
        std::abs(q_gradient[128] - expected / 2) > 0.001f) {
      throw std::runtime_error("mixed GDN q gradient differs from analytic readout");
    }
    const auto chunked_objective = [](std::span<const Tensor> x) {
      const auto a = gated_delta(slice(x[0], 1, 0, 1),
                                 slice(x[1], 1, 0, 1),
                                 slice(x[2], 1, 0, 1),
                                 slice(x[3], 1, 0, 1),
                                 slice(x[4], 1, 0, 1),
                                 x[5]);
      const auto b = gated_delta(slice(x[0], 1, 1, 2),
                                 slice(x[1], 1, 1, 2),
                                 slice(x[2], 1, 1, 2),
                                 slice(x[3], 1, 1, 2),
                                 slice(x[4], 1, 1, 2),
                                 a.recurrent_state);
      return mean(concatenate({a.output, b.output}, 1)) +
             scalar_f32(0.07f) * mean(b.recurrent_state);
    };
    const auto chunked_gradients = value_and_grad(chunked_objective, {0, 1, 2, 3, 4, 5})(arguments);
    for (std::size_t i = 0; i < 6; ++i) {
      if (max_difference(gradients.gradients[i], chunked_gradients.gradients[i]) > 0.001f) {
        throw std::runtime_error("mixed GDN chunked VJP mismatch");
      }
    }
    if (!std::isfinite(analytic_error) || analytic_error > 1e-6f || chunk_error > 1e-6f ||
        fp32.recurrent_state.dtype() != DType::float32) {
      throw std::runtime_error("GDN differs from analytic decay or chunked state");
    }
    std::cout << "expected_state_first_component: " << expected
              << "\nanalytic_state_max_error: " << analytic_error
              << "\nchunk_state_max_error: " << chunk_error << "\nmixed_vjp_inputs_verified: 6"
              << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
