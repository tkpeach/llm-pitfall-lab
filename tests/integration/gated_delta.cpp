// Parse the BF16 GDN recurrence and compare single-step with chunked project-API calls.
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
    bool backward_rejected = false;
    try {
      const auto objective = [&](std::span<const Tensor> inputs) {
        return mean(gated_delta(inputs[0], q, v, decay, beta).output);
      };
      const std::array<Tensor, 1> inputs{q};
      (void)value_and_grad(objective, {0})(inputs);
    } catch (const std::exception &error) {
      const std::string message = error.what();
      backward_rejected = message.find("vjp") != std::string::npos ||
                          message.find("VJP") != std::string::npos ||
                          message.find("gradient") != std::string::npos;
    }
    if (!backward_rejected) {
      throw std::runtime_error("forward-only BF16 GDN must reject differentiation");
    }
    if (!std::isfinite(analytic_error) || analytic_error > 1e-6f || chunk_error > 1e-6f ||
        fp32.recurrent_state.dtype() != DType::float32) {
      throw std::runtime_error("GDN differs from analytic decay or chunked state");
    }
    std::cout << "expected_state_first_component: " << expected
              << "\nanalytic_state_max_error: " << analytic_error
              << "\nchunk_state_max_error: " << chunk_error << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
