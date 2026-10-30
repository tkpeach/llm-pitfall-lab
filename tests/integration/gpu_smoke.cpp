// Fixed analytic reference for the public Tensor forward/gradient path on the selected GPU.
#include "compute/mlx_runtime.hpp"
#include "compute/tensor.hpp"
#include "lab_build_info.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <print>
#include <stdexcept>

int main() {
  try {
    const auto runtime = lab::compute::initialize_gpu();
    if (!runtime) {
      std::println(stderr, "GPU initialization failed: {}", runtime.error());
      return 1;
    }
    using namespace lab::compute;
    reset_peak_memory();
    const std::array<float, 6> x_values{1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    const std::array<float, 6> weight_values{1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    const auto x = from_f32(x_values, {2, 3});
    const auto weights = from_f32(weight_values, {3, 2});
    const auto objective = [x](std::span<const Tensor> parameters) {
      return mean(square(matmul(x, parameters[0])));
    };
    const auto y = matmul(x, weights);
    const std::array<Tensor, 1> parameters{weights};
    const auto differentiated = value_and_grad(objective, {0})(parameters);
    const std::array<float, 4> expected_y{22.f, 28.f, 49.f, 64.f};
    const std::array<float, 6> expected_g{109.f, 142.f, 144.5f, 188.f, 180.f, 234.f};
    auto max_error = [](const std::vector<float> &actual, auto expected) {
      if (actual.size() != expected.size()) {
        return std::numeric_limits<float>::infinity();
      }
      float error = 0.f;
      for (std::size_t i = 0; i < actual.size(); ++i) {
        error = std::max(error, std::abs(actual[i] - expected[i]));
      }
      return error;
    };
    const auto forward_error = max_error(read_f32(y), expected_y);
    const auto gradient_error = max_error(read_f32(differentiated.gradients.at(0)), expected_g);
    constexpr auto tolerance = 1e-5f;
    if (!std::isfinite(forward_error) || !std::isfinite(gradient_error) ||
        forward_error > tolerance || gradient_error > tolerance) {
      throw std::runtime_error("GPU forward/gradient differs from the analytic reference");
    }
    std::println("status: ok\ndevice: GPU\ndevice_name: {}\nmlx_version: {}\ncpp_standard: {}\n"
                 "forward_max_error: {}\ngradient_max_error: {}\npeak_bytes: {}",
                 runtime->device_name,
                 runtime->mlx_version,
                 __cplusplus,
                 forward_error,
                 gradient_error,
                 peak_memory());
    return 0;
  } catch (const std::exception &error) {
    std::println(stderr, "GPU smoke test failed: {}", error.what());
    return 1;
  }
}
