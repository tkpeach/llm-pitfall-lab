// 有界 GDN 梯度观测 worker；调用正式计算接口，独立参考由 Python 进程执行。
#include "compute/gated_delta.hpp"
#include "compute/mlx_runtime.hpp"
#include "resources/preflight.hpp"
#include <array>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace c = lab::compute;

int main(int argc, char **argv) {
  try {
    if (argc != 4) {
      throw std::runtime_error("usage: gdn_backward ROOT INPUT OUTPUT");
    }
    const std::filesystem::path root = argv[1], input = argv[2], output = argv[3];
    if (std::filesystem::file_size(input) > 16 * 1024 * 1024 || std::filesystem::exists(output)) {
      throw std::runtime_error("GDN input/output bound");
    }
    const auto policy = lab::resources::load_policy(root / "configs/resources.toml");
    if (!policy) {
      throw std::runtime_error(policy.error());
    }
    const auto space = lab::resources::inspect(root, *policy);
    if (!space) {
      throw std::runtime_error(space.error());
    }
    const auto decision = lab::resources::assess(*policy, *space, 64 * 1024 * 1024);
    if (!decision || !decision->allowed) {
      throw std::runtime_error("GDN disk preflight refused");
    }
    const auto runtime = c::initialize_gpu();
    if (!runtime) {
      throw std::runtime_error(runtime.error());
    }
    auto tensors = c::load_tensors(input.string());
    const std::array<std::string, 6> names{"q", "k", "v", "decay", "beta", "initial"};
    std::vector<c::Tensor> values;
    for (const auto &name : names) {
      values.push_back(tensors.at(name));
    }
    if (values[0].ndim() != 4 || values[0].shape(0) > 2 || values[0].shape(1) > 16 ||
        values[0].shape(2) > 4 || values[0].shape(3) > 64 || values[2].shape(2) > 4 ||
        values[2].shape(3) > 8) {
      throw std::runtime_error("GDN work bound");
    }
    const auto objective = [&](std::span<const c::Tensor> x) {
      const auto result = c::gated_delta(x[0], x[1], x[2], x[3], x[4], x[5]);
      if (result.output.shape() != tensors.at("dy").shape() ||
          result.recurrent_state.shape() != tensors.at("ds").shape()) {
        throw std::runtime_error("GDN cotangent shape");
      }
      return c::mean(c::cast(result.output, c::DType::float32) * tensors.at("dy")) +
             c::mean(result.recurrent_state * tensors.at("ds"));
    };
    const auto gradients = c::value_and_grad(objective, {0, 1, 2, 3, 4, 5})(values);
    const auto result =
        c::gated_delta(values[0], values[1], values[2], values[3], values[4], values[5]);
    c::TensorMap observed{
        {"loss", gradients.value}, {"output", result.output}, {"state", result.recurrent_state}};
    for (std::size_t i = 0; i < names.size(); ++i) {
      observed.emplace("grad." + names[i], gradients.gradients[i]);
    }
    c::save_tensors(output.string(), observed);
    std::cout << "PASS GDN six-input VJP export\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
