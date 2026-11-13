// 真实模型上的诊断契约：只读读出、无操作替换与非法干预拒绝。
#include "compute/mlx_runtime.hpp"
#include "model/qwen35_diagnostics.hpp"
#include <iostream>
#include <stdexcept>

namespace c = lab::compute;
namespace m = lab::model;

void check(bool ok, const char *message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

int main(int argc, char **argv) {
  try {
    check(argc == 2, "artifact required");
    auto runtime = c::initialize_gpu();
    check(bool(runtime), "Metal required");
    m::Qwen35 model(argv[1]);
    const std::vector<int> tokens{1, 2, 3};
    m::TensorMap residuals;
    auto state = model.make_state();
    auto logits = model.forward(tokens, state, [&](std::string_view name, const c::Tensor &value) {
      if (name == "layer.7" || name == "layer.31") {
        residuals.insert_or_assign(std::string(name), value);
      }
    });
    check(c::equal(logits, m::Qwen35Diagnostics::readout(model, residuals.at("layer.31"))),
          "final readout differs");
    for (int layer : {7, 31}) {
      auto patched_state = model.make_state();
      m::ResidualPatch patch{
          layer, 1, c::slice(residuals.at("layer." + std::to_string(layer)), 1, 1, 2)};
      auto actual = m::Qwen35Diagnostics::forward(model, tokens, patched_state, patch);
      check(c::equal(actual, logits), "no-op patch changed logits");
      auto baseline_cache = model.state_tensors(state);
      auto patched_cache = model.state_tensors(patched_state);
      for (const auto &[name, value] : baseline_cache) {
        check(c::equal(value, patched_cache.at(name)), "no-op patch changed request cache");
      }
    }
    int rejected = 0;
    auto expect_rejection = [&](int layer, int position, const c::Tensor &value, bool used) {
      auto candidate_state = used ? state : model.make_state();
      try {
        m::ResidualPatch patch{layer, position, value};
        (void)m::Qwen35Diagnostics::forward(model, tokens, candidate_state, patch);
      } catch (const std::exception &) {
        ++rejected;
      }
    };
    const auto valid = c::slice(residuals.at("layer.7"), 1, 1, 2);
    expect_rejection(-1, 1, valid, false);
    expect_rejection(32, 1, valid, false);
    expect_rejection(7, -1, valid, false);
    expect_rejection(7, 3, valid, false);
    expect_rejection(7, 1, valid, true);
    expect_rejection(7, 1, c::zeros({1, 2, 2560}, valid.dtype()), false);
    expect_rejection(7, 1, c::cast(valid, c::DType::float32), false);
    check(rejected == 7, "invalid diagnostic intervention accepted");
    std::cout
        << "PASS: final readout, two no-op logits/cache comparisons, seven invalid interventions\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
