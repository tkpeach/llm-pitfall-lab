// 验证请求缓存的类型、完整性、shape、dtype 与 offset 拒绝契约。
#include "compute/mlx_runtime.hpp"
#include "model/qwen35.hpp"

#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace compute = lab::compute;
using Json = nlohmann::json;

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <class F> void reject(F operation, const char *message) {
  try {
    operation();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error(message);
}

std::vector<lab::model::LayerState> empty_layers(const lab::model::Qwen35Config &config) {
  std::vector<lab::model::LayerState> layers;
  for (int layer = 0; layer < config.layers; ++layer) {
    if ((layer + 1) % config.attention_interval == 0) {
      layers.emplace_back(lab::model::AttentionState{});
    } else {
      layers.emplace_back(lab::model::DeltaState{});
    }
  }
  return layers;
}

int main(int argc, char **argv) {
  const auto runtime = lab::compute::initialize_gpu();
  if (!runtime) {
    throw std::runtime_error(runtime.error());
  }
  require(argc == 2, "expected configuration fixture");
  std::ifstream file(argv[1]);
  Json json;
  file >> json;
  const auto config = lab::model::Qwen35Config::parse(json.dump());

  auto layers = empty_layers(config);
  lab::model::validate_state(config, 0, layers);

  auto wrong_type = layers;
  wrong_type[0] = lab::model::AttentionState{};
  reject(
      [&] {
        lab::model::validate_state(config, 0, wrong_type);
      },
      "wrong cache variant was accepted");
  reject(
      [&] {
        lab::model::validate_state(config, -1, layers);
      },
      "negative offset was accepted");
  reject(
      [&] {
        lab::model::validate_state(config, config.max_positions + 1, layers);
      },
      "offset beyond model limit was accepted");

  auto incomplete = empty_layers(config);
  auto &incomplete_delta = std::get<lab::model::DeltaState>(incomplete[0]);
  incomplete_delta.conv_history =
      compute::zeros({1, config.conv_kernel - 1, 8192}, compute::DType::bfloat16);
  reject(
      [&] {
        lab::model::validate_state(config, 1, incomplete);
      },
      "incomplete delta cache was accepted");

  auto bad_shape = empty_layers(config);
  auto &shape_delta = std::get<lab::model::DeltaState>(bad_shape[0]);
  shape_delta.conv_history =
      compute::zeros({1, config.conv_kernel - 1, 8192}, compute::DType::bfloat16);
  shape_delta.recurrent = compute::zeros({1, 1, 1, 1}, compute::DType::float32);
  reject(
      [&] {
        lab::model::validate_state(config, 1, bad_shape);
      },
      "misaligned delta cache shape was accepted");

  auto bad_dtype = empty_layers(config);
  auto &dtype_delta = std::get<lab::model::DeltaState>(bad_dtype[0]);
  dtype_delta.conv_history =
      compute::zeros({1, config.conv_kernel - 1, 8192}, compute::DType::float32);
  dtype_delta.recurrent = compute::zeros({1, config.value_heads, config.value_dim, config.key_dim},
                                         compute::DType::float32);
  reject(
      [&] {
        lab::model::validate_state(config, 1, bad_dtype);
      },
      "wrong convolution cache dtype was accepted");
}
