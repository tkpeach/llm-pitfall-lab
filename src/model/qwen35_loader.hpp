// Fixed Qwen3.5-4B artifact identity and weight verification, separate from forward math.
#pragma once

#include "model/qwen35.hpp"

namespace lab::model {

struct LoadedQwen35 {
  Qwen35Config config;
  TensorMap weights;
};

LoadedQwen35 load_qwen35_artifact(const std::filesystem::path &directory);

} // namespace lab::model
