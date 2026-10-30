// 固定 Qwen3.5-4B 执行制品身份、文件与张量语义校验；与前向计算分离。
#pragma once

#include "model/qwen35.hpp"

namespace lab::model {

struct LoadedQwen35 {
  Qwen35Config config;
  TensorMap weights;
};

// 输入：执行制品目录。输出：固定配置与已核验权重；身份、摘要、分片或张量语义不符时抛异常。
LoadedQwen35 load_qwen35_artifact(const std::filesystem::path &directory);

} // namespace lab::model
