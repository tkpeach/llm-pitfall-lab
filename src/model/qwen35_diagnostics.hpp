// 显式实验入口：复用正式模型的读出与前向，不由正常推理隐式启用。
#pragma once

#include "model/qwen35.hpp"

namespace lab::model {
struct ResidualPatch {
  int layer;             // 零起始层号，替换该层完整残差输出。
  int position;          // 当前完整输入中的零起始 token 位置。
  compute::Tensor value; // [1,1,hidden]，与运行中的残差 dtype 相同。
};

class Qwen35Diagnostics {
public:
  // 对未归一化残差应用模型自己的最终归一化和绑定输出投影。
  static compute::Tensor readout(const Qwen35 &model, const compute::Tensor &residual);
  // 仅接受新请求的完整输入；不直接替换缓存，仍按正式前向推进 KV/GDN 状态。
  static compute::Tensor forward(const Qwen35 &model,
                                 const std::vector<int> &tokens,
                                 Qwen35State &state,
                                 const ResidualPatch &patch,
                                 const Observer &observer = {});
};
} // namespace lab::model
