// 项目 Tensor 句柄与 MLX 实现文件之间的私有桥接，不暴露给模型和公共调用方。
#pragma once

#include "compute/tensor.hpp"
#include <mlx/mlx.h>

namespace lab::compute {

class TransformAccess {
public:
  static Tensor wrap(mlx::core::array value);
  static const mlx::core::array &native(const Tensor &value);
};

} // namespace lab::compute
