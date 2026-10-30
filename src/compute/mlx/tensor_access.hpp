// Private bridge between project Tensor handles and the MLX implementation files.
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
