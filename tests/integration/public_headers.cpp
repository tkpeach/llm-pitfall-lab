// 不添加 MLX SDK include 路径编译项目公开计算、模型与训练头文件，验证边界未泄漏后端依赖。
#include "compute/tensor.hpp"
#include "model/qwen35.hpp"
#include "training/qwen35.hpp"

#include <type_traits>

static_assert(!std::is_default_constructible_v<lab::compute::Tensor>);

int main() {
  return 0;
}
