// Compile the public compute and model headers without adding MLX SDK include paths.
#include "compute/tensor.hpp"
#include "model/qwen35.hpp"

#include <type_traits>

static_assert(!std::is_default_constructible_v<lab::compute::Tensor>);

int main() {
  return 0;
}
