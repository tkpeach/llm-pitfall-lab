// 计算运行时的初始化接口与设备身份信息，供实际计算入口和集成测试共用。
// 这里只约定运行时准备能力，不暴露固定数值样例或测试断言。

#pragma once

#include <expected>
#include <string>

namespace lab::compute {
struct RuntimeInfo {
  // 初始化时实际选中的设备名称及已链接 MLX 版本。
  std::string device_name;
  std::string mlx_version;
};

// 在 worker 的其他 MLX 操作或线程启动前调用；返回实际 GPU 与 MLX
// 版本，不执行数值测试；失败返回原因。
std::expected<RuntimeInfo, std::string> initialize_gpu();
} // namespace lab::compute
