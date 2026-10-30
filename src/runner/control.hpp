// 训练循环的信号暂停控制与安全更新边界保存协调。
#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <signal.h>
#include <string>

namespace lab::runner {

enum class BoundaryAction {
  continue_training,
  paused
};

struct RunResult {
  std::uint64_t completed_steps;
  bool paused;
};

class PauseControl {
public:
  PauseControl() = default;
  PauseControl(const PauseControl &) = delete;
  PauseControl &operator=(const PauseControl &) = delete;
  ~PauseControl();

  // 安装 SIGINT/SIGTERM 处理器；worker 启动且开始 GPU 工作前调用一次，重复安装返回错误。
  std::expected<void, std::string> install();
  // 查询处理器是否已安装，以及是否收到暂停信号；不执行保存。
  bool installed() const noexcept;
  bool requested() const noexcept;

  // 在安全边界调用：未请求暂停时继续；收到请求时调用 save，成功后返回 paused，失败则返回错误。
  std::expected<BoundaryAction, std::string>
  at_safe_boundary(const std::function<std::expected<void, std::string>()> &save);

private:
  bool installed_ = false;
  struct sigaction old_sigint_{};
  struct sigaction old_sigterm_{};
};

using UpdateStep = std::function<std::expected<void, std::string>()>;
using SaveCheckpoint =
    std::function<std::expected<void, std::string>(std::uint64_t completed_steps)>;

// 输入：已有步数、目标步数、单步更新和检查点回调。输出：完成步数及是否暂停；
// 入口和每次完整更新后检查暂停，绝不在未完成的更新中间保存。
std::expected<RunResult, std::string> run(PauseControl &control,
                                          std::uint64_t completed_steps,
                                          std::uint64_t total_steps,
                                          const UpdateStep &update,
                                          const SaveCheckpoint &save);

} // namespace lab::runner
