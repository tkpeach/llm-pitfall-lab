// 定义磁盘策略、卷空间快照与峰值决策接口；轻量实现不递归统计项目文件占用。
// 项目使用量未知时明确返回空值，不代表已预留额度或具备并发写入保护。

#pragma once
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace lab::resources {
struct Policy {
  std::uint64_t project_limit_bytes;
  std::uint64_t warning_bytes;
  std::uint64_t min_free_bytes;
  std::vector<std::filesystem::path> extra_owned_paths;
};

struct Snapshot {
  // 当前轻量检查不遍历文件，因此项目占用未知；卷可用空间仍会读取。
  std::optional<std::uint64_t> allocated_bytes;
  std::uint64_t available_bytes = 0;
};

struct Decision {
  bool allowed = false;
  bool warning = false;
  std::uint64_t max_growth_bytes = 0;
  std::uint64_t requested_peak_bytes = 0;
  std::string reason;
};

// 配置无效即拒绝，不用默认阈值掩盖拼写、类型或缺失项错误。
std::expected<Policy, std::string> parse_policy(std::string_view text);
// 输入：TOML 文件路径。输出：已校验策略；读取、解析或策略关系错误返回原因。
std::expected<Policy, std::string> load_policy(const std::filesystem::path &file);
// 输入：项目根和策略。输出：卷可用空间快照；检查路径归属但不递归统计项目文件。
std::expected<Snapshot, std::string> inspect(const std::filesystem::path &root,
                                             const Policy &policy);
// 输入：策略、只读空间快照和本次预计新增峰值。输出：是否允许及原因；不创建额度预留。
std::expected<Decision, std::string>
assess(const Policy &policy, const Snapshot &snapshot, std::uint64_t peak);
std::string report_json(const Policy &policy, const Snapshot &snapshot, const Decision &decision);
} // namespace lab::resources
