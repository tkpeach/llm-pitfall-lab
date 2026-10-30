// 版本化检查点的保存与核验接口：控制状态用 JSON，张量保持独立文件，整体原子发布。
// 这里只保证容器完整性与运行身份；哪些训练状态必须保存由后续运行控制/模型模块负责。
#pragma once
#include "resources/preflight.hpp"
#include <map>

namespace lab::checkpoint {
// 检查点身份由模型、数据、模板和配置共同确定；恢复时必须逐项匹配。
struct Identity {
  std::string model, data, template_id, configuration;
  bool operator==(const Identity &) const = default;
};

struct InputFile {
  std::string name;
  std::filesystem::path source;
};

struct Artifact {
  std::string name;
  std::uint64_t bytes;
  std::string sha256;
};

struct Request {
  std::string name;
  Identity identity;
  std::string control_json;
  std::vector<InputFile> files;
  std::uint64_t peak_bytes;
};

// 保存或核验成功后的摘要；control_json 是容器内状态，artifacts 列出已校验的张量/附件文件。
struct Verified {
  std::filesystem::path directory;
  Identity identity;
  std::string control_json;
  std::vector<Artifact> artifacts;
};

// 输入：项目根、资源策略和待保存请求。输出：发布后的核验信息；失败时保留旧版本。
std::expected<Verified, std::string>
save(const std::filesystem::path &root, const resources::Policy &policy, const Request &request);
// 输入：项目根、显式版本名和预期身份。输出：完整性及身份均通过的检查点；不会猜测“最新版本”。
std::expected<Verified, std::string>
verify(const std::filesystem::path &root, std::string_view name, const Identity &expected);
// CLI 输入/报告与容器格式一起维护，不让命令入口复制检查点校验规则。
// 输入：CLI JSON 文本。输出：经过字段和路径契约校验的请求或身份；格式错误返回原因。
std::expected<Request, std::string> parse_request(std::string_view text);
std::expected<Identity, std::string> parse_identity(std::string_view text);
// 将已核验检查点摘要序列化为 CLI JSON 报告。
std::string report_json(const Verified &checkpoint);
} // namespace lab::checkpoint
