// 固定 macOS 文件原语：描述符生命周期、安全相对路径和内容摘要，供受控写入/检查点共用。
// 本层不判断资源额度或训练状态；失败抛异常，由业务接口转换为显式错误。
#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace lab::storage {
// 唯一拥有文件描述符的移动类型；析构关闭描述符，复制被禁止以避免双重关闭。
class Fd {
  int fd_ = -1;

public:
  explicit Fd(int fd = -1) noexcept : fd_(fd) {
  }

  ~Fd();

  Fd(Fd &&other) noexcept : fd_(std::exchange(other.fd_, -1)) {
  }

  Fd &operator=(Fd &&other) noexcept;
  Fd(const Fd &) = delete;
  Fd &operator=(const Fd &) = delete;

  int get() const noexcept {
    return fd_;
  }
};

struct Parent {
  Fd directory;
  std::string name;
};

// 已打开文件的字节数与 SHA-256，用于写入后核验和检查点清单。
struct Fingerprint {
  std::uint64_t bytes;
  std::string sha256;
};

[[noreturn]] void fail(std::string_view operation);
// 文件访问原语：相对已打开目录解析路径，并拒绝遍历符号链接。
// directory 要求真实目录；parent_at 返回相对路径父目录句柄和最后一级名称。
Fd directory(const std::filesystem::path &path);
Parent parent_at(int root, const std::filesystem::path &relative);
// 只打开指定目录中的普通文件；符号链接、非普通文件和不安全文件名均拒绝。
Fd file_at(int directory, std::string_view name);
struct stat stat_fd(int fd);
void sync(int fd);
void write_all(int fd, const char *bytes, std::size_t size);
// 从当前文件偏移读取到 EOF；超过 limit 或 I/O 失败时抛异常。
std::string read_all(int fd, std::size_t limit);
// 对文件描述符从头计算 SHA-256，并返回实际读取字节数。
Fingerprint fingerprint(int fd);
std::vector<std::string> entries(int directory);
} // namespace lab::storage
