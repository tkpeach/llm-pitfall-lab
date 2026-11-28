#pragma once
#include <cstdint>

namespace lab::training {
// 固定 D5 张量集合的文件头、控制文件、清单与目录余量。
constexpr std::uint64_t checkpoint_metadata_room = 512 * 1024;

constexpr std::uint64_t publish_peak(std::uint64_t staged_file_bytes) {
  return staged_file_bytes + checkpoint_metadata_room;
}

constexpr std::uint64_t staging_peak(std::uint64_t tensor_bytes) {
  const auto staged_file = tensor_bytes + checkpoint_metadata_room;
  return staged_file + publish_peak(staged_file);
}
} // namespace lab::training
