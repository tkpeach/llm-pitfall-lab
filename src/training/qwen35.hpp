// 固定 Qwen 的短序列 LoRA/Adam 更新与完整恢复状态；模型数学继续由 model 承担。
#pragma once
#include "checkpoint/store.hpp"
#include "model/qwen35.hpp"
#include <span>

namespace lab::training {
struct Sample {
  std::vector<std::int32_t> tokens, labels;
  std::vector<float> mask;
};

struct AdamConfig {
  double learning_rate = 0.0001, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8;
  bool operator==(const AdamConfig &) const = default;
};

struct State {
  model::Qwen35Adapter adapter;
  compute::TensorMap first_moment, second_moment;
  compute::Tensor rng_key;
  std::uint64_t step = 0;
  std::vector<std::int32_t> sample_ids;
  std::vector<float> losses;
};

struct SampleSelection {
  std::int32_t index;
  compute::Tensor next_key;
};

SampleSelection select_sample(const State &, std::size_t sample_count);

struct Gradient {
  compute::Tensor loss;
  compute::TensorMap tensors;
};

// 校验与前向相同的输入上限、词表和显式监督 mask；不修改样本。
void validate_sample(const model::Qwen35Config &, const Sample &);
void validate_optimizer(const AdamConfig &);
State initialize(const model::Qwen35 &, int rank, float scale, std::uint64_t seed);
void validate_state(const model::Qwen35 &, const State &, std::size_t sample_count);
compute::Tensor loss(const model::Qwen35 &, const model::Qwen35Adapter &, const Sample &);
Gradient gradient(const model::Qwen35 &, const model::Qwen35Adapter &, const Sample &);
// 完整更新并求值、检查非有限后一次性替换状态；失败不提交 RNG 或训练进度。
void update(const model::Qwen35 &, State &, std::span<const Sample>, const AdamConfig &);

// 持有经过校验的状态和样本，连续更新期间外部只读。
class TrainingRun {
public:
  TrainingRun(const model::Qwen35 &, State, std::vector<Sample>, AdamConfig);
  void update();

  const State &state() const {
    return state_;
  }

  const std::vector<Sample> &samples() const {
    return samples_;
  }

private:
  const model::Qwen35 &model_;
  State state_;
  std::vector<Sample> samples_;
  AdamConfig optimizer_;
};

// 张量导出用于数值观察与完整状态序列化；不包含冻结基座。
compute::TensorMap state_tensors(const State &);
// 保存走正式写入/检查点容器；恢复校验身份、布局、配置与数据进度，不自动回退。
checkpoint::Verified save(const std::filesystem::path &root,
                          const resources::Policy &,
                          const checkpoint::Identity &,
                          std::string name,
                          const State &,
                          const AdamConfig &,
                          bool adapter_only = false);
State restore(const std::filesystem::path &root,
              std::string_view name,
              const checkpoint::Identity &,
              const model::Qwen35 &,
              const AdamConfig &,
              std::size_t sample_count);
model::Qwen35Adapter load_adapter(const std::filesystem::path &root,
                                  std::string_view name,
                                  const checkpoint::Identity &,
                                  const model::Qwen35 &);
} // namespace lab::training
