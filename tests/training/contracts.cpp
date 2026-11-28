// 训练数据/优化器的确定性拒绝行为；不初始化 GPU 或加载目标权重。
#include "training/checkpoint_space.hpp"
#include "training/qwen35.hpp"
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace t = lab::training;

void require(bool value) {
  if (!value) {
    throw std::runtime_error("training host contract failed");
  }
}

template <class F> void rejected(F action) {
  bool failed = false;
  try {
    action();
  } catch (const std::invalid_argument &) {
    failed = true;
  }
  require(failed);
}

int main(int argc, char **argv) {
  if (argc != 2) {
    return 2;
  }
  std::ifstream stream(argv[1]);
  std::string json((std::istreambuf_iterator<char>(stream)), {});
  const auto config = lab::model::Qwen35Config::parse(json);
  const t::Sample valid{{1, 2, 3}, {2, 3, 4}, {0, 1, 1}};
  t::validate_sample(config, valid);
  for (int kind = 0; kind < 7; ++kind) {
    auto sample = valid;
    if (kind == 0) {
      sample.tokens.clear();
    }
    if (kind == 1) {
      sample.labels.pop_back();
    }
    if (kind == 2) {
      sample.mask = {0, 0, 0};
    }
    if (kind == 3) {
      sample.mask[0] = 0.5f;
    }
    if (kind == 4) {
      sample.labels[0] = config.vocab;
    }
    if (kind == 5) {
      sample.tokens[0] = -1;
    }
    if (kind == 6) {
      sample.mask[0] = std::numeric_limits<float>::quiet_NaN();
    }
    rejected([&] {
      t::validate_sample(config, sample);
    });
  }
  // 模拟恰够两阶段写入的卷：暂存后的第二次检查只为发布预留。
  const lab::resources::Policy policy{1000, 800, 200, {}};
  constexpr auto payload = 4 * 1024 * 1024;
  const auto available = policy.min_free_bytes + t::staging_peak(payload);
  const auto source_size = payload + t::checkpoint_metadata_room;
  auto allowed = [&](auto free_bytes, auto peak) {
    return lab::resources::assess(policy, {std::nullopt, free_bytes}, peak).value().allowed;
  };
  require(allowed(available, t::staging_peak(payload)));
  require(allowed(available - source_size, t::publish_peak(source_size)));
  require(!allowed(available - source_size - 1, t::publish_peak(source_size)));

  t::validate_optimizer({});
  for (int kind = 0; kind < 5; ++kind) {
    t::AdamConfig adam;
    if (kind == 0) {
      adam.learning_rate = 0;
    }
    if (kind == 1) {
      adam.beta1 = 1;
    }
    if (kind == 2) {
      adam.beta2 = -0.1;
    }
    if (kind == 3) {
      adam.epsilon = 0;
    }
    if (kind == 4) {
      adam.learning_rate = std::numeric_limits<double>::infinity();
    }
    rejected([&] {
      t::validate_optimizer(adam);
    });
  }
}
