// 在正式使用前核对源模型身份、转换记录、文件摘要、分片索引和张量语义。
#include "model/qwen35_loader.hpp"

#include "storage/files.hpp"
#include <nlohmann/json.hpp>

#include <set>
#include <stdexcept>
#include <utility>

namespace lab::model {
namespace compute = lab::compute;
namespace fs = std::filesystem;
using Json = nlohmann::json;

namespace {
constexpr auto repository = "Qwen/Qwen3.5-4B";
constexpr auto revision = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a";
const std::string prefix = "language_model.model.";

std::string layer_name(int i) {
  return prefix + "layers." + std::to_string(i) + ".";
}

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::string read_file(const fs::path &directory, const std::string &file, std::size_t limit) {
  auto dir = storage::directory(directory);
  auto fd = storage::file_at(dir.get(), file);
  return storage::read_all(fd.get(), limit);
}
} // namespace

LoadedQwen35 load_qwen35_artifact(const fs::path &directory) {
  auto config = Qwen35Config::parse(read_file(directory, "config.json", 64 * 1024));
  TensorMap weights;
  const auto manifest = Json::parse(read_file(directory, "artifact.json", 1024 * 1024));
  require(manifest.at("schema_version") == 1 && manifest.at("repository") == repository &&
              manifest.at("revision") == revision && manifest.at("component") == "language_only",
          "artifact source identity mismatch");
  const auto &conversion = manifest.at("conversion");
  require(conversion.at("mlx") == "0.32.4" && conversion.at("mlx_lm") == "0.32.2" &&
              conversion.at("bits") == 4 && conversion.at("group_size") == 64 &&
              conversion.at("mode") == "affine" && conversion.at("dtype") == "bfloat16",
          "unsupported artifact conversion identity");
  auto dir = storage::directory(directory);
  std::set<std::string> verified_files;
  std::uint64_t bytes = 0;
  for (const auto &[name, entry] : manifest.at("files").items()) {
    require(fs::path(name).filename() == name && name != "." && name != "..",
            "invalid artifact filename");
    auto fd = storage::file_at(dir.get(), name);
    const auto actual = storage::fingerprint(fd.get());
    require(actual.bytes == entry.at("bytes").get<std::uint64_t>() &&
                actual.sha256 == entry.at("sha256").get<std::string>(),
            "artifact digest mismatch: " + name);
    bytes += actual.bytes;
    require(bytes <= 3ULL * 1024 * 1024 * 1024, "artifact exceeds 3 GiB bound");
    verified_files.insert(name);
  }
  for (const auto *name : {"config.json",
                           "model.safetensors.index.json",
                           "tokenizer.json",
                           "tokenizer_config.json",
                           "chat_template.jinja"}) {
    require(verified_files.contains(name),
            std::string("unverified required artifact file: ") + name);
  }
  const auto index = Json::parse(read_file(directory, "model.safetensors.index.json", 1024 * 1024));
  std::set<std::string> shards;
  for (const auto &[name, shard] : index.at("weight_map").items()) {
    (void)name;
    require(shard.is_string() && verified_files.contains(shard.get<std::string>()),
            "unverified tensor shard");
    shards.insert(shard.get<std::string>());
  }
  for (const auto &shard : shards) {
    auto tensors = compute::load_tensors((directory / shard).string());
    for (auto &[name, tensor] : tensors) {
      require(index.at("weight_map").contains(name) && index.at("weight_map").at(name) == shard,
              "tensor does not match shard index: " + name);
      require(weights.emplace(name, std::move(tensor)).second, "duplicate tensor: " + name);
    }
  }
  require(weights.size() == index.at("weight_map").size(), "missing indexed tensors");
  std::set<std::string> expected;
  auto check = [&](const std::string &name, compute::Shape shape, bool packed = false) {
    require(weights.contains(name), "missing weight: " + name);
    const auto &w = weights.at(name);
    require(w.shape() == shape, "weight shape mismatch: " + name);
    require(packed
                ? w.dtype() == compute::DType::uint32
                : (w.dtype() == compute::DType::bfloat16 || w.dtype() == compute::DType::float32),
            "weight dtype mismatch: " + name);
    expected.insert(name);
  };
  auto matrix = [&](const std::string &name, int out, int in) {
    // 逻辑矩阵的形状是 [输出特征数, 输入特征数]，转置后与输入相乘。
    // 制品将 4-bit 权重打包存储：每个 uint32 放 8 个权重；每 64 个输入特征共用一组 scale 和 bias。
    // 反量化关系：权重值 = 量化编码 × scale + bias。
    check(name + ".weight", {out, in / 8}, true);
    check(name + ".scales", {out, in / 64});
    check(name + ".biases", {out, in / 64});
  };
  const auto &c = config;
  matrix(prefix + "embed_tokens", c.vocab, c.hidden);
  check(prefix + "norm.weight", {c.hidden});
  for (int i = 0; i < c.layers; ++i) {
    const auto p = layer_name(i);
    check(p + "input_layernorm.weight", {c.hidden});
    check(p + "post_attention_layernorm.weight", {c.hidden});
    matrix(p + "mlp.gate_proj", c.intermediate, c.hidden);
    matrix(p + "mlp.up_proj", c.intermediate, c.hidden);
    matrix(p + "mlp.down_proj", c.hidden, c.intermediate);
    if ((i + 1) % c.attention_interval == 0) {
      matrix(p + "self_attn.q_proj", c.heads * c.head_dim * 2, c.hidden);
      matrix(p + "self_attn.k_proj", c.kv_heads * c.head_dim, c.hidden);
      matrix(p + "self_attn.v_proj", c.kv_heads * c.head_dim, c.hidden);
      matrix(p + "self_attn.o_proj", c.hidden, c.heads * c.head_dim);
      check(p + "self_attn.q_norm.weight", {c.head_dim});
      check(p + "self_attn.k_norm.weight", {c.head_dim});
    } else {
      const int kd = c.key_heads * c.key_dim, vd = c.value_heads * c.value_dim, cd = 2 * kd + vd;
      // Q、K、V 的权重按输出特征方向拼成一张矩阵，行数是 kd + kd + vd，列数是 hidden。
      // 记作 W_qkv = [W_q; W_k; W_v]，后续一次矩阵乘就能同时得到三路投影结果。
      matrix(p + "linear_attn.in_proj_qkv", cd, c.hidden);
      matrix(p + "linear_attn.in_proj_z", vd, c.hidden);
      matrix(p + "linear_attn.in_proj_a", c.value_heads, c.hidden);
      matrix(p + "linear_attn.in_proj_b", c.value_heads, c.hidden);
      matrix(p + "linear_attn.out_proj", c.hidden, vd);
      check(p + "linear_attn.conv1d.weight", {cd, c.conv_kernel, 1});
      check(p + "linear_attn.norm.weight", {c.value_dim});
      check(p + "linear_attn.A_log", {c.value_heads});
      check(p + "linear_attn.dt_bias", {c.value_heads});
    }
  }
  require(expected.size() == weights.size(), "unexpected tensor outside fixed text model");
  return {std::move(config), std::move(weights)};
}

} // namespace lab::model
