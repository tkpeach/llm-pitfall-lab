// 解析并严格限制为仓库固定的 Qwen3.5-4B 文本模型结构，不接受近似或部分兼容配置。
#include "model/qwen35.hpp"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace lab::model {
using Json = nlohmann::json;

namespace {
void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}
} // namespace

Qwen35Config Qwen35Config::parse(const std::string &text) {
  const auto root = Json::parse(text);
  require(root.at("model_type") == "qwen3_5",
          "expected Qwen3.5 conditional-generation configuration");
  const auto &t = root.at("text_config");
  const auto &rope = t.at("rope_parameters");
  for (const auto *name : {"hidden_size",
                           "intermediate_size",
                           "num_hidden_layers",
                           "num_attention_heads",
                           "num_key_value_heads",
                           "head_dim",
                           "vocab_size",
                           "linear_num_key_heads",
                           "linear_num_value_heads",
                           "linear_key_head_dim",
                           "linear_value_head_dim",
                           "linear_conv_kernel_dim",
                           "full_attention_interval",
                           "max_position_embeddings"}) {
    require(t.at(name).is_number_integer(),
            std::string("expected integer text configuration: ") + name);
  }
  Qwen35Config c;
  // hidden_size 表示每个 token 的隐藏向量有多少个特征。
  // 因此一批输入的形状是 [batch, token数, hidden_size]；它不是 token 的字段列表。
  c.hidden = t.at("hidden_size");
  c.intermediate = t.at("intermediate_size");
  c.layers = t.at("num_hidden_layers");
  c.heads = t.at("num_attention_heads");
  c.kv_heads = t.at("num_key_value_heads");
  c.head_dim = t.at("head_dim");
  c.vocab = t.at("vocab_size");
  c.key_heads = t.at("linear_num_key_heads");
  c.value_heads = t.at("linear_num_value_heads");
  c.key_dim = t.at("linear_key_head_dim");
  c.value_dim = t.at("linear_value_head_dim");
  c.conv_kernel = t.at("linear_conv_kernel_dim");
  c.attention_interval = t.at("full_attention_interval");
  c.max_positions = t.at("max_position_embeddings");
  c.eps = t.at("rms_norm_eps");
  c.rope_base = rope.at("rope_theta");
  c.rotary_factor = rope.at("partial_rotary_factor");
  require(c.hidden == 2560 && c.intermediate == 9216 && c.layers == 32 && c.heads == 16 &&
              c.kv_heads == 4 && c.head_dim == 256 && c.vocab == 248320 && c.key_heads == 16 &&
              c.value_heads == 32 && c.key_dim == 128 && c.value_dim == 128 && c.conv_kernel == 4 &&
              c.attention_interval == 4 && c.max_positions == 262144 && c.eps == 1e-6f &&
              c.rope_base == 10000000.f && c.rotary_factor == 0.25f,
          "unsupported configuration: only the fixed Qwen3.5-4B text geometry is supported");
  require(t.at("tie_word_embeddings") == true && root.at("tie_word_embeddings") == true &&
              t.at("attention_bias") == false && t.at("attn_output_gate") == true &&
              t.at("hidden_act") == "silu" && t.at("dtype") == "bfloat16" &&
              t.at("model_type") == "qwen3_5_text" &&
              rope.value("rope_type", rope.value("type", "")) == "default",
          "unsupported text attention, embedding or dtype configuration");
  const auto &types = t.at("layer_types");
  require(types.is_array() && types.size() == static_cast<std::size_t>(c.layers),
          "invalid layer_types");
  for (int i = 0; i < c.layers; ++i) {
    require(types[i] == ((i + 1) % c.attention_interval ? "linear_attention" : "full_attention"),
            "layer_types disagree with full_attention_interval");
  }
  const auto &q = root.at("quantization");
  require(q.size() == 3 && q.at("bits") == 4 && q.at("group_size") == 64 &&
              q.at("mode") == "affine",
          "expected uniform affine 4-bit group-64 weights");
  return c;
}

} // namespace lab::model
