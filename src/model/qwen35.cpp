// 参考固定 MLX-LM 0.32.2 的 Qwen3.5 语言结构；张量计算经项目接口执行。
// 制品来源和摘要在张量加载前核验，不从研究目录或 Python 运行时加载模型。
#include "model/qwen35.hpp"
#include "compute/gated_delta.hpp"
#include "model/qwen35_loader.hpp"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace lab::model {
namespace mx = lab::compute;
namespace fs = std::filesystem;

namespace {
const std::string prefix = "language_model.model.";

std::string layer_name(int i) {
  return prefix + "layers." + std::to_string(i) + ".";
}

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

mx::Tensor cut(const mx::Tensor &x, int axis, int start, int end) {
  return mx::slice(x, axis, start, end);
}
} // namespace

Qwen35::Qwen35(const fs::path &directory) {
  auto loaded = load_qwen35_artifact(directory);
  config_ = std::move(loaded.config);
  weights_ = std::move(loaded.weights);
}

Qwen35State Qwen35::make_state() const {
  std::vector<LayerState> layers;
  layers.reserve(config_.layers);
  for (int layer = 0; layer < config_.layers; ++layer) {
    if ((layer + 1) % config_.attention_interval == 0) {
      layers.emplace_back(AttentionState{});
    } else {
      layers.emplace_back(DeltaState{});
    }
  }
  return {0, std::move(layers)};
}

mx::Tensor Qwen35::linear(const mx::Tensor &x, const std::string &name) const {
  return mx::quantized_matmul(x,
                              weights_.at(name + ".weight"),
                              weights_.at(name + ".scales"),
                              weights_.at(name + ".biases"),
                              true,
                              64,
                              4);
}

mx::Tensor Qwen35::norm(const mx::Tensor &x, const std::string &name) const {
  return mx::rms_norm(x, weights_.at(name + ".weight"), config_.eps);
}

mx::Tensor Qwen35::attention(const mx::Tensor &x, int i, int offset, AttentionState &state) const {
  const auto &c = config_;
  const auto p = layer_name(i) + "self_attn.";
  const int n = x.shape(1);
  auto qg = mx::split(mx::reshape(linear(x, p + "q_proj"), {1, n, c.heads, c.head_dim * 2}), 2, -1);
  // Attention tensors are [batch, heads, sequence, head_dim] before cache append.
  auto q = mx::transpose(norm(qg[0], p + "q_norm"), {0, 2, 1, 3});
  auto k = mx::transpose(
      norm(mx::reshape(linear(x, p + "k_proj"), {1, n, c.kv_heads, c.head_dim}), p + "k_norm"),
      {0, 2, 1, 3});
  auto v = mx::transpose(mx::reshape(linear(x, p + "v_proj"), {1, n, c.kv_heads, c.head_dim}),
                         {0, 2, 1, 3});
  q = mx::rotary_embedding(
      q, static_cast<int>(c.head_dim * c.rotary_factor), c.rope_base, 1.f, offset);
  k = mx::rotary_embedding(
      k, static_cast<int>(c.head_dim * c.rotary_factor), c.rope_base, 1.f, offset);
  if (state.keys) {
    k = mx::concatenate({*state.keys, k}, 2);
    v = mx::concatenate({*state.values, v}, 2);
  }
  state.keys = k;
  state.values = v;
  // Explicit absolute positions also cover chunked prefill with a nonzero offset.
  auto mask = mx::causal_mask(offset, n);
  auto out = mx::scaled_dot_product_attention(
      q, k, v, 1.f / std::sqrt(static_cast<float>(c.head_dim)), mask);
  out = mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {1, n, c.heads * c.head_dim});
  return linear(out * mx::sigmoid(mx::reshape(qg[1], {1, n, c.heads * c.head_dim})), p + "o_proj");
}

mx::Tensor
Qwen35::delta(const mx::Tensor &x, int i, DeltaState &state, const Observer &observer) const {
  const auto &c = config_;
  const auto p = layer_name(i) + "linear_attn.";
  const int n = x.shape(1), kd = c.key_heads * c.key_dim, vd = c.value_heads * c.value_dim,
            cd = 2 * kd + vd;
  auto trace = [&](const std::string &name, const mx::Tensor &value) {
    if (observer) {
      observer("layer." + std::to_string(i) + ".delta." + name, value);
    }
  };
  auto qkv = linear(x, p + "in_proj_qkv");
  trace("qkv", qkv);
  auto previous =
      state.conv_history ? *state.conv_history : mx::zeros({1, c.conv_kernel - 1, cd}, x.dtype());
  auto joined = mx::concatenate({previous, qkv}, 1);
  state.conv_history =
      mx::contiguous(cut(joined, 1, joined.shape(1) - (c.conv_kernel - 1), joined.shape(1)));
  auto conv_pre = mx::depthwise_conv1d(joined, weights_.at(p + "conv1d.weight"), 1, 0, 1, cd);
  trace("conv_pre", conv_pre);
  auto conv = mx::silu(conv_pre);
  trace("conv", conv);
  auto q = mx::reshape(cut(conv, 2, 0, kd), {1, n, c.key_heads, c.key_dim});
  auto k = mx::reshape(cut(conv, 2, kd, 2 * kd), {1, n, c.key_heads, c.key_dim});
  auto v = mx::reshape(cut(conv, 2, 2 * kd, cd), {1, n, c.value_heads, c.value_dim});
  const float inv = 1.f / std::sqrt(static_cast<float>(c.key_dim));
  // Fold the read scale into normalized q; keep q/k normalization and scale in BF16.
  q = mx::scalar_f32(inv * inv, q.dtype()) * mx::rms_norm(q, std::nullopt, 1e-6f * inv * inv);
  k = mx::scalar_f32(inv, k.dtype()) * mx::rms_norm(k, std::nullopt, 1e-6f * inv * inv);
  auto decay = mx::compute_decay(
      linear(x, p + "in_proj_a"), weights_.at(p + "dt_bias"), weights_.at(p + "A_log"));
  auto beta = mx::sigmoid(linear(x, p + "in_proj_b"));
  trace("q", q);
  trace("k", k);
  trace("v", v);
  trace("decay", decay);
  trace("beta", beta);
  // C++ SDK's native GDN accepts normalized q/k and multiplicative decay.
  auto updated = compute::gated_delta(q, k, v, decay, beta, state.recurrent);
  state.recurrent = updated.recurrent_state;
  trace("raw_out", updated.output);
  auto z = mx::reshape(linear(x, p + "in_proj_z"), {1, n, c.value_heads, c.value_dim});
  trace("z", z);
  auto normalized = norm(updated.output, p + "norm");
  trace("normalized", normalized);
  auto gated =
      mx::cast(mx::cast(normalized, mx::DType::float32) * mx::silu(mx::cast(z, mx::DType::float32)),
               x.dtype());
  trace("gated", gated);
  auto output = linear(mx::reshape(gated, {1, n, vd}), p + "out_proj");
  trace("out", output);
  return output;
}

mx::Tensor Qwen35::forward(const std::vector<int> &tokens,
                           Qwen35State &state,
                           const Observer &observer) const {
  const auto &c = config_;
  require(!tokens.empty() && tokens.size() <= static_cast<std::size_t>(c.max_positions),
          "invalid token count");
  require(state.offset <= c.max_positions - static_cast<int>(tokens.size()),
          "invalid request cache progress");
  for (int id : tokens) {
    require(id >= 0 && id < c.vocab, "token id outside vocabulary");
  }
  validate_state(c, state.offset, state.layers);
  auto ids = mx::from_i32(tokens, {1, static_cast<int>(tokens.size())});
  const auto ep = prefix + "embed_tokens";
  // Gather packed embedding rows first; never expand the complete vocabulary matrix.
  auto x = mx::dequantize(mx::take(weights_.at(ep + ".weight"), ids, 0),
                          mx::take(weights_.at(ep + ".scales"), ids, 0),
                          mx::take(weights_.at(ep + ".biases"), ids, 0),
                          64,
                          4);
  if (observer) {
    observer("embedding", x);
  }
  for (int i = 0; i < c.layers; ++i) {
    const auto p = layer_name(i);
    auto input = norm(x, p + "input_layernorm");
    const auto trace_prefix = "layer." + std::to_string(i) + ".";
    if (observer) {
      observer(trace_prefix + "inputnorm", input);
    }
    auto mixed = (i + 1) % c.attention_interval == 0
                     ? attention(input, i, state.offset, std::get<AttentionState>(state.layers[i]))
                     : delta(input, i, std::get<DeltaState>(state.layers[i]), observer);
    x = x + mixed;
    auto h = norm(x, p + "post_attention_layernorm");
    auto gate = linear(h, p + "mlp.gate_proj"), up = linear(h, p + "mlp.up_proj");
    auto glu = mx::swiglu(gate, up);
    auto mlp_out = linear(glu, p + "mlp.down_proj");
    if (observer) {
      observer(trace_prefix + "postnorm", h);
      observer(trace_prefix + "mlp.gate", gate);
      observer(trace_prefix + "mlp.up", up);
      observer(trace_prefix + "mlp.glu", glu);
      observer(trace_prefix + "mlp.out", mlp_out);
    }
    x = x + mlp_out;
    if (observer) {
      observer("layer." + std::to_string(i), x);
    }
  }
  auto hidden = norm(x, prefix + "norm");
  state.offset += static_cast<int>(tokens.size());
  if (observer) {
    observer("final_hidden", hidden);
  }
  return linear(hidden, ep);
}

TensorMap Qwen35::state_tensors(const Qwen35State &state) const {
  validate_state(config_, state.offset, state.layers);
  TensorMap result;
  for (int i = 0; i < config_.layers; ++i) {
    const auto p = "layer." + std::to_string(i) + ".";
    const bool full = (i + 1) % config_.attention_interval == 0;
    if (full) {
      const auto &layer_state = std::get<AttentionState>(state.layers[i]);
      if (layer_state.keys) {
        result.emplace(p + "keys", *layer_state.keys);
      }
      if (layer_state.values) {
        result.emplace(p + "values", *layer_state.values);
      }
    } else {
      const auto &layer_state = std::get<DeltaState>(state.layers[i]);
      if (layer_state.conv_history) {
        result.emplace(p + "conv", *layer_state.conv_history);
      }
      if (layer_state.recurrent) {
        result.emplace(p + "recurrent", *layer_state.recurrent);
      }
    }
  }
  return result;
}
} // namespace lab::model
