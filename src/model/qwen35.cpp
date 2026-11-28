// 参考固定 MLX-LM 0.32.2 的 Qwen3.5 语言结构；张量计算经项目接口执行。
// 制品来源和摘要在张量加载前核验，不从研究目录或 Python 运行时加载模型。
#include "model/qwen35.hpp"
#include "compute/gated_delta.hpp"
#include "model/qwen35_diagnostics.hpp"
#include "model/qwen35_loader.hpp"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace lab::model {
namespace compute = lab::compute;
namespace fs = std::filesystem;

namespace {
// 权重名统一从语言模型子树开始拼接；层内投影名由 layer_name 与模块前缀组合。
const std::string prefix = "language_model.model.";

std::string layer_name(int i) {
  return prefix + "layers." + std::to_string(i) + ".";
}

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

compute::Tensor cut(const compute::Tensor &x, int axis, int start, int end) {
  return compute::slice(x, axis, start, end);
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

// 输入：隐状态 [..., K] 和投影层权重名；输出：量化线性变换 [..., N]。
// 用途：注意力、线性注意力与 MLP 的投影。
// 逻辑权重为 [N,K]，按 X·Wᵀ 计算；scale/bias 用于解码 4-bit group-64 权重。
compute::Tensor Qwen35::linear(const compute::Tensor &x,
                               const std::string &name,
                               const Qwen35Adapter *adapter) const {
  // 输入最后一维有 K 个特征，权重矩阵 W 的形状是 [N,K]，输出最后一维有 N 个特征。
  // 计算关系为 Y = X · W^T。量化矩阵乘会使用打包权重及其 scale、bias；这里不先展开完整浮点权重。
  // true 表示按 W^T 参与乘法；当前制品使用 4-bit 权重，每 64 个输入特征一组。
  auto result = compute::quantized_matmul(x,
                                          weights_.at(name + ".weight"),
                                          weights_.at(name + ".scales"),
                                          weights_.at(name + ".biases"),
                                          true,
                                          64,
                                          4);
  if (adapter && adapter->tensors.contains(name + ".lora_a")) {
    const auto low_rank = compute::matmul(compute::matmul(x, adapter->tensors.at(name + ".lora_a")),
                                          adapter->tensors.at(name + ".lora_b"));
    result = result + compute::cast(compute::scalar_f32(adapter->scale) * low_rank, x.dtype());
  }
  return result;
}

compute::Tensor Qwen35::norm(const compute::Tensor &x, const std::string &name) const {
  return compute::rms_norm(x, weights_.at(name + ".weight"), config_.eps);
}

// 输入：形状 [1,T,hidden] 的隐状态、层号、绝对 token offset 和可变 KV 状态。
// 输出：形状 [1,T,hidden] 的全注意力投影结果；同时将当前 K/V 追加到缓存。
compute::Tensor Qwen35::attention(const compute::Tensor &x,
                                  int i,
                                  int offset,
                                  AttentionState &state,
                                  const Qwen35Adapter *adapter) const {
  const auto &c = config_;
  const auto p = layer_name(i) + "self_attn.";
  const int n = x.shape(1);
  // Q 投影同时产生注意力查询 q 与输出门控 g；Q/K/V 的最后一维先保留 head 结构，
  // 再转成 [batch, heads, sequence, head_dim] 以匹配注意力算子和 KV 缓存布局。
  auto qg = compute::split(
      compute::reshape(linear(x, p + "q_proj"), {1, n, c.heads, c.head_dim * 2}), 2, -1);
  // 转置后注意力张量为 [batch, heads, sequence, head_dim]，便于沿序列轴拼接缓存。
  auto q = compute::transpose(norm(qg[0], p + "q_norm"), {0, 2, 1, 3});
  auto k = compute::transpose(
      norm(compute::reshape(linear(x, p + "k_proj"), {1, n, c.kv_heads, c.head_dim}), p + "k_norm"),
      {0, 2, 1, 3});
  auto v = compute::transpose(
      compute::reshape(linear(x, p + "v_proj"), {1, n, c.kv_heads, c.head_dim}), {0, 2, 1, 3});

  q = compute::rotary_embedding(
      q, static_cast<int>(c.head_dim * c.rotary_factor), c.rope_base, 1.f, offset);
  k = compute::rotary_embedding(
      k, static_cast<int>(c.head_dim * c.rotary_factor), c.rope_base, 1.f, offset);

  if (state.keys) {
    // 单 token 解码或分块预填充时，将历史 K/V 接到当前块后面；缓存只保存已处理位置。
    k = compute::concatenate({*state.keys, k}, 2);
    v = compute::concatenate({*state.values, v}, 2);
  }
  state.keys = k;
  state.values = v;

  // 使用绝对位置构造因果掩码，因此非零 offset 的分块预填充与逐 token 解码共用此路径。
  auto mask = compute::causal_mask(offset, n);
  auto out = compute::scaled_dot_product_attention(
      q, k, v, 1.f / std::sqrt(static_cast<float>(c.head_dim)), mask);
  out = compute::reshape(compute::transpose(out, {0, 2, 1, 3}), {1, n, c.heads * c.head_dim});
  // 注意力输出乘以 sigmoid(g)，再经输出投影回到模型 hidden 维度。
  return linear(out * compute::sigmoid(compute::reshape(qg[1], {1, n, c.heads * c.head_dim})),
                p + "o_proj",
                adapter);
}

// 输入：形状 [1,T,hidden] 的隐状态、层号、可变卷积/GDN 状态和可选观察器。
// 输出：形状 [1,T,hidden] 的线性注意力投影结果；状态推进到当前块末尾，观察器可接收命名中间张量。
compute::Tensor Qwen35::delta(const compute::Tensor &x,
                              int i,
                              DeltaState &state,
                              const Observer &observer,
                              const Qwen35Adapter *adapter) const {
  const auto &c = config_;
  const auto p = layer_name(i) + "linear_attn.";
  // kd 是 Q（也等于 K）的宽度，vd 是 V 的宽度；QKV 合并后的总宽度为 2*kd + vd。
  const int n = x.shape(1), kd = c.key_heads * c.key_dim, vd = c.value_heads * c.value_dim,
            cd = 2 * kd + vd;
  auto trace = [&](const std::string &name, const compute::Tensor &value) {
    if (observer) {
      observer("layer." + std::to_string(i) + ".delta." + name, value);
    }
  };
  // 用同一个权重矩阵一次算出 Q、K、V 三路结果：QKV = X · W_qkv^T。
  // X 的形状为 [1,T,hidden]，输出 qkv 的形状为 [1,T,2*kd+vd]。
  // qkv 是由当前输入算出的激活值；权重矩阵本身保存在 weights_ 中。
  auto qkv = linear(x, p + "in_proj_qkv");
  trace("qkv", qkv);

  // 线性注意力的深度卷积同样跨 token：拼接前一块末尾的 kernel-1 个位置，
  // 卷积后仅保留新块末尾的历史，供下一块继续计算。
  // 优化候选：单 token 解码可评估专用因果卷积更新内核，直接读取并更新短历史，
  // 避免拼接完整 joined；分块路径仍保留批量卷积。须分别测量并做数值对照后再决定是否实现。
  auto previous = state.conv_history ? *state.conv_history
                                     : compute::zeros({1, c.conv_kernel - 1, cd}, x.dtype());
  auto joined = compute::concatenate({previous, qkv}, 1);
  state.conv_history =
      compute::contiguous(cut(joined, 1, joined.shape(1) - (c.conv_kernel - 1), joined.shape(1)));
  auto conv_pre = compute::depthwise_conv1d(joined, weights_.at(p + "conv1d.weight"), 1, 0, 1, cd);
  trace("conv_pre", conv_pre);
  auto conv = compute::silu(conv_pre);
  trace("conv", conv);

  // qkv 先经过卷积和 SiLU，再沿最后一维拆成三段：前 kd 个特征是 Q，接着 kd 个是 K，其余 vd 个是 V。
  // 将各段整理为 head 结构：Q/K 的形状为 [1,T,key_heads,key_dim]，V 为
  // [1,T,value_heads,value_dim]。
  auto q = compute::reshape(cut(conv, 2, 0, kd), {1, n, c.key_heads, c.key_dim});
  auto k = compute::reshape(cut(conv, 2, kd, 2 * kd), {1, n, c.key_heads, c.key_dim});
  auto v = compute::reshape(cut(conv, 2, 2 * kd, cd), {1, n, c.value_heads, c.value_dim});
  const float inv = 1.f / std::sqrt(static_cast<float>(c.key_dim));
  // 将注意力读取缩放折入 q；q/k 的归一化与缩放仍按输入 dtype 执行，保持 BF16 路径。
  q = compute::scalar_f32(inv * inv, q.dtype()) *
      compute::rms_norm(q, std::nullopt, 1e-6f * inv * inv);
  k = compute::scalar_f32(inv, k.dtype()) * compute::rms_norm(k, std::nullopt, 1e-6f * inv * inv);

  // decay 决定历史状态保留比例，beta 决定当前 value 残差写入比例。
  auto decay = compute::compute_decay(
      linear(x, p + "in_proj_a"), weights_.at(p + "dt_bias"), weights_.at(p + "A_log"));
  auto beta = compute::sigmoid(linear(x, p + "in_proj_b"));

  trace("q", q);
  trace("k", k);
  trace("v", v);
  trace("decay", decay);
  trace("beta", beta);
  // GDN 每个 token 先按 decay 衰减矩阵状态，再用 k 与 value 残差修正状态，最后由 q 读出。
  // beta 控制写入强度；计算接口返回当前块输出和块末状态，后者成为下一块的输入状态。
  auto updated = compute::gated_delta(q, k, v, decay, beta, state.recurrent);
  state.recurrent = updated.recurrent_state;
  trace("raw_out", updated.output);

  // GDN 输出经归一化和 z 门控后，再投影回 hidden 维度。
  auto z = compute::reshape(linear(x, p + "in_proj_z"), {1, n, c.value_heads, c.value_dim});
  trace("z", z);
  auto normalized = norm(updated.output, p + "norm");
  trace("normalized", normalized);
  // 门控支路 z 与归一化后的 GDN 输出逐元素相乘，保留原 dtype 后进入输出投影。
  auto gated = compute::precise_swiglu(z, normalized);
  trace("gated", gated);
  auto output = linear(compute::reshape(gated, {1, n, vd}), p + "out_proj", adapter);
  trace("out", output);
  return output;
}

compute::Tensor Qwen35::forward(const std::vector<int> &tokens,
                                Qwen35State &state,
                                const Observer &observer) const {
  return forward_impl(tokens, state, observer, nullptr);
}

compute::Tensor Qwen35::forward_impl(const std::vector<int> &tokens,
                                     Qwen35State &state,
                                     const Observer &observer,
                                     const ResidualPatch *patch,
                                     const Qwen35Adapter *adapter) const {
  const auto &c = config_;
  require(!tokens.empty() && tokens.size() <= static_cast<std::size_t>(c.max_positions),
          "invalid token count");
  require(state.offset <= c.max_positions - static_cast<int>(tokens.size()),
          "invalid request cache progress");
  for (int id : tokens) {
    require(id >= 0 && id < c.vocab, "token id outside vocabulary");
  }

  validate_state(c, state.offset, state.layers);
  auto ids = compute::from_i32(tokens, {1, static_cast<int>(tokens.size())});
  const auto ep = prefix + "embed_tokens";

  // 只取本批 token 对应的量化 embedding 行再反量化，避免把整个词表矩阵展开到内存。
  auto x = compute::dequantize(compute::take(weights_.at(ep + ".weight"), ids, 0),
                               compute::take(weights_.at(ep + ".scales"), ids, 0),
                               compute::take(weights_.at(ep + ".biases"), ids, 0),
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
    // 固定模型按周期交错线性注意力与全注意力；每层分支与其缓存类型一一对应。
    auto mixed =
        (i + 1) % c.attention_interval == 0
            ? attention(input, i, state.offset, std::get<AttentionState>(state.layers[i]), adapter)
            : delta(input, i, std::get<DeltaState>(state.layers[i]), observer, adapter);
    x = x + mixed;
    auto h = norm(x, p + "post_attention_layernorm");
    // 第二个子层是 SwiGLU 前馈网络：门控/上投影两路先组合，再由下投影回隐维并残差相加。
    auto gate = linear(h, p + "mlp.gate_proj"), up = linear(h, p + "mlp.up_proj");
    auto glu = compute::swiglu(gate, up);
    auto mlp_out = linear(glu, p + "mlp.down_proj");
    if (observer) {
      observer(trace_prefix + "postnorm", h);
      observer(trace_prefix + "mlp.gate", gate);
      observer(trace_prefix + "mlp.up", up);
      observer(trace_prefix + "mlp.glu", glu);
      observer(trace_prefix + "mlp.out", mlp_out);
    }
    x = x + mlp_out;
    if (patch && patch->layer == i) {
      require(patch->value.shape() == compute::Shape{1, 1, c.hidden} &&
                  patch->value.dtype() == x.dtype(),
              "residual patch shape/dtype mismatch");
      std::vector<compute::Tensor> parts;
      if (patch->position > 0) {
        parts.push_back(cut(x, 1, 0, patch->position));
      }
      parts.push_back(patch->value);
      if (patch->position + 1 < x.shape(1)) {
        parts.push_back(cut(x, 1, patch->position + 1, x.shape(1)));
      }
      x = compute::concatenate(parts, 1);
    }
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

compute::Tensor Qwen35Diagnostics::readout(const Qwen35 &model, const compute::Tensor &residual) {
  require(residual.ndim() == 3 && residual.shape(0) == 1 &&
              residual.shape(2) == model.config_.hidden,
          "diagnostic readout requires [1,T,hidden]");
  return model.linear(model.norm(residual, prefix + "norm"), prefix + "embed_tokens");
}

compute::Tensor Qwen35Diagnostics::forward(const Qwen35 &model,
                                           const std::vector<int> &tokens,
                                           Qwen35State &state,
                                           const ResidualPatch &patch,
                                           const Observer &observer) {
  require(state.offset == 0 && patch.layer >= 0 && patch.layer < model.config_.layers &&
              patch.position >= 0 && patch.position < static_cast<int>(tokens.size()),
          "diagnostic patch requires fresh state and valid layer/position");
  return model.forward_impl(tokens, state, observer, &patch);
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
