// GDN 混合精度计算实现：FP32 走 MLX 原生算子，BF16 使用有来源记录的 Metal 前向内核。
#include "compute/gated_delta.hpp"
#include "compute/mlx/tensor_access.hpp"

#include <stdexcept>
#include <utility>

namespace lab::compute {
namespace mx = mlx::core;

namespace {
std::vector<mx::array> mixed_forward(const std::vector<mx::array> &inputs) {
  const auto &q = inputs[0], &k = inputs[1], &v = inputs[2], &g = inputs[3], &b = inputs[4],
             &initial = inputs[5];
  const int batch = q.shape(0), time = q.shape(1), key_heads = q.shape(2), key_dim = q.shape(3),
            value_heads = v.shape(2), value_dim = v.shape(3);
  // 混合精度约定：Q/K/V、beta 与输出使用 BF16；decay 和递推状态 S 使用 FP32。
  // S 的布局为 [batch, value_head, value_dim, key_dim]，时间步之间持续传递。
  static const auto operation =
      mx::fast::metal_kernel("lab_gated_delta_bf16",
                             {"q", "k", "v", "g", "beta", "state_in", "T"},
                             {"y", "state_out"},
                             R"MSL(
    auto n = thread_position_in_grid.z;
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    constexpr int n_per_t = Dk / 32;
    auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
    auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
    auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
    y += b_idx * T * Hv * Dv + hv_idx * Dv;
    auto dk_idx = thread_position_in_threadgroup.x;
    auto dv_idx = thread_position_in_grid.y;
    auto i_state = state_in + (n * Dv + dv_idx) * Dk;
    auto o_state = state_out + (n * Dv + dv_idx) * Dk;

    float local_state[n_per_t];
    for (int i = 0; i < n_per_t; i++) {
      local_state[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
    }
    auto g_ = g + b_idx * T * Hv;
    auto beta_ = beta + b_idx * T * Hv;

    for (int t = 0; t < T; t++) {
      float kv_mem = 0.0f;
      for (int i = 0; i < n_per_t; i++) {
        auto s_idx = n_per_t * dk_idx + i;
        local_state[i] = local_state[i] * g_[hv_idx];
        kv_mem += local_state[i] * k_[s_idx];
      }
      kv_mem = simd_sum(kv_mem);
      auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

      float out = 0.0f;
      for (int i = 0; i < n_per_t; i++) {
        auto s_idx = n_per_t * dk_idx + i;
        local_state[i] = local_state[i] + k_[s_idx] * delta;
        out += local_state[i] * q_[s_idx];
      }
      out = simd_sum(out);
      if (thread_index_in_simdgroup == 0) y[dv_idx] = static_cast<InT>(out);
      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      g_ += Hv;
      beta_ += Hv;
      y += Hv * Dv;
    }

    for (int i = 0; i < n_per_t; i++) {
      o_state[n_per_t * dk_idx + i] = static_cast<StT>(local_state[i]);
    }
)MSL");
  // 对每个时间步 t，按以下顺序更新状态并产生输出：
  //
  //   1. 衰减历史：       S_t^- = decay_t × S_(t-1)
  //   2. 计算 value 残差： delta_t = beta_t × (v_t - S_t^- · k_t)
  //   3. 写入当前信息：   S_t = S_t^- + k_t ⊗ delta_t
  //   4. 从状态读出：     y_t = S_t · q_t
  //
  // 记号：S 的行沿 value_dim、列沿 key_dim；q/k 属于 key_dim，v/delta/y 属于 value_dim。
  // “·”表示点积，“⊗”表示外积；每个 value_head 按比例共享一个 Q/K head。
  return operation(
      {q, k, v, g, b, initial, mx::array(time)},
      {{batch, time, value_heads, value_dim}, {batch, value_heads, value_dim, key_dim}},
      {q.dtype(), mx::float32},
      {32, value_dim, batch * value_heads},
      {32, 4, 1},
      {{"Dk", key_dim},
       {"Dv", value_dim},
       {"Hk", key_heads},
       {"Hv", value_heads},
       {"InT", q.dtype()},
       {"StT", mx::float32}},
      std::nullopt,
      false,
      {});
}

// 仅供反向的递推重放；前向始终调用上面的既有混合精度 Metal 内核。
// FP32 状态使乘加与归约提升至 FP32；保留原 BF16 操数，匹配参考中各分支的梯度舍入。
std::vector<mx::array> mixed_replay(const std::vector<mx::array> &inputs) {
  auto q = inputs[0], k = inputs[1];
  const auto &v = inputs[2], &g = inputs[3], &beta = inputs[4];
  const int batch = q.shape(0), time = q.shape(1), key_heads = q.shape(2), key_dim = q.shape(3),
            heads = v.shape(2), dim = v.shape(3);
  if (heads != key_heads) {
    q = mx::repeat(q, heads / key_heads, 2);
    k = mx::repeat(k, heads / key_heads, 2);
  }
  // 与独立上游参考保持单步编译边界和分支累加顺序；BF16 VJP 的舍入取决于这些边界。
  static auto step = mx::compile([](const std::vector<mx::array> &x) {
    auto state = x[5] * mx::expand_dims(mx::expand_dims(x[3], -1), -1);
    auto delta =
        (x[2] - mx::sum(state * mx::expand_dims(x[1], -2), -1)) * mx::expand_dims(x[4], -1);
    state = state + mx::expand_dims(x[1], -2) * mx::expand_dims(delta, -1);
    auto y = mx::sum(state * mx::expand_dims(x[0], -2), -1);
    return std::vector<mx::array>{mx::astype(y, x[0].dtype()), state};
  });
  auto state = inputs[5];
  std::vector<mx::array> outputs;
  for (int t = 0; t < time; ++t) {
    auto qt = mx::reshape(mx::slice(q, {0, t, 0, 0}, {batch, t + 1, heads, key_dim}),
                          {batch, heads, key_dim});
    auto kt = mx::reshape(mx::slice(k, {0, t, 0, 0}, {batch, t + 1, heads, key_dim}),
                          {batch, heads, key_dim});
    auto vt =
        mx::reshape(mx::slice(v, {0, t, 0, 0}, {batch, t + 1, heads, dim}), {batch, heads, dim});
    auto gt = mx::reshape(mx::slice(g, {0, t, 0}, {batch, t + 1, heads}), {batch, heads});
    auto bt = mx::reshape(mx::slice(beta, {0, t, 0}, {batch, t + 1, heads}), {batch, heads});
    auto updated = step({qt, kt, vt, gt, bt, state});
    outputs.push_back(updated[0]);
    state = updated[1];
  }
  return {mx::stack(outputs, 1), state};
}
} // namespace

GatedDeltaResult gated_delta(const Tensor &query,
                             const Tensor &key,
                             const Tensor &value,
                             const Tensor &decay,
                             const Tensor &beta,
                             const std::optional<Tensor> &recurrent_state) {
  const auto &q = TransformAccess::native(query);
  const auto &k = TransformAccess::native(key);
  const auto &v = TransformAccess::native(value);
  const auto &g = TransformAccess::native(decay);
  const auto &b = TransformAccess::native(beta);

  // 两条路径对应不同精度契约：FP32 复用 MLX 原生 GDN，保留其已有自动微分；
  // BF16 保留原 Metal 前向，VJP 通过 FP32 状态的原生运算重放定义。
  if (q.dtype() == mx::float32) {
    std::optional<mx::array> state;
    if (recurrent_state) {
      state = TransformAccess::native(*recurrent_state);
    }
    const auto result = mx::fast::gated_delta_update(q, k, v, g, b, state);
    return {TransformAccess::wrap(result[0]), TransformAccess::wrap(result[1])};
  }

  if (q.dtype() != mx::bfloat16) {
    throw std::invalid_argument("GDN supports float32 or mixed BF16 inputs only");
  }
  if (mx::default_device() != mx::Device(mx::Device::gpu)) {
    throw std::runtime_error("mixed-precision GDN requires the GPU");
  }
  if (q.ndim() != 4 || k.shape() != q.shape() || v.ndim() != 4 || g.ndim() != 3 ||
      b.shape() != g.shape()) {
    throw std::invalid_argument("invalid mixed-precision GDN ranks/shapes");
  }
  const int batch = q.shape(0), time = q.shape(1), key_heads = q.shape(2), key_dim = q.shape(3),
            value_heads = v.shape(2), value_dim = v.shape(3);

  if (batch <= 0 || time <= 0 || key_heads <= 0 || key_dim <= 0 || key_dim % 32 ||
      value_heads <= 0 || value_heads % key_heads || value_dim <= 0 || v.shape(0) != batch ||
      v.shape(1) != time || g.shape() != mx::Shape{batch, time, value_heads} ||
      k.dtype() != mx::bfloat16 || v.dtype() != mx::bfloat16 || g.dtype() != mx::float32 ||
      b.dtype() != mx::bfloat16) {
    throw std::invalid_argument("unsupported mixed-precision GDN geometry or dtype");
  }

  auto initial = recurrent_state ? TransformAccess::native(*recurrent_state)
                                 : mx::zeros({batch, value_heads, value_dim, key_dim}, mx::float32);
  if (initial.shape() != mx::Shape{batch, value_heads, value_dim, key_dim} ||
      initial.dtype() != mx::float32) {
    throw std::invalid_argument("invalid float32 GDN recurrent state");
  }

  static const auto differentiable =
      mx::custom_vjp(mixed_forward,
                     [](const std::vector<mx::array> &inputs,
                        const std::vector<mx::array> &cotangents,
                        const std::vector<mx::array> &outputs) {
                       (void)outputs;
                       return mx::vjp(mixed_replay, inputs, cotangents).second;
                     });
  auto result = differentiable({q, k, v, g, b, initial});
  return {TransformAccess::wrap(std::move(result[0])), TransformAccess::wrap(std::move(result[1]))};
}

} // namespace lab::compute
