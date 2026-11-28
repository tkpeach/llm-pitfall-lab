# MLX-LM mixed-precision gated-delta kernel

The short scalar-gate Metal recurrence in `src/compute/mlx/gated_delta.cpp` is adapted from Apple MLX-LM 0.32.2, `mlx_lm/models/gated_delta.py`, `_make_gated_delta_kernel` (unmasked branch).

Source: [MLX-LM 0.32.2 gated_delta.py](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/gated_delta.py). The Python package used as the numerical reference is pinned in the root dependency lock. The original MIT permission notice is retained in [LICENSE](LICENSE). Kernel-source copyright: © 2025 Apple Inc.

The C++ adaptation passes BF16 q/k/v and float32 decay/state directly through MLX's C++ custom-kernel interface. It does not import or invoke Python. The original forward is preserved. A first-order VJP separately replays the scalar-gate recurrence with native MLX operations, following the pinned upstream `gated_delta_ops`/`_gated_delta_step_ops` arithmetic and compilation boundary; state and decay stay float32. Higher-order differentiation is not claimed. Target-model training and restore validation is described in [the D5 contract](../../docs/training-validation.md).
