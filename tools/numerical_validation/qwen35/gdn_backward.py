#!/usr/bin/env python3
"""独立 MLX-LM 运算参考与正式 GDN VJP 的小型对照；不导入测试或研究代码。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from process import require, run, require_success

NAMES = ("q", "k", "v", "decay", "beta", "initial")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    report = {"status": "running", "cases": []}
    # These are explicitly bounded mechanism inputs, not target-model acceptance data.
    import mlx.core as mx
    from mlx_lm.models.gated_delta import gated_delta_ops

    mx.set_default_device(mx.gpu)
    try:
        with tempfile.TemporaryDirectory(prefix="gdn-vjp-", dir=root / "runs") as tmp:
            tmp = Path(tmp)
            for index, (batch, time, hk, hv, dk, dv) in enumerate(
                ((1, 3, 1, 2, 32, 4), (2, 2, 2, 4, 64, 3))
            ):
                shapes = (
                    (batch, time, hk, dk),
                    (batch, time, hk, dk),
                    (batch, time, hv, dv),
                    (batch, time, hv),
                    (batch, time, hv),
                    (batch, hv, dv, dk),
                )
                keys = mx.random.split(mx.random.key(71 + index), 8)
                values = [
                    mx.random.normal(shape, key=keys[i]) * 0.1 for i, shape in enumerate(shapes)
                ]
                values[3] = mx.full(shapes[3], 0.95, dtype=mx.float32)
                values[4] = mx.sigmoid(values[4])
                values = [
                    v.astype(mx.bfloat16 if i in (0, 1, 2, 4) else mx.float32)
                    for i, v in enumerate(values)
                ]
                dy = mx.random.normal((batch, time, hv, dv), key=keys[6])
                ds = mx.random.normal(shapes[5], key=keys[7])
                inp = tmp / f"{index}-input.safetensors"
                out = tmp / f"{index}-native.safetensors"
                mx.save_safetensors(str(inp), dict(zip(NAMES, values)) | {"dy": dy, "ds": ds})

                def objective(*args):
                    y, state = gated_delta_ops(*args)
                    return mx.mean(y.astype(mx.float32) * dy) + mx.mean(state * ds)

                loss, gradients = mx.value_and_grad(objective, argnums=tuple(range(6)))(*values)
                expected = {
                    "loss": loss,
                    **{"grad." + name: g for name, g in zip(NAMES, gradients)},
                }
                mx.eval(expected)
                result = run([str(a.binary.resolve()), str(root), str(inp), str(out)], timeout=90)
                require_success(result, "native GDN VJP")
                actual = mx.load(str(out))
                metrics = {}
                for name, target in expected.items():
                    observed = actual[name]
                    require(target.shape == observed.shape and target.dtype == observed.dtype, name)
                    diff = observed.astype(mx.float32) - target.astype(mx.float32)
                    maximum = mx.max(mx.abs(diff)).item()
                    rms = mx.sqrt(mx.mean(mx.square(target.astype(mx.float32)))).item()
                    rmse = mx.sqrt(mx.mean(mx.square(diff))).item()
                    scaled = rmse / rms if rms else rmse
                    metrics[name] = {"max_absolute_error": maximum, "scaled_rmse": scaled}
                    require(maximum <= 0.01 and scaled <= 0.03, (name, metrics[name]))
                report["cases"].append(
                    {"shape_parameters": [batch, time, hk, hv, dk, dv], "metrics": metrics}
                )
        report["status"] = "passed"
    except BaseException as error:
        report["status"] = "failed"
        report["reason"] = str(error)
        raise
    finally:
        report["reference"] = "mlx-lm==0.32.2 gated_delta_ops automatic differentiation"
        report["binary_sha256"] = hashlib.sha256(a.binary.read_bytes()).hexdigest()
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=2) + "\n")
    print("PASS independent GDN reference: two grouped/nonzero-state cases, all six gradients")


if __name__ == "__main__":
    main()
