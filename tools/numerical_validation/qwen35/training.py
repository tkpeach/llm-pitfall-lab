#!/usr/bin/env python3
"""D5 显式数据准备、独立参考和目标模型更新/恢复对照；正式计算由 C++ 模块承担。"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from process import require, run, require_success, worker

ROOT = Path(__file__).resolve().parents[3]
ARTIFACT = ROOT / "runs/models/qwen35-4b-text-4bit"
BINARY = ROOT / "runs/build/tools/numerical_validation/qwen35/lab_qwen35_training_probe"
LOSS_MAX_ABSOLUTE = 0.001


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def preflight():
    import tomllib, os

    floor = tomllib.loads((ROOT / "configs/resources.toml").read_text())["min_free_bytes"]
    volume = os.statvfs(ROOT)
    if volume.f_bavail * volume.f_frsize - 1024**3 < floor:
        raise ValueError("D5 phase disk peak refused")


def prepare(directory, artifact):
    preflight()
    if directory.exists():
        raise ValueError("D5 preparation requires a new directory")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        artifact, local_files_only=True, trust_remote_code=False
    )
    samples = []
    for question, answer in [
        ("请只输出数字：一加一等于几？", "2"),
        ("请只输出数字：一加二等于几？", "3"),
    ]:
        messages = [{"role": "user", "content": question}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        text = prompt + answer + "<|im_end|>"
        ids = tokenizer.encode(text, add_special_tokens=False)
        require(
            ids[: len(prefix)] == prefix and ids[-1] == 248046,
            "tokenizer changed the supervised suffix",
        )
        samples.append(
            {
                "messages": messages,
                "answer": answer,
                "rendered": text,
                "prompt_length": len(prefix),
                "tokens": ids[:-1],
                "labels": ids[1:],
                "mask": [float(i >= len(prefix) - 1) for i in range(len(ids) - 1)],
            }
        )
    directory.mkdir(parents=True)
    write(
        directory / "data.json",
        {
            "schema_version": 1,
            "purpose": "short numerical/recovery fixtures; not task-effect training data",
            "samples": samples,
        },
    )
    write(
        directory / "config.json",
        {
            "schema_version": 1,
            "rank": 2,
            "scale": 1.0,
            "seed": 123,
            "model_artifact_sha256": sha(artifact / "artifact.json"),
            "optimizer": {
                "learning_rate": 0.0001,
                "beta1": 0.9,
                "beta2": 0.999,
                "epsilon": 1e-8,
                "bias_correction": False,
                "weight_decay": 0,
            },
        },
    )
    write(
        directory / "preparation.json",
        {
            "prepared_at": datetime.now().astimezone().isoformat(),
            "data_sha256": sha(directory / "data.json"),
            "config_sha256": sha(directory / "config.json"),
            "artifact_manifest_sha256": sha(artifact / "artifact.json"),
        },
    )
    print(
        "Prepared two short assistant-supervision fixtures:",
        [(len(s["tokens"]), sum(s["mask"])) for s in samples],
    )


def reference(directory, artifact):
    preflight()
    import fcntl, os

    lease_fd = os.open(directory / ".worker.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    fcntl.flock(lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_model
    from mlx_lm.tuner.lora import LoRALinear
    from mlx_lm.models import gated_delta as gd
    from mlx_lm.models import qwen3_5 as qwen

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(10 * 1024**3)
    config = json.loads((directory / "config.json").read_text())
    samples = json.loads((directory / "data.json").read_text())["samples"]
    initial = mx.load(str(directory / "initial.safetensors"))
    native_state = mx.load(str(directory / "initial.safetensors.state.safetensors"))
    # Keep the established inference kernel for primal values; the independent upstream
    # operations implementation defines VJP. model.eval() keeps use_kernel=True and dropout=0.
    original = gd.gated_delta_kernel

    @mx.custom_function
    def recurrent(q, k, v, g, beta, state):
        return original(q, k, v, g, beta, state, None)

    @recurrent.vjp
    def recurrent_vjp(primals, cotangents, outputs):
        return mx.vjp(lambda *x: gd.gated_delta_ops(*x), primals, cotangents)[1]

    gd.gated_delta_kernel = lambda q, k, v, g, beta, state, mask=None: (
        recurrent(q, k, v, g, beta, state)
        if mask is None
        else original(q, k, v, g, beta, state, mask)
    )
    # Match the formal boolean causal-mask contract. The upstream string shortcut
    # chooses a different SDPA primal while AD is tracing on this SDK.
    original_mask = qwen.create_attention_mask
    qwen.create_attention_mask = lambda h, cache=None: original_mask(h, cache, return_array=True)
    model, _ = load_model(artifact)
    loras = []
    for i, layer in enumerate(model.layers):
        owner = layer.self_attn if (i + 1) % 4 == 0 else layer.linear_attn
        attribute = "o_proj" if (i + 1) % 4 == 0 else "out_proj"
        lora = LoRALinear.from_base(
            getattr(owner, attribute), r=config["rank"], dropout=0, scale=config["scale"]
        )
        prefix = f"language_model.model.layers.{i}." + (
            "self_attn.o_proj" if (i + 1) % 4 == 0 else "linear_attn.out_proj"
        )
        lora.lora_a = initial[prefix + ".lora_a"]
        lora.lora_b = initial[prefix + ".lora_b"]
        setattr(owner, attribute, lora)
        loras.append(lora)
    model.freeze()
    for lora in loras:
        lora.unfreeze(recurse=False, keys=["lora_a", "lora_b"])
    model.eval()
    require(
        set(dict(tree_flatten(model.trainable_parameters()))) == set(initial),
        "unexpected trainable parameter set",
    )
    keys = mx.random.split(native_state["rng_key"], 2)
    selected = int(mx.random.randint(0, len(samples), (1,), key=keys[1]).item())
    sample = samples[selected]

    def objective(model):
        logits = model(mx.array([sample["tokens"]], mx.int32), cache=model.make_cache())
        mask = mx.array([sample["mask"]], mx.float32)
        ce = nn.losses.cross_entropy(
            logits.astype(mx.float32), mx.array([sample["labels"]], mx.int32)
        )
        return (ce * mask).sum() / mask.sum(), logits

    normal_loss, normal_logits = objective(model)
    mx.eval(normal_loss, normal_logits)
    (loss, ad_logits), gradients = nn.value_and_grad(model, objective)(model)
    require(
        mx.array_equal(normal_logits, ad_logits).item() and normal_loss.item() == loss.item(),
        "AD changed reference primal",
    )
    flat_grad = dict(tree_flatten(gradients))
    mx.eval(loss, gradients)
    mx.save_safetensors(str(directory / "reference.grad.safetensors"), flat_grad | {"loss": loss})
    optimizer = optim.Adam(
        learning_rate=config["optimizer"]["learning_rate"],
        betas=(0.9, 0.999),
        eps=1e-8,
        bias_correction=False,
    )
    optimizer.update(model, gradients)
    mx.eval(model.trainable_parameters(), optimizer.state)
    moments = dict(tree_flatten(optimizer.state))
    parameters = dict(tree_flatten(model.trainable_parameters()))
    state = {
        "rng_key": keys[0],
        "losses": mx.array([loss.item()], mx.float32),
        "sample_ids": mx.array([selected], mx.int32),
    }
    for name, value in parameters.items():
        state["adapter." + name] = value
        state["adam.m." + name] = moments[name + ".m"]
        state["adam.v." + name] = moments[name + ".v"]
    mx.save_safetensors(str(directory / "reference.state.safetensors"), state)
    write(
        directory / "reference.json",
        {
            "status": "passed",
            "reference": "mlx-lm==0.32.2 LoRALinear + gated_delta_ops VJP; mlx.optimizers.Adam",
            "sample_id": selected,
            "loss": loss.item(),
            "ad_primal_exact": True,
            "causal_mask": "explicit upstream boolean array",
            "trainable_tensors": len(parameters),
            "mlx_peak_bytes": mx.get_peak_memory(),
            "adapter_initial_sha256": sha(directory / "initial.safetensors"),
        },
    )
    print("Reference gradient/update completed")


def compare_tensors(native_path, reference_path, *, relative, absolute, exact=False):
    import mlx.core as mx

    a, b = mx.load(str(native_path)), mx.load(str(reference_path))
    require(set(a) == set(b), (set(a) - set(b), set(b) - set(a)))
    metrics = {}
    for name in sorted(a):
        actual, expected = a[name], b[name]
        require(actual.shape == expected.shape and actual.dtype == expected.dtype, name)
        floating = mx.issubdtype(actual.dtype, mx.floating)
        require(floating or mx.issubdtype(actual.dtype, mx.integer) or actual.dtype == mx.bool_, name)
        if floating:
            require(
                (mx.all(mx.isfinite(actual)) & mx.all(mx.isfinite(expected))).item(),
                (name, "nonfinite tensor"),
            )
        # Discrete state (notably uint32 RNG keys) must never be rounded through FP32.
        if exact or not floating:
            require(mx.array_equal(actual, expected).item(), name)
            metrics[name] = {"exact": True}
            continue
        x = actual.astype(mx.float32)
        y = expected.astype(mx.float32)
        maximum = mx.max(mx.abs(x - y)).item() if x.size else 0.0
        rms = mx.sqrt(mx.mean(mx.square(y))).item() if x.size else 0.0
        rmse = mx.sqrt(mx.mean(mx.square(x - y))).item() if x.size else 0.0
        scaled = rmse / rms if rms else rmse
        if name in ("loss", "losses"):
            require(maximum <= LOSS_MAX_ABSOLUTE, (name, maximum))
        else:
            require(maximum <= absolute and scaled <= relative, (name, maximum, scaled))
        metrics[name] = {"max_absolute_error": maximum, "scaled_rmse": scaled, "reference_rms": rms}
    return metrics


def require_identity_rejection(result, output):
    require(
        result.returncode == 1
        and "training probe failed: checkpoint identity mismatch" in result.stderr.splitlines()
        and not output.exists() and not output.is_symlink(),
        ("expected checkpoint identity rejection without output", result.returncode, result.stderr, str(output)),
    )


def validate(directory, artifact, binary):
    preflight()
    report_path = directory / "report.json"
    if report_path.exists():
        raise ValueError("D5 report exists; prepare a fresh directory")
    prep = json.loads((directory / "preparation.json").read_text())
    require(
        sha(directory / "data.json") == prep["data_sha256"]
        and sha(directory / "config.json") == prep["config_sha256"]
        and sha(artifact / "artifact.json") == prep["artifact_manifest_sha256"],
        "prepared inputs or model identity changed",
    )
    report = {
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "preparation": prep,
        "binary_sha256": sha(binary),
        "tolerances": {
            "gradient_scaled_rmse": 0.03,
            "gradient_max_absolute": 0.01,
            "update_scaled_rmse": 0.01,
            "update_max_absolute": 0.00001,
            "loss_max_absolute": LOSS_MAX_ABSOLUTE,
            "reload_resume": "exact",
        },
        "workers": {},
        "checks": {},
    }
    suffix = directory.name + "-" + str(int(time.time()))
    prefix = "d5-" + suffix

    def execute(name, request, *, pause=False, expect_identity_rejection=False, config_path=None):
        preflight()
        output = directory / (name + ".safetensors")
        request = dict(request, output=str(output))
        path = directory / (name + ".request.json")
        write(path, request)
        command = [
            str(binary),
            str(ROOT),
            str(artifact),
            str(directory / "data.json"),
            str(config_path or directory / "config.json"),
            str(path),
        ]
        latency = None
        if pause:
            ready = Path(request["ready"])
            with worker(command) as process:
                deadline = time.monotonic() + 240
                while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                if not ready.exists():
                    out, err = process.communicate(timeout=5)
                    raise AssertionError("D5 pause rendezvous failed: " + out + err)
                began = time.monotonic()
                process.send_signal(signal.SIGINT)
                out, err = process.communicate(timeout=120)
                latency = time.monotonic() - began
                result = subprocess.CompletedProcess(command, process.returncode, out, err)
        else:
            result = run(command, timeout=300)
        record = {
            "command": command,
            "returncode": result.returncode,
            "stderr": result.stderr,
            "output_path": str(output),
            "output_sha256": sha(output) if output.exists() else None,
        }
        report["workers"][name] = record
        if expect_identity_rejection:
            require_identity_rejection(result, output)
        else:
            require_success(result, name)
            record["result"] = json.loads(result.stdout)
            if latency is not None:
                record["pause_latency_seconds"] = latency
        write(report_path, report)
        return output

    try:
        initial = execute("initial", {"action": "initialize"})
        result = run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "reference",
                "--directory",
                str(directory),
                "--artifact",
                str(artifact),
            ],
            timeout=300,
        )
        require_success(result, "independent training reference")
        step = execute(
            "step",
            {"action": "step", "adapter_checkpoint": prefix + "-adapter", "verify_frozen": True},
        )
        report["checks"]["reference_gradient"] = compare_tensors(
            str(step) + ".grad.safetensors",
            directory / "reference.grad.safetensors",
            relative=0.03,
            absolute=0.01,
        )
        report["checks"]["reference_update"] = compare_tensors(
            step, directory / "reference.state.safetensors", relative=0.01, absolute=0.00001
        )
        ref = json.loads((directory / "reference.json").read_text())
        require(
            ref["sample_id"] == report["workers"]["step"]["result"]["sample_id"],
            "sample selection differs from reference",
        )
        require(
            report["workers"]["initial"]["result"]["zero_adapter_logits_equal"]
            and report["workers"]["step"]["result"]["frozen_parameters_equal"] == 924,
            "frozen parameter or zero-adapter check failed",
        )
        reload = execute(
            "reload", {"action": "reload_adapter", "adapter_checkpoint": prefix + "-adapter"}
        )
        report["checks"]["adapter_reload"] = compare_tensors(
            reload, str(step) + ".forward.safetensors", relative=0, absolute=0, exact=True
        )
        continuous = execute(
            "continuous", {"action": "train", "steps": 3, "checkpoint": prefix + "-continuous"}
        )
        paused = execute(
            "paused",
            {
                "action": "train",
                "steps": 3,
                "checkpoint": prefix + "-split",
                "pause_after": 1,
                "ready": str(directory / "ready"),
            },
            pause=True,
        )
        require(
            report["workers"]["paused"]["result"]["paused"]
            and report["workers"]["paused"]["result"]["step"] == 1,
            "pause did not stop at step one",
        )
        resumed = execute(
            "resumed",
            {
                "action": "train",
                "steps": 3,
                "resume": prefix + "-split",
                "checkpoint": prefix + "-resumed",
            },
        )
        report["checks"]["new_process_resume"] = compare_tensors(
            resumed, continuous, relative=0, absolute=0, exact=True
        )
        require(
            report["workers"]["resumed"]["result"]["losses"]
            == report["workers"]["continuous"]["result"]["losses"],
            "resumed loss history differs",
        )
        changed = json.loads((directory / "config.json").read_text())
        changed["optimizer"]["learning_rate"] *= 2
        write(directory / "wrong-config.json", changed)
        execute(
            "wrong-identity",
            {"action": "restore", "resume": prefix + "-split"},
            config_path=directory / "wrong-config.json",
            expect_identity_rejection=True,
        )
        report["status"] = "passed"
    except BaseException as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report["error"] = str(error)
        raise
    finally:
        report["finished_at"] = datetime.now().astimezone().isoformat()
        write(report_path, report)
    print("PASS target model loss/gradient/update, adapter reload and full new-process restore")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "reference", "run"))
    p.add_argument("--directory", type=Path, default=ROOT / "runs/d5/validation")
    p.add_argument("--artifact", type=Path, default=ARTIFACT)
    p.add_argument("--binary", type=Path, default=BINARY)
    a = p.parse_args()
    directory = a.directory.resolve()
    artifact = a.artifact.resolve()
    if not directory.is_relative_to(ROOT / "runs"):
        raise ValueError("D5 directory must be under runs")
    if a.action == "prepare":
        prepare(directory, artifact)
    elif a.action == "reference":
        reference(directory, artifact)
    else:
        validate(directory, artifact, a.binary.resolve())


if __name__ == "__main__":
    main()
