#!/usr/bin/env python3
"""D5 固定场景验收及容器通过后的训练语义破坏用例；调用独立工具与正式恢复。"""
import argparse
from contextlib import contextmanager
import hashlib
import os
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/numerical_validation/qwen35"))
from process import require, run, require_success


def rejections(directory, artifact, binary, report):
    import mlx.core as mx

    source = (
        Path(report["workers"]["paused"]["result"]["checkpoint"])
        if "checkpoint" in report["workers"]["paused"]["result"]
        else None
    )
    if source is None:
        request = json.loads((directory / "paused.request.json").read_text())
        source = ROOT / "runs/checkpoints" / request["checkpoint"]
    result = {}
    with tempfile.TemporaryDirectory(
        prefix="d5-rejection-", dir=ROOT / "runs/checkpoints"
    ) as temporary:
        parent = Path(temporary)
        for case in (
            "missing-moment",
            "moment-dtype",
            "rng-layout",
            "history-progress",
            "sample-position",
            "nonfinite",
            "negative-variance",
            "optimizer-config",
        ):
            clone = parent / case
            shutil.copytree(source, clone)
            tensors = mx.load(str(clone / "training.safetensors"))
            moment = next(k for k in tensors if k.startswith("adam.m."))
            variance = next(k for k in tensors if k.startswith("adam.v."))
            if case == "missing-moment":
                del tensors[moment]
            elif case == "moment-dtype":
                tensors[moment] = tensors[moment].astype(mx.bfloat16)
            elif case == "rng-layout":
                tensors["rng_key"] = mx.zeros((1,), mx.uint32)
            elif case == "history-progress":
                tensors["losses"] = mx.zeros((2,), mx.float32)
            elif case == "sample-position":
                tensors["sample_ids"] = mx.array([2], mx.int32)
            elif case == "nonfinite":
                tensors[moment] = mx.full(tensors[moment].shape, float("nan"))
            elif case == "negative-variance":
                tensors[variance] = mx.full(tensors[variance].shape, -1.0)
            else:
                control = json.loads((clone / "control.json").read_text())
                control["state"]["optimizer"]["learning_rate"] *= 2
                (clone / "control.json").write_text(json.dumps(control))
            if case != "optimizer-config":
                mx.save_safetensors(str(clone / "training.safetensors"), tensors)
            expected = {
                "missing-moment": "optimizer count",
                "moment-dtype": "optimizer name/shape/dtype",
                "rng-layout": "progress/RNG",
                "history-progress": "history dtype/shape",
                "sample-position": "data position mismatch",
                "nonfinite": "state nonfinite",
                "negative-variance": "negative Adam",
                "optimizer-config": "optimizer configuration mismatch",
            }[case]
            # 容器摘要重新计算，以验证语义层拒绝，不能只由 SHA 失配替代。
            manifest = json.loads((clone / "manifest.json").read_text())
            for entry in manifest["files"]:
                data = (clone / entry["name"]).read_bytes()
                entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            (clone / "manifest.json").write_text(json.dumps(manifest))
            # 发布目录只接受一级显式名称；将测试拥有的副本移入检查点根。
            published = ROOT / "runs/checkpoints" / (parent.name + "-" + case)
            clone.rename(published)
            try:
                request = directory / (case + ".request.json")
                output = directory / (case + ".safetensors")
                request.write_text(
                    json.dumps(
                        {"action": "restore", "resume": published.name, "output": str(output)}
                    )
                )
                completed = run(
                    [
                        str(binary),
                        str(ROOT),
                        str(artifact),
                        str(directory / "data.json"),
                        str(directory / "config.json"),
                        str(request),
                    ],
                    timeout=90,
                )
                require(
                    completed.returncode != 0 and not output.exists(),
                    (case, completed.stdout, completed.stderr),
                )
                require(expected in completed.stderr, (case, completed.stderr))
                result[case] = {
                    "returncode": completed.returncode,
                    "stderr": completed.stderr.strip(),
                }
            finally:
                shutil.rmtree(published)
    return result


def verify_tolerance_rejection(directory):
    import mlx.core as mx

    expected = directory / "tolerance-reference.safetensors"
    actual = directory / "tolerance-mismatch.safetensors"
    mx.save_safetensors(str(expected), {"weight": mx.array([1.0])})
    mx.save_safetensors(str(actual), {"weight": mx.array([2.0])})
    script = """
import sys
sys.path.insert(0, sys.argv[1])
from training import compare_tensors
try:
    compare_tensors(sys.argv[2], sys.argv[3], relative=.01, absolute=.01)
except AssertionError as error:
    if error.args[0][0] != "weight":
        raise
else:
    raise RuntimeError("out-of-tolerance tensor passed")
"""
    for flags in ([], ["-O"]):
        completed = run(
            [
                sys.executable,
                *flags,
                "-c",
                script,
                str(ROOT / "tools/numerical_validation/qwen35"),
                str(actual),
                str(expected),
            ]
        )
        require_success(completed, "tensor tolerance rejection")


@contextmanager
def owned_scratch():
    """失败时保留现场；成功时只通过创建时持有的目录描述符清理内容。"""
    runs = ROOT / "runs"
    scratch = Path(tempfile.mkdtemp(prefix="d5-target-", dir=runs))
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(scratch, flags)
    try:
        yield scratch

        def check_identity():
            require(
                os.path.samestat(os.fstat(fd), scratch.lstat()),
                ("refusing to remove replaced scratch directory", str(scratch)),
            )

        check_identity()
        # 子项始终相对于原目录访问，不通过可能已被替换的顶层路径递归删除。
        with os.scandir(fd) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    shutil.rmtree(entry.name, dir_fd=fd)
                else:
                    os.unlink(entry.name, dir_fd=fd)
        check_identity()
        scratch.rmdir()
    finally:
        os.close(fd)


def main():
    p = argparse.ArgumentParser()
    for key in ("artifact", "binary", "report"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    a.binary = a.binary.resolve()
    a.artifact = a.artifact.resolve()
    # 每次使用新的暂存目录，不覆盖旧检查点。目录约 220 MB（前向观测张量为主）：
    # 通过后删除，报告已写到 --report；失败时保留，供定位输入、请求和中间张量。
    with owned_scratch() as scratch:
        validate_target(a, scratch / "validation")
    print(
        "PASS D5: 64 gradients, 195 update/resume arrays, adapter reload, real SIGINT exit, "
        "eight semantic rejections; scratch directory removed"
    )


def validate_target(a, directory):
    tool = ROOT / "tools/numerical_validation/qwen35/training.py"
    for action in ("prepare", "run"):
        completed = run(
            [
                sys.executable,
                str(tool),
                action,
                "--directory",
                str(directory),
                "--artifact",
                str(a.artifact),
                "--binary",
                str(a.binary),
            ],
            timeout=600,
        )
        require_success(completed, "D5 " + action)
    verify_tolerance_rejection(directory)
    report = json.loads((directory / "report.json").read_text())
    require(report["status"] == "passed", "D5 report failed")
    samples = json.loads((directory / "data.json").read_text())["samples"]
    require(
        len(samples) == 2
        and all(
            len(s["tokens"]) == 23
            and s["prompt_length"] == 22
            and s["mask"] == [0.0] * 21 + [1.0, 1.0]
            for s in samples
        ),
        "unexpected D5 supervised sample layout",
    )
    checks = report["checks"]
    require(
        len(checks["reference_gradient"]) == 65 and len(checks["reference_update"]) == 195,
        "missing gradient or update comparisons",
    )
    require(
        len(checks["adapter_reload"]) == 130 and len(checks["new_process_resume"]) == 195,
        "missing reload or resume comparisons",
    )
    require(report["workers"]["paused"]["result"]["step"] == 1, "expected pause at step one")
    require(
        report["workers"]["continuous"]["result"]["step"]
        == report["workers"]["resumed"]["result"]["step"]
        == 3,
        "expected both runs to finish at step three",
    )
    require(
        report["workers"]["step"]["result"]["frozen_parameters_equal"] == 924,
        "frozen parameters changed",
    )
    import mlx.core as mx

    initial = mx.load(str(directory / "initial.safetensors"))
    trained = mx.load(str(directory / "continuous.safetensors"))
    gradients = mx.load(str(directory / "step.safetensors.grad.safetensors"))
    for name, value in initial.items():
        if name.endswith(".lora_a"):
            require(mx.all(gradients[name] == 0).item(), name)
        else:
            require(mx.all(value == 0).item() and mx.any(gradients[name] != 0).item(), name)
    for name, value in initial.items():
        require(not mx.array_equal(value, trained["adapter." + name]).item(), name)
    report["checks"]["both_factors_updated"] = 64
    report["checks"]["semantic_restore_rejections"] = rejections(
        directory, a.artifact, a.binary, report
    )
    a.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
