#!/usr/bin/env python3
"""冻结重构前后源码，构建相同测量 worker，串行交替测量；不自动宣告性能验收。"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import signal
import statistics
import subprocess
import sys
import tarfile
import tomllib

from process import run, require_success

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASELINE = "5adc015"
COPY_PATHS = ("CMakeLists.txt", "cmake", "src", "tools", "configs", "third_party",
              "pyproject.toml", "uv.lock", ".python-version", ".clang-format")
METRICS = ("load_seconds", "prefill_seconds", "decode_seconds", "request_seconds",
           "mlx_peak_bytes", "initialization_mlx_peak_bytes", "process_mlx_peak_bytes", "max_rss_bytes")


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def preflight(root: Path, peak: int) -> dict:
    # 准备/构建前不能依赖待构建的 CLI；使用同一份 TOML 规则和 f_bavail 语义。
    policy = tomllib.loads((root / "configs/resources.toml").read_text())
    volume = os.statvfs(root)
    available = volume.f_bavail * volume.f_frsize
    floor = policy["min_free_bytes"]
    result = {"available_bytes": available, "min_free_bytes": floor, "peak_bytes": peak}
    if available - peak < floor:
        raise ValueError(f"disk preflight refused: {result}")
    return result


def files(root: Path) -> dict[str, str]:
    paths = []
    for name in COPY_PATHS:
        path = root / name
        paths.extend(path.rglob("*") if path.is_dir() else [path])
    return {str(p.relative_to(root)): sha(p) for p in sorted(paths)
            if p.is_file() and not p.is_symlink() and "__pycache__" not in p.parts
            and p.suffix != ".pyc" and p.name != ".DS_Store"}


def legacy_source(source: str) -> str:
    # 只替换 worker API 拼写；不改变旧模型/算子、循环、求值或计时边界。
    replacements = {
        "namespace compute = lab::compute;": "namespace compute = mlx::core;",
        "compute::Tensor": "compute::array",
        "compute::peak_memory()": "compute::get_peak_memory()",
        "compute::slice(logits, 1, size - 1, size)":
            "compute::slice(logits, {0, size - 1, 0}, {1, size, model.config().vocab})",
        "compute::read_i32(compute::argmax(next, -1)).front()":
            "compute::argmax(next, -1).item<int>()",
    }
    for old, new in replacements.items():
        if old not in source:
            raise ValueError(f"worker adaptation no longer matches: {old}")
        source = source.replace(old, new)
    return source


def prepare(directory: Path) -> None:
    preflight(ROOT, 512 * 1024**2)
    if directory.exists():
        raise ValueError("prepare requires a new directory; existing results are never overwritten")
    commit = subprocess.check_output(["git", "rev-parse", BASELINE], cwd=ROOT, text=True).strip()
    current = files(ROOT)
    baseline_tar = subprocess.check_output(["git", "archive", commit, *COPY_PATHS], cwd=ROOT)
    directory.mkdir(parents=True)
    for label in ("before", "after"):
        destination = directory / label
        destination.mkdir()
        if label == "before":
            with tarfile.open(fileobj=io.BytesIO(baseline_tar)) as archive:
                archive.extractall(destination, filter="data")
            worker = destination / "tools/numerical_validation/qwen35/benchmark.cpp"
            worker.write_text(legacy_source((HERE / "benchmark.cpp").read_text()))
            # 原有目标不变，仅向历史副本增加测量目标。
            cmake = worker.parent / "CMakeLists.txt"
            current_cmake = (HERE / "CMakeLists.txt").read_text()
            block = current_cmake[current_cmake.index("add_executable(lab_qwen35_benchmark"):]
            with cmake.open("a") as stream:
                stream.write("\n" + block)
        else:
            for name in current:
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / name).read_bytes())
    receipt = {"schema_version": 1, "created_at": datetime.now().astimezone().isoformat(),
               "baseline_commit": commit,
               "current_base_commit": subprocess.check_output(
                   ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "git_worktree_status": subprocess.check_output(
                   ["git", "status", "--short"], cwd=ROOT, text=True),
               "current_original_sources": current,
               "sources": {label: files(directory / label) for label in ("before", "after")},
               "adaptation": "Only benchmark worker API spelling and one added CMake target; model sources unchanged."}
    write_json(directory / "sources.json", receipt)


def verify_sources(directory: Path) -> dict:
    receipt = json.loads((directory / "sources.json").read_text())
    for label in ("before", "after"):
        if files(directory / label) != receipt["sources"][label]:
            raise ValueError(f"frozen {label} sources changed; prepare a fresh comparison")
    if files(ROOT) != receipt["current_original_sources"]:
        raise ValueError("current source changed since prepare; prepare a fresh comparison")
    return receipt


def build(directory: Path) -> None:
    preflight(ROOT, 512 * 1024**2)
    verify_sources(directory)
    sdk = subprocess.check_output([sys.executable, str(ROOT / "cmake/mlx/locate_sdk.py")], text=True).strip()
    commands = []
    for label in ("before", "after"):
        source = directory / label
        output = directory / (label + "-build")
        for command in (["cmake", "-S", str(source), "-B", str(output), "-G", "Unix Makefiles",
                         "-DBUILD_TESTING=OFF", "-DCMAKE_BUILD_TYPE=Release",
                         "-DCMAKE_CXX_COMPILER=/usr/bin/clang++", f"-DPython3_EXECUTABLE={sys.executable}",
                         f"-DLAB_MLX_ROOT={sdk}"],
                        ["cmake", "--build", str(output), "--target", "lab_qwen35_benchmark", "-j", "2"]):
            preflight(ROOT, 512 * 1024**2)
            # 独立进程组，构建超时/中断时连同编译器一起回收。
            process = subprocess.Popen(command, start_new_session=True)
            try:
                if process.wait(timeout=300) != 0:
                    raise ValueError(f"build failed: {command}")
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            commands.append(command)
    binaries = {label: directory / (label + "-build/tools/numerical_validation/qwen35/lab_qwen35_benchmark")
                for label in ("before", "after")}
    write_json(directory / "build.json", {
        "commands": commands, "python": sys.version, "platform": platform.platform(),
        "compiler_version": subprocess.check_output(["/usr/bin/clang++", "--version"], text=True),
        "cmake_version": subprocess.check_output(["cmake", "--version"], text=True),
        "compile_database_sha256": {label: sha(directory / (label + "-build/compile_commands.json"))
                                    for label in ("before", "after")},
        "sdk": sdk, "sdk_sha256": {name: sha(Path(sdk) / name) for name in ("lib/libmlx.dylib", "lib/mlx.metallib")},
        "binaries": {label: {"path": str(path), "sha256": sha(path)} for label, path in binaries.items()},
        "source_receipt_sha256": sha(directory / "sources.json")})


def summarize(records: list[dict]) -> dict:
    summary = {}
    for chunk in (0, 1, 3):
        modes = {}
        for label in ("before", "after"):
            workers = [r["result"] for r in records if r["chunk"] == chunk and r["label"] == label]
            if not workers:
                raise ValueError("incomplete comparison")
            # 每个独立进程先取样本中位数；跨进程统计，不将内部重复视作独立样本。
            metrics = {}
            for metric in METRICS:
                values = [statistics.median(s[metric] for s in w["samples"])
                          if metric.endswith("seconds") and metric != "load_seconds" else w[metric]
                          for w in workers]
                if any(not isinstance(v, (int, float)) or not 0 < v < float("inf") for v in values):
                    raise ValueError(f"invalid measurement: {metric}")
                metrics[metric] = {"median": statistics.median(values), "min": min(values),
                                   "max": max(values), "process_values": values}
            modes[label] = metrics
        summary[str(chunk)] = {"metrics": modes, "after_over_before": {
            m: modes["after"][m]["median"] / modes["before"][m]["median"] for m in METRICS}}
    return summary


def measure(directory: Path, artifact: Path, input_path: Path, repetitions: int) -> None:
    preflight(ROOT, 64 * 1024**2)
    receipt = verify_sources(directory)
    built = json.loads((directory / "build.json").read_text())
    if sha(directory / "sources.json") != built["source_receipt_sha256"]:
        raise ValueError("build receipt does not match frozen sources")
    for label, entry in built["binaries"].items():
        if sha(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"{label} binary changed since build")
    for name, digest in built["sdk_sha256"].items():
        if sha(Path(built["sdk"]) / name) != digest:
            raise ValueError("SDK changed since build")
    request = json.loads(input_path.read_text())
    tokens = request.get("tokens")
    if not isinstance(tokens, list) or not 1 <= len(tokens) <= 128 or any(type(v) is not int or v < 0 for v in tokens):
        raise ValueError("input requires 1..128 nonnegative integer token IDs")
    report_path = directory / "report.json"
    if report_path.exists():
        raise ValueError("report exists; use a fresh prepared directory")
    frozen_input = directory / "input.json"
    write_json(frozen_input, request)
    report = {"status": "running", "started_at": datetime.now().astimezone().isoformat(),
              "sources": receipt, "build": built, "input": request,
              "artifact_manifest_sha256": sha(artifact / "artifact.json"),
              "protocol": {"repetitions": repetitions, "warmups": 2, "samples_per_process": 5,
                           "generation_steps": 8, "chunks": [0, 1, 3], "order": "paired AB/BA alternating",
                           "observer": False, "tensor_export": False,
                           "mlx_peak": "reset after warmup; includes resident weights/allocator cache",
                           "rss": "macOS process lifetime high-water bytes, including load/warmup"},
              "records": []}
    write_json(report_path, report)
    identities = {}
    outputs = {}
    try:
        for repetition in range(repetitions):
            for chunk in (0, 1, 3):
                labels = ("before", "after") if repetition % 2 == 0 else ("after", "before")
                for label in labels:
                    checked = preflight(ROOT, 64 * 1024**2)
                    load_average = os.getloadavg()
                    result = run([built["binaries"][label]["path"], str(ROOT), str(artifact), str(frozen_input),
                                  str(chunk), "8", "2", "5"], timeout=90)
                    require_success(result, f"benchmark {label}/{chunk}")
                    value = json.loads(result.stdout)
                    identity = (value["device"], value["mlx_version"])
                    identities[label] = identity
                    if len(set(identities.values())) != 1:
                        raise ValueError("workers selected different device/MLX")
                    if (value["chunk"], value["input_tokens"], value["warmups"], value["generation_steps"],
                            len(value["samples"])) != (chunk, len(tokens), 2, 8, 5):
                        raise ValueError("worker did not execute the requested protocol")
                    for sample in value["samples"]:
                        signature = (sample["generated"], sample["final_offset"])
                        if chunk in outputs and outputs[chunk] != signature:
                            raise ValueError("generation/state progress changed across versions/repeats")
                        outputs[chunk] = signature
                    report["records"].append({"label": label, "chunk": chunk, "repetition": repetition,
                                              "preflight": checked, "host_load_average_before": load_average, "result": value})
                    write_json(report_path, report)
        report["summary"] = summarize(report["records"])
        report["status"] = "measurement_complete_review_required"
        report["limits"] = ["Short bounded input only; no target training or long-context acceptance.",
                            "Generated IDs/progress checks do not replace independent D4 numerical validation.",
                            "Ratios are descriptive; noise and any degradation need explicit review.",
                            "Load includes artifact validation/lazy loading; RSS includes warmup; no cold-cache claim."]
    except BaseException as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report["error"] = str(error)
        raise
    finally:
        report["finished_at"] = datetime.now().astimezone().isoformat()
        write_json(report_path, report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "build", "run"))
    parser.add_argument("--directory", type=Path, default=ROOT / "runs/boundary-benchmark")
    parser.add_argument("--artifact", type=Path, default=ROOT / "runs/models/qwen35-4b-text-4bit")
    parser.add_argument("--input", type=Path, help="prepared JSON token IDs; no implicit tokenizer")
    parser.add_argument("--repetitions", type=int, default=7)
    args = parser.parse_args()
    try:
        directory = args.directory.resolve()
        if not directory.is_relative_to((ROOT / "runs").resolve()):
            raise ValueError("benchmark directory must be inside project runs/")
        if args.action == "prepare":
            prepare(directory)
        elif args.action == "build":
            build(directory)
        else:
            if args.input is None or not 3 <= args.repetitions <= 20:
                raise ValueError("run requires --input and 3..20 repetitions")
            measure(directory, args.artifact.resolve(), args.input.resolve(), args.repetitions)
    except (ValueError, OSError, KeyError, subprocess.SubprocessError, AssertionError) as error:
        parser.exit(1, f"benchmark failed: {error}\n")


if __name__ == "__main__":
    main()
