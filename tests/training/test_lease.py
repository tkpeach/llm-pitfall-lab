#!/usr/bin/env python3
"""训练 worker 在初始化 GPU 之前拒绝同运行目录并发；不加载模型。"""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser()
p.add_argument("--binary", required=True)
a = p.parse_args()
root = Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(dir=root / "runs", prefix="d5-lease-") as temporary:
    directory = Path(temporary)
    for name in ("data", "config", "request"):
        (directory / (name + ".json")).write_text("{}")
    with (directory / ".worker.lock").open("w") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run(
            [
                a.binary,
                str(root),
                str(directory),
                *[str(directory / (name + ".json")) for name in ("data", "config", "request")],
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode != 0 and "lease busy/unavailable" in result.stderr, result
print("PASS concurrent training worker refused before GPU initialization")
