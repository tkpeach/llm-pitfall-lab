#!/usr/bin/env python3
"""Format or check project-owned C++ files with the pinned clang-format release."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_VERSION = "22.1.8"
SOURCE_ROOTS = (ROOT / "src", ROOT / "tests", ROOT / "tools/numerical_validation")
EXPLICIT_FILES = (ROOT / "research/cpp-feasibility/project_tensor_probe.cpp",)
EXTENSIONS = {".c", ".cc", ".cpp", ".h", ".hh", ".hpp"}


def formatter_path() -> str:
    configured = os.environ.get("CLANG_FORMAT")
    executable = configured or shutil.which("clang-format")
    if not executable:
        raise RuntimeError("clang-format not found; install Homebrew llvm@22 once")
    version = subprocess.run(
        [executable, "--version"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if not version.endswith(EXPECTED_VERSION):
        raise RuntimeError(f"expected clang-format {EXPECTED_VERSION}, found: {version}")
    return executable


def source_files() -> list[Path]:
    files = {
        path
        for root in SOURCE_ROOTS
        if root.is_dir()
        for path in root.rglob("*")
        if path.is_file() and path.suffix in EXTENSIONS
    }
    files.update(path for path in EXPLICIT_FILES if path.is_file())
    return sorted(files)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true", help="format project-owned files in place")
    action.add_argument("--check", action="store_true", help="check formatting without edits")
    args = parser.parse_args()

    try:
        executable = formatter_path()
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 2

    command = [executable, "--style=file"]
    if args.write:
        command.append("-i")
    else:
        command.extend(("--dry-run", "--Werror"))
    files = source_files()
    if not files:
        print("no project C++ files found", file=sys.stderr)
        return 2
    result = subprocess.run([*command, *(str(path) for path in files)], cwd=ROOT)
    if result.returncode == 0:
        action_name = "formatted" if args.write else "format check passed"
        print(f"{action_name}: {len(files)} files (clang-format {EXPECTED_VERSION})")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
