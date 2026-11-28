"""运行有界数值对照子进程，并在超时或异常时终止和回收进程。"""
from contextlib import contextmanager
from collections.abc import Iterator
import subprocess


@contextmanager
def worker(command: list[str]) -> Iterator[subprocess.Popen[str]]:
    """启动子进程并托管其生命周期；无论调用成功与否，退出上下文前都回收进程。"""
    process = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        yield process
    finally:
        # 卡住的 worker 可能延迟或忽略 SIGINT/SIGTERM；异常清理必须终止并回收进程，之后才能删临时文件。
        if process.poll() is None:
            process.kill()
        process.communicate()


def run(command: list[str], *, timeout: float = 30) -> subprocess.CompletedProcess[str]:
    """在限定时间内运行命令；超时由调用方捕获，worker 上下文负责清理进程。"""
    with worker(command) as process:
        stdout, stderr = process.communicate(timeout=timeout)
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def require_success(result: subprocess.CompletedProcess[str], label: str) -> None:
    """将非零退出转换为包含 stdout/stderr 的诊断失败。"""
    if result.returncode != 0:
        raise AssertionError(f"{label} failed ({result.returncode})\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}")


def require(condition, detail):
    """验收条件在普通模式和优化模式下均须执行。"""
    if not condition:
        raise AssertionError(detail)
