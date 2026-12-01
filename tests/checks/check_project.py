"""D0 仓库检查；静态边界检查用于补充运行验证，不能替代运行测试。"""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shlex
import subprocess
from urllib.parse import unquote, urlsplit


def source_inventory(root: Path) -> dict[str, str]:
    """仅收集运行/构建输入；正式文档和验收证据由独立规则检查。

    排除解释器缓存和 Finder 的 .DS_Store：它们由本机生成且不入 Git，
    纳入后会让换机器检出或一次目录浏览改变源码身份。
    """
    root = root.resolve()
    files = {root / name for name in
             (".clang-format", ".python-version", "CMakeLists.txt", "pyproject.toml", "uv.lock")
             if (root / name).is_file()}
    for directory in ("cmake", "src", "tests", "tools", "configs", "fixtures", "third_party"):
        files.update(path for path in (root / directory).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts
                     and path.suffix != ".pyc" and path.name != ".DS_Store")
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(files)}


def check_evidence(root: Path):
    recorded = json.loads((root / "evidence/current.json").read_text())["source_sha256"]
    actual = source_inventory(root)
    if recorded.keys() != actual.keys():
        raise ValueError(f"evidence source inventory differs: missing={sorted(actual.keys() - recorded.keys())}; "
                         f"extra={sorted(recorded.keys() - actual.keys())}")
    mismatches = [name for name in actual if recorded[name] != actual[name]]
    if mismatches:
        raise ValueError(f"evidence source hashes differ: {mismatches}")


def markdown_targets(text: str):
    # 代码示例不算导航链接；当前正式文档使用行内 Markdown 链接建立入口。
    text = re.sub(r"^```[^\n]*\n.*?^```\s*$", "", text, flags=re.M | re.S)
    return re.findall(r"\]\(([^)]+)\)", text)


def heading_ids(text: str):
    ids, counts = set(), {}
    for heading in re.findall(r"^#{1,6}\s+(.+?)\s*$", text, flags=re.M):
        base = "".join(c for c in heading.lower() if c.isalnum() or c in "_ -").replace(" ", "-")
        suffix = counts.get(base, 0)
        ids.add(base if not suffix else f"{base}-{suffix}")
        counts[base] = suffix + 1
    return ids


class HtmlNavigation(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name == "href" and tag == "a" and value:
                self.targets.append(value)
            elif name == "id" and value:
                self.ids.add(value)


def check_learning(root: Path):
    """学习笔记的本地链接与锚点；不校验远端网页，也不判断内容是否与源码一致。"""
    pages = {}

    def page(path):
        if path not in pages:
            parser = HtmlNavigation()
            parser.feed(path.read_text())
            parser.close()
            pages[path] = parser
        return pages[path]

    for file in sorted((root / "learning").rglob("*.html")):
        for target in page(file).targets:
            url = urlsplit(target)
            if url.scheme or url.netloc:
                continue
            path = (file.parent / unquote(url.path)).resolve() if url.path else file
            if not path.is_relative_to(root) or not path.exists():
                raise ValueError(f"broken or out-of-repository link: {file.relative_to(root)} -> {target}")
            fragment = unquote(url.fragment)
            if not fragment:
                continue
            if path.suffix == ".html" and fragment not in page(path).ids:
                raise ValueError(f"missing anchor: {file.relative_to(root)} -> {target}")
            if path.suffix == ".md" and fragment not in heading_ids(path.read_text()):
                raise ValueError(f"missing heading: {file.relative_to(root)} -> {target}")


def check_docs(root: Path):
    root = root.resolve()
    index = root / "docs/README.md"
    decision_dir = root / "decisions"
    decision_index = decision_dir / "README.md"
    decisions = sorted(decision_dir.glob("*.md"))
    files = [root / "README.md", root / "AGENTS.md", *sorted((root / "docs").glob("*.md")), *decisions]
    for required in (root / "README.md", root / "AGENTS.md", index, decision_index):
        if not required.is_file():
            raise ValueError(f"missing documentation entry: {required}")
    indexed = set()
    decision_indexed = set()
    for file in files:
        for target in markdown_targets(file.read_text()):
            url = urlsplit(target)
            if url.scheme or url.netloc:
                continue  # Network availability is not a local consistency requirement.
            path = (file.parent / unquote(url.path)).resolve() if url.path else file
            if not path.is_relative_to(root) or not path.exists():
                raise ValueError(f"broken or out-of-repository link: {file.relative_to(root)} -> {target}")
            if url.fragment and path.suffix == ".md" and unquote(url.fragment) not in heading_ids(path.read_text()):
                raise ValueError(f"missing heading: {file.relative_to(root)} -> {target}")
            if file == index:
                indexed.add(path)
            if file == decision_index:
                decision_indexed.add(path)
    numbers = set()
    for file in decisions:
        if file == decision_index:
            continue
        match = re.fullmatch(r"(\d{4})-[a-z0-9]+(?:-[a-z0-9]+)*\.md", file.name)
        if not match or match.group(1) in numbers:
            raise ValueError(f"invalid or duplicate decision filename: {file.name}")
        numbers.add(match.group(1))
        body = file.read_text()
        states = re.findall(r"^决策状态：(.+)$", body, re.M)
        implementations = re.findall(r"^实施状态：(.+)$", body, re.M)
        if len(states) != 1 or states[0] not in {"提议中", "已确认", "已拒绝", "已部分取代", "已取代"}:
            raise ValueError(f"invalid decision status: {file.name}")
        if len(implementations) != 1 or implementations[0] not in {"未实施", "部分实施", "已实施", "不适用"}:
            raise ValueError(f"invalid implementation status: {file.name}")
        for field in ("决策日期：", "当前规范：", "后继："):
            if len(re.findall(r"^" + field + r"\S.*$", body, re.M)) != 1:
                raise ValueError(f"missing or duplicate decision field {field}: {file.name}")
        for heading in ("问题与背景", "决定", "考虑过的方案", "依据与不确定性", "后果与重新评估条件"):
            if f"## {heading}\n" not in body:
                raise ValueError(f"missing decision section {heading}: {file.name}")
        successor = re.search(r"^后继：(.+)$", body, re.M).group(1)
        if states[0] in {"已部分取代", "已取代"}:
            targets = markdown_targets(successor)
            if not targets or not all((file.parent / urlsplit(t).path).resolve() in decisions and (file.parent / urlsplit(t).path).resolve() not in {file, decision_index} for t in targets):
                raise ValueError(f"missing decision successor: {file.name}")
        if file not in decision_indexed:
            raise ValueError(f"decision missing from index: {file.name}")
    missing = set((root / "docs").glob("*.md")) - indexed - {index}
    if missing:
        raise ValueError(f"formal documents missing from docs/README.md: {sorted(map(str, missing))}")
    check_learning(root)


def check_commands(root: Path, commands: list[dict]):
    if not commands:
        raise ValueError("empty compile database")
    research = (root / "research").resolve()
    for entry in commands:
        directory = Path(entry["directory"])
        source = (directory / entry["file"]).resolve()
        if source.is_relative_to(research):
            raise ValueError(f"research source in formal build: {source}")
        args = entry.get("arguments") or shlex.split(entry["command"])
        standards = [a for a in args if a.startswith("-std=")]
        # 本机 CMake 使用 Clang 的 c++2b 别名；原生 build_info 和正式构建还会核对实际 __cplusplus，
        # 因此只检查标准名称不足以证明最终编译语言级别。
        if not standards or standards[-1] not in ("-std=c++23", "-std=c++2b"):
            raise ValueError(f"formal source not built in strict C++23: {source}")
        for i, arg in enumerate(args):
            value = None
            if arg in ("-I", "-isystem", "-iquote") and i + 1 < len(args):
                value = args[i + 1]
            elif arg.startswith("-I") and len(arg) > 2:
                value = arg[2:]
            elif arg.startswith("-isystem") and len(arg) > len("-isystem"):
                value = arg[len("-isystem"):]
            if value and (directory / value).resolve().is_relative_to(research):
                raise ValueError(f"research include path in formal build: {value}")


def check_compute_boundary(root: Path, commands: list[dict] | None = None):
    root = root.resolve()
    implementation = (root / "src/compute/mlx").resolve()
    checked_roots = [root / "src", root / "tests", root / "tools/numerical_validation"]
    sdk_use = re.compile(r"#\s*include\s*[<\"]mlx/|\bmlx::(?:core|fast|metal|random)\b")
    for base in checked_roots:
        if not base.exists():
            continue
        for file in base.rglob("*"):
            if file.suffix not in (".cpp", ".hpp", ".h") or file.resolve().is_relative_to(implementation):
                continue
            if sdk_use.search(file.read_text()):
                raise ValueError(f"direct MLX dependency outside compute implementation: {file}")
    for header in (root / "src/compute/tensor.hpp", root / "src/model/qwen35.hpp"):
        if not header.is_file() or sdk_use.search(header.read_text()):
            raise ValueError(f"public project header exposes the MLX SDK: {header}")
    if commands is None:
        return
    for entry in commands:
        directory = Path(entry["directory"])
        source = (directory / entry["file"]).resolve()
        if not any(source.is_relative_to((root / part).resolve()) for part in
                   ("src/model", "src/runner", "src/storage", "src/checkpoint", "tests", "tools/numerical_validation")):
            continue
        args = entry.get("arguments") or shlex.split(entry["command"])
        if any("mlx/include" in arg.replace("\\", "/") for arg in args):
            raise ValueError(f"MLX SDK include path leaked into project caller compile: {source}")


def check_build(root: Path, build: Path, binary: Path, gpu_binary: Path):
    commands = json.loads((build / "compile_commands.json").read_text())
    check_commands(root, commands)
    check_compute_boundary(root, commands)
    # 检出原生源码中的显式 research 路径；动态拼接路径不在该静态检查的证明范围内。
    for file in (root / "src").rglob("*"):
        if file.suffix not in (".cpp", ".hpp", ".h"):
            continue
        if re.search(r"research[/\\]", file.read_text()):
            raise ValueError(f"research path in native source: {file}")
    for executable in (binary, gpu_binary):
        linked = subprocess.check_output(["otool", "-L", str(executable)], text=True)
        if ("libpython" in linked.lower() or "python.framework" in linked.lower()
                or "research/" in linked):
            raise ValueError(f"unexpected native runtime linkage:\n{linked}")
        if executable == gpu_binary and "libmlx.dylib" not in linked:
            raise ValueError("native GPU integration test must link MLX")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("docs", "build", "evidence"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--gpu-binary", type=Path)
    args = parser.parse_args()
    try:
        if args.kind == "docs":
            check_docs(args.root)
        elif args.kind == "evidence":
            check_evidence(args.root.resolve())
        else:
            if args.build is None or args.binary is None or args.gpu_binary is None:
                parser.error("build checks require --build, --binary and --gpu-binary")
            check_build(args.root.resolve(), args.build.resolve(), args.binary.resolve(), args.gpu_binary.resolve())
        print(f"PASS: {args.kind}")
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"check failed: {error}\n")


if __name__ == "__main__":
    main()
