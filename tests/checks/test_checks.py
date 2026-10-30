"""Meaningful refusal cases for navigation and native dependency boundaries."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cmake" / "mlx"))
from check_project import check_commands, check_compute_boundary, check_docs, check_evidence, source_inventory
from locate_sdk import sdk_info


class RepositoryChecks(unittest.TestCase):
    def evidence_fixture(self):
        (self.root / "src").mkdir()
        (self.root / "src/value.cpp").write_text("int value() { return 1; }\n")
        (self.root / "evidence").mkdir()
        path = self.root / "evidence/current.json"
        path.write_text(json.dumps({"source_sha256": source_inventory(self.root)}))
        return path

    def test_evidence_hashes_reject_changed_source(self):
        self.evidence_fixture()
        check_evidence(self.root)
        (self.root / "src/value.cpp").write_text("int value() { return 2; }\n")
        with self.assertRaisesRegex(ValueError, "source hashes differ"):
            check_evidence(self.root)

    def test_evidence_inventory_rejects_added_and_deleted_sources(self):
        self.evidence_fixture()
        (self.root / "src/value.cpp").rename(self.root / "src/new.cpp")
        with self.assertRaisesRegex(ValueError, "source inventory differs"):
            check_evidence(self.root)

    def test_evidence_inventory_excludes_formal_docs(self):
        path = self.evidence_fixture()
        recorded = json.loads(path.read_text())
        self.assertNotIn("docs/design.md", recorded["source_sha256"])
        recorded["source_sha256"]["docs/design.md"] = "stale-document-hash"
        path.write_text(json.dumps(recorded))
        with self.assertRaisesRegex(ValueError, "source inventory differs"):
            check_evidence(self.root)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "docs").mkdir()
        (self.root / "decisions").mkdir()
        (self.root / "decisions/README.md").write_text("# 决策\n[记录](0001-choice.md)\n")
        (self.root / "decisions/0001-choice.md").write_text("# 决策\n决策状态：已确认\n实施状态：未实施\n决策日期：未知\n当前规范：[设计](../docs/design.md)\n后继：无\n## 问题与背景\n## 决定\n## 考虑过的方案\n## 依据与不确定性\n## 后果与重新评估条件\n")
        (self.root / "README.md").write_text("[入口](docs/README.md)\n")
        (self.root / "AGENTS.md").write_text("# Instructions\n")
        (self.root / "docs/README.md").write_text("# 文档入口\n[设计](design.md#边界)\n")
        (self.root / "docs/design.md").write_text("# 设计\n## 边界\n")

    def test_valid_unicode_anchor_and_navigation(self):
        check_docs(self.root)

    def test_missing_document_is_rejected(self):
        (self.root / "docs/design.md").unlink()
        with self.assertRaisesRegex(ValueError, "broken"):
            check_docs(self.root)

    def test_missing_anchor_is_rejected(self):
        (self.root / "docs/design.md").write_text("# 设计\n")
        with self.assertRaisesRegex(ValueError, "heading"):
            check_docs(self.root)

    def test_unindexed_document_is_rejected(self):
        (self.root / "docs/unindexed.md").write_text("# Missing\n")
        with self.assertRaisesRegex(ValueError, "missing from"):
            check_docs(self.root)

    def test_decision_missing_section_is_rejected(self):
        path = self.root / "decisions/0001-choice.md"
        path.write_text(path.read_text().replace("## 考虑过的方案\n", ""))
        with self.assertRaisesRegex(ValueError, "missing decision section"):
            check_docs(self.root)

    def test_superseded_decision_requires_successor(self):
        path = self.root / "decisions/0001-choice.md"
        path.write_text(path.read_text().replace("决策状态：已确认", "决策状态：已取代"))
        with self.assertRaisesRegex(ValueError, "missing decision successor"):
            check_docs(self.root)

    def test_duplicate_decision_number_is_rejected(self):
        path = self.root / "decisions/0001-other.md"
        path.write_text((self.root / "decisions/0001-choice.md").read_text())
        with self.assertRaisesRegex(ValueError, "duplicate decision"):
            check_docs(self.root)

    def test_unindexed_decision_is_rejected(self):
        (self.root / "decisions/README.md").write_text("# 决策\n")
        with self.assertRaisesRegex(ValueError, "decision missing from index"):
            check_docs(self.root)

    def test_research_source_and_include_paths_are_rejected(self):
        entry = dict(directory=str(self.root), file="src/main.cpp",
                     arguments=["c++", "-std=c++23", "-Iresearch/headers"])
        with self.assertRaisesRegex(ValueError, "research include"):
            check_commands(self.root, [entry])
        entry.update(file="research/old.cpp", arguments=["c++", "-std=c++23"])
        with self.assertRaisesRegex(ValueError, "research source"):
            check_commands(self.root, [entry])

    def test_old_or_extension_language_mode_is_rejected(self):
        for mode in ("c++17", "c++20", "gnu++23"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "C\\+\\+23"):
                check_commands(self.root, [dict(directory=str(self.root), file="src/main.cpp",
                                               arguments=["c++", f"-std={mode}"])])

    def test_clang_cxx23_alias_is_accepted(self):
        check_commands(self.root, [dict(directory=str(self.root), file="src/main.cpp",
                                       arguments=["c++", "-std=c++2b"])])

    def test_mlx_is_confined_to_compute_implementation(self):
        implementation = self.root / "src/compute/mlx"
        caller = self.root / "src/model"
        implementation.mkdir(parents=True)
        caller.mkdir(parents=True)
        (self.root / "src/compute/tensor.hpp").write_text("#pragma once\n")
        (self.root / "src/model/qwen35.hpp").write_text("#pragma once\n")
        (implementation / "tensor.cpp").write_text('#include <mlx/mlx.h>\n')
        (caller / "forward.cpp").write_text('#include "compute/tensor.hpp"\n')
        check_compute_boundary(self.root)
        (caller / "forward.cpp").write_text('#include <mlx/mlx.h>\n')
        with self.assertRaisesRegex(ValueError, "outside compute implementation"):
            check_compute_boundary(self.root)

    def test_mismatched_sdk_is_rejected_without_gpu_import(self):
        with self.assertRaisesRegex(ValueError, "differs"):
            sdk_info(self.root / "not-the-selected-sdk")


if __name__ == "__main__":
    unittest.main()
