"""有界性能工具的拒绝行为、身份和统计契约；不运行 GPU 模型。"""
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools/numerical_validation/qwen35"
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location("boundary_benchmark", TOOLS / "benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class BenchmarkContract(unittest.TestCase):
    def test_build_timeout_reaps_compiler_process_group(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(benchmark, "preflight", return_value={}), \
                 patch.object(benchmark, "verify_sources", return_value={}), \
                 patch.object(benchmark.subprocess, "check_output", return_value="/sdk"), \
                 patch.object(benchmark.subprocess, "Popen") as spawn, \
                 patch.object(benchmark.os, "killpg") as kill:
                child = spawn.return_value
                child.pid = 12345
                child.poll.return_value = None
                child.wait.side_effect = [subprocess.TimeoutExpired("cmake", 300), 0]
                with self.assertRaises(subprocess.TimeoutExpired):
                    benchmark.build(Path(temporary))
                kill.assert_called_once_with(12345, benchmark.signal.SIGKILL)
                self.assertEqual(child.wait.call_count, 2)

    def test_paired_order_protocol_and_success_report(self):
        self.check_protocol("before-after")

    def test_same_version_control_runs_selected_binary_in_both_slots(self):
        self.check_protocol("after-after")
        self.check_protocol("before-before")

    def test_timing_breakdown_is_explicit_and_forwarded(self):
        self.check_protocol("before-after", timing_breakdown=True)

    def test_invalid_diagnostic_measurements_fail_without_success_summary(self):
        for corrupt in ("mode", "calls", "phase_cpu", "total_cpu"):
            with self.subTest(corrupt=corrupt):
                self.check_protocol("before-after", timing_breakdown=True, corrupt=corrupt)

    def test_repeated_graphs_are_explicit_and_forwarded(self):
        self.check_protocol("before-after", graph_repeats=100)

    def test_graph_phases_are_explicit_and_forwarded(self):
        self.check_protocol("before-after", graph_repeats=100, graph_phase_timing=True)

    def test_invalid_graph_phases_fail_without_success_summary(self):
        for corrupt in ("graph_phase_mode", "graph_phase_calls", "graph_phase_cpu"):
            with self.subTest(corrupt=corrupt):
                self.check_protocol("before-after", graph_repeats=100,
                                    graph_phase_timing=True, corrupt=corrupt)
        self.check_protocol("before-after", graph_repeats=100, corrupt="unexpected_phases")

    def test_invalid_repeated_graphs_fail_without_success_summary(self):
        for corrupt in ("graph_seed", "graph_output", "graph_cpu"):
            with self.subTest(corrupt=corrupt):
                self.check_protocol("before-after", graph_repeats=100, corrupt=corrupt)

    def test_graph_option_bounds_and_conflict_refuse_before_io(self):
        with patch.object(benchmark, "preflight") as preflight:
            for kwargs in ({"graph_repeats": 9}, {"graph_repeats": 201},
                           {"graph_repeats": 100, "timing_breakdown": True},
                           {"graph_phase_timing": True}):
                with self.assertRaises(ValueError):
                    benchmark.measure(Path("unused"), Path("unused"), Path("unused"), 4, **kwargs)
            preflight.assert_not_called()

    def check_protocol(self, comparison, timing_breakdown=False, corrupt=None, graph_repeats=0,
                       graph_phase_timing=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "sources.json").write_text("{}")
            binaries = {label: root / label for label in ("before", "after")}
            for binary in binaries.values():
                binary.write_text("unused")
            built = {"binaries": {label: {"path": str(binary), "sha256": benchmark.sha(binary)}
                                   for label, binary in binaries.items()}, "sdk_sha256": {}, "sdk": str(root),
                     "source_receipt_sha256": benchmark.sha(root / "sources.json")}
            (root / "build.json").write_text(json.dumps(built))
            (root / "artifact.json").write_text("{}")
            request = root / "prepared.json"
            request.write_text('{"tokens": [1, 2]}')

            commands = []

            def worker(command, *, timeout):
                commands.append(command)
                expected = (["--graph-repeats", str(graph_repeats)] if graph_repeats
                            else (["--timing-breakdown"] if timing_breakdown else []))
                if graph_phase_timing:
                    expected.append("--graph-phase-timing")
                self.assertEqual(command[8:], expected)
                chunk = int(command[4])
                value = {"device": "test-device", "mlx_version": "test-version", "chunk": chunk,
                         "input_tokens": 2, "warmups": 2, "generation_steps": 8, "load_seconds": 1,
                         "mlx_peak_bytes": 100, "initialization_mlx_peak_bytes": 100,
                         "process_mlx_peak_bytes": 100, "max_rss_bytes": 200,
                         "samples": [{"generated": [3, 248046], "final_offset": 3,
                                      "prefill_seconds": 1, "decode_seconds": 1, "request_seconds": 2}
                                     for _ in range(5)]}
                value["graph_repeats"] = graph_repeats
                if graph_repeats:
                    value["graph_construction"] = [{"name": "first", "prefix_tokens": 0,
                        "input_tokens": min(chunk or 2, 2), "final_offset": min(chunk or 2, 2),
                        "seed_offset_after": 0, "reference_token": 3, "verified_token": 3,
                        "samples": [{"wall_seconds": 0.1, "process_cpu_seconds": 0.1}
                                    for _ in range(5)]}]
                    if chunk == 1:
                        value["graph_construction"].append(dict(value["graph_construction"][0],
                            name="cached", prefix_tokens=1, final_offset=2, seed_offset_after=1))
                value["graph_phase_timing_enabled"] = graph_phase_timing
                if graph_phase_timing or corrupt == "unexpected_phases":
                    for case in value["graph_construction"]:
                        for batch in case["samples"]:
                            batch["phases"] = {phase: {"wall_seconds": 0.01,
                                "process_cpu_seconds": 0.01, "calls": graph_repeats}
                                for phase in ("state_copy", "forward", "destroy")}
                value["timing_breakdown_enabled"] = timing_breakdown
                if timing_breakdown:
                    calls = 1 if chunk == 0 else (2 + chunk - 1) // chunk
                    for sample in value["samples"]:
                        sample["timing_breakdown"] = {
                            "prefill_process_cpu_seconds": 0.5,
                            "forward": {"wall_seconds": 0.2, "process_cpu_seconds": 0.2, "calls": calls},
                            "eval": {"wall_seconds": 0.7, "process_cpu_seconds": 0.3, "calls": calls}}
                if corrupt == "graph_phase_mode":
                    value["graph_phase_timing_enabled"] = False
                elif corrupt == "graph_phase_calls":
                    value["graph_construction"][0]["samples"][0]["phases"]["state_copy"]["calls"] = 0
                elif corrupt == "graph_phase_cpu":
                    value["graph_construction"][0]["samples"][0]["phases"]["destroy"]["process_cpu_seconds"] = float("nan")
                elif corrupt == "graph_seed":
                    value["graph_construction"][0]["seed_offset_after"] = 100
                elif corrupt == "graph_output":
                    value["graph_construction"][0]["verified_token"] = 4
                elif corrupt == "graph_cpu":
                    value["graph_construction"][0]["samples"][0]["process_cpu_seconds"] = float("nan")
                elif corrupt == "mode":
                    value["timing_breakdown_enabled"] = False
                elif corrupt == "calls":
                    value["samples"][0]["timing_breakdown"]["forward"]["calls"] = -1
                elif corrupt == "phase_cpu":
                    value["samples"][0]["timing_breakdown"]["eval"]["process_cpu_seconds"] = float("nan")
                elif corrupt == "total_cpu":
                    value["samples"][0]["timing_breakdown"]["prefill_process_cpu_seconds"] = -1
                return subprocess.CompletedProcess(command, 0, json.dumps(value), "")

            with patch.object(benchmark, "preflight", return_value={}), \
                 patch.object(benchmark, "verify_sources", return_value={}), \
                 patch.object(benchmark, "run", side_effect=worker):
                if corrupt:
                    with self.assertRaises(ValueError):
                        benchmark.measure(root, root, request, 3, comparison=comparison,
                                          timing_breakdown=timing_breakdown, graph_repeats=graph_repeats,
                                          graph_phase_timing=graph_phase_timing)
                    failed = json.loads((root / "report.json").read_text())
                    self.assertEqual(failed["status"], "failed")
                    self.assertNotIn("summary", failed)
                    return
                benchmark.measure(root, root, request, 3, comparison=comparison,
                                  timing_breakdown=timing_breakdown, graph_repeats=graph_repeats,
                                  graph_phase_timing=graph_phase_timing)
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["status"], "measurement_complete_review_required")
            self.assertEqual(report["protocol"]["timing_breakdown"], timing_breakdown)
            self.assertEqual(report["protocol"]["graph_repeats"], graph_repeats)
            self.assertEqual(report["protocol"]["graph_phase_timing"], graph_phase_timing)
            self.assertEqual(len(report["records"]), 18)
            self.assertEqual([(r["label"], r["chunk"]) for r in report["records"][:8]],
                             [("before", 0), ("after", 0), ("before", 1), ("after", 1),
                              ("before", 3), ("after", 3), ("after", 0), ("before", 0)])
            self.assertEqual(report["summary"]["0"]["after_over_before"]["max_rss_bytes"], 1)
            assignments = dict(zip(("before", "after"), comparison.split("-")))
            self.assertEqual(report["protocol"]["binary_assignments"], assignments)
            for record, command in zip(report["records"], commands):
                self.assertEqual(command[0], str(binaries[assignments[record["label"]]]))
            review = report["paired_timing"]["0"]["prefill_seconds"]
            self.assertEqual(review["AB"]["count"], 2)
            self.assertEqual(review["BA"]["count"], 1)
            self.assertEqual(review["AB"]["median_ratio"], 1)

    def test_order_stratification_preserves_each_pair(self):
        records = []
        for repetition, ratio in enumerate((2, 0.5, 4)):
            for label, value in (("before", 2), ("after", 2 * ratio)):
                records.append({"chunk": 0, "label": label, "repetition": repetition,
                                "result": {}})
                records[-1]["result"]["samples"] = [
                    {metric: value for metric in ("prefill_seconds", "decode_seconds", "request_seconds")}
                    for _ in range(5)]
        review = benchmark.paired_timing(records)["0"]["prefill_seconds"]
        self.assertEqual(review["AB"]["ratios"], [2, 4])
        self.assertEqual(review["AB"]["median_ratio"], 3)
        self.assertEqual(review["BA"]["ratios"], [0.5])
        with self.assertRaisesRegex(ValueError, "incomplete timing pair"):
            benchmark.paired_timing(records[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate worker"):
            benchmark.paired_timing(records + [records[0]])

    def test_space_refusal_before_prepare_writes_or_git(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "new"
            with patch.object(benchmark.os, "statvfs") as volume, patch.object(benchmark.subprocess, "check_output") as git:
                volume.return_value.f_bavail = 1
                volume.return_value.f_frsize = 4096
                with self.assertRaisesRegex(ValueError, "disk preflight refused"):
                    benchmark.prepare(destination)
                self.assertFalse(destination.exists())
                git.assert_not_called()

    def test_floor_includes_declared_peak(self):
        with patch.object(benchmark.os, "statvfs") as volume:
            volume.return_value.f_frsize = 1
            floor = 32212254720
            volume.return_value.f_bavail = floor + 512
            self.assertEqual(benchmark.preflight(ROOT, 512)["peak_bytes"], 512)
            with self.assertRaisesRegex(ValueError, "refused"):
                benchmark.preflight(ROOT, 513)

    def test_changed_worker_refuses_legacy_adaptation(self):
        source = (TOOLS / "benchmark.cpp").read_text()
        legacy = benchmark.legacy_source(source)
        self.assertIn("compute::argmax(next, -1).item<int>()", legacy)
        self.assertNotIn("compute::Tensor", legacy)
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            benchmark.legacy_source(source.replace("compute::peak_memory()", "other_peak()"))

    def test_snapshot_rejects_additions_deletions_and_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = root / "original"
            for base in (original, root / "before", root / "after"):
                (base / "src").mkdir(parents=True)
                (base / "src/model.cpp").write_text("original")
            receipt = {"sources": {label: benchmark.files(root / label) for label in ("before", "after")},
                       "current_original_sources": benchmark.files(original)}
            (root / "sources.json").write_text(json.dumps(receipt))
            with patch.object(benchmark, "ROOT", original):
                benchmark.verify_sources(root)
                changed = root / "after/src/model.cpp"
                changed.write_text("changed")
                with self.assertRaisesRegex(ValueError, "sources changed"):
                    benchmark.verify_sources(root)
                changed.write_text("original")
                changed.unlink()
                with self.assertRaisesRegex(ValueError, "sources changed"):
                    benchmark.verify_sources(root)
                changed.write_text("original")
                (original / "src/new.cpp").write_text("added")
                with self.assertRaisesRegex(ValueError, "current source changed"):
                    benchmark.verify_sources(root)

    def test_process_medians_prevent_pseudoreplication(self):
        records = []
        for chunk in (0, 1, 3):
            for label, multiplier in (("before", 1), ("after", 2)):
                for samples in ([1, 100, 1], [5, 5, 5]):
                    records.append({"chunk": chunk, "label": label, "result": {
                        "load_seconds": multiplier, "mlx_peak_bytes": 10 * multiplier,
                        "initialization_mlx_peak_bytes": 10 * multiplier,
                        "process_mlx_peak_bytes": 10 * multiplier,
                        "max_rss_bytes": 20 * multiplier,
                        "samples": [{m: n * multiplier for m in ("prefill_seconds", "decode_seconds", "request_seconds")}
                                    for n in samples]}})
        summary = benchmark.summarize(records)
        self.assertEqual(summary["0"]["metrics"]["before"]["prefill_seconds"]["median"], 3)
        self.assertEqual(summary["0"]["after_over_before"]["prefill_seconds"], 2)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            benchmark.summarize(records[:1])
        records[0]["result"]["mlx_peak_bytes"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid measurement"):
            benchmark.summarize(records)

    def test_interruption_saves_failure_without_success_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "sources.json").write_text("{}")
            worker = root / "worker"
            worker.write_text("unused")
            built = {"binaries": {label: {"path": str(worker), "sha256": benchmark.sha(worker)}
                                   for label in ("before", "after")}, "sdk_sha256": {}, "sdk": str(root),
                     "source_receipt_sha256": benchmark.sha(root / "sources.json")}
            (root / "build.json").write_text(json.dumps(built))
            (root / "artifact.json").write_text("{}")
            source_input = root / "prepared.json"
            source_input.write_text('{"tokens": [1, 2]}')
            with patch.object(benchmark, "preflight", return_value={}), \
                 patch.object(benchmark, "verify_sources", return_value={}), \
                 patch.object(benchmark, "run", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    benchmark.measure(root, root, source_input, 3)
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["status"], "interrupted")
            self.assertNotIn("summary", report)
            self.assertEqual(report["records"], [])
            with patch.object(benchmark, "preflight", return_value={}), \
                 patch.object(benchmark, "verify_sources", return_value={}):
                with self.assertRaisesRegex(ValueError, "report exists"):
                    benchmark.measure(root, root, source_input, 3)


if __name__ == "__main__":
    unittest.main()
