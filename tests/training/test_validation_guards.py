"""D5 验收防护的反例：使用微型 safetensors，不加载模型。"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/numerical_validation/qwen35"))
import training


class ValidationGuards(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def compare(self, name, observed, reference, dtype, *, exact=False):
        native = self.directory / "native.safetensors"
        other = self.directory / "reference.safetensors"
        with mx.stream(mx.cpu):
            mx.save_safetensors(str(native), {name: mx.array(observed, dtype)})
            mx.save_safetensors(str(other), {name: mx.array(reference, dtype)})
            return training.compare_tensors(native, other, relative=0.01, absolute=1e-5, exact=exact)

    def test_discrete_state_compared_without_float_rounding(self):
        for name, dtype, value in (("rng_key", mx.uint32, 2**31), ("sample_ids", mx.int32, 2**24)):
            with self.subTest(name=name):
                self.compare(name, [value], [value], dtype)
                with self.assertRaises(AssertionError):
                    self.compare(name, [value + 1], [value], dtype)

    def test_loss_scalar_and_history_use_loss_tolerance_only_for_reference(self):
        for name, baseline, within, outside in (
            ("loss", 1.0, 1.0005, 1.002), ("losses", [1.0], [1.0005], [1.002]),
        ):
            with self.subTest(name=name):
                self.compare(name, within, baseline, mx.float32)
                with self.assertRaises(AssertionError):
                    self.compare(name, outside, baseline, mx.float32)
                with self.assertRaises(AssertionError):
                    self.compare(name, within, baseline, mx.float32, exact=True)
        with self.assertRaises(AssertionError):
            self.compare("adam.m.weight", [1.0005], [1.0], mx.float32)

    def test_nonfinite_values_never_match(self):
        for exact in (False, True):
            for bad in (float("inf"), float("-inf"), float("nan")):
                for native, reference in ((bad, bad), (bad, 1.0), (1.0, bad)):
                    with self.subTest(exact=exact, native=native, reference=reference):
                        with self.assertRaises(AssertionError):
                            self.compare("adapter.weight", [native], [reference], mx.float32, exact=exact)

    def test_wrong_identity_requires_expected_exit_diagnostic_and_no_output(self):
        output = self.directory / "restore.safetensors"
        reason = "training probe failed: checkpoint identity mismatch\n"

        def check(code, message):
            result = subprocess.CompletedProcess(["probe"], code, "", message)
            training.require_identity_rejection(result, output)

        check(1, reason)
        for code, message in ((0, reason), (-11, reason), (1, "unrelated crash\n")):
            with self.subTest(code=code, message=message), self.assertRaises(AssertionError):
                check(code, message)
        output.write_bytes(b"unexpected restore output")
        with self.assertRaises(AssertionError):
            check(1, reason)


if __name__ == "__main__":
    unittest.main()
