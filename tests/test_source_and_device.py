"""Regression tests for trusted helper protection and GPU device allocation."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openrse.runtime import isolation
from openrse.tasks.autorse.source import check_changes, editable_files


class TestTrustedHelperProtection(unittest.TestCase):
    def _trees(self, root):
        parent, candidate = root / "parent", root / "candidate"
        parent.mkdir()
        candidate.mkdir()
        (parent / "model.py").write_text("x = 1\n", encoding="utf-8")
        (candidate / "model.py").write_text("x = 2\n", encoding="utf-8")
        return parent, candidate

    def test_candidate_cannot_add_or_change_trusted_helper_modules(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent, candidate = self._trees(root)
            for relative in ("execution_support.py", "scripts/loaded.py", "sampling/__init__.py"):
                path = candidate / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# shadow\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    check_changes("hstu", parent, candidate, None)
                path.unlink()

    def test_normal_candidate_sources_remain_writable(self):
        with TemporaryDirectory() as directory:
            parent, candidate = self._trees(Path(directory))
            (candidate / "scripts").mkdir()
            (candidate / "scripts" / "train.py").write_text("print(1)\n", encoding="utf-8")
            changed = check_changes("hstu", parent, candidate, None)
            self.assertEqual(changed, {"model.py", "scripts/train.py"})
            editable = editable_files("hstu", candidate)
            self.assertEqual(sorted(editable), ["model.py", "scripts/train.py"])


class TestGpuDeviceAllocation(unittest.TestCase):
    def _capture(self, **kwargs):
        captured = []
        original = (isolation._docker_binary, isolation.resolve_image, isolation.subprocess.run)

        def fake_run(argv, **options):
            captured.append(argv)
            return subprocess.CompletedProcess(argv, 0, "ok\n", "")

        isolation._docker_binary = lambda: "/usr/bin/docker"
        isolation.resolve_image = lambda image: "sha256:" + "a" * 64
        isolation.subprocess.run = fake_run
        try:
            isolation.run_isolated(["python", "-c", "print(1)"], [], cwd="/tmp",
                                   capture_output=True, check=False, **kwargs)
        finally:
            isolation._docker_binary, isolation.resolve_image, isolation.subprocess.run = original
        return captured[0]

    def test_logical_gpu_maps_to_explicit_docker_device(self):
        flags = self._capture(gpu=True, device="gpu:1")
        self.assertEqual(flags[flags.index("--gpus") + 1], "device=1")
        self.assertNotIn("all", flags)

    def test_unspecified_device_keeps_compatibility_allocation(self):
        flags = self._capture(gpu=True)
        self.assertEqual(flags[flags.index("--gpus") + 1], "all")

    def test_invalid_or_disabled_device_fails_closed(self):
        with self.assertRaises(ValueError):
            self._capture(gpu=True, device="gpu:01")
        with self.assertRaises(ValueError):
            self._capture(gpu=False, device="gpu:0")
        self.assertEqual(isolation.gpu_device("gpu:12"), 12)


if __name__ == "__main__":
    unittest.main()
