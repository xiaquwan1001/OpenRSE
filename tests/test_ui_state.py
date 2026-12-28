"""Regression tests for workbench run discovery and stop requests."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openrse.store import RunStore
from openrse.ui.app import list_runs, request_stop, summarize


class TestWorkbenchState(unittest.TestCase):
    def test_null_summary_after_recovery_is_empty_active_summary(self):
        with TemporaryDirectory() as directory:
            run = Path(directory) / "runs" / "study"
            with RunStore(run) as store:
                store.set("status", "running")
                store.set("summary", None)
                store.set("config", {"scenario": {"task_id": "task", "metric": "score"},
                                     "model": {"model_name": "fake"}, "budget": {"max_rounds": 1}})
            summary = summarize(run)
            self.assertEqual(summary["summary"], {})
            self.assertEqual(summary["status"], "running")

    def test_list_runs_skips_shared_budget_and_non_main_phases(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            study = root / "runs" / "study"
            study.mkdir(parents=True)
            (study / "acceptance.json").write_text(json.dumps({
                "run_dir": str(study), "phases": [{"label": "main", "run_dir": str(study), "status": "failed"}],
            }), encoding="utf-8")
            with RunStore(study / "budget") as budget:
                budget.set("budget_owner", str(study))
            phase = root / "runs" / "study-search"
            with RunStore(phase) as store:
                store.set("status", "running")
            (phase / ".acceptance-owner").write_text(str(study), encoding="utf-8")

            runs = list_runs(root)
            self.assertEqual([item["id"] for item in runs], ["study"])
            self.assertEqual(runs[0]["status"], "interrupted")

    def test_stop_validates_every_phase_before_writing_markers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            study = root / "runs" / "study"
            phase = root / "runs" / "study-search"
            with RunStore(study) as store:
                store.set("status", "running")
            phase.mkdir(parents=True)
            study.mkdir(parents=True, exist_ok=True)
            (study / ".acceptance-owner").write_text(str(study), encoding="utf-8")
            (phase / ".acceptance-owner").write_text(str(root / "runs" / "other"), encoding="utf-8")
            (study / "acceptance.json").write_text(json.dumps({
                "run_dir": str(study), "phases": [
                    {"label": "main", "run_dir": str(study), "status": "running"},
                    {"label": "search", "run_dir": str(phase), "status": "pending"},
                ],
            }), encoding="utf-8")

            with self.assertRaises(ValueError):
                request_stop(root, "study")
            self.assertFalse((study / "cancel.requested").exists())
            self.assertFalse((phase / "cancel.requested").exists())


class TestArtifactPreview(unittest.TestCase):
    def test_single_long_log_line_previews_its_tail(self):
        from openrse.ui.app import artifact_text

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "worker.LOG").write_bytes(b"x" * 100000)
            preview = artifact_text(root, "worker.LOG")
            self.assertTrue(preview["partial"])
            self.assertEqual(len(preview["text"]), 64000)


if __name__ == "__main__":
    unittest.main()
