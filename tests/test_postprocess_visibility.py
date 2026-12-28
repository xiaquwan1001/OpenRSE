"""Regression tests for postprocess recovery visibility and summary semantics."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openrse.postprocess import _postprocess_complete
from openrse.store import RunStore
from openrse.tasks.acceptance import _collect
from openrse.ui.app import workflow


class TestPostprocessVisibility(unittest.TestCase):
    def test_workflow_exposes_recovered_postprocess_step(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            study = root / "runs" / "study"
            with RunStore(study) as store:
                store.set("status", "partial")
                store.set("config", {"scenario": {"task_id": "task", "metric": "score",
                                                  "direction": "max", "adapter": "fake"}})
                store.set("round:001:active_plan", "exp-001")
                store.checkpoint("step:001:analyze_result", {
                    "status": "failed", "method": {"id": "old"}, "error_type": "ValueError",
                }, "001", "analyze_result", {"scope_id": "001", "method": {"id": "old"}})
                store.checkpoint("step:001:postprocess-1:analyze_result", {
                    "status": "success", "method": {"id": "new"},
                    "output": {"summary": "recovered interpretation"},
                }, "001", "analyze_result", {"scope_id": "001:postprocess-1", "method": {"id": "new"}})
                store.set("postprocess:exp-001", {
                    "experiment": "exp-001", "status": "completed",
                    "steps": {"analyze_result": "step:001:postprocess-1:analyze_result"},
                })

            report = workflow(root, "study", number=1, node="analyze_result")
            self.assertEqual(report["statuses"]["analyze_result"], "success")
            self.assertEqual(report["detail"]["checkpoint"]["status"], "success")
            self.assertEqual(report["detail"]["output"], {"summary": "recovered interpretation"})

    def test_acceptance_collects_postprocess_step_receipts(self):
        with TemporaryDirectory() as directory:
            study = Path(directory) / "study"
            with RunStore(study) as store:
                store.set("round:001:active_plan", "exp-001")
                store.set("postprocess:exp-001", {
                    "experiment": "exp-001", "status": "completed",
                    "steps": {"analyze_result": "step:001:postprocess-1:analyze_result"},
                })
                store.checkpoint("step:001:postprocess-1:analyze_result", {
                    "status": "success", "method": {"id": "leaf"}, "output": {"summary": "ok"},
                }, "001", "analyze_result", {
                    "scope_id": "001:postprocess-1", "method": {"id": "leaf"},
                })
            instances = {"leaf": {"method": "leaf", "selected_in": [], "step_receipts": []}}
            phase = {"label": "main", "provider_attempts": 0, "provider_responses": 0}
            _collect(study, phase, instances)
            self.assertEqual(
                instances["leaf"]["step_receipts"],
                [{"phase": "main", "key": "step:001:postprocess-1:analyze_result"}],
            )

    def test_empty_postprocess_results_are_not_complete(self):
        self.assertFalse(_postprocess_complete([]))
        self.assertTrue(_postprocess_complete([{"status": "completed"}]))
        self.assertFalse(_postprocess_complete([{"status": "completed"}, {"status": "failed"}]))


if __name__ == "__main__":
    unittest.main()
