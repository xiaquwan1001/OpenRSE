"""Regression tests for step checkpoint input binding and provider sync failures."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from openrse.runtime.budget import BudgetLedger
from openrse.store import RunStore
from openrse.workflow import InterruptedStepError, step


class TestStepInputBinding(unittest.TestCase):
    def test_changed_inputs_do_not_reuse_cached_output(self):
        with TemporaryDirectory() as directory:
            calls = []

            def action(label):
                def run():
                    calls.append(label)
                    return {"label": label}

                return run

            with RunStore(Path(directory)) as store:
                first = step(store, "001", "demo", action("A"), method={"id": "m"}, input_sha256="a")
                second = step(store, "001", "demo", action("A"), method={"id": "m"}, input_sha256="a")
                self.assertEqual(first, second)
                with self.assertRaises(InterruptedStepError):
                    step(store, "001", "demo", action("B"), method={"id": "m"}, input_sha256="b")
                self.assertEqual(calls, ["A"])

    def test_legacy_checkpoint_without_input_hash_still_resumes(self):
        with TemporaryDirectory() as directory:
            with RunStore(Path(directory)) as store:
                with store.connection:
                    store._set("step:001:demo", {
                        "status": "success", "method": {"id": "m"}, "output": {"legacy": True},
                    })
                output = step(store, "001", "demo", lambda: {"legacy": False},
                              method={"id": "m"}, input_sha256="new")
                self.assertEqual(output, {"legacy": True})


class TestProviderBeginFailure(unittest.TestCase):
    def test_local_sync_failure_settles_unknown_call_record(self):
        with TemporaryDirectory() as directory:
            with RunStore(Path(directory)) as store:
                ledger = BudgetLedger(store, max_calls=10, wall_time_seconds=60)
                with patch.object(ledger, "_sync_local", side_effect=RuntimeError("local sync failure")):
                    with self.assertRaises(RuntimeError):
                        ledger.begin_provider("reasoner")
                calls = [json.loads(row[0]) for row in store.connection.execute(
                    "SELECT value FROM state WHERE key LIKE 'call:%'")]
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["status"], "provider_error")
                self.assertTrue(calls[0]["settlement_error"])
                self.assertGreaterEqual(store.get("budget")["unknown_cost_calls"], 1)


if __name__ == "__main__":
    unittest.main()
