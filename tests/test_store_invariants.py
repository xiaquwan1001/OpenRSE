"""Regression tests for durable promotion invariants."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openrse.store import RunStore


class TestChampionPromotion(unittest.TestCase):
    def _result(self, *, disposition="measured", code_version="sha"):
        return {
            "experiment_id": "candidate",
            "status": "success",
            "checks_passed": True,
            "kind": "formal",
            "protocol_id": "protocol",
            "disposition": disposition,
            "code_version": code_version,
            "evaluated_code_version": code_version,
            "metrics": {"score": 0.5},
            "artifacts": {
                "workspace": "/tmp/workspace",
                "files": {"checkpoint": "/tmp/checkpoint.pt"},
                "hashes": {"checkpoint": "a" * 64},
            },
        }

    def test_non_measured_success_cannot_become_champion(self):
        with TemporaryDirectory() as directory:
            with RunStore(Path(directory)) as store:
                result = self._result(disposition="failed", code_version="")
                self.assertFalse(store.update_champion(result, "max", "score", "protocol"))
                self.assertIsNone(store.get("champion"))

    def test_measured_success_with_bound_code_can_become_champion(self):
        with TemporaryDirectory() as directory:
            with RunStore(Path(directory)) as store:
                result = self._result()
                self.assertTrue(store.update_champion(result, "max", "score", "protocol"))
                self.assertEqual(store.get("champion")["experiment_id"], "candidate")

    def test_tampered_capability_artifact_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / "policies" / "exp-001" / "research_model.json"
            report.parent.mkdir(parents=True)
            report.write_text('{"rules": []}', encoding="utf-8")
            with RunStore(root) as store:
                from openrse.runtime.workspace import file_digest

                with store.connection:
                    store._set("capability_publication:exp-001", {
                        "hashes": {str(report): file_digest(report)},
                    })
                store.verify_capability_artifact(report)
                report.write_text('{"rules": ["tampered"]}', encoding="utf-8")
                with self.assertRaises(ValueError):
                    store.verify_capability_artifact(report)

    def test_inherited_capability_hash_is_verified(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            inherited = root / "inheritance" / "capabilities" / "report.json"
            inherited.parent.mkdir(parents=True)
            inherited.write_text('{"ok": true}', encoding="utf-8")
            with RunStore(root) as store:
                from openrse.runtime.workspace import file_digest

                store.set("continuation", {
                    "capability_hashes": {"inheritance/capabilities/report.json": file_digest(inherited)},
                })
                store.verify_capability_artifact(inherited)
                inherited.write_text('{"ok": false}', encoding="utf-8")
                with self.assertRaises(ValueError):
                    store.verify_capability_artifact(inherited)

    def test_empty_memory_update_is_a_noop(self):
        with TemporaryDirectory() as directory:
            with RunStore(Path(directory)) as store:
                self.assertFalse(store.apply_memory("empty", []))
                self.assertIsNone(store.get("memory_version"))
                self.assertEqual(store.memories(), [])
                self.assertEqual(store.events(), [])


if __name__ == "__main__":
    unittest.main()
