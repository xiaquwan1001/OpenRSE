"""Regression tests for portable memory preflight task identities."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openrse.config import load_task_yaml, preview_definition, validate_inputs
from openrse.tasks.autorse.prepare import prepared_task_id

ROOT = Path(__file__).resolve().parents[1]


class TestPortableMemoryTaskId(unittest.TestCase):
    def test_preview_uses_prepared_task_id(self):
        config = load_task_yaml(ROOT / "configs/tasks/intsr_kindle.yaml")
        config.scenario.knowledge_paths = []
        self.assertEqual(prepared_task_id(config.scenario), "intsr-Amazon")
        self.assertEqual(preview_definition(config)["task_id"], "intsr-Amazon")

    def test_memory_preflight_uses_bound_task_id(self):
        config = load_task_yaml(ROOT / "configs/tasks/intsr_kindle.yaml")
        config.scenario.knowledge_paths = []
        with tempfile.TemporaryDirectory() as directory:
            config.memory_source = Path(directory)
            seen = {}

            def fake_read_memory(source, task_id, protocol):
                seen["task_id"] = task_id
                seen["protocol"] = protocol
                return protocol, []

            with patch("openrse.config.read_memory", side_effect=fake_read_memory):
                validate_inputs(config, set())
            self.assertEqual(seen["task_id"], "intsr-Amazon")
            self.assertIn("task_id", seen)


if __name__ == "__main__":
    unittest.main()
