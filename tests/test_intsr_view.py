"""Regression tests for the IntSR stage-local view."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

VIEWS = Path(__file__).resolve().parents[1] / "src/openrse/tasks/autorse/views.py"


def load_views():
    spec = importlib.util.spec_from_file_location("views_under_test", VIEWS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(
    importlib.util.find_spec("pandas") and importlib.util.find_spec("numpy"),
    "pandas and numpy are installed in the task environment only",
)
class TestIntsrView(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import pandas as pd

        self.pd = pd
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "input"
        src = self.source / "train_data"
        (src / "vocab").mkdir(parents=True)
        (src / "dataset").mkdir()
        (src / "features").mkdir()
        (src / "features/dummy.txt").write_text("feature")

        def profile(user, rec, rec_ts, sessions, session_ts):
            return {
                "user_id": user,
                "rec_his": rec,
                "rec_his_ts": rec_ts,
                "src_session_his": sessions,
                "src_session_his_ts": session_ts,
                "src_his": rec[: len(sessions)],
                "src_his_ts": session_ts,
                "src_his_query": [[1]] * len(sessions),
                "all_his": rec + rec,
                "all_his_ts": rec_ts + rec_ts,
                "all_his_query": [0] * (2 * len(rec)),
            }

        # User 1 has a training row at ts=40 and a formal request at ts=50.
        # Both recommendation profile events at ts < 50 are visible, including
        # the training row itself (whose own rec_his=1 only counts the earlier
        # ts=10 event); only the ts=10 source session is strictly before 50.
        # User 2 has no training row strictly before the ts=50 formal request,
        # but still has one strictly-past profile event at ts=20 in both views.
        profiles = {
            1: profile(1, [101, 102, 103, 104, 105], [10, 40, 50, 50, 50], [1, 2], [10, 50]),
            2: profile(2, [201, 202], [20, 50], [3, 4], [20, 50]),
        }
        pd.to_pickle(profiles, src / "vocab/user_vocab.pkl")
        for name, value in (
            ("query_vocab.pkl", {1: [1]}),
            ("user_vocab_np.pkl", {1: 1}),
            ("item_vocab_np.pkl", {1: 1}),
        ):
            pd.to_pickle(value, src / "vocab" / name)
        pd.to_pickle(
            {"pos_items": np.zeros((5, 2), dtype=np.int64)},
            src / "vocab/src_session_vocab_np.pkl",
        )

        def frame(rows):
            return pd.DataFrame(
                rows,
                columns=[
                    "user_id", "item_id", "ts", "rec_his", "src_session_his",
                    "src_his", "all_his", "neg_items",
                ],
            )

        # Training rows before the formal boundary. User 1 ts=40 is retained;
        # user 2's ts=50 row is excluded by the strict cutoff.
        frame([
            (1, 102, 40, 1, 1, 1, 2, np.array([901, 902])),
            (2, 201, 50, 1, 1, 1, 2, np.array([903, 904])),
        ]).to_pickle(src / "dataset/rec_train.pkl")
        frame([
            (1, 102, 40, 1, 1, 1, 2, np.array([901, 902])),
            (2, 201, 50, 1, 1, 1, 2, np.array([903, 904])),
        ]).to_pickle(src / "dataset/src_train.pkl")

        frame([
            (1, 103, 50, 2, 2, 2, 4, np.array([801, 802])),
            (2, 202, 50, 1, 1, 1, 2, np.array([803, 804])),
        ]).to_pickle(src / "dataset/rec_val.pkl")
        src_val = frame([
            (1, 103, 50, 2, 2, 2, 4, np.array([801, 802])),
            (2, 202, 50, 1, 1, 1, 2, np.array([803, 804])),
        ])
        src_val["search_session_id"] = [2, 2]
        src_val["keyword"] = [[1, 2], [1, 2]]
        src_val.to_pickle(src / "dataset/src_val.pkl")

    def build(self, training):
        out = self.root / ("train_view" if training else "eval_view")
        load_views().build_view("intsr", self.source, out, training=training)
        return out / "train_data"

    def test_candidate_entrypoint_rejects_excluded_workspace_directory(self):
        from openrse.contracts import ExecutionSpec

        with self.assertRaises(ValueError):
            ExecutionSpec(entrypoint="runs/train.py")
        with self.assertRaises(ValueError):
            ExecutionSpec(entrypoint="artifacts/check.py")
        self.assertEqual(ExecutionSpec(entrypoint="scripts/train.py").entrypoint, "scripts/train.py")

    def test_formal_view_keeps_all_events_strictly_before_cutoff(self):
        import numpy as np

        out = self.build(training=False)
        profiles = self.pd.read_pickle(out / "vocab/user_vocab.pkl")
        # User 1: events at ts=10 and ts=40 are strictly before the ts=50
        # request; the old max(rec_his) bound stopped at one event.
        self.assertEqual(profiles[1]["rec_his"], [101, 102])
        self.assertEqual(profiles[1]["rec_his_ts"], [10, 40])
        self.assertEqual(profiles[1]["src_session_his"], [1])
        self.assertEqual(profiles[1]["src_session_his_ts"], [10])
        self.assertEqual(profiles[1]["src_his"], [101])
        self.assertEqual(profiles[1]["src_his_ts"], [10])
        # User 2 has no retained training row but still has a strictly-past
        # event at ts=20. The event at ts=50 is not exposed as history.
        self.assertEqual(profiles[2]["rec_his"], [201])
        self.assertEqual(profiles[2]["src_session_his"], [3])
        self.assertEqual(profiles[2]["src_his"], [201])
        # Only sanitized history fields are exposed; full profile fields that
        # may contain future events stay dropped.
        expected_fields = {
            "user_id",
            "rec_his",
            "rec_his_ts",
            "src_his",
            "src_his_ts",
            "src_session_his",
            "src_session_his_ts",
        }
        for user in (1, 2):
            self.assertEqual(set(profiles[user]), expected_fields)

        sessions = np.load(out / "vocab/src_session_pos_items.npy")
        self.assertEqual(sessions[1, 0], 101)
        self.assertEqual(sessions[2, 0], 0)
        self.assertEqual(sessions[3, 0], 201)
        self.assertEqual(sessions[4, 0], 0)

        requests = self.pd.read_pickle(out.parent / "requests.pkl")
        self.assertEqual(set(requests), {"rec", "src"})
        self.assertEqual(requests["rec"]["sample_id"].tolist(), [0, 1])
        self.assertEqual(requests["src"]["sample_id"].tolist(), [2, 3])
        self.assertEqual(
            requests["rec"].loc[0, "candidate_items"].tolist(), [103, 801, 802]
        )
        self.assertEqual(
            requests["src"].loc[1, "candidate_items"].tolist(), [202, 803, 804]
        )
        for task in ("rec", "src"):
            self.assertNotIn("item_id", requests[task].columns)
            self.assertNotIn("neg_items", requests[task].columns)
            self.assertNotIn("score", requests[task].columns)

    def test_training_view_keeps_the_training_row_boundary(self):
        out = self.build(training=True)
        profiles = self.pd.read_pickle(out / "vocab/user_vocab.pkl")
        # Training rows only slice their own rec_his counts: user 1 retains
        # just the earlier event, and user 2's excluded row leaves no history.
        self.assertEqual(profiles[1]["rec_his"], [101])
        self.assertEqual(profiles[1]["src_session_his"], [1])
        self.assertEqual(profiles[2]["rec_his"], [])
        self.assertEqual(profiles[2]["src_session_his"], [])


if __name__ == "__main__":
    unittest.main()
