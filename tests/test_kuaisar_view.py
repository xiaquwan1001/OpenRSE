"""Regression tests for the KuaiSAR stage-local views."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

VIEWS = Path(__file__).resolve().parents[1] / "src/openrse/tasks/autorse/views.py"
SAMPLE_FIELDS = [
    "sample_id", "user_id", "item_id", "timestamp", "history_start", "history_end",
    "click", "like", "follow", "forward", "author_id", "category_id", "item_type_hash",
    "upload_type_hash", "duration_bucket", "hour", "weekday", "search_active_level",
    "rec_active_level", "onehot_feat1", "onehot_feat2",
]


def load_views():
    spec = importlib.util.spec_from_file_location("views_under_test", VIEWS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(importlib.util.find_spec("polars"), "polars is installed in the task environment only")
class TestKuaisarView(unittest.TestCase):
    def setUp(self):
        import polars as pl

        self.pl = pl
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source = self.root / "input/processed"
        source.mkdir(parents=True)
        # User 1 has training samples (cutoff=40) and later events; user 2 has
        # no training sample (null cutoff edge case).
        pl.DataFrame({
            "user_id": [1, 1, 1, 1, 1, 1, 2, 2],
            "item_id": [101, 102, 103, 104, 105, 106, 201, 202],
            "timestamp": [10, 20, 30, 40, 50, 60, 15, 25],
            "source": [7, 7, 7, 7, 7, 7, 7, 7],
            "click": [1, 0, 1, 1, 1, 0, 0, 1],
            "like": [1, 2, 3, 4, 5, 6, 7, 8],
            "follow": [1, 1, 1, 1, 1, 1, 1, 1],
            "forward": [2, 2, 2, 2, 2, 2, 2, 2],
            "search_action": [1, 1, 1, 1, 1, 1, 1, 1],
            "author_id": [1] * 8, "category_id": [2] * 8, "item_type_hash": [3] * 8,
            "upload_type_hash": [4] * 8, "search_source_hash": [5] * 8,
        }).write_parquet(source / "events.parquet")

        def row(sample_id, user, item, timestamp, start, end, click):
            return (sample_id, user, item, timestamp, start, end, click, 0, 0, 0,
                    1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0)

        def frame(rows):
            return pl.DataFrame({key: values for key, values in zip(SAMPLE_FIELDS, zip(*rows))})

        frame([
            row(0, 1, 102, 20, 0, 1, 0),
            row(1, 1, 103, 30, 0, 2, 1),
            row(2, 1, 104, 40, 0, 3, 0),
        ]).write_parquet(source / "samples_train.parquet")
        frame([
            row(0, 1, 105, 50, 0, 4, 1),
            row(1, 1, 106, 60, 0, 5, 0),
            row(2, 2, 202, 25, 6, 7, 1),
        ]).write_parquet(source / "samples_val.parquet")
        (source / "metadata.json").write_text("{}")
        self.source = source
        self.event_columns = pl.read_parquet(source / "events.parquet").collect_schema()

    def build(self, training, root=None):
        root = root or self.root
        out = root / ("train_view" if training else "eval_view")
        load_views().build_view("onetrans", root / "input", out, training=training)
        return out / "processed"

    def test_formal_view_retains_history_features_and_hides_held_out_outcomes(self):
        pl = self.pl
        out = self.build(training=False)
        events = pl.read_parquet(out / "events.parquet")
        original = pl.read_parquet(self.source / "events.parquet")
        self.assertEqual(events.collect_schema(), self.event_columns)
        self.assertEqual(events.height, original.height)
        # Row order/offsets and every non-outcome feature are preserved.
        for field in original.columns:
            if field not in {"click", "like", "follow", "forward"}:
                self.assertEqual(events[field].to_list(), original[field].to_list(), field)
        # cutoff=40: earlier outcomes are kept; rows at/after cutoff are masked.
        self.assertEqual(events["click"].to_list(), [1, 0, 1, 0, 0, 0, 0, 0])
        self.assertEqual(events["like"].to_list(), [1, 2, 3, 0, 0, 0, 0, 0])
        self.assertEqual(events["follow"].to_list(), [1, 1, 1, 0, 0, 0, 0, 0])
        self.assertEqual(events["forward"].to_list(), [2, 2, 2, 0, 0, 0, 0, 0])
        self.assertEqual(events["search_action"].to_list(), [1] * 8)
        samples = pl.read_parquet(out / "samples_val.parquet")
        for field in ("click", "like", "follow", "forward"):
            self.assertEqual(samples[field].to_list(), [0, 0, 0], field)

    def test_training_view_keeps_post_cutoff_rows_zeroed(self):
        pl = self.pl
        out = self.build(training=True)
        events = pl.read_parquet(out / "events.parquet")
        masked = events.filter((pl.col("timestamp") == 0) & (pl.col("item_id") == 0))
        # User 1 rows at/after cutoff (3) and user 2's null-cutoff rows (2).
        self.assertEqual(masked.height, 5)
        self.assertEqual(events.height, 8)
        self.assertEqual(pl.read_parquet(out / "samples_train.parquet").height, 2)
        self.assertEqual(pl.read_parquet(out / "samples_val.parquet").height, 1)

    def test_formal_validation_samples_are_truncated_to_204800_rows(self):
        pl = self.pl
        root = self.root / "large"
        source = root / "input/processed"
        source.mkdir(parents=True)
        pl.read_parquet(self.source / "events.parquet").write_parquet(source / "events.parquet")
        pl.read_parquet(self.source / "samples_train.parquet").write_parquet(source / "samples_train.parquet")
        (source / "metadata.json").write_text("{}")
        count = 204801
        pl.DataFrame({
            "sample_id": list(range(count)),
            "user_id": [1] * count,
            "item_id": [105] * count,
            "timestamp": [50] * count,
            "history_start": [0] * count,
            "history_end": [4] * count,
            "click": [1] * count,
            "like": [1] * count,
            "follow": [1] * count,
            "forward": [1] * count,
            "author_id": [1] * count,
            "category_id": [2] * count,
            "item_type_hash": [3] * count,
            "upload_type_hash": [4] * count,
            "duration_bucket": [0] * count,
            "hour": [0] * count,
            "weekday": [0] * count,
            "search_active_level": [0] * count,
            "rec_active_level": [0] * count,
            "onehot_feat1": [0] * count,
            "onehot_feat2": [0] * count,
        }).write_parquet(source / "samples_val.parquet")
        out = self.build(training=False, root=root)
        samples = pl.read_parquet(out / "samples_val.parquet")
        self.assertEqual(samples.height, 204800)
        self.assertTrue((samples["click"] == 0).all())


if __name__ == "__main__":
    unittest.main()
