"""Build stage-local public inputs. Formal labels stay in the trusted scorer."""

import json
from pathlib import Path
import shutil


def beauty(data, view, training):
    import numpy as np

    for name in ("catalog.npy", "metadata.json", "item_popularity.npy"):
        shutil.copyfile(data / name, view / name)
    history = view / "train_sequences"
    shutil.copytree(data / history.name, history)
    val = view / "validation"
    val.mkdir()
    if training:
        users, offsets, items, times = (
            np.load(history / (key + ".npy"))
            for key in ("user_ids", "offsets", "items", "timestamps")
        )
        lengths = np.diff(offsets)
        rows = np.flatnonzero(lengths >= 3)[::10]
        if not len(rows):
            raise ValueError("No eligible HSTU inner validation users")
        last = offsets[rows + 1] - 1
        keep = np.ones(len(items), dtype=bool)
        keep[last] = False
        for key, values in [
            ("user_ids", users[rows]),
            ("target_items", items[last]),
            ("target_timestamps", times[last]),
        ]:
            np.save(val / key, values)
        lengths[rows] -= 1
        np.save(history / "items", items[keep])
        np.save(history / "timestamps", times[keep])
        np.save(history / "offsets", np.r_[0, np.cumsum(lengths)].astype(offsets.dtype))
        popularity = np.load(view / "item_popularity.npy")
        np.save(
            view / "item_popularity.npy",
            np.bincount(items[keep], minlength=len(popularity)).astype(
                popularity.dtype
            ),
        )
    else:
        users = np.load(data / "validation/user_ids.npy")
        np.save(val / "user_ids", users)
        for key in ("target_items", "target_timestamps"):
            np.save(val / key, np.zeros_like(users))


def criteo(data, view, training):
    import numpy as np

    shutil.copyfile(data / "meta.json", view / "meta.json")
    if not training:
        target = view / "test"
        target.mkdir()
        for field in ("numericals", "categoricals"):
            shutil.copyfile(data / "val" / (field + ".npy"), target / (field + ".npy"))
        np.save(
            target / "sample_ids.npy",
            np.arange(len(np.load(target / "numericals.npy", mmap_mode="r"))),
        )
        return
    for split in ("train", "val"):
        (view / split).mkdir()
    for field in ("numericals", "categoricals", "labels"):
        table = np.load(data / "train" / (field + ".npy"), mmap_mode="r")
        for split, hold in [("train", False), ("val", True)]:
            indices = np.flatnonzero((np.arange(len(table)) % 20 == 0) == hold)
            dest = np.lib.format.open_memmap(
                view / split / (field + ".npy"),
                mode="w+",
                dtype=table.dtype,
                shape=(len(indices), *table.shape[1:]),
            )
            for offset in range(0, len(indices), 16384):
                dest[offset : offset + 16384] = table[indices[offset : offset + 16384]]
            del dest


def movielens(data, view, training):
    import numpy as np
    import pandas as pd

    shutil.copyfile(data / "metadata.json", view / "metadata.json")
    key = json.loads((view / "metadata.json").read_text())["label_column"]
    if not training:
        frame = pd.read_csv(data / "validation_data.csv")
        frame[key] = 0
        frame.to_csv(view / "validation_data.csv", index=False)
        return
    frame = pd.read_csv(data / "train_data.csv")
    held = np.arange(len(frame)) % 20 == 0
    frame.loc[~held].to_csv(view / "train_data.csv", index=False)
    frame.loc[held].to_csv(view / "validation_data.csv", index=False)
    features = frame.loc[held].drop(columns=[key]).copy()
    features["sample_id"] = np.arange(len(features))
    features.to_csv(view / "test_data_unlabeled.csv", index=False)


def kuaisar(data, view, training):
    import polars as pl

    source = data / "processed"
    dst = view / "processed"
    dst.mkdir()
    shutil.copyfile(source / "metadata.json", dst / "metadata.json")
    events = pl.scan_parquet(source / "events.parquet")
    outcomes = ("click", "like", "follow", "forward")

    def mask(frame):
        schema = frame.collect_schema()
        return frame.with_columns(
            [pl.lit(0).cast(schema[k]).alias(k) for k in outcomes if k in schema]
        )

    # Retain genuine past behavior, zeroing the entire future event row while
    # preserving row offsets used by all sequence samples.
    cutoff = (
        pl.scan_parquet(source / "samples_train.parquet")
        .group_by("user_id")
        .agg(pl.col("timestamp").max().alias("_cutoff"))
    )
    joined = events.join(
        cutoff, on="user_id", how="left", maintain_order="left"
    )
    schema = events.collect_schema()
    if training:
        visible = pl.col("timestamp") < pl.col("_cutoff")
        history = joined.select(
            [
                pl.when(visible)
                .then(pl.col(field))
                .otherwise(pl.lit(0).cast(dtype))
                .alias(field)
                for field, dtype in schema.items()
            ]
        )
    else:
        # Formal evaluation keeps history features strictly before each request
        # (bounded by history_end) but never exposes held-out outcome columns.
        hidden = pl.col("_cutoff").is_null() | (
            pl.col("timestamp") >= pl.col("_cutoff")
        )
        history = joined.select(
            [
                pl.when(hidden)
                .then(pl.lit(0).cast(schema[field]))
                .otherwise(pl.col(field))
                .alias(field)
                if field in outcomes
                else pl.col(field)
                for field in schema
            ]
        )
    history.sink_parquet(dst / "events.parquet")
    if training:
        samples = pl.scan_parquet(source / "samples_train.parquet").with_row_index(
            "_position"
        )
        for split, inner in [("train", False), ("val", True)]:
            samples.filter(((pl.col("_position") % 20) == 0) == inner).drop(
                "_position"
            ).sink_parquet(dst / f"samples_{split}.parquet")
    else:
        mask(pl.scan_parquet(source / "samples_val.parquet").head(204800)).sink_parquet(
            dst / "samples_val.parquet"
        )


def kindle(data, view, training):
    import numpy as np
    import pandas as pd

    src = data / "train_data"
    dst = view / "train_data"
    vocab = dst / "vocab"
    tables = dst / "dataset"
    vocab.mkdir(parents=True)
    tables.mkdir()
    shutil.copytree(src / "features", dst / "features")
    for key in ("query_vocab", "user_vocab_np", "item_vocab_np"):
        shutil.copyfile(src / f"vocab/{key}.pkl", vocab / f"{key}.pkl")
    # Recommendation and search overlap on public user actions. Freeze one
    # cross-task cutoff per user before deriving either training view.
    held_frames = {
        key: pd.read_pickle(src / f"dataset/{key}_val.pkl") for key in ("rec", "src")
    }
    first_formal = (
        pd.concat(
            [frame.groupby("user_id")["ts"].min() for frame in held_frames.values()]
        )
        .groupby(level=0)
        .min()
    )
    limits = []
    requests = {}
    offset = 0
    for key in ("rec", "src"):
        frame = pd.read_pickle(src / f"dataset/{key}_train.pkl")
        cutoff = frame["user_id"].map(first_formal)
        frame = frame.loc[cutoff.isna() | frame["ts"].lt(cutoff)]
        limits.append(frame.groupby("user_id")[["rec_his", "src_session_his"]].max())
        if training:
            inner = np.arange(len(frame)) % 20 == 0
            for split, mask in [("train", ~inner), ("val", inner)]:
                frame.loc[mask].reset_index(drop=True).to_pickle(
                    tables / f"{key}_{split}.pkl"
                )
        else:
            frame = held_frames[key]
            fields = [
                "user_id",
                "ts",
                "rec_his",
                "src_session_his",
                "src_his",
                "all_his",
            ]
            if key == "src":
                fields += ["search_session_id", "keyword"]
            blind = frame[fields].copy()
            blind["sample_id"] = np.arange(offset, offset + len(blind))
            offset += len(blind)
            pool = np.column_stack((frame["item_id"], np.stack(frame["neg_items"])))
            blind["candidate_items"] = list(np.sort(pool, axis=1))
            requests[key] = blind
    if requests:
        pd.to_pickle(requests, view / "requests.pkl")
    bound = pd.concat(limits).groupby(level=0).max().to_dict("index")
    profiles = pd.read_pickle(src / "vocab/user_vocab.pkl")
    permitted = {}
    for user, profile in profiles.items():
        n = bound.get(user, {})
        sanitized = {"user_id": profile["user_id"]}
        for field in (
            "rec_his",
            "rec_his_ts",
            "src_his",
            "src_his_ts",
            "src_session_his",
            "src_session_his_ts",
        ):
            sanitized[field] = profile[field][
                : int(
                    n.get(
                        "rec_his" if field.startswith("rec") else "src_session_his", 0
                    )
                )
            ]
        profiles[user] = sanitized
        for session, item in zip(sanitized["src_session_his"], sanitized["src_his"]):
            permitted.setdefault(int(session), set()).add(int(item))
    pd.to_pickle(profiles, vocab / "user_vocab.pkl")
    sessions = pd.read_pickle(src / "vocab/src_session_vocab_np.pkl")
    pos = np.zeros_like(sessions["pos_items"])
    for sid, items in permitted.items():
        values = sorted(items)
        pos[sid, : len(values)] = values
    sessions["pos_items"] = pos
    pd.to_pickle(sessions, vocab / "src_session_vocab_np.pkl")
    np.save(vocab / "src_session_pos_items.npy", pos)


def build_view(task, data, view, *, training):
    view.mkdir()
    {
        "hstu": beauty,
        "rankmixer": criteo,
        "wukong": movielens,
        "onetrans": kuaisar,
        "intsr": kindle,
    }[task](Path(data), view, training)
