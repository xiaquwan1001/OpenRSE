"""Describe the existing stage-local data views to research agents.

These are evidence semantics, not a new split or a research strategy. Keep the
descriptions aligned with views.py, truth.py and TIGER's dataset_view/rescore.
"""


def data_context(task, scenario, manifest, *, training_mode="retrain"):
    if task in {"hstu", "tiger"}:
        monitor = {
            "source": "train_sequences only",
            "population": "Every tenth eligible training-history user (history length >= 3); hold out that user's last training event and remove it from the visible training history.",
            "view_files": "stage-local validation/{user_ids,target_items,target_timestamps}.npy",
        }
        formal = {
            "source": "original prepared validation/{user_ids,target_items}.npy",
            "population": "All original validation user IDs, using their original training histories; rank the full catalog with seen items excluded.",
        }
        if task == "hstu":
            monitor["population_limit"] = (
                "The pinned HSTU trainer passes --max-users to its internal evaluate_checkpoint too. "
                "A training_user_limit of 2048 therefore also caps that internal monitor at 2048 inner-holdout users. "
                "Those are not a subset score from formal validation; confirm actual CLI/code in training evidence."
            )
        else:
            monitor["usage"] = ("Optional calibrate.py selection only; no model retraining."
                                if training_mode == "fixed_checkpoint" else "Candidate retraining/checkpoint selection.")
            formal["probe_exception"] = "Only a declared inference probe may use a user prefix; formal evaluation always uses all original validation users."
    elif task == "rankmixer":
        monitor = {
            "source": "original train/{numericals,categoricals,labels}.npy",
            "population": "Training rows with zero-based index % 20 == 0 are held out; other rows form the training view.",
            "view_files": "stage-local val/*.npy",
        }
        formal = {
            "source": "original val/{numericals,categoricals,labels}.npy",
            "population": "All original validation rows in original order; inference receives features and sample IDs under the stage-local test/ directory.",
        }
    elif task == "wukong":
        monitor = {
            "source": "original train_data.csv",
            "population": "Training rows with zero-based index % 20 == 0 are held out; other rows form the training view.",
            "view_files": "stage-local validation_data.csv; test_data_unlabeled.csv is a feature-only copy of the same inner rows",
        }
        formal = {
            "source": "original validation_data.csv, label column from metadata.json",
            "population": "All original validation rows in original order.",
        }
    elif task == "onetrans":
        monitor = {
            "source": "original processed/samples_train.parquet",
            "population": "Training rows with zero-based position % 20 == 0 are held out; other rows form the training view. Event history is limited by each user's latest training-sample timestamp, with future event rows zeroed.",
            "view_files": "stage-local processed/samples_val.parquet",
        }
        formal = {
            "source": "original processed/samples_val.parquet, click labels",
            "population": "The first 204800 original validation rows, as fixed by this task protocol; this is not the whole upstream validation file.",
            "history": "Original event rows before each request are retained for sequence features; click/like/follow/forward are zeroed at or after each user's latest training timestamp (or on every row when the user has no training timestamp), while search_action and source remain historical features. history_end keeps every history strictly before the label.",
        }
    elif task == "intsr":
        monitor = {
            "source": "original train_data/dataset/{rec_train,src_train}.pkl",
            "population": "First remove each user's training events at or after their earliest formal recommendation/search validation timestamp. Within each filtered training table, rows with zero-based position % 20 == 0 are held out. Histories are truncated to the permitted training boundary.",
            "view_files": "stage-local train_data/dataset/{rec_val,src_val}.pkl",
        }
        formal = {
            "source": "original train_data/dataset/{rec_val,src_val}.pkl",
            "population": "All recommendation and search validation rows, using the frozen candidate pools. Inference receives blinded requests with sorted candidate IDs; the scorer restores their canonical identity/order.",
        }
    else:
        raise ValueError(f"Unknown task data context: {task}")
    monitor.update(
        identity="training_inner_holdout",
        distinct_from_formal=True,
        interpretation="Training-log validation metrics are internal monitoring/selection evidence, not formal scores. Identical filenames or metric names do not imply the same labels, population or data view.",
    )
    formal.update(
        identity="formal_validation",
        protocol_id=scenario.protocol_id,
        data_sha256=manifest.get("data_sha256"),
        sample_manifest=manifest.get("validation_samples"),
        interpretation="Use the independently scored evaluation result and its sealed protocol/prediction receipts for parent comparison and promotion; do not substitute a training-log metric.",
        labels="Formal targets are withheld from candidate inference and read by the independent scorer.",
    )
    return {"training_monitor": monitor, "formal_evaluation": formal}
