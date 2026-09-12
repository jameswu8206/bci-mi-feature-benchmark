"""Full-matrix, split-boundary, and A/C inheritance validation."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from bci_mi_benchmark.data.provenance import sha256_file, write_json
from bci_mi_benchmark.evaluation.tasks import TASK_LABELS

from .config import (
    ANALYSES,
    CONDITIONS,
    EXPECTED_ROWS,
    FAMILIES,
    COMPOSITE_FAMILIES,
    LEARNED_FAMILIES,
    MODELS,
    OUTER_SPLITS,
    REGIMES,
    TASKS,
)
from .handoff import feature_name_order_sha256, index_sha256


def validate_sbs(result: dict) -> None:
    history = result.get("history", [])
    if not history:
        raise AssertionError("SBS history is missing")
    sizes = [int(step["subset_size"]) for step in history]
    if sizes != list(range(sizes[0], 0, -1)):
        raise AssertionError("SBS trajectory must include every size down to one")
    best_score = max(float(step["score"]) for step in history)
    tied = [
        step for step in history
        if np.isclose(float(step["score"]), best_score, rtol=0, atol=1e-12)
    ]
    if int(result["best_subset_size"]) != min(int(step["subset_size"]) for step in tied):
        raise AssertionError("SBS smallest-subset tie rule violated")
    if not np.isclose(float(result["best_score"]), best_score, rtol=0, atol=1e-12):
        raise AssertionError("SBS best score is not the trajectory maximum")
    if list(map(int, result["best_subset"])) != list(
        map(int, history[int(result["best_step"])] ["selected_indices"])
    ):
        raise AssertionError("SBS best subset does not match best step")
    for step in history[1:]:
        if "candidate_tie_count" not in step:
            raise AssertionError("SBS removal tie count is missing")


def _validate_predictions(row: dict) -> None:
    y_true = np.asarray(row["y_true"], dtype=int)
    y_pred = np.asarray(row["y_pred"], dtype=int)
    if len(y_true) != len(y_pred) or len(y_true) != int(row["n_test"]):
        raise AssertionError("prediction length mismatch")
    if not np.isclose(accuracy_score(y_true, y_pred), row["accuracy"]):
        raise AssertionError("accuracy mismatch")
    if not np.isclose(
        f1_score(y_true, y_pred, average="macro", zero_division=0), row["macro_f1"]
    ):
        raise AssertionError("macro-F1 mismatch")
    labels = list(TASK_LABELS[row["task"]])
    expected_cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    if expected_cm != row["confusion_matrix"]:
        raise AssertionError("confusion matrix mismatch")
    if list(row["confusion_labels"]) != labels:
        raise AssertionError("confusion label order mismatch")


def _validate_handoff(row: dict) -> None:
    handoff = row.get("a_to_c_handoff")
    if not handoff:
        raise AssertionError("A-to-C handoff is missing")
    if handoff["family"] != row["feature_family"]:
        raise AssertionError("handoff family mismatch")
    if handoff["regime"] != row["regime"] or handoff["analysis"] != row["analysis"]:
        raise AssertionError("handoff split context mismatch")
    if handoff["task"] != row["task"] or handoff["model"] != row["model"]:
        raise AssertionError("handoff model/task mismatch")
    if handoff["a_representation_params"] != row["representation_params"]:
        raise AssertionError("row representation differs from A handoff")
    if handoff["a_model_params"] != row["model_params"]:
        raise AssertionError("row model differs from A handoff")
    if int(handoff["a_original_feature_count"]) != int(row["representation_feature_count"]):
        raise AssertionError("A handoff feature space differs from row feature space")
    if handoff["a_feature_name_order_sha256"] != row["feature_name_order_sha256"]:
        raise AssertionError("A handoff feature order hash mismatch")
    if handoff["outer_training_indices_sha256"] != index_sha256(row["train_indices"]):
        raise AssertionError("A handoff outer-training hash mismatch")
    if handoff["outer_test_indices_sha256"] != index_sha256(row["test_indices"]):
        raise AssertionError("A handoff outer-test hash mismatch")


def _validate_selection_candidates(row: dict) -> None:
    candidates = row.get("selection_candidates", [])
    if not candidates:
        raise AssertionError("selection candidate audit is missing")
    max_score = max(float(item["selection_score"]) for item in candidates)
    if not np.isclose(float(row["selection_score"]), max_score, rtol=0, atol=1e-12):
        raise AssertionError("selected score is not the maximum candidate score")
    tied = [
        item for item in candidates
        if np.isclose(float(item["selection_score"]), max_score, rtol=0, atol=1e-12)
    ]
    if int(row["configuration_tie_count"]) != len(tied):
        raise AssertionError("configuration tie count mismatch")
    match = [
        item for item in tied
        if item["representation_params"] == row["representation_params"]
        and item["model_params"] == row["model_params"]
        and int(item["selected_feature_count"]) == int(row["selected_feature_count"])
    ]
    if not match:
        raise AssertionError("selected configuration is absent from candidate audit")


def validate_row(row: dict) -> None:
    if row["feature_family"] not in FAMILIES:
        raise AssertionError("unknown seven-family feature family")
    if row["regime"] not in REGIMES or row["analysis"] not in ANALYSES:
        raise AssertionError("invalid regime or analysis")
    if row["task"] not in TASKS or row["model"] not in MODELS or row["condition"] not in CONDITIONS:
        raise AssertionError("invalid task, model, or condition")
    if row["selection_score_source"] not in {
        "inner_macro_f1",
        "outer_training_resubstitution_macro_f1",
    }:
        raise AssertionError("invalid selection score source")
    _validate_predictions(row)
    _validate_selection_candidates(row)
    _validate_handoff(row)

    train = set(map(int, row["train_indices"]))
    test = set(map(int, row["test_indices"]))
    if train & test or len(train) != int(row["n_train"]):
        raise AssertionError("outer train/test boundary mismatch")
    for inner in row.get("inner_splits", []):
        inner_train = set(map(int, inner["train_indices"]))
        inner_val = set(map(int, inner["validation_indices"]))
        if inner_train & inner_val:
            raise AssertionError("inner train/validation overlap")
        if not (inner_train | inner_val) <= train:
            raise AssertionError("inner split extends outside outer training")
        if (inner_train | inner_val) & test:
            raise AssertionError("outer test appears in inner selection")

    records = row.get("fit_scope_records", [])
    if row["feature_family"] in set(LEARNED_FAMILIES) | set(COMPOSITE_FAMILIES):
        if not records:
            raise AssertionError("learned family has no fit-scope audit")
        for record in records:
            fit = set(map(int, record["fit_indices"]))
            if not fit <= train or fit & test:
                raise AssertionError("learned representation fit outside outer training")
            if int(record["fit_count"]) < 1:
                raise AssertionError("invalid learned-fit count")
        if not any(
            record["phase"] == "outer_refit" and set(map(int, record["fit_indices"])) == train
            for record in records
        ):
            raise AssertionError("missing full outer-training refit")
        selection_records = [
            record for record in records
            if record["phase"] in {"inner_selection", "relaxed_selection"}
        ]
        if not selection_records:
            raise AssertionError("learned family selection fit audit is missing")
        if row["regime"] == "relaxed" and any(
            set(map(int, record["fit_indices"])) != train for record in selection_records
        ):
            raise AssertionError("relaxed learned selection did not fit on outer training")
        if row["regime"] == "strict_nested":
            inner_sets = [set(map(int, item["train_indices"])) for item in row["inner_splits"]]
            if any(set(map(int, record["fit_indices"])) not in inner_sets for record in selection_records):
                raise AssertionError("strict learned selection fit outside inner training")

    if row["regime"] == "strict_nested":
        if row["selection_score_source"] != "inner_macro_f1" or len(row.get("inner_splits", [])) != 4:
            raise AssertionError("strict nested selection contract mismatch")
        if row["analysis"] == "inter_subject":
            held_out = [item.get("held_out_subject") for item in row["inner_splits"]]
            if sorted(held_out) != sorted(set(held_out)) or len(held_out) != 4:
                raise AssertionError("inter-subject inner folds must hold out four subjects")
    else:
        if row["selection_score_source"] != "outer_training_resubstitution_macro_f1":
            raise AssertionError("relaxed selection contract mismatch")
        if row.get("inner_splits"):
            raise AssertionError("relaxed row must not contain inner folds")

    if row["condition"] == "A":
        if row.get("sbs") is not None:
            raise AssertionError("Condition A unexpectedly contains an SBS trajectory")
        if int(row["selected_feature_count"]) != int(row["representation_feature_count"]):
            raise AssertionError("Condition A must retain all A features")
    else:
        validate_sbs(row.get("sbs", {}))
        if int(row["selected_feature_count"]) != int(row["sbs"]["best_subset_size"]):
            raise AssertionError("C selected count differs from SBS best subset")
        if row["representation_params"] != row["a_to_c_handoff"]["a_representation_params"]:
            raise AssertionError("C representation is not inherited from A")
        if row["model_params"] != row["a_to_c_handoff"]["a_model_params"]:
            raise AssertionError("C model is not inherited from A")


def _coverage_counter(rows):
    return Counter(
        (
            row["feature_family"],
            row["regime"],
            row["analysis"],
            row["task"],
            row["model"],
            row["condition"],
        )
        for row in rows
    )


def validate_matrix_coverage(rows, expected_families=FAMILIES) -> dict:
    expected_families = tuple(expected_families)
    expected_total = sum(
        len(expected_families)
        * len(REGIMES)
        * len(TASKS)
        * len(MODELS)
        * len(CONDITIONS)
        * OUTER_SPLITS[analysis]
        for analysis in ANALYSES
    )
    if len(rows) != expected_total:
        raise AssertionError(f"row count {len(rows)} != expected {expected_total}")
    counts = _coverage_counter(rows)
    expected_keys = 0
    for family in expected_families:
        for regime in REGIMES:
            for analysis in ANALYSES:
                for task in TASKS:
                    for model in MODELS:
                        for condition in CONDITIONS:
                            expected_keys += 1
                            key = (family, regime, analysis, task, model, condition)
                            expected_outer = OUTER_SPLITS[analysis]
                            if counts[key] != expected_outer:
                                raise AssertionError(f"coverage {key}: {counts[key]} != {expected_outer}")
    if len(counts) != expected_keys:
        raise AssertionError("unexpected matrix cells present")
    if expected_total != EXPECTED_ROWS and expected_families == FAMILIES:
        raise AssertionError("full integrated-only row arithmetic changed")
    return {"status": "PASS", "row_count": len(rows), "expected_rows": expected_total}


def validate_participant_aggregation(rows) -> None:
    grouped = defaultdict(list)
    for row in rows:
        grouped[
            (
                row["feature_family"],
                row["regime"],
                row["analysis"],
                row["task"],
                row["model"],
                row["condition"],
                int(row["subject"]),
            )
        ].append(row)
    for key, group in grouped.items():
        expected = 1 if key[2] == "inter_subject" else 5
        if len(group) != expected:
            raise AssertionError(f"participant aggregation {key}: {len(group)} != {expected}")


def read_jsonl(path: str | Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_results_file(
    results_jsonl: str | Path,
    validation_json: str | Path,
    *,
    cache_sha256: str,
    split_manifest_sha256: str,
    expected_families=FAMILIES,
    require_full: bool = False,
    expected_git_commit: str | None = None,
    expected_run_id: str | None = None,
) -> dict:
    rows = read_jsonl(results_jsonl)
    if not rows:
        raise AssertionError("no result rows")
    seen = set()
    for row in rows:
        if row.get("cache_file_sha256") != cache_sha256:
            raise AssertionError("cache SHA mismatch")
        if row.get("split_manifest_sha256") != split_manifest_sha256:
            raise AssertionError("split-manifest SHA mismatch")
        if expected_git_commit is not None and row.get("git_commit") != expected_git_commit:
            raise AssertionError("Git commit mismatch")
        if expected_run_id is not None and row.get("run_id") != expected_run_id:
            raise AssertionError("run ID mismatch")
        key = (
            row["feature_family"], row["regime"], row["analysis"], row["task"],
            row["model"], row["condition"], str(row["outer_fold"]), int(row["subject"]),
        )
        if key in seen:
            raise AssertionError(f"duplicate result row {key}")
        seen.add(key)
        validate_row(row)
        if not np.isfinite(float(row["accuracy"])) or not np.isfinite(float(row["macro_f1"])):
            raise AssertionError("non-finite metric")
    coverage = None
    if require_full:
        coverage = validate_matrix_coverage(rows, expected_families=expected_families)
        validate_participant_aggregation(rows)
    report = {
        "status": "PASS",
        "row_count": len(rows),
        "require_full": bool(require_full),
        "expected_families": list(expected_families),
        "cache_file_sha256": cache_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "git_commit": expected_git_commit,
        "run_id": expected_run_id,
    }
    if coverage:
        report["coverage"] = coverage
    report["results_file_sha256"] = sha256_file(results_jsonl)
    write_json(validation_json, report)
    return report
