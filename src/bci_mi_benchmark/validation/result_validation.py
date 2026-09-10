from __future__ import annotations
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from bci_mi_benchmark.evaluation.tasks import TASK_LABELS
from bci_mi_benchmark.features.representations import ACTIVE_FAMILIES, LEARNED_FAMILIES, RUNNER_FAMILIES
from bci_mi_benchmark.data.provenance import sha256_file, write_json

REGIMES = ("strict_nested", "relaxed")
ANALYSES = ("inter_subject", "within_subject")
TASKS = ("left_right", "rest_left", "rest_right", "three_class")
MODELS = ("LDA", "KNN", "SVM")
CONDITIONS = ("A", "C")


def validate_sbs(result):
    hist = result["history"]
    sizes = [int(x["subset_size"]) for x in hist]
    if sizes != list(range(sizes[0], 0, -1)):
        raise AssertionError("SBS trajectory must include every subset size down to 1")
    max_score = max(float(x["score"]) for x in hist)
    tied = [x for x in hist if np.isclose(float(x["score"]), max_score, rtol=0, atol=1e-12)]
    smallest = min(int(x["subset_size"]) for x in tied)
    if int(result["best_subset_size"]) != smallest:
        raise AssertionError("smallest-subset trajectory tie rule violated")
    if not np.isclose(float(result["best_score"]), max_score, rtol=0, atol=1e-12):
        raise AssertionError("SBS best_score is not the trajectory maximum")
    for step in hist[1:]:
        if "candidate_tie_count" not in step:
            raise AssertionError("SBS removal tie count missing")


def validate_prediction_row(row):
    yt = np.asarray(row["y_true"], dtype=int)
    yp = np.asarray(row["y_pred"], dtype=int)
    if len(yt) != len(yp) or len(yt) != int(row["n_test"]):
        raise AssertionError("prediction length mismatch")
    if not np.isclose(accuracy_score(yt, yp), row["accuracy"]):
        raise AssertionError("accuracy mismatch")
    if not np.isclose(f1_score(yt, yp, average="macro", zero_division=0), row["macro_f1"]):
        raise AssertionError("macro-F1 mismatch")
    labels = list(TASK_LABELS[row["task"]])
    cm = confusion_matrix(yt, yp, labels=labels).tolist()
    if cm != row["confusion_matrix"]:
        raise AssertionError("confusion matrix mismatch")
    if sum(sum(int(x) for x in r) for r in cm) != len(yt):
        raise AssertionError("confusion matrix length mismatch")


def validate_row_boundaries(row):
    if row["feature_family"] not in RUNNER_FAMILIES:
        raise AssertionError("inactive feature family in result row")
    if row["regime"] not in REGIMES or row["analysis"] not in ANALYSES:
        raise AssertionError("invalid regime/analysis in result row")
    if row["task"] not in TASKS or row["model"] not in MODELS or row["condition"] not in CONDITIONS:
        raise AssertionError("invalid task/model/condition in result row")
    if list(row.get("confusion_labels", [])) != list(TASK_LABELS[row["task"]]):
        raise AssertionError("confusion label order mismatch")

    candidates = row.get("selection_candidates", [])
    if not candidates:
        raise AssertionError("selection candidate audit is missing")
    candidate_scores = [float(x["selection_score"]) for x in candidates]
    best_config_score = max(candidate_scores)
    tied_configs = [x for x in candidates if np.isclose(float(x["selection_score"]), best_config_score, rtol=0, atol=1e-12)]
    if not np.isclose(float(row["selection_score"]), best_config_score, rtol=0, atol=1e-12):
        raise AssertionError("selected configuration is not a maximum selection-score candidate")
    if int(row["configuration_tie_count"]) != len(tied_configs):
        raise AssertionError("configuration tie count mismatch")
    chosen_matches = [
        x for x in tied_configs
        if x["representation_params"] == row["representation_params"]
        and x["model_params"] == row["model_params"]
        and int(x["selected_feature_count"]) == int(row["selected_feature_count"])
    ]
    if not chosen_matches:
        raise AssertionError("selected representation/model/subset size is not among maximum-score configurations")

    train = set(map(int, row["train_indices"]))
    test = set(map(int, row["test_indices"]))
    if train & test:
        raise AssertionError("outer train/test overlap")
    if len(train) != int(row["n_train"]):
        raise AssertionError("n_train mismatch")

    for inner in row.get("inner_splits", []):
        inner_train = set(map(int, inner["train_indices"]))
        inner_val = set(map(int, inner["validation_indices"]))
        if inner_train & inner_val:
            raise AssertionError("inner train/validation overlap")
        if not (inner_train | inner_val) <= train:
            raise AssertionError("inner split extends outside outer training")
        if (inner_train | inner_val) & test:
            raise AssertionError("outer test appears in inner selection")

    if row["feature_family"] in LEARNED_FAMILIES:
        records = row.get("fit_scope_records", [])
        if not records:
            raise AssertionError("learned representation has no fit-scope audit")
        for rec in records:
            fit = set(map(int, rec["fit_indices"]))
            if not fit <= train:
                raise AssertionError("CSP/FBCSP fit outside outer training")
            if fit & test:
                raise AssertionError("CSP/FBCSP fit touched outer test")
            if int(rec["fit_count"]) < 1:
                raise AssertionError("invalid fit-scope count")
        if not any(rec["phase"] == "outer_refit" and set(map(int, rec["fit_indices"])) == train for rec in records):
            raise AssertionError("learned representation missing full outer-training refit")
        if row["regime"] == "strict_nested":
            inner_train_sets = [set(map(int, x["train_indices"])) for x in row.get("inner_splits", [])]
            selection_records = [rec for rec in records if rec["phase"] == "inner_selection"]
            if not selection_records:
                raise AssertionError("strict nested learned representation missing inner-train fits")
            for rec in selection_records:
                fit = set(map(int, rec["fit_indices"]))
                if fit not in inner_train_sets:
                    raise AssertionError("strict nested CSP/FBCSP fit scope is not exactly an allowed inner-training split")
        if row["regime"] == "relaxed":
            selection_records = [rec for rec in records if rec["phase"] == "relaxed_selection"]
            if not selection_records:
                raise AssertionError("relaxed learned representation missing outer-training selection fits")
            if any(set(map(int, rec["fit_indices"])) != train for rec in selection_records):
                raise AssertionError("relaxed CSP/FBCSP selection must fit exactly on outer training")

    if row["regime"] == "strict_nested":
        if row["selection_score_source"] != "inner_macro_f1":
            raise AssertionError("strict nested selection source must be inner Macro-F1")
        if len(row.get("inner_splits", [])) != 4:
            raise AssertionError("strict nested requires four inner folds")
        if row["analysis"] == "inter_subject":
            held_out = [x.get("held_out_subject") for x in row["inner_splits"]]
            if len(set(held_out)) != 4 or any(x is None for x in held_out):
                raise AssertionError("LOPO inner CV must hold out each of four outer-training subjects")
    else:
        if row["selection_score_source"] != "outer_training_resubstitution_macro_f1":
            raise AssertionError("relaxed selection must use outer-training resubstitution Macro-F1")
        if row.get("inner_splits"):
            raise AssertionError("relaxed regime must not contain inner CV splits")

    if row["condition"] == "C":
        validate_sbs(row["sbs"])
        if int(row["selected_feature_count"]) != int(row["sbs"]["best_subset_size"]):
            raise AssertionError("selected feature count differs from SBS best subset")
    else:
        if int(row["selected_feature_count"]) != int(row["representation_feature_count"]):
            raise AssertionError("Condition A must retain all representation features")


def _coverage_counter(rows):
    return Counter((
        r["feature_family"], r["regime"], r["analysis"], r["task"], r["model"], r["condition"]
    ) for r in rows)


def validate_matrix_coverage(rows, expected_families=ACTIVE_FAMILIES):
    expected_families = tuple(expected_families)
    expected_total = 1440 * len(expected_families)
    if len(rows) != expected_total:
        raise AssertionError(f"row count {len(rows)} != expected {expected_total}")
    counts = _coverage_counter(rows)
    expected_keys = 0
    for family in expected_families:
        for regime in REGIMES:
            for analysis in ANALYSES:
                expected_outer_rows = 5 if analysis == "inter_subject" else 25
                for task in TASKS:
                    for model in MODELS:
                        for condition in CONDITIONS:
                            expected_keys += 1
                            key = (family, regime, analysis, task, model, condition)
                            if counts[key] != expected_outer_rows:
                                raise AssertionError(f"coverage {key}: {counts[key]} != {expected_outer_rows}")
    if len(counts) != expected_keys:
        raise AssertionError("unexpected matrix cells present")


def validate_participant_aggregation(rows):
    grouped = defaultdict(list)
    for row in rows:
        key = (
            row["feature_family"], row["regime"], row["analysis"], row["task"],
            row["model"], row["condition"], int(row["subject"]),
        )
        grouped[key].append(row)
    for key, group in grouped.items():
        analysis = key[2]
        expected = 1 if analysis == "inter_subject" else 5
        if len(group) != expected:
            raise AssertionError(f"participant aggregation {key}: {len(group)} != {expected}")


def validate_saved_results(
    rows: list[dict],
    *,
    cache_sha256: str,
    split_manifest_sha256: str,
    expected_families=ACTIVE_FAMILIES,
    require_full: bool = False,
    expected_git_commit: str | None = None,
    expected_run_id: str | None = None,
) -> dict:
    if not rows:
        raise AssertionError("no result rows")
    seen = set()
    for row in rows:
        if row["cache_file_sha256"] != cache_sha256:
            raise AssertionError("cache SHA mismatch in result row")
        if row["split_manifest_sha256"] != split_manifest_sha256:
            raise AssertionError("split-manifest SHA mismatch in result row")
        if expected_git_commit is not None and row.get("git_commit") != expected_git_commit:
            raise AssertionError("Git commit mismatch in result row")
        if expected_run_id is not None and row.get("run_id") != expected_run_id:
            raise AssertionError("run ID mismatch in result row")
        if not row.get("split_id"):
            raise AssertionError("split ID missing from result row")
        row_key = (
            row["feature_family"], row["regime"], row["analysis"], row["task"], row["model"],
            row["condition"], str(row["outer_fold"]), int(row["subject"]),
        )
        if row_key in seen:
            raise AssertionError(f"duplicate outer result row {row_key}")
        seen.add(row_key)
        validate_prediction_row(row)
        validate_row_boundaries(row)
        if not np.isfinite(float(row["macro_f1"])) or not np.isfinite(float(row["accuracy"])):
            raise AssertionError("non-finite metric")
        if int(row["selected_feature_count"]) < 1:
            raise AssertionError("invalid feature count")
    if require_full:
        validate_matrix_coverage(rows, expected_families=expected_families)
        validate_participant_aggregation(rows)
    return {
        "status": "PASS",
        "row_count": len(rows),
        "require_full": bool(require_full),
        "expected_families": list(expected_families),
        "cache_file_sha256": cache_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "git_commit": expected_git_commit,
        "run_id": expected_run_id,
    }


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_results_file(
    results_jsonl: str | Path,
    validation_json: str | Path,
    *,
    cache_sha256: str,
    split_manifest_sha256: str,
    expected_families=ACTIVE_FAMILIES,
    require_full: bool = False,
    expected_git_commit: str | None = None,
    expected_run_id: str | None = None,
) -> dict:
    rows = read_jsonl(results_jsonl)
    report = validate_saved_results(
        rows,
        cache_sha256=cache_sha256,
        split_manifest_sha256=split_manifest_sha256,
        expected_families=expected_families,
        require_full=require_full,
        expected_git_commit=expected_git_commit,
        expected_run_id=expected_run_id,
    )
    report["results_file_sha256"] = sha256_file(results_jsonl)
    write_json(validation_json, report)
    return report
