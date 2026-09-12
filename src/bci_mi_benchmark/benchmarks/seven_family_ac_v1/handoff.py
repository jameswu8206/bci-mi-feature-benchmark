"""Auditable A-to-C handoff records."""

from __future__ import annotations

import hashlib
import json

import numpy as np


def index_sha256(indices) -> str:
    array = np.asarray(indices, dtype=np.int64)
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def feature_name_order_sha256(names) -> str:
    payload = ("\n".join(map(str, names)) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def handoff_id(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_a_to_c_handoff(
    *,
    family: str,
    regime: str,
    analysis: str,
    task: str,
    model: str,
    subject: int,
    outer_fold,
    representation_params: dict,
    model_params: dict,
    feature_names,
    feature_matrix_key: str,
    selection_score: float,
    selection_score_source: str,
    outer_train_indices,
    outer_test_indices,
) -> dict:
    """Create the immutable record that C must inherit exactly."""

    base = {
        "schema_version": 1,
        "family": family,
        "regime": regime,
        "analysis": analysis,
        "task": task,
        "model": model,
        "subject": int(subject),
        "outer_fold": outer_fold,
        "a_representation_params": dict(representation_params),
        "a_model_params": dict(model_params),
        "a_original_feature_count": int(len(feature_names)),
        "a_feature_name_order_sha256": feature_name_order_sha256(feature_names),
        "a_feature_matrix_key": str(feature_matrix_key),
        "a_selection_score": float(selection_score),
        "a_selection_score_source": str(selection_score_source),
        "outer_training_indices_sha256": index_sha256(outer_train_indices),
        "outer_test_indices_sha256": index_sha256(outer_test_indices),
        "c_inheritance_contract": {
            "representation_params": "inherit_exactly",
            "model_params": "inherit_exactly",
            "feature_space": "inherit_exactly",
            "sbs_start": "all_A_features",
        },
    }
    record = dict(base)
    record["handoff_id"] = handoff_id(base)
    return record
