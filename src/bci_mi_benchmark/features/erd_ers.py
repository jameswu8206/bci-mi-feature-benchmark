from __future__ import annotations

def audit_baseline_window(*, cue_duration_s: float, available_markers: dict) -> dict:
    # Protocol correction: cue duration is 4 s. Cue is not assumed neutral.
    has_precue = bool(available_markers.get("neutral_precue_interval"))
    return {
        "cue_duration_s": float(cue_duration_s),
        "cue_is_classifier_class": False,
        "cue_accepted_as_neutral_baseline": False,
        "neutral_precue_available": has_precue,
        "classifier_feature_enabled": has_precue,
        "reason": (
            "A separately supported neutral pre-cue interval exists."
            if has_precue else
            "No defensible neutral pre-cue baseline identified; 4 s cue may contain visual/attention/motor-preparation activity."
        ),
    }
