from bci_mi_benchmark.constants import CUE_DURATION_S, MI_DURATION_S, EPOCH_DURATION_S
from bci_mi_benchmark.features.erd_ers import audit_baseline_window

def test_corrected_protocol_timing():
    assert CUE_DURATION_S == 4.0
    assert MI_DURATION_S == 4.0
    assert EPOCH_DURATION_S == 4.0

def test_cue_not_accepted_as_erd_baseline():
    audit = audit_baseline_window(cue_duration_s=4.0, available_markers={})
    assert audit["cue_accepted_as_neutral_baseline"] is False
    assert audit["classifier_feature_enabled"] is False
