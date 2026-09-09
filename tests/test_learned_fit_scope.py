import numpy as np
from bci_mi_benchmark.validation.leakage_checks import FitScopeAudit


def test_fit_scope_audit_rejects_outer_test_and_aggregates_repeated_scopes():
    audit = FitScopeAudit()
    outer_train = np.arange(20)
    outer_test = np.arange(20,25)
    fit = np.arange(15)
    audit.record("inner_selection", fit, outer_train, outer_test)
    audit.record("inner_selection", fit, outer_train, outer_test)
    rows = audit.as_list()
    assert len(rows) == 1
    assert rows[0]["fit_count"] == 2
    try:
        audit.record("bad", [0,20], outer_train, outer_test)
    except AssertionError:
        pass
    else:
        raise AssertionError("outer-test fit scope should be rejected")
