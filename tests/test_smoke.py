from bci_mi_benchmark.smoke import run_smoke

def test_end_to_end_micro_smoke(tmp_path):
    out = run_smoke(tmp_path / "smoke.json")
    assert out["status"] == "PASS"
    assert out["scientific_result"] is False
    assert not (set(out["train_indices"]) & set(out["test_indices"]))
    assert len(out["y_true"]) == len(out["y_pred"])
