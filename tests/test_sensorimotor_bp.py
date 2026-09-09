import numpy as np
from bci_mi_benchmark.features.sensorimotor_bp import transform

def test_sensorimotor_feature_shape():
    sf = 100.0
    channels = ["C3","C4","FC3","FC4","CP3","CP4"]
    X = np.random.default_rng(0).normal(size=(5,6,400))
    feats, names = transform(X, sf, channels)
    assert feats.shape == (5, 21)
    assert len(names) == 21
    assert np.isfinite(feats).all()
