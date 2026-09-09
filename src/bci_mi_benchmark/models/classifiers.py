from __future__ import annotations
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

def model_and_grid(name: str):
    if name == "LDA":
        return Pipeline([("scaler", StandardScaler()), ("classifier", LinearDiscriminantAnalysis())]), [{}]
    if name == "KNN":
        return Pipeline([("scaler", StandardScaler()), ("classifier", KNeighborsClassifier())]), [{
            "classifier__n_neighbors": [3,5,7], "classifier__weights": ["uniform","distance"]
        }]
    if name == "SVM":
        return Pipeline([("scaler", StandardScaler()), ("classifier", SVC())]), [
            {"classifier__kernel": ["linear"], "classifier__C": [0.1,1,10]},
            {"classifier__kernel": ["rbf"], "classifier__C": [0.1,1,10], "classifier__gamma": ["scale","auto"]},
        ]
    raise KeyError(name)
