# Traceability requirements

Each outer result row must include:

- run ID
- Git commit
- epoch-cache SHA-256
- split ID
- split-manifest SHA-256
- feature family
- task
- analysis
- subject
- outer fold
- train indices
- test indices
- model
- condition
- model parameters
- representation parameters
- selected feature identities
- subset size
- selection score
- accuracy
- Macro-F1
- y_true
- y_pred

Condition C additionally stores every SBS step down to one feature, removed feature, candidate tie count, best step, best subset, and the deterministic tie rule.

CSP/FBCSP metadata must identify frequency band, number of components, training split identity, feature names, and software version.

A failed validation report disqualifies a run from comparison plots.


Validation recomputes Accuracy, Macro-F1, and confusion matrices from saved predictions; verifies outer/inner disjointness and CSP/FBCSP fit scopes; checks joint configuration maximum-score selection; validates full SBS trajectories to one feature and the smallest-subset tie rule; verifies full matrix row coverage (1,440 rows/family, 4,320 total for three active families); and verifies participant-level outer-row grouping before aggregation.
