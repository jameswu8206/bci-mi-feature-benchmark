# Traceability requirements

Each outer result row must include:

- run ID
- Git commit
- epoch-cache SHA-256
- split ID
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
