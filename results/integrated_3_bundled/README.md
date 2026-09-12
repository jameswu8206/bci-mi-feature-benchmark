# Flattened accuracy outputs

These files expose the completed integrated three-family benchmark in flat, web-readable form. They are generated from `all_conditions_opt.jsonl` in this directory. The original detailed JSONL and validation record are preserved.

## Coverage

- Representation: `integrated_3` (integrated CSP, sensorimotor BP, and FBCSP features)
- Models: KNN, LDA, SVM
- Conditions: A, C
- Tasks: `left_right`, `rest_left`, `rest_right` (2-class), and `three_class` (3-class)
- Regimes: `relaxed`, `strict_nested`
- Evaluation scopes: 25 within-subject splits and 5 inter-subject splits per configuration
- Configuration cells: 48
- Row-level accuracy scores: 1,440

## Files

- [accuracy_summary.csv](accuracy_summary.csv): one row per configuration cell, with within-subject, inter-subject, and overall accuracy mean, sample SD, minimum, maximum, and sample count.
- [accuracy_by_split.csv](accuracy_by_split.csv): one flat row per recorded split-level score, including accuracy, macro-F1, evaluation scope, subject/split identifiers, and selected-feature counts.
- [all_conditions_opt.jsonl](all_conditions_opt.jsonl): original detailed rows, including prediction arrays and confusion matrices.
- [all_conditions_opt.validation.json](all_conditions_opt.validation.json): source validation record.

The flattened files omit nested prediction arrays, confusion matrices, train/test index arrays, and SBS histories so that GitHub and web chat can load the numerical results directly. The source JSONL remains available for full provenance and audit detail.

## Provenance

- Source SHA-256: `083960f8ce1c81af0c979b8cf97ac2a5b41d4ff98e51f09d21ec2eb5f0f1098c`
- Source run ID: `integrated-3-full-a-c-bundled-87fc1d2`
- Source git commit: `87fc1d20c265819ec5fbec29e224174fae92f5a4`
- Source validation status: `PASS`
- Source validation row count: 1,440
