# Integrated-3 benchmark outputs

These files expose the completed integrated three-family benchmark in flat, web-readable form. They are generated from the completed `all_conditions_opt.jsonl` run on the lab PC. Accuracy tables and detailed feature-selection tables are published here; the large source JSONL remains local because it also contains prediction, index, and confusion-matrix arrays.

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
- [sbs_history_by_step.csv](sbs_history_by_step.csv): 30,186 rows containing every recorded SBS trajectory step for the 720 condition-C result rows. `step_index` is zero-based; each row includes the subset size, removed feature index, selection score, tie count, best-step marker, and the full selected-index list as compact JSON.
- [retained_subsets.csv](retained_subsets.csv): 1,440 rows containing the final retained subset for every result row, including feature indices, feature names, selection metadata, and SBS best-subset metadata where SBS was run. Condition A has `sbs_available=false` because that condition did not run SBS.
- [retained_subset_features.csv](retained_subset_features.csv): 37,922 rows in long form, one row per retained feature, with rank, feature index, feature name, and result identifiers for direct filtering and counting.

The published selection tables omit prediction arrays, confusion matrices, train/test index arrays, and cache paths. JSON columns are compact, valid JSON arrays or objects so they can be parsed after downloading; the long-form feature table is available when a completely row-wise representation is preferred. The source SHA-256 below identifies the complete local JSONL used to generate all five tables.

## Provenance

- Source SHA-256: `083960f8ce1c81af0c979b8cf97ac2a5b41d4ff98e51f09d21ec2eb5f0f1098c`
- Source run ID: `integrated-3-full-a-c-bundled-87fc1d2`
- Source git commit: `87fc1d20c265819ec5fbec29e224174fae92f5a4`
- Source validation status: `PASS`
- Source validation row count: 1,440
- SBS result rows: 720 (all condition-C rows)
- SBS history steps: 30,186
- Retained subset rows: 1,440
- Retained feature membership rows: 37,922
