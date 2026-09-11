# Flattened accuracy outputs

These files expose the completed separate feature-family benchmark in flat, web-readable form. They are generated from all_families_opt.jsonl under results/full_matrix only. The live results/integrated_3_bundled run is excluded.

## Coverage

- Feature families: csp, sensorimotor_bp, fbcsp
- Models: KNN, LDA, SVM
- Conditions: A, C
- Tasks: left_right, rest_left, rest_right (2-class) and three_class (3-class)
- Regimes: relaxed, strict_nested
- Evaluation scopes: 25 within-subject splits and 5 inter-subject splits per configuration
- Configuration cells: 144
- Row-level accuracy scores: 4320

## Files

- [accuracy_summary.csv](accuracy_summary.csv): one row per configuration cell. It contains within-subject, inter-subject, and overall accuracy mean, sample SD, minimum, maximum, and sample count.
- [accuracy_by_split.csv](accuracy_by_split.csv): one flat row per recorded split-level score, including accuracy, macro-F1, split scope, subject/split identifiers, and selected-feature counts.
- [all_families_opt.jsonl](all_families_opt.jsonl): original detailed rows, including prediction arrays and confusion matrices.
- [all_families_opt.validation.json](all_families_opt.validation.json): source validation record.

within_subject is identified by split_id beginning with within_subject:. inter_subject is identified by split_id beginning with inter_subject:. The summary SD values are sample standard deviations across the recorded splits in that scope.

## Provenance

- Source SHA-256: f1f283a1c0cd578b351082894c1a8df3fdc1acd2e02ad6e480073b40fb47d0fb
- Source run IDs: v3-bp-full-opt-6524134, v3-csp-full-opt-6524134, v3-fbcsp-full-opt-6524134
- Source git commits: 65241343a6e295431f7b749f381fe68041d2b618
- Source validation status: PASS
- Source validation results SHA-256: f1f283a1c0cd578b351082894c1a8df3fdc1acd2e02ad6e480073b40fb47d0fb
