# Left-vs-right pooled confusion matrices

These four figures were generated directly from saved y_true and y_pred arrays. For each subject, the five within-subject outer-test folds are concatenated into one 80-trial evaluation pool. No accuracy or macro-F1 summary is used to reconstruct a cell.

Every cell is annotated as:

- first line: raw test-trial count;
- second line: row-normalized percentage, where the row is the true class.

All twenty matrices use the same 0–100% row-normalized color scale. The text labels remain the authoritative count and percentage encoding, so interpretation does not depend on color alone.

The integrated-3 relaxed figure is labeled Relaxed outer-CV diagnostic. It is not presented as a strict nested estimate. The V3 old non-nested figure is retained only as the requested historical diagnostic comparison.

The V3 nested and old non-nested slides use the paired historical traceability archives, which reproduce the V3 comparison specified for this report. The separate corrected v3_authoritative archive is not substituted for that requested pair.

Only the left-vs-right task is included. The source task semantics provide the Left/Right labels; no participant handedness metadata is used or inferred.

## Files

- v3_strict_nested_c_knn.png and v3_strict_nested_c_knn.pdf — V3 strict nested — Condition C / KNN — Left-vs-Right
- integrated_3_strict_nested_a_svm.png and integrated_3_strict_nested_a_svm.pdf — integrated_3 strict nested — Condition A / SVM — Left-vs-Right
- v3_old_non_nested_c_knn.png and v3_old_non_nested_c_knn.pdf — V3 old non-nested — Condition C / KNN — Left-vs-Right
- integrated_3_relaxed_a_svm.png and integrated_3_relaxed_a_svm.pdf — integrated_3 relaxed outer-CV diagnostic — Condition A / SVM — Left-vs-Right
- confusion_matrix_summary.csv — pooled counts and metrics.
- confusion_matrix_manifest.json — source hashes, filters, validation, and rendering provenance.

The PDFs are vector outputs; the PNGs are 300-DPI raster outputs.
