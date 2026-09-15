# Integrated-7 production results

This directory publishes the completed integrated-7 run with 1,440 validated rows. The raw JSONL is compressed only for transport; decompressing it reproduces the full per-row result objects, including y_true, y_pred, selected features, fit-scope records, and complete SBS objects.

The run contract is integrated_7 only: all seven component families are combined in one feature vector, with A/C, KNN/LDA/SVM, strict_nested/relaxed, inter_subject/within_subject, and all four tasks.

Files:

- all_results.jsonl.gz: complete raw result archive.
- all_results_flat.csv: one flattened row per outer result with metrics, confusion counts, predictions, and selected feature indices.
- performance_summary.csv: 96 configuration-level summary rows.
- retained_subsets.csv: final retained subset per C row.
- sbs_history.csv: every numeric SBS trajectory step.
- validation.json: PASS validation sidecar copied from the completed run.
- checkpoint_manifest.json: completion and protocol contract record.
- published_manifest.json: hashes and provenance for this published package.

The separate confusion-matrix figures are published in figures/confusion_matrices and are not the source of this run package.
