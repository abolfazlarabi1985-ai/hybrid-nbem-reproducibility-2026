# Adaptive and Hybrid Naive Bayes Enrichment for Mixed-Type Classification

## Reproducibility repository

This repository provides the source code, recorded experimental configuration, validation utilities, and statistical results for a corrected hybrid Naive Bayes enrichment (NBEM) study on mixed-type classification. The evaluated protocol comprises **20 datasets**, **five random seeds**, and **eight methods**, producing **7,640 held-out fold records**. The source files of the original experimental run are preserved byte-for-byte and identified by SHA-256 digests in `provenance/run_manifest_public.json`.

The results and comparisons below are specific to the recorded five-seed protocol. This repository does not establish that the proposed Hybrid method is the best classifier in general.

### Experimental design

| Attribute | Recorded setting |
|---|---|
| Datasets | 20 processed datasets; SHA-256 reference digests in `provenance/dataset_hashes.json` |
| Seeds | 13, 21, 42, 87, 123 |
| Methods | `hybrid_corrected`, `matched_no_type_proxy`, `generic_stack`, `no_dependency`, `no_adaptive`, `no_mlp`, `nbem_prop`, `random_forest` |
| Outer evaluation | Stratified or group-aware cross-validation, up to 10 folds per dataset and seed; fewer where required by the recorded protocol |
| Stacking | Three-fold inner out-of-fold (cross-fitted) meta-features |
| MLP | Two hidden layers of 128 and 64 neurons; 300 maximum iterations; nominal features one-hot encoded |
| Group handling | Group-aware patient splitting for the Diabetes dataset; internal random MLP early-stopping split disabled |
| Statistical unit | Each dataset contributes one paired mean per method; fold and seed replicates are averaged within datasets before comparisons |
| Significance | Two-sided paired Wilcoxon signed-rank tests; Holm adjustment across seven comparisons separately for each F1 metric |
| Uncertainty | Descriptive bootstrap intervals for paired dataset-level mean differences, 5,000 resamples |
| Reference environment | Python 3.10.11; scikit-learn 1.7.2, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3 |

The precise preprocessing, model settings, splitting strategy, and randomization are defined in the recorded source modules and manifest rather than inferred from this summary.

### Recorded performance

Equal-weight dataset means across the five-seed study:

| Method | Weighted F1 | Macro F1 |
|---|---:|---:|
| Random Forest | 0.787447 | 0.694192 |
| Matched no-type proxy | 0.777332 | 0.674657 |
| Generic stacking | 0.776864 | 0.674209 |
| Corrected Hybrid NBEM | 0.774429 | 0.670238 |
| No adaptive branch | 0.769340 | 0.662797 |
| No dependency branch | 0.767216 | 0.662172 |
| No MLP | 0.752919 | 0.630085 |
| NBEM-prop | 0.708112 | 0.600795 |

The corrected Hybrid method outperforms `nbem_prop` in both reported F1 averages. It does **not** outperform generic stacking or Random Forest in their overall means. Full-precision metrics and per-dataset comparisons are provided in `results/summary/`, including accuracy, logarithmic loss, multiclass Brier score, ECE, paired Wilcoxon tests, Holm-adjusted p-values, and bootstrap intervals.

### Repository contents

| Location | Contents |
|---|---|
| `code/` | Five original, run-hashed scientific source/configuration files; analysis and validation implementation |
| `tests/` | Unit tests for the model and archive procedures |
| `scripts/` | Independent raw-result auditing, archive integrity checking, statistical verification and figure generation |
| `provenance/` | Run metadata, recorded dataset/source hashes, and original server validation report |
| `results/summary/` | Observed dataset-level, overall and paired statistical tables |
| `results/figures/` | Figures generated from the observed result tables |
| `assets/data/` | Distribution location for versioned original dataset archives, subject to source licensing and privacy restrictions |
| `assets/results/` | Distribution location for original held-out fold records, in a three-volume RAR archive |

Two run-hashed scientific dependencies retain their historical filenames (`run_stage1_compat.py` and `nbem_article_experiments_v4_EXACT_USED.py`) because those are the actual modules imported by the evaluated runner. Their presence does not imply that historical experimental results are pooled into this study.

### Verification of the supplied source code and summary statistics

Using Python 3.10.11 and the pinned environment:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/verify_summary_only.py
```

These checks verify the original scientific source hashes and reproduce the recorded summary statistics. They do **not** constitute independent re-training or verification of individual held-out predictions.

### Verification of original fold-level results

The released assets are the **original archives of the recorded experiment**:

- `assets/data/local_data.rar` (20 processed CSV datasets).
- `assets/results/REPAIRED_FIVE_SEEDS_20261107.part1.rar`, `.part2.rar`, and `.part3.rar` (one multi-volume RAR archive containing the original 7,640 fold JSON records and run reports).

The exact byte sizes and SHA-256 checksums of all four RAR files are embedded in `scripts/artifact_archives.py`. The archive index from a different ZIP-packaging procedure is **not** required. To authenticate the downloaded archives without extracting them:

```bash
python scripts/artifact_archives.py verify-archives
```

To extract the original records and datasets to standardized locations, **WinRAR, UnRAR, or 7-Zip** must be installed and available to the restoration tool (no model fitting occurs):

```bash
python scripts/artifact_archives.py restore --destination workspace
python scripts/audit_real_results.py --results-root workspace/results/five_seed --data-root workspace/data
```

On Windows, the extractor can be located automatically in common `Program Files` installation paths. Run the restore command from the repository root; all three result RAR parts must remain together in `assets/results/`. The restoration tool reads `part1.rar` and automatically uses parts 2 and 3. It checks the original manifest digest, the five scientific source digests, all 20 dataset digests, the 7,640-fold inventory, and the statistical table digests before it moves the restored files into `workspace/`. The subsequent audit independently recalculates saved prediction metrics and statistical comparisons; it does **not** re-train models.

The initial code-package hash inventory (`DELIVERY_SHA256.csv`) predates a correction to these two maintenance scripts and this README. For unchanged code and records, including the five experiment source files, run:

```bash
python scripts/verify_delivery.py
python scripts/verify_summary_only.py
```

`verify_delivery.py` recognizes harmless CRLF/LF conversion of non-scientific text, while comparing all five scientific source files against their exact original-run hashes without normalization.

For complete fold-index and inner out-of-fold proof reconstruction, using the original scikit-learn 1.7.2 environment:

```bash
python code/nbem_fast_validate_analyze.py --input workspace/results/five_seed --data-root workspace/data --output workspace/reverified --seeds 5
```

Exact fold-index regeneration can differ with scikit-learn versions. The original server validation reported 7,640 of 7,640 records verified, complete coverage for the specified five seeds, and no reported errors. Full independent retraining of the entire five-seed study was **not** performed as part of the repository packaging audit.

### Independent re-training

The full experimental protocol can be re-executed with the original CSVs:

```bash
python code/run_repaired.py --data-root workspace/data --output workspace/new_training_run --datasets all --models hybrid_corrected,matched_no_type_proxy,generic_stack,no_dependency,no_adaptive,no_mlp,nbem_prop,random_forest --seeds 13,21,42,87,123 --outer-folds 10 --inner-folds 3 --mlp-iter 300 --n-bins 5 --max-mlp-features 100000
```

This is computationally expensive. Re-generated predictions can vary across BLAS implementations, hardware and software configurations; the original read-only records are the reference for exact comparison. New experiment output directories should not overwrite the original records.

### Figure regeneration

```bash
python scripts/make_figures.py --summary results/summary --output results/figures
```

### Interpretation and limitations

- `nbem_prop` is the measured proportion-weighted **proxy** and is **not** a validated reproduction of the original NBEM procedure with AutoTFS.
- The generic stacking comparison is not a strictly parameter-count-matched control. Therefore the source of the Hybrid performance difference cannot be unambiguously attributed to the NBEM-specific component.
- The recorded study uses **five**, not twenty, seeds. The source manifest's `pilot: true` label reflects that original wider plan; the recorded five-seed protocol itself is complete.
- Performance comparisons are descriptive and statistical only for the reported datasets and protocol, not claims of universal superiority.
- Dataset redistribution and privacy rights must be established separately. Source data availability and permission to republish are not equivalent.
