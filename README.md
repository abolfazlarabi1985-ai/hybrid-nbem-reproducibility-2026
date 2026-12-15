# Adaptive and Hybrid Naive Bayes Enrichment for Mixed-Type Classification

## Reproducibility repository

This repository contains the scientific implementations, recorded experimental configuration, fold-level predictions, validation software and statistical results for **ten methods on 20 mixed-type datasets under five seeds (13, 21, 42, 87, 123)**. The evaluated protocol produced **9,550 held-out fold records**: 7,640 from the original corrected eight-model run and 1,910 from two independently evaluated standalone NB-family models. The supplementary models use the **exact outer test indices** stored in the original run, allowing paired comparisons on identical held-out observations.

Scientific sources are identified by the recorded SHA-256 digests in `provenance/run_manifest_public.json` and `provenance/run_manifest_additions.json`. The original eight-model results, code and source data were **not altered** when the two standalone models were added.

### Experimental protocol

| Attribute | Recorded setting |
|---|---|
| Datasets | 20 recorded processed CSV datasets; original SHA-256 inventory in `provenance/dataset_hashes.json` |
| Random seeds | 13, 21, 42, 87, 123 |
| Outer evaluation | Stratified or group-aware cross-validation; 955 outer folds per model across all datasets and seeds (fewer than ten folds on datasets requiring that protocol) |
| Corrected Hybrid stacking | Three-fold inner out-of-fold meta-features; two-hidden-layer MLP (128 and 64 neurons, max 300 iterations); one-hot nominal features |
| Grouped Diabetes | Patient-aware outer splitting, with the recorded group-separation safeguards |
| Standalone additions | Original `WeightedCategoricalNB` on discretized inputs, and original `AdaptiveWeightedNBEM` on NBEM-preprocessed inputs; outer training-only preprocessing |
| Statistical unit | Dataset-level paired means after averaging folds within seed and then seeds within dataset |
| Inference | Two-sided paired Wilcoxon signed-rank test; Holm adjustment for **nine Hybrid-versus-comparator tests per metric** in the ten-model analysis |
| Bootstrap intervals | 5,000 descriptive bootstrap resamples over the 20 paired dataset differences |
| Reference environment | Python 3.10.11; scikit-learn 1.7.2; NumPy 2.2.6; pandas 2.3.3; SciPy 1.15.3 |

The exact model implementations, preprocessing, randomization and other settings are in `code/` and the original run manifests. The two additional methods are single estimators, not new Hybrid or MLP retrainings.

### Evaluated methods and results

Equal-weight means over the 20 datasets in the validated five-seed protocol:

| Method | Weighted-F1 | Macro-F1 |
|---|---:|---:|
| Random Forest | 0.787447 | 0.694192 |
| Matched no-type proxy | 0.777332 | 0.674657 |
| Generic stacking | 0.776864 | 0.674209 |
| **Corrected Hybrid NBEM** | **0.774429** | **0.670238** |
| No adaptive branch | 0.769340 | 0.662797 |
| No dependency branch | 0.767216 | 0.662172 |
| No MLP | 0.752919 | 0.630085 |
| Adaptive Weighted NBEM (standalone) | 0.708498 | 0.600194 |
| NBEM-prop | 0.708112 | 0.600795 |
| Weighted NB (standalone) | 0.660412 | 0.468017 |

The corrected Hybrid improves upon the standalone NB-family controls in the recorded experimental setting, but does **not** have the highest overall mean among all evaluated models. In particular, it does not exceed generic stacking or Random Forest in the overall F1 means. The standalone Adaptive Weighted NBEM model does **not** establish a statistically significant advantage over the measured NBEM-prop comparator.

The statistical family of the full ten-model analysis contains nine pre-specified Hybrid-versus-other-method comparisons per F1 metric. The earlier eight-model study used seven comparisons per F1 metric; hence the earlier and updated Holm-adjusted p-values are not interchangeable. The original tables are preserved in `results/summary/`, while the complete validated ten-model tables reside in `results/ten_model/`.

### Repository structure

| Location | Recorded content |
|---|---|
| `code/` | Original five run-hashed scientific sources, original validation code, standalone runner and ten-model validator |
| `tests/` | Tests for original modeling and the two standalone additions |
| `scripts/` | Source-integrity checks, original RAR archive restoration, additional ZIP restoration, summary verification, and figure regeneration |
| `provenance/` | Original run manifest/hash information, new standalone run manifest, both recorded validation reports |
| `results/summary/` | **Unchanged** eight-model summary and original seven-comparison-per-metric statistics |
| `results/ten_model/` | Validated ten-model per-seed/per-dataset summaries and **nine-comparison-per-metric** statistics |
| `results/figures/` | Original eight-model figures and extended ten-model figures |
| `assets/data/local_data.rar` | Original 20 processed CSV datasets |
| `assets/results/REPAIRED_FIVE_SEEDS_20261107.part*.rar` | Original 7,640 fold-level JSON records (three-volume RAR) |
| `assets/results/ADDITIONAL_TWO_STANDALONE_20261215.rar` | Original 1,910 fold-level JSON records from the additional standalone run (one RAR) |
| `assets/results/additional_two_standalone_archives.json` | Original RAR SHA-256 and SHA-256 inventory for all 1,918 original files |

Two original scientific modules retain historical filenames because they are imported by the recorded experiment. Historical experimental results are not pooled into the new protocol.

### Verify the recorded code and statistical results

After installing the pinned environment in `requirements.txt`, from the repository root:

```bash
python -m unittest discover -s tests -v
python scripts/verify_delivery.py
python scripts/verify_summary_only.py
python scripts/verify_ten_model_summary.py
```

These tests verify source integrity, the original eight-model results, the ten-model aggregation and pairwise statistical calculations. They do **not** retrain all estimators.

### Verify and restore the actual held-out predictions

The original eight-model results use a three-volume RAR archive. The additional standalone results use a single original RAR archive. Both are authenticated by exact original-archive SHA-256 checksums.

```bash
python scripts/artifact_archives.py verify-archives
python scripts/restore_two_standalone.py verify
python scripts/artifact_archives.py restore --destination workspace
python scripts/restore_two_standalone.py restore --destination workspace
```

Restoration of either RAR archive requires WinRAR, UnRAR, or 7-Zip. The `verify` commands authenticate the archive bytes without extraction; the `restore` commands validate extracted source files against individual SHA-256 hashes. The original run is restored into `workspace/results/five_seed`, and the standalone additions into `workspace/results/additional_two_standalone`; the 20 processed datasets are restored into `workspace/data`.

For independent recomputation of the observed fold metrics, exact matching against the original held-out indices and full ten-model statistical analysis:

```bash
python code/validate_and_analyze_two.py --reference workspace/results/five_seed --additional workspace/results/additional_two_standalone --data-root workspace/data
```

This command recalculates the recorded ten-model tables from the **9,550 held-out fold records**. It is a validation/analysis operation, **not** model fitting. The original eight-model data and new additions are linked by source hash, dataset hash and the original test indices.

### Re-execute the experiment (optional, computationally expensive)

The original eight methods:

```bash
python code/run_repaired.py --data-root workspace/data --output workspace/retrained_eight --datasets all --models hybrid_corrected,matched_no_type_proxy,generic_stack,no_dependency,no_adaptive,no_mlp,nbem_prop,random_forest --seeds 13,21,42,87,123 --outer-folds 10 --inner-folds 3 --mlp-iter 300 --n-bins 5 --max-mlp-features 100000
```

The additional standalone methods use recorded original outer splits (and therefore require restored original fold records):

```bash
python code/run_two_standalone.py --reference workspace/results/five_seed --data-root workspace/data --output workspace/retrained_standalone
```

Full re-training is computationally expensive; new output paths should not overwrite the supplied observed records. Exact floating-point repeatability can depend on operating system, library versions and numerical backends.

### Regenerate figures

```bash
python scripts/make_figures.py --summary results/summary --output results/figures
python scripts/make_ten_model_figures.py --summary results/ten_model --output results/figures
```

### Interpretation and methodological limitations

- `nbem_prop` is the recorded proportion-weighted *proxy*. It is **not** a validated reproduction of the original NBEM procedure with AutoTFS.
- The generic stacking benchmark is not a strictly parameter-count-matched control; specific gains cannot be attributed exclusively to the NBEM-specific structure.
- Five recorded seeds were executed, not twenty. The original run manifest's `pilot: true` label refers to an earlier wider execution plan; the reported five-seed protocol is complete.
- The addition of two standalone NB-family controls strengthens the direct evaluation within the NB/NBEM family but does not establish universal superiority of the corrected Hybrid method.
- The stored results are observed measurements of the recorded protocol, not simulated or synthetic experimental outcomes. Unit tests may use synthetic fixtures to validate software behavior; those fixtures are not used for the empirical results.
