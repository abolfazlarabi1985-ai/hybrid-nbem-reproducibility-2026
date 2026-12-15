#!/usr/bin/env python3
"""Independently validate two standalone additions and rebuild 10-model statistics.

Reads both completed runs and the original CSVs. Does NOT train any model or
change prior experiment files. Inferential comparisons only for a COMPLETE run.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_two_standalone as addition
from repaired_models import probability_diagnostics

METRICS = ("f1_weighted", "f1_macro", "accuracy", "log_loss", "brier_multiclass", "ece_10bins")


def check_metrics(rec):
    yt = np.asarray(rec["y_true"], dtype=np.int64)
    yp = np.asarray(rec["y_pred"], dtype=np.int64)
    pr = np.asarray(rec["proba"], dtype=np.float64)
    c = int(rec["class_count"])
    if (yt.ndim != 1 or yp.shape != yt.shape or pr.shape != (len(yt), c)
            or not np.isfinite(pr).all() or (pr < -1e-12).any()
            or not np.allclose(pr.sum(axis=1), 1, atol=1e-6)
            or not np.array_equal(yp, np.argmax(pr, axis=1))):
        raise RuntimeError("Invalid recorded held-out predictions/probabilities")
    expected = {
        "accuracy": float(accuracy_score(yt, yp)),
        "f1_weighted": float(f1_score(yt, yp, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
        **probability_diagnostics(yt, pr),
    }
    for key in METRICS:
        if not np.isclose(float(rec[key]), expected[key], atol=1e-8, rtol=1e-8):
            raise RuntimeError("Recorded metric mismatch: " + key)
    return {m: float(rec[m]) for m in METRICS}


def holm(pvals):
    vals = np.asarray(pvals, dtype=float)
    result = np.zeros(len(vals), dtype=float)
    highest = 0.0
    for j, i in enumerate(np.argsort(vals)):
        highest = max(highest, min(1.0, (len(vals) - j) * vals[i]))
        result[i] = highest
    return result


def pair_rows(dataset_means, pairs):
    output = []
    for metric in ("f1_weighted", "f1_macro"):
        pivot = dataset_means.pivot(index="dataset", columns="model", values=metric)
        current = []
        for aa, bb in pairs:
            sub = pivot[[aa, bb]].dropna()
            if len(sub) != 20:
                raise RuntimeError("Comparison needs all 20 datasets: %s / %s" % (aa, bb))
            diff = sub[aa].to_numpy() - sub[bb].to_numpy()
            raw = float(wilcoxon(diff).pvalue) if np.any(abs(diff) > 1e-12) else 1.0
            rng = np.random.RandomState(1049)
            boots = np.mean(rng.choice(diff, size=(5000, len(diff)), replace=True), axis=1)
            current.append({
                "metric": metric, "model_a": aa, "model_b": bb, "datasets": len(diff),
                "mean_delta_a_minus_b": float(np.mean(diff)),
                "median_delta": float(np.median(diff)),
                "wins": int((diff > 1e-12).sum()),
                "losses": int((diff < -1e-12).sum()),
                "ties": int((abs(diff) <= 1e-12).sum()),
                "p_raw": raw,
                "bootstrap95_low": float(np.quantile(boots, .025)),
                "bootstrap95_high": float(np.quantile(boots, .975)),
            })
        for r, adjusted in zip(current, holm([r["p_raw"] for r in current])):
            r["p_holm"] = float(adjusted)
        output.extend(current)
    return pd.DataFrame(output)


def validate(reference, additional, data_root, smoke=False):
    old_manifest, hashes, old_manifest_sha = addition.assert_original_provenance(reference)
    new_manifest = addition.load_json(additional / "run_manifest_additions.json")
    if (new_manifest["reference_run_manifest_sha256"] != old_manifest_sha
            or new_manifest["reference_scientific_source_hashes"] != old_manifest["sources"]
            or new_manifest["new_runner_sha256"] != addition.digest(HERE / "run_two_standalone.py")
            or new_manifest["reference_dataset_sha256"] != hashes
            or tuple(new_manifest["model_names"]) != addition.MODELS):
        raise RuntimeError("New run manifest is not linked to the original scientific sources")
    if bool(new_manifest["partial_smoke"]) != smoke:
        raise RuntimeError("Partial smoke data cannot be analyzed as a full scientific run")
    expected_datasets = (new_manifest["datasets"] if smoke else sorted(hashes))
    expected_seeds = (new_manifest["seeds"] if smoke else list(addition.SEEDS))
    if not smoke and (expected_datasets != sorted(hashes) or new_manifest["datasets"] != sorted(hashes)
                      or expected_seeds != list(addition.SEEDS) or int(new_manifest["max_folds"]) != 0):
        raise RuntimeError("Not a complete 20-dataset, five-seed benchmark")

    known = {addition.original.old.canonical_dataset_key(f): f for f in
             addition.original.old.find_datasets(data_root, use_canonical_20=True)}
    if set(known) != set(hashes):
        raise RuntimeError("Incorrect dataset inventory")
    metric_rows = []
    checked_base = checked_new = checked_folds = 0
    for dataset in expected_datasets:
        path = known[dataset]
        if addition.digest(path) != hashes[dataset]:
            raise RuntimeError("Dataset SHA changed: " + dataset)
        config = json.loads((HERE / "dataset_config_v4_bank_corrected_final.json").read_text(encoding="utf8"))
        d = addition.original.old.prepare_dataset(path, config)
        if d.critical_issues or d.key != dataset:
            raise RuntimeError("Dataset audit failed: " + dataset)
        y = LabelEncoder().fit_transform(d.df[d.target].astype(str))
        for seed in expected_seeds:
            refs = addition.recorded_folds(reference, dataset, int(seed), len(y), y,
                d.groups, hashes[dataset], old_manifest["sources"]["run_repaired.py"])
            selected_folds = sorted(refs)
            if smoke and int(new_manifest["max_folds"]):
                selected_folds = selected_folds[:int(new_manifest["max_folds"])]
            for fold in selected_folds:
                base, refsha = refs[fold]
                for model in (*addition.original.MODELS, *addition.MODELS):
                    root = reference if model in addition.original.MODELS else additional
                    path_rec = root / "folds" / ("%s__%s__seed%d__fold%d.json" % (dataset, model, seed, fold))
                    if not path_rec.is_file():
                        raise RuntimeError("Missing required fold JSON: " + str(path_rec))
                    r = addition.load_json(path_rec)
                    if ((r["dataset"], r["model"], int(r["seed"]), int(r["fold"])) !=
                            (dataset, model, int(seed), fold)):
                        raise RuntimeError("Inconsistent model/dataset/seed/fold key")
                    if (r["test_indices"] != base["test_indices"]
                            or r["y_true"] != base["y_true"]
                            or r["source_data_sha256"] != hashes[dataset]
                            or int(r["class_count"]) != len(np.unique(y))
                            or r["cv_protocol"] != base["cv_protocol"]):
                        raise RuntimeError("Misaligned outer-fold results: " + str(path_rec))
                    if model in addition.MODELS:
                        if (r.get("source_code_sha256") != new_manifest["new_runner_sha256"]
                                or r.get("reference_source_code_sha256") != old_manifest["sources"]["run_repaired.py"]
                                or r.get("reference_record_sha256") != refsha
                                or r.get("new_runner_sha256") != new_manifest["new_runner_sha256"]
                                or bool(r.get("partial_smoke")) != smoke):
                            raise RuntimeError("Additions provenance mismatch: " + str(path_rec))
                        checked_new += 1
                    else:
                        if r.get("source_code_sha256") != old_manifest["sources"]["run_repaired.py"]:
                            raise RuntimeError("Original source code provenance mismatch: " + str(path_rec))
                        checked_base += 1
                    metrics = check_metrics(r)
                    metric_rows.append({"dataset": dataset, "model": model,
                                        "seed": int(seed), "fold": fold, **metrics})
                checked_folds += 1
            print("CHECKED", dataset, "seed", seed, "folds", len(selected_folds), flush=True)
    count = checked_folds
    if not smoke and (count != 955 or checked_base != 7640 or checked_new != 1910):
        raise RuntimeError("Incomplete coverage: %d folds, %d old, %d new" %
                           (count, checked_base, checked_new))
    new_files = list((additional / "folds").glob("*.json"))
    if len(new_files) != checked_new:
        raise RuntimeError("Unexpected extra new JSONs (possibly mixed runs)")
    # Original prior run must remain complete, not just the records we choose.
    original_files = list((reference / "folds").glob("*.json"))
    if len(original_files) != 7640:
        raise RuntimeError("Original eight-model run has unexpected file count")
    status = {
        "validation_success": True,
        "is_complete_20_dataset_five_seed_study": not smoke,
        "original_fold_records_validated": checked_base,
        "new_standalone_fold_records_validated": checked_new,
        "all_model_fold_records_validated": checked_base + checked_new,
        "outer_folds_per_model_all_seeds": count,
        "models": list(addition.original.MODELS) + list(addition.MODELS),
        "datasets": len(expected_datasets), "seeds": expected_seeds,
        "data_sha256_verified": True,
        "exact_heldout_indices_reused": True,
        "original_manifest_sha256": old_manifest_sha,
        "new_run_manifest_sha256": addition.digest(additional / "run_manifest_additions.json"),
        "note": "Independent held-out record consistency, not a new training run or AutoTFS validation."
    }
    return pd.DataFrame(metric_rows), status


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--additional", required=True, type=Path)
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--smoke", action="store_true", help="Test mode: descriptive CSV only, no inferential p-values")
    args = p.parse_args()
    reference, additional, data_root = args.reference.resolve(), args.additional.resolve(), args.data_root.resolve()
    try:
        rows, status = validate(reference, additional, data_root, args.smoke)
    except Exception as exc:
        addition.atomic_json(additional / "validation_report_additions.json",
                             {"validation_success": False, "error": str(exc)})
        raise
    addition.atomic_json(additional / "validation_report_additions.json", status)
    seed_means = rows.groupby(["dataset", "model", "seed"], as_index=False)[list(METRICS)].mean()
    ds_means = seed_means.groupby(["dataset", "model"], as_index=False)[list(METRICS)].mean()
    summary = ds_means.groupby("model", as_index=False)[list(METRICS)].mean()
    output = additional / "ANALYSIS"
    output.mkdir(parents=True, exist_ok=True)
    seed_means.to_csv(output / "per_dataset_seed_means.csv", index=False, float_format="%.12g")
    ds_means.to_csv(output / "per_dataset_equal_weight.csv", index=False, float_format="%.12g")
    summary.to_csv(output / "overall_equal_dataset_means.csv", index=False, float_format="%.12g")
    if args.smoke:
        print("SMOKE VALIDATION PASSED; NO INFERENTIAL TABLES PRODUCED", flush=True)
    else:
        compare = [("hybrid_corrected", other) for other in summary["model"] if other != "hybrid_corrected"]
        pair_rows(ds_means, compare).to_csv(output / "paired_wilcoxon_holm.csv", index=False, float_format="%.12g")
        pair_rows(ds_means, [
            ("adaptive_weighted_nbem_standalone", "nbem_prop"),
            ("weighted_nb_standalone", "nbem_prop")
        ]).to_csv(output / "exploratory_standalone_vs_nbem_prop.csv", index=False, float_format="%.12g")
    addition.atomic_json(output / "analysis_status.json", status)
    print("SUCCESS: validated %d original + %d new fold JSON; outputs at %s" %
          (status["original_fold_records_validated"], status["new_standalone_fold_records_validated"], output),
          flush=True)


if __name__ == "__main__":
    main()
