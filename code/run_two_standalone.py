#!/usr/bin/env python3
"""Add two *standalone* NB-family controls on the EXACT recorded five-seed outer folds.

The previously recorded eight-model fold JSONs, source CSVs and scientific
model implementations are READ ONLY. This module never re-trains Hybrid/MLP.
The earlier source code is imported, not re-implemented here.

Standalone methods:
  weighted_nb_standalone: historical WeightedCategoricalNB on discretized X.
  adaptive_weighted_nbem_standalone: historical AdaptiveWeightedNBEM on NBEM views.

Run with Python 3.10.11 / scikit-learn 1.7.2 to match the reference environment.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_repaired as original  # Original, run-hashed modules, unchanged.
from repaired_models import probability_diagnostics

SEEDS = (13, 21, 42, 87, 123)
MODELS = ("weighted_nb_standalone", "adaptive_weighted_nbem_standalone")
SOURCE_FILES = (
    "run_repaired.py", "repaired_models.py", "run_stage1_compat.py",
    "nbem_article_experiments_v4_EXACT_USED.py",
    "dataset_config_v4_bank_corrected_final.json",
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".writing")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(str(tmp), str(path))


def assert_original_provenance(reference):
    manifest_path = reference / "run_manifest.json"
    data_hashes_path = reference / "dataset_hashes.json"
    if not manifest_path.is_file() or not data_hashes_path.is_file():
        raise RuntimeError("Missing original run_manifest.json or dataset_hashes.json")
    manifest = load_json(manifest_path)
    hashes = load_json(data_hashes_path)
    for name in SOURCE_FILES:
        expected = manifest.get("sources", {}).get(name)
        f = HERE / name
        if not expected or not f.is_file() or digest(f) != expected:
            raise RuntimeError("Original scientific source SHA-256 mismatch: " + name)
    arguments = manifest.get("arguments", {})
    expected_models = ",".join(original.MODELS)
    if (arguments.get("models") != expected_models
            or arguments.get("datasets") != "all"
            or arguments.get("seeds") != ",".join(map(str, SEEDS))
            or int(arguments.get("outer_folds", -1)) != 10
            or int(arguments.get("n_bins", -1)) != 5
            or int(arguments.get("max_outer_folds", -1)) != 0):
        raise RuntimeError("The referenced original run is not the agreed five-seed protocol")
    if sorted(hashes) != sorted(original.old.CANONICAL_20_DATASETS):
        raise RuntimeError("Original dataset SHA-256 inventory does not cover the canonical 20")
    return manifest, hashes, digest(manifest_path)


def recorded_folds(reference, dataset, seed, n_rows, y, groups, expected_data_hash, reference_src_sha):
    """Use held-out indices from the actual recorded run, NOT regenerated CV."""
    folder = reference / "folds"
    files = list(folder.glob("%s__nbem_prop__seed%d__fold*.json" % (dataset, seed)))
    if not files:
        raise RuntimeError("Missing original NBEM-prop fold records: %s seed=%d" % (dataset, seed))
    records = {}
    n_planned = None
    seen = np.zeros(n_rows, dtype=np.uint8)
    for f in files:
        r = load_json(f)
        fold = int(r["fold"])
        if fold in records or f.name != ("%s__nbem_prop__seed%d__fold%d.json" % (dataset, seed, fold)):
            raise RuntimeError("Duplicate/misnamed original reference fold: " + str(f))
        if (r["dataset"] != dataset or int(r["seed"]) != seed
                or r["model"] != "nbem_prop"
                or r["source_data_sha256"] != expected_data_hash
                or r["source_code_sha256"] != reference_src_sha):
            raise RuntimeError("Original fold provenance mismatch: " + str(f))
        te = np.asarray(r["test_indices"], dtype=np.int64)
        if (te.ndim != 1 or len(te) != len(set(te.tolist()))
                or np.any(te < 0) or np.any(te >= n_rows)):
            raise RuntimeError("Invalid original held-out indices: " + str(f))
        if not np.array_equal(y[te], np.asarray(r["y_true"], dtype=np.int64)):
            raise RuntimeError("Recorded held-out labels do not match original CSV: " + str(f))
        if int(r["train_count"]) != n_rows - len(te) or int(r["test_count"]) != len(te):
            raise RuntimeError("Recorded reference fold has inconsistent sizes: " + str(f))
        if bool(r["grouped"]) != (groups is not None):
            raise RuntimeError("Group protocol mismatch: " + str(f))
        if groups is not None:
            mask = np.ones(n_rows, dtype=bool); mask[te] = False
            if set(groups[te]) & set(groups[mask]):
                raise RuntimeError("Patient/group leakage in reference outer fold: " + str(f))
        seen[te] += 1
        records[fold] = (r, digest(f))
        n_new = int(r["outer_folds_planned"])
        if n_planned is None:
            n_planned = n_new
        elif n_planned != n_new:
            raise RuntimeError("Inconsistent original fold count")
    if sorted(records) != list(range(1, n_planned + 1)) or not np.all(seen == 1):
        raise RuntimeError("Original reference folds do not partition the dataset exactly once")
    return records


def fit_two_models(df_train, df_test, y_train, target, seed, n_bins=5):
    """Same NBEMPreprocessor as corrected study; no unnecessary MLP fitting."""
    start = time.perf_counter()
    prep = original.old.NBEMPreprocessor(n_bins=n_bins).fit(df_train, target)
    a = prep.transform(df_train)
    b = prep.transform(df_test)
    prep_seconds = time.perf_counter() - start
    out = {}
    specs = [
        (MODELS[0], original.old.WeightedCategoricalNB(random_state=seed), "X_disc"),
        (MODELS[1], original.old.AdaptiveWeightedNBEM(temperature=1.0, lambda_entropy=0.5), "data"),
    ]
    for name, model, mode in specs:
        t = time.perf_counter()
        model.fit(a if mode == "data" else a[mode], y_train)
        fit_seconds = time.perf_counter() - t
        t = time.perf_counter()
        raw = model.predict_proba(b if mode == "data" else b[mode])
        predict_seconds = time.perf_counter() - t
        out[name] = (model, raw, prep_seconds, fit_seconds, predict_seconds)
    return out


def run(args):
    reference = args.reference.resolve()
    data_root = args.data_root.resolve()
    output = args.output.resolve()
    if output == reference or output in reference.parents or reference in output.parents:
        raise RuntimeError("The new output MUST be separate from the original eight-model run")
    old_manifest, hashes, original_manifest_sha = assert_original_provenance(reference)
    full = args.dataset == "all" and args.seed == "all" and args.max_folds == 0
    if full:
        current_versions = {name: __import__(name).__version__ for name in ("numpy", "pandas", "scipy", "sklearn")}
        expected_versions = old_manifest["versions"]
        if platform.python_version() != old_manifest["python"] or any(
                current_versions[name] != expected_versions[name] for name in current_versions):
            raise RuntimeError("Full study requires the original recorded Python/package versions: Python %s, %s; currently Python %s, %s" %
                (old_manifest["python"], expected_versions, platform.python_version(), current_versions))
    if not full and not args.allow_smoke:
        raise RuntimeError("Partial run requires --allow-smoke and a SEPARATE smoke output folder")
    if not full and "SMOKE" not in output.name.upper():
        raise RuntimeError("A partial run MUST use an output folder containing SMOKE")
    files = original.old.find_datasets(data_root, use_canonical_20=True)
    available = {original.old.canonical_dataset_key(f): f for f in files}
    if set(available) != set(hashes):
        raise RuntimeError("Data root must contain the same canonical 20 CSV files as the reference run")
    selected = list(sorted(available)) if args.dataset == "all" else [args.dataset]
    if any(s not in available for s in selected):
        raise RuntimeError("Unknown or missing --dataset")
    selected_seeds = SEEDS if args.seed == "all" else (int(args.seed),)
    if not set(selected_seeds).issubset(SEEDS):
        raise RuntimeError("Seed is not in the original five-seed protocol")

    new_manifest = {
        "research_scope": "standalone_control_additions_to_original_eight_model_five_seed_study",
        "reference_run_manifest_sha256": original_manifest_sha,
        "reference_scientific_source_hashes": old_manifest["sources"],
        "new_runner_sha256": digest(Path(__file__)),
        "model_names": list(MODELS),
        "model_settings": {
            MODELS[0]: "Original WeightedCategoricalNB(alpha=1.0, random_state=outer_seed), X_disc",
            MODELS[1]: "Original AdaptiveWeightedNBEM(temperature=1.0, lambda_entropy=0.5), NBEM data views",
        },
        "outer_split_source": "recorded nbem_prop test_indices for each original dataset/seed/fold",
        "preprocessing": "original NBEMPreprocessor(n_bins=5), fit on outer train only",
        "seeds": list(selected_seeds), "datasets": selected,
        "max_folds": int(args.max_folds), "partial_smoke": not full,
        "reference_dataset_sha256": hashes,
        "python_runtime": platform.python_version(),
        "package_versions": {name: __import__(name).__version__ for name in ("numpy", "pandas", "scipy", "sklearn")},
        "results_not_ready_until_validation": True,
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "run_manifest_additions.json"
    if manifest_path.exists():
        if load_json(manifest_path) != new_manifest:
            raise RuntimeError("Existing additions output was produced by a DIFFERENT code/protocol")
    else:
        atomic_json(manifest_path, new_manifest)

    total = 0
    for dataset in selected:
        path = available[dataset]
        observed_sha = digest(path)
        if observed_sha != hashes[dataset]:
            raise RuntimeError("Original dataset bytes differ: " + dataset)
        config = json.loads((HERE / "dataset_config_v4_bank_corrected_final.json").read_text(encoding="utf-8"))
        prepared = original.old.prepare_dataset(path, config)
        if prepared.key != dataset or prepared.critical_issues:
            raise RuntimeError("CRITICAL dataset audit failed: " + dataset + " " + str(prepared.critical_issues))
        y = LabelEncoder().fit_transform(prepared.df[prepared.target].astype(str))
        classes = np.unique(y)
        for seed in selected_seeds:
            folds = recorded_folds(reference, dataset, seed, len(y), y, prepared.groups,
                                   observed_sha, old_manifest["sources"]["run_repaired.py"])
            chosen = sorted(folds)[:args.max_folds] if args.max_folds else sorted(folds)
            for fold in chosen:
                ref, ref_digest = folds[fold]
                te = np.asarray(ref["test_indices"], dtype=np.int64)
                mask = np.ones(len(y), dtype=bool); mask[te] = False
                tr = np.flatnonzero(mask)
                if len(np.unique(y[tr])) < 2:
                    raise RuntimeError("Outer training set has fewer than two classes")
                paths = {m: output / "folds" / ("%s__%s__seed%d__fold%d.json" % (dataset, m, seed, fold)) for m in MODELS}
                pending = []
                for name in MODELS:
                    dest = paths[name]
                    if not dest.exists():
                        pending.append(name)
                        continue
                    existing = load_json(dest)
                    if (existing.get("reference_record_sha256") != ref_digest
                            or existing.get("new_runner_sha256") != new_manifest["new_runner_sha256"]
                            or existing.get("source_data_sha256") != observed_sha
                            or existing.get("test_indices") != ref["test_indices"]
                            or existing.get("model") != name):
                        raise RuntimeError("Cached fold does not match original provenance: " + str(dest))
                if not pending:
                    continue
                fitted = fit_two_models(prepared.df.iloc[tr], prepared.df.iloc[te],
                                        y[tr], prepared.target, seed)
                for name in pending:
                    model, raw, prep_sec, fit_sec, pred_sec = fitted[name]
                    probs = np.asarray(original.old.align_proba(raw, model.classes_, classes), dtype=float)
                    if (probs.shape != (len(te), len(classes)) or not np.isfinite(probs).all()
                            or (probs < -1e-12).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-6)):
                        raise RuntimeError("Invalid probabilities in " + name)
                    pred = classes[probs.argmax(axis=1)]
                    rec = {
                        "dataset": dataset, "model": name, "seed": int(seed), "fold": int(fold),
                        "cv_protocol": ref["cv_protocol"], "outer_folds_planned": int(ref["outer_folds_planned"]),
                        "partial_smoke": not full, "grouped": prepared.groups is not None,
                        "outer_group_overlap": False if prepared.groups is not None else None,
                        "train_count": int(len(tr)), "test_count": int(len(te)),
                        "class_count": int(len(classes)),
                        "accuracy": float(accuracy_score(y[te], pred)),
                        "f1_weighted": float(f1_score(y[te], pred, average="weighted", zero_division=0)),
                        "f1_macro": float(f1_score(y[te], pred, average="macro", zero_division=0)),
                        **probability_diagnostics(y[te], probs),
                        "preprocessing_seconds": float(prep_sec), "fit_seconds": float(fit_sec),
                        "predict_seconds": float(pred_sec),
                        "test_indices": list(map(int, te)),
                        "y_true": list(map(int, y[te])), "y_pred": list(map(int, pred)),
                        "proba": probs.tolist(),
                        "reference_model": "nbem_prop", "reference_record_sha256": ref_digest,
                        "source_data_sha256": observed_sha,
                        "source_code_sha256": new_manifest["new_runner_sha256"],
                        "reference_source_code_sha256": old_manifest["sources"]["run_repaired.py"],
                        "new_runner_sha256": new_manifest["new_runner_sha256"],
                    }
                    atomic_json(paths[name], rec)
                    total += 1
                    print("DONE", dataset, name, "seed", seed, "fold", fold,
                          "weighted-F1", round(rec["f1_weighted"], 5), flush=True)
    print("ADDITIONAL TWO-MODEL RUN FINISHED; new records written:", total, flush=True)
    print("NEXT: validate_and_analyze_two.py --reference ... --additional ... --data-root ...", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--dataset", default="all")
    p.add_argument("--seed", default="all")
    p.add_argument("--max-folds", type=int, default=0)
    p.add_argument("--allow-smoke", action="store_true")
    args = p.parse_args()
    if args.max_folds < 0:
        p.error("--max-folds must be >=0")
    run(args)


if __name__ == "__main__":
    main()
