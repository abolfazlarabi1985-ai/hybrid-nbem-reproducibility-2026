"""Structural and model-equivalence tests; synthetic fixtures are NOT article results."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from run_two_standalone import (fit_two_models, recorded_folds, MODELS, digest)
from validate_and_analyze_two import check_metrics, holm, pair_rows
import run_repaired as original
from repaired_models import probability_diagnostics
from sklearn.metrics import accuracy_score, f1_score


class TestTwoStandalone(unittest.TestCase):
    @staticmethod
    def fixture():
        n = 54
        x = pd.DataFrame({
            "num": [float((i * 7) % 19) for i in range(n)],
            "cat": ["red" if i % 3 == 0 else "blue" if i % 3 == 1 else "green" for i in range(n)],
            "target": ["yes" if i % 3 == 0 else "no" for i in range(n)]
        })
        return x, np.array([1 if v == "yes" else 0 for v in x["target"]], dtype=int)

    def test_models_are_original_estimators_and_same_preprocessed_inputs(self):
        x, y = self.fixture()
        output = fit_two_models(x.iloc[:42], x.iloc[42:], y[:42], "target", 13)
        pp = original.old.NBEMPreprocessor(n_bins=5).fit(x.iloc[:42], "target")
        train = pp.transform(x.iloc[:42])
        test = pp.transform(x.iloc[42:])
        w = original.old.WeightedCategoricalNB(random_state=13).fit(train["X_disc"], y[:42])
        a = original.old.AdaptiveWeightedNBEM(temperature=1.0, lambda_entropy=0.5).fit(train, y[:42])
        np.testing.assert_allclose(output[MODELS[0]][1], w.predict_proba(test["X_disc"]), atol=1e-12)
        np.testing.assert_allclose(output[MODELS[1]][1], a.predict_proba(test), atol=1e-12)
        self.assertEqual(set(output), set(MODELS))

    def test_recorded_fold_partition_and_group_isolation(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "source"; folds = root / "folds"; folds.mkdir(parents=True)
            y = np.array([0, 1, 0, 1, 0, 1]); groups = np.array([1, 1, 2, 2, 3, 3])
            for n, indices in [(1, [0, 1]), (2, [2, 3]), (3, [4, 5])]:
                r = {"dataset": "toy", "model": "nbem_prop", "seed": 13, "fold": n,
                     "source_data_sha256": "DATA", "source_code_sha256": "CODE",
                     "test_indices": indices, "y_true": list(map(int, y[indices])),
                     "train_count": 4, "test_count": 2, "grouped": True,
                     "cv_protocol": "GroupKFold_3", "outer_folds_planned": 3}
                (folds / ("toy__nbem_prop__seed13__fold%d.json" % n)).write_text(json.dumps(r))
            result = recorded_folds(root, "toy", 13, 6, y, groups, "DATA", "CODE")
            self.assertEqual(len(result), 3)
            # Deliberately break a held-out label; validation MUST reject it.
            target = folds / "toy__nbem_prop__seed13__fold1.json"
            bad = json.loads(target.read_text()); bad["y_true"][0] = 1
            target.write_text(json.dumps(bad))
            with self.assertRaises(RuntimeError):
                recorded_folds(root, "toy", 13, 6, y, groups, "DATA", "CODE")

    def test_metric_corruption_is_rejected(self):
        yt = np.array([0, 1, 1, 0]); proba = np.array([[.9, .1], [.2, .8], [.3, .7], [.8, .2]])
        yp = proba.argmax(axis=1)
        record = {"y_true": yt.tolist(), "y_pred": yp.tolist(), "proba": proba.tolist(),
                  "class_count": 2, "accuracy": float(accuracy_score(yt, yp)),
                  "f1_weighted": float(f1_score(yt, yp, average="weighted")),
                  "f1_macro": float(f1_score(yt, yp, average="macro")),
                  **probability_diagnostics(yt, proba)}
        self.assertEqual(len(check_metrics(record)), 6)
        record["f1_macro"] -= .02
        with self.assertRaises(RuntimeError):
            check_metrics(record)

    def test_holm_and_twenty_paired_dataset_requirement(self):
        np.testing.assert_allclose(holm([.01, .03, .06]), [.03, .06, .06])
        rows = [{"dataset": "ds%d" % i, "model": m, "f1_weighted": .6 + .001 * i + bump,
                 "f1_macro": .5 + .001 * i + bump}
                for i in range(20) for m, bump in [("a", .02), ("b", 0.0)]]
        df = pair_rows(pd.DataFrame(rows), [("a", "b")])
        self.assertEqual(len(df), 2)
        self.assertTrue((df["mean_delta_a_minus_b"] > .019).all())
        with self.assertRaises(RuntimeError):
            pair_rows(pd.DataFrame(rows).query('dataset != "ds19"'), [("a", "b")])


if __name__ == "__main__":
    unittest.main()
