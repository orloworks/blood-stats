"""Check Python estimators and Wasm kernels against installed sklearn."""

import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse
from sklearn import preprocessing as sp, metrics as sm, linear_model as sl
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.utils.estimator_checks import estimator_checks_generator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bindings.blood_stats import Stats, Learning  # noqa: E402
from blood_sklearn import Unsupported, Mismatch, config_context  # noqa: E402
from blood_sklearn import linear_model as lm, preprocessing as pp, metrics  # noqa: E402

root = Path(os.environ.get("OUT", "build")).resolve()
os.environ["BLOOD_STATS_LIBRARY"] = str(
    root / ("stats.dylib" if sys.platform == "darwin" else "stats.so")
)
rng = np.random.default_rng(79)
X = rng.normal(size=(101, 7))
X[:, 1] = 1
X[0, :] = 0
y = rng.normal(size=101)
Y = rng.normal(size=(101, 3))


class Compatibility(unittest.TestCase):
    def test_exports(self):
        header = (root / "stats.h").read_text()
        symbols = set(re.findall(r"^extern (?:int32_t|double) (\w+)\(", header, re.M))
        expected = {
            op["symbol"]
            for cls in (Stats, Learning)
            for op in cls._contract["methods"].values()
        }
        self.assertEqual(
            {s for s in symbols if not s.startswith("blood_")},
            expected | {"bs_abi_version"},
        )

    def test_preprocessing(self):
        cases = [
            ("StandardScaler", {}),
            ("StandardScaler", dict(with_mean=False)),
            ("StandardScaler", dict(with_std=False)),
            ("StandardScaler", dict(with_std=False, with_mean=False)),
            ("MaxAbsScaler", {}),
            ("MinMaxScaler", dict(feature_range=(-3, 4), clip=True)),
            ("RobustScaler", dict(unit_variance=True)),
            ("RobustScaler", dict(with_centering=False)),
            ("RobustScaler", dict(with_scaling=False)),
            ("Normalizer", dict(norm="l1")),
            ("Normalizer", dict(norm="l2")),
            ("Normalizer", dict(norm="max")),
            ("Binarizer", dict(threshold=0.3)),
        ]
        original = X.copy()
        for name, params in cases:
            with self.subTest(name=name, params=params), config_context(mode="audit"):
                est = getattr(pp, name)(**params)
                oracle = getattr(sp, name)(**params)
                self.assertEqual(clone(est).get_params(), oracle.get_params())
                transformed = est.fit_transform(X)
                np.testing.assert_allclose(
                    transformed, oracle.fit_transform(X), atol=1e-12
                )
                est.transform(X * 10)
                if hasattr(est, "inverse_transform"):
                    np.testing.assert_allclose(
                        est.inverse_transform(transformed), X, atol=1e-12
                    )
        np.testing.assert_equal(X, original)

    def test_fit_and_predict(self):
        for name in ("LinearRegression", "Ridge", "Lasso", "ElasticNet"):
            for target in (y, Y):
                with (
                    self.subTest(name=name, shape=target.shape),
                    config_context(mode="audit"),
                ):
                    est = getattr(lm, name)(fit_intercept=False).fit(X, target)
                    expected = (
                        getattr(sl, name)(fit_intercept=False).fit(X, target).predict(X)
                    )
                    np.testing.assert_allclose(est.predict(X), expected, atol=1e-12)
        for target in (y > 0, np.arange(len(y)) % 3):
            with config_context(mode="audit"):
                classifier = lm.LogisticRegression().fit(X, target)
                oracle = sl.LogisticRegression().fit(X, target)
                np.testing.assert_equal(classifier.predict(X), oracle.predict(X))
                np.testing.assert_allclose(
                    classifier.predict_proba(X), oracle.predict_proba(X)
                )

    def test_estimator_protocol(self):
        # The generic n_iter_ check expects an iterative solver. Both upstream
        # and adapted Ridge return None with the default dense direct solver.
        self.assertEqual(lm.Ridge().fit(X, y).n_iter_, sl.Ridge().fit(X, y).n_iter_)
        for estimator in (
            pp.StandardScaler(),
            pp.MinMaxScaler(),
            pp.RobustScaler(),
            pp.MaxAbsScaler(),
            pp.Normalizer(),
            pp.Binarizer(),
            lm.LinearRegression(),
            lm.Ridge(),
            lm.Lasso(),
            lm.ElasticNet(),
            lm.LogisticRegression(max_iter=500),
        ):
            passed = skipped = 0
            for instance, check in estimator_checks_generator(estimator):
                name = getattr(check, "func", check).__name__
                with self.subTest(estimator=type(estimator).__name__, check=name):
                    if (
                        isinstance(instance, lm.Ridge)
                        and name == "check_non_transformer_estimators_n_iter"
                    ):
                        instance = clone(instance).set_params(solver="lsqr")
                    try:
                        check(instance)
                    except unittest.SkipTest:
                        skipped += 1
                        continue
                    passed += 1
            print(
                type(estimator).__name__,
                passed,
                "estimator checks passed,",
                skipped,
                "skipped",
            )

    def test_pipeline(self):
        with config_context(mode="strict"):
            pipe = make_pipeline(pp.StandardScaler(), lm.Ridge())
            model = GridSearchCV(
                pipe, dict(ridge__alpha=[0.1, 1.0]), cv=3, error_score="raise"
            ).fit(X, y)
            actual = model.predict(X)
        expected = (
            make_pipeline(
                sp.StandardScaler(), sl.Ridge(alpha=model.best_params_["ridge__alpha"])
            )
            .fit(X, y)
            .predict(X)
        )
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        est = pp.StandardScaler().partial_fit(X[:50]).partial_fit(X[50:])
        with config_context(mode="audit"):
            est.transform(X)

    def test_metrics(self):
        for name in (
            "mean_absolute_error",
            "mean_squared_error",
            "root_mean_squared_error",
            "r2_score",
        ):
            fn, ref = getattr(metrics, name), getattr(sm, name)
            self.assertEqual(inspect.signature(fn), inspect.signature(ref))
            with config_context(mode="audit"):
                for a, b in [(y, y * 2), (np.ones_like(y), y), (y, y)]:
                    self.assertAlmostEqual(fn(a, b), ref(a, b))
            self.assertAlmostEqual(
                fn(y, y * 2, sample_weight=abs(y)), ref(y, y * 2, sample_weight=abs(y))
            )
            np.testing.assert_allclose(
                fn(Y, Y * 2, multioutput="raw_values"),
                ref(Y, Y * 2, multioutput="raw_values"),
            )

    def test_fallback_and_exceptions(self):
        scaler = pp.StandardScaler(with_mean=False).fit(X)
        for data in [
            X.astype("f"),
            np.asfortranarray(X),
            X.tolist(),
            X[::2],
            X * np.nan,
        ]:
            with config_context(mode="strict"), self.assertRaises(Unsupported):
                scaler.transform(data)
            result = scaler.transform(data)
            expected = sp.StandardScaler(with_mean=False).fit(X).transform(data)
            self.assertEqual(result.dtype, expected.dtype)
            np.testing.assert_allclose(result, expected)
        self.assertTrue(sparse.issparse(scaler.transform(sparse.csr_matrix(X))))
        configured = pp.StandardScaler().set_output(transform="pandas").fit(X)
        with config_context(mode="strict"), self.assertRaises(Unsupported):
            configured.transform(X)
        data = X.copy()
        self.assertIs(scaler.transform(data, copy=False), data)
        with self.assertRaises(NotFittedError):
            pp.StandardScaler().transform(X)
        with self.assertRaises(ValueError):
            scaler.transform(X[:, :2].copy())
        with patch.object(Learning, "affine", side_effect=RuntimeError("trap")):
            with self.assertRaisesRegex(RuntimeError, "trap"):
                scaler.transform(X)
            with config_context(mode="sklearn"):
                scaler.transform(X)
        with (
            patch.object(Learning, "affine", return_value=np.zeros(X.size)),
            config_context(mode="audit"),
            self.assertRaises(Mismatch),
        ):
            scaler.transform(X)

    def test_wasm(self):
        cases = []

        def add(name, args, expected):
            cases.append(
                dict(
                    method=name,
                    args=args,
                    expected=np.asarray(expected).ravel().tolist(),
                )
            )

        for rows in (2, 7, 101):
            a = X[:rows].copy()
            a[0, 0] = 1e-20
            x = a.ravel().tolist()
            s = sp.StandardScaler().fit(a)
            add("affine", [x, s.mean_.tolist(), s.scale_.tolist(), 0], s.transform(a))
            add(
                "affine",
                [x, s.mean_.tolist(), s.scale_.tolist(), 1],
                s.inverse_transform(a),
            )
            add("affine", [x, [0] * 7, [1] * 7, 2], sp.binarize(a))
            for code, norm in enumerate(("l1", "l2", "max")):
                add("normalize", [x, 7, code], sp.normalize(a, norm=norm))
            model = sl.Ridge().fit(X, Y)
            n = rows * 3
            add(
                "linear",
                [
                    x,
                    model.coef_.ravel().tolist(),
                    model.intercept_.tolist(),
                    dict(capacity=n, length=n),
                ],
                model.predict(a),
            )
            b = y[:rows]
            add(
                "regression",
                [b.tolist(), (b + 1).tolist()],
                [
                    fn(b, b + 1)
                    for fn in (
                        sm.mean_absolute_error,
                        sm.mean_squared_error,
                        sm.root_mean_squared_error,
                        sm.r2_score,
                    )
                ],
            )
        subprocess.run(
            ["node", "tests/learning.mjs", str(root / "stats.wasm")],
            input=json.dumps(cases, allow_nan=False),
            text=True,
            check=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
