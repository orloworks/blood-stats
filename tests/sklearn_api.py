"""Check every public path, estimator construction and fallback behavior."""

from importlib import import_module
import inspect
import json
from pathlib import Path
import pickle
import sys
import unittest

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.utils import all_estimators

if "--installed" in sys.argv:
    sys.argv.remove("--installed")
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import blood_sklearn as bs  # noqa: E402

api = json.loads(Path(bs.__file__).with_name("api.json").read_text())
X = np.random.default_rng(61).normal(size=(60, 4))
Y = (X[:, 0] > X[:, 1]).astype(int)


def lookup(root, path):
    module, _, name = path.rpartition(".")
    return getattr(import_module(f"{root}.{module}" if module else root), name)


def required_args(cls):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    model = Ridge() if "Regressor" in cls.__name__ else LogisticRegression()
    options = {
        "dictionary": np.eye(4),
        "estimator": model,
        "estimators": [("model", model)],
        "steps": [("model", model)],
        "transformers": [("scale", StandardScaler(), [0, 1])],
        "transformer_list": [("scale", StandardScaler())],
        "param_grid": {"C": [1.0]},
        "param_distributions": {"C": [1.0]},
    }
    return {
        name: options[name]
        for name, p in inspect.signature(cls).parameters.items()
        if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }


class PublicAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Experimental imports are intentionally opt-in, just as in sklearn.
        cls.stable = dict(all_estimators())
        if len(cls.stable) != 208:
            raise AssertionError("Run this inventory in a fresh Python process")
        for path in ("impute.IterativeImputer", "model_selection.HalvingGridSearchCV"):
            with np.testing.assert_raises(ImportError):
                lookup("blood_sklearn", path)
        import_module("blood_sklearn.experimental.enable_iterative_imputer")
        import_module("blood_sklearn.experimental.enable_halving_search_cv")

    def test_public_names(self):
        self.assertEqual(sklearn.__version__, api["version"])
        self.assertEqual(bs.__version__, sklearn.__version__)
        inventory = bs.coverage()
        self.assertEqual(
            set(inventory), set(api["documented"] + api["additional_exports"])
        )
        self.assertEqual(len(api["documented"]), 573)
        self.assertEqual(sum(v != "sklearn" for v in inventory.values()), 15)
        estimators = dict(all_estimators())
        self.assertEqual(len(estimators), 211)
        count = 0
        for path in inventory:
            with self.subTest(path=path):
                actual = lookup("blood_sklearn", path)
                expected = lookup("sklearn", path)
                if inspect.ismodule(expected):
                    self.assertTrue(inspect.ismodule(actual))
                    continue
                if inspect.isclass(expected):
                    self.assertTrue(issubclass(actual, expected))
                if callable(expected):
                    try:
                        sig = inspect.signature(expected)
                    except (ValueError, TypeError):
                        self.assertIs(actual, expected)
                    else:
                        candidate = inspect.signature(actual)
                        if path == "config_context":
                            candidate = candidate.replace(
                                parameters=[
                                    p
                                    for k, p in candidate.parameters.items()
                                    if k not in {"mode", "on_fallback"}
                                ]
                            )
                        # Some sklearn defaults are NaNs or NumPy arrays.
                        self.assertEqual(str(candidate), str(sig))
                name = path.rsplit(".", 1)[-1]
                if estimators.get(name) is expected:
                    instance = actual(**required_args(expected))
                    duplicate = pickle.loads(pickle.dumps(clone(instance)))
                    self.assertIs(type(duplicate), actual)
                    self.assertEqual(
                        set(duplicate.get_params(deep=False)),
                        set(instance.get_params(deep=False)),
                    )
                    del estimators[name]
                    count += 1
        self.assertFalse(estimators, estimators)
        print(
            len(inventory),
            "API paths and",
            count,
            "estimator constructors, clones and pickle round trips checked",
        )

    def test_modules_and_exports(self):
        for path in ["", *api["modules"]]:
            suffix = "." + path if path else ""
            with self.subTest(module=path):
                original = import_module("sklearn" + suffix)
                adapter = import_module("blood_sklearn" + suffix)
                for name in getattr(original, "__all__", ()):
                    self.assertIn(name, dir(adapter))
                    self.assertTrue(hasattr(adapter, name))
                    self.assertIn((path + "." if path else "") + name, bs.coverage())

    def test_public_imports(self):
        for module in ("", ".svm", ".metrics", ".linear_model", ".preprocessing"):
            namespace = {}
            exec(f"from blood_sklearn{module} import *", namespace)
            self.assertTrue(
                set(import_module("sklearn" + module).__all__).issubset(namespace)
            )
        self.assertIsNot(
            bs.ensemble.RandomForestClassifier, sklearn.ensemble.RandomForestClassifier
        )
        with bs.config_context(mode="strict"):
            self.assertEqual(sklearn.metrics.accuracy_score(Y, Y), 1.0)

    def test_mixed_pipeline(self):
        from blood_sklearn.decomposition import PCA
        from blood_sklearn.ensemble import RandomForestClassifier
        from blood_sklearn.pipeline import make_pipeline
        from blood_sklearn.preprocessing import StandardScaler
        from sklearn import decomposition, ensemble, preprocessing

        params = dict(n_estimators=9, random_state=19)
        events = []
        model = make_pipeline(
            StandardScaler(), PCA(n_components=2), RandomForestClassifier(**params)
        )
        reference = make_pipeline(
            preprocessing.StandardScaler(),
            decomposition.PCA(n_components=2),
            ensemble.RandomForestClassifier(**params),
        )
        with bs.config_context(on_fallback=events.append):
            model.fit(X, Y)
            prediction = model.predict_proba(X)
        np.testing.assert_allclose(prediction, reference.fit(X, Y).predict_proba(X))
        self.assertIn("decomposition.PCA.fit_transform", events)
        self.assertIn("ensemble.RandomForestClassifier.predict_proba", events)
        self.assertNotIn("StandardScaler", events)
        with bs.config_context(mode="strict"), self.assertRaises(bs.Unsupported):
            model.predict(X)

    def test_strict_imports_and_context(self):
        from blood_sklearn.cluster import KMeans
        from blood_sklearn.metrics import accuracy_score
        from blood_sklearn.metrics.pairwise import euclidean_distances
        from blood_sklearn.preprocessing import StandardScaler
        from blood_sklearn.svm import SVC
        from blood_sklearn.utils.extmath import safe_sparse_dot

        self.assertFalse(hasattr(SVC(), "predict_proba"))
        self.assertTrue(hasattr(SVC(probability=True), "predict_proba"))
        self.assertIs(pickle.loads(pickle.dumps(accuracy_score)), accuracy_score)
        original = sklearn.get_config()
        model = KMeans(n_clusters=2, n_init=1, random_state=8).fit(X)
        bound = pickle.loads(pickle.dumps(model.predict))
        self.assertTrue(inspect.ismethod(bound))
        np.testing.assert_array_equal(bound(X), model.predict(X))
        conditional = pickle.loads(pickle.dumps(SVC(probability=True).predict_proba))
        self.assertTrue(inspect.ismethod(conditional))
        with bs.config_context(mode="strict", working_memory=13):
            self.assertEqual(bs.get_config()["working_memory"], 13)
            with bs.config_context(assume_finite=True):
                for call in (
                    lambda: bound(X),
                    lambda: conditional(X),
                    lambda: safe_sparse_dot(X.T, X),
                    lambda: model.predict(X),
                    lambda: KMeans().fit(X),
                    lambda: accuracy_score(Y, Y),
                    lambda: euclidean_distances(X),
                ):
                    with self.assertRaises(bs.Unsupported):
                        call()
            with bs.config_context(mode="sklearn"):
                self.assertEqual(accuracy_score(Y, Y), 1.0)
        self.assertEqual(sklearn.get_config(), original)
        calls = []
        with bs.config_context(on_fallback=calls.append):
            StandardScaler().fit_transform(X.astype("f"))
            self.assertEqual(accuracy_score(Y, Y), 1)
        self.assertEqual(calls, ["StandardScaler", "metrics.accuracy_score"])
        np.testing.assert_allclose(
            euclidean_distances(X), sklearn.metrics.pairwise.euclidean_distances(X)
        )

    def test_delegated_estimators(self):
        # Exercise several families with real data, beyond constructors and imports.
        for path, params in [
            ("svm.SVC", {"probability": True}),
            ("neighbors.KNeighborsClassifier", {}),
            ("tree.DecisionTreeClassifier", {"random_state": 12}),
            ("naive_bayes.GaussianNB", {}),
            ("ensemble.HistGradientBoostingClassifier", {"max_iter": 4}),
            ("discriminant_analysis.LinearDiscriminantAnalysis", {}),
            ("neural_network.MLPClassifier", {"random_state": 14, "solver": "lbfgs"}),
            ("linear_model.SGDClassifier", {"random_state": 17}),
        ]:
            with self.subTest(path=path):
                events = []
                reference = lookup("sklearn", path)(**params).fit(X, Y)
                with bs.config_context(on_fallback=events.append):
                    est = lookup("blood_sklearn", path)(**params).fit(X, Y)
                    self.assertIn(path + ".fit", events)
                    fitted = pickle.loads(pickle.dumps(est))
                    np.testing.assert_array_equal(
                        fitted.predict(X), reference.predict(X)
                    )
                    self.assertIn(path + ".predict", events)

    def test_real_kernels(self):
        from blood_sklearn.linear_model import Ridge
        from blood_sklearn.preprocessing import StandardScaler
        from blood_sklearn.metrics import mean_squared_error

        with bs.config_context(mode="audit"):
            samples = StandardScaler().fit_transform(X)
            actual = Y.astype(float)
            predictions = Ridge().fit(samples, actual).predict(samples)
            self.assertGreater(mean_squared_error(actual, predictions), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2, warnings="default")
