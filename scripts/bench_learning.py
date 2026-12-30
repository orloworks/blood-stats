"""Paired end-to-end timings. Excludes training, construction and one-time imports."""

import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
import sklearn
from sklearn import linear_model, metrics, preprocessing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blood_sklearn import config_context  # noqa: E402
from blood_sklearn import preprocessing as pp, linear_model as lm, metrics as bm  # noqa: E402


def measure(name, original, candidate, x, repeats):
    calls = {"sklearn": original, "bridge": candidate}
    samples = {key: [] for key in calls}
    expected = original(x)
    np.testing.assert_allclose(candidate(x), expected, atol=1e-12, rtol=1e-9)
    for i in range(18):
        for key in list(calls)[:: (-1 if i % 2 else 1)]:
            func = calls[key]
            start = perf_counter_ns()
            for _ in range(repeats):
                actual = func(x)
            elapsed = (perf_counter_ns() - start) / repeats / 1000
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-9)
            if i >= 3:
                samples[key].append(elapsed)
    times = {key: median(v) for key, v in samples.items()}
    print(len(x), name, times)
    return dict(
        n=len(x), method=name, reps=repeats, median_us=times, samples_us=samples
    )


def main():
    results = []
    rng = np.random.default_rng(35)
    with config_context(mode="strict"):
        for n, repeats in [(252, 120), (2520, 30), (100000, 3)]:
            x = rng.standard_normal((n, 8))
            y = rng.standard_normal(n)
            pred = rng.standard_normal(n)
            for name, base, new, method in [
                (
                    "StandardScaler",
                    preprocessing.StandardScaler,
                    pp.StandardScaler,
                    "transform",
                ),
                ("Normalizer", preprocessing.Normalizer, pp.Normalizer, "transform"),
                ("Ridge", linear_model.Ridge, lm.Ridge, "predict"),
            ]:
                orig = getattr(base().fit(x, y), method)
                backend = getattr(new().fit(x, y), method)
                results.append(measure(name, orig, backend, x, repeats))
            results.append(
                measure(
                    "MSE",
                    lambda a: metrics.mean_squared_error(a, pred),
                    lambda a: bm.mean_squared_error(a, pred),
                    y,
                    repeats,
                )
            )
    Path("build/learning-timings.json").write_text(
        json.dumps(
            {"sklearn": sklearn.__version__, "features": 8, "results": results},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
