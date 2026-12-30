"""Check both bindings against independent reference implementations."""

import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import special

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings"))
from blood_stats import Stats  # noqa: E402


def main(root):
    s = Stats(root / ("stats.dylib" if platform.system() == "Darwin" else "stats.so"))
    cases = []

    def check(name, args, expected, rtol=2e-12, atol=1e-14):
        result = getattr(s, name)(*args)
        if isinstance(result, dict):
            result = list(result.values())
        np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol, err_msg=name)
        cases.append(
            {
                "name": name,
                "args": [np.asarray(x).tolist() for x in args],
                "expected": np.asarray(expected).reshape(-1).tolist(),
                "rtol": rtol,
                "atol": atol,
            }
        )

    rng = np.random.default_rng(104)
    for n in (2, 3, 4, 15, 16, 17, 32, 63, 127, 128, 129, 252, 511):
        for a in (
            rng.normal(size=n),
            rng.integers(-5, 5, n).astype(float),
            np.arange(n, dtype=float)[::-1],
        ):
            original = a.copy()
            y = rng.normal(size=n)
            check("variance", [a], np.var(a, ddof=1))
            check("variance_two_pass", [a], np.var(a, ddof=1))
            check(
                "describe",
                [a],
                [
                    math.fsum(a),
                    np.mean(a),
                    min(a),
                    max(a),
                    np.var(a, ddof=1),
                    np.std(a, ddof=1),
                ],
            )
            if np.ptp(a) > 0:
                check("pair", [a, y], [np.cov(a, y)[0, 1], np.corrcoef(a, y)[0, 1]])
            check("tails", [a], np.quantile(a, [0.05, 0.95]), 0, 0)
            check("tails_sort", [a], np.quantile(a, [0.05, 0.95]), 0, 0)
            for p in (0, 0.01, 0.05, 0.25, 0.5, 0.77, 0.95, 0.999, 1):
                check("quantile", [a, p], np.quantile(a, p), 0, 0)
            for w in sorted({2, n, min(7, n), min(30, n)}):
                view = np.lib.stride_tricks.sliding_window_view(a, w)
                check(
                    "rolling",
                    [a, w],
                    np.column_stack([view.mean(axis=1), view.var(axis=1, ddof=1)]),
                )
            np.testing.assert_array_equal(original, a)
    for n in (1, 2, 3, 4, 7, 8, 16, 31, 64, 128, 255, 256):
        x = np.random.default_rng([8127, n]).normal(size=n)
        for q in (0, .01, .05, .1, .25, .4, .5, .6, .75, .9, .95, .99, 1):
            check("quantile", [x, q], np.quantile(x, q), 0, 0)
    check("quantile", [[-1e308, 1e308], 0.5], 0.0, 0, 0)
    for x in (np.array([1e16, 1, -1e16]), np.full(1000, 0.01)):
        assert s.describe(x)["sum"] == math.fsum(x)
    a = 1e12 + rng.normal(0, 0.01, 300)
    for w in (3, 17, 128):
        windows = np.lib.stride_tricks.sliding_window_view(a, w)
        ref = (windows - windows[:, 0, None]).var(axis=1, ddof=1)
        np.testing.assert_allclose(s.rolling(a, w)[:, 1], ref, rtol=1e-11, atol=1e-20)
    p = np.r_[
        np.geomspace(1e-300, 0.1, 5000),
        np.linspace(0.1, 0.99, 5000),
        np.nextafter(0.5, 1.0),
        np.nextafter(1.0, 0.0),
    ]
    check("normal_ppf", [p], special.ndtri(p), rtol=2e-14, atol=1e-15)
    for z in (-35.0, -10.0, -1.0, 0.0, 1.0, 8.0):
        check("normal_cdf", [z], special.ndtr(z), rtol=5e-13, atol=0)
    for name, args in [
        ("variance", [[]]),
        ("variance", [[1.0, np.inf]]),
        ("quantile", [[1.0, 2.0], np.nan]),
        ("normal_ppf", [[0.0]]),
        ("normal_ppf", [[1.0]]),
        ("normal_ppf", [[1e-310]]),
        ("pair", [[1, 1], [1, 2]]),
        ("pair", [[1, 2], [1]]),
        ("describe", [[1.0, np.nan]]),
        ("tails", [[1.0, np.nan]]),
        ("rolling", [[1.0, 2.0], 1]),
        ("rolling", [[1.0, np.inf], 2]),
        ("describe", [np.zeros((2, 2))]),
    ]:
        with np.testing.assert_raises(ValueError):
            getattr(s, name)(*args)
    print(
        f"{len(cases)} native comparisons passed, including {len(p)} inverse CDF inputs",
        flush=True,
    )
    subprocess.run(
        ["node", "tests/check.mjs", str(root / "stats.wasm")],
        input=json.dumps(cases, allow_nan=False),
        text=True,
        check=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "build"))
