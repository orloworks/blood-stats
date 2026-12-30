"""Exercise every packaged export through ctypes and both Blood Bridge adapters."""

import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import ndtr, ndtri

from blood_sklearn.kernels import Stats, Learning, library_path


def cases():
    x, y = [1.0, 2.0, 3.0, 4.0], [4.0, 1.0, 5.0, 2.0]
    p = [0.1, 0.3, 0.5, 0.75]
    v = np.var(x, ddof=1)
    diff = np.subtract(x, y)
    return {
        "variance": ([x], v),
        "variance_two_pass": ([x], v),
        "describe": ([x], [10, 2.5, 1, 4, v, np.sqrt(v)]),
        "pair": ([x, y], [np.cov(x, y)[0, 1], np.corrcoef(x, y)[0, 1]]),
        "quantile": ([x, 0.25], 1.75),
        "tails": ([x], [1.15, 3.85]),
        "tails_sort": ([x], [1.15, 3.85]),
        "rolling": ([x, 2], [1.5, 0.5, 2.5, 0.5, 3.5, 0.5]),
        "normal_ppf": ([p], ndtri(p)),
        "normal_cdf": ([0.25], ndtr(0.25)),
        "affine": ([x, [1.0, 2.0], [2.0, 1.0], 0], [0.0, 0.0, 1.0, 2.0]),
        "normalize": ([x, 2, 1], [1 / np.sqrt(5), 2 / np.sqrt(5), 0.6, 0.8]),
        "linear": ([x, [1.0, 2.0], [0.25]], [5.25, 11.25]),
        "regression": (
            [x, y],
            [
                np.mean(abs(diff)),
                np.mean(diff**2),
                np.sqrt(np.mean(diff**2)),
                1 - (diff @ diff) / (3 * v),
            ],
        ),
    }


def direct(lib, symbol, args, capacity, count):
    # Use the ctypes signatures checked against stats.h, bypassing bridge dispatch.
    buffers = []
    params = []
    for arg in args:
        if isinstance(arg, list):
            buf = np.array(arg, dtype=np.float64)
            buffers.append(buf)
            params.extend([buf.ctypes.data, buf.size])
        else:
            params.append(arg)
    fn = getattr(lib, symbol)
    if not capacity:
        result = [fn(*params)]
    else:
        out = np.empty(capacity)
        status = fn(*params, out.ctypes.data, capacity)
        assert status == 1, (symbol, status)
        result = out[:count]
    assert lib.blood_last_trap_code() == 0
    return result


def main():
    path = library_path()
    assert path.resolve().is_relative_to(Path.cwd() / "site"), path
    vectors = cases()
    checks = []
    for cls in (Stats, Learning):
        bridge = cls(path)
        for name, op in cls._contract["methods"].items():
            args, reference = vectors.pop(name)
            expected = np.asarray(reference).reshape(-1).tolist()
            count = len(expected)
            capacity = count
            layout = []
            if op.get("scratch"):
                capacity = len(args[0])
            elif op["result"] in ("nonnegative", "f64"):
                capacity = 0
            elif op["result"] == "buffer":
                layout = [dict(length=count, capacity=count)]
            symbol = op["symbol"]
            raw = direct(bridge.library, symbol, args, capacity, count)
            wrapped = getattr(bridge, name)(*args, *layout)
            if layout:
                assert wrapped["status"] == 1
                wrapped = wrapped["values"]
            if isinstance(wrapped, dict):
                wrapped = list(wrapped.values())
            for actual in (raw, wrapped):
                np.testing.assert_allclose(
                    np.ravel(actual), expected, rtol=1e-12, atol=1e-14, err_msg=symbol
                )
            checks.append(
                dict(
                    group=cls.__name__,
                    name=name,
                    symbol=symbol,
                    args=args,
                    layout=layout,
                    capacity=capacity,
                    expected=expected,
                )
            )
    assert not vectors and len(checks) == 14
    print(
        len(checks),
        "installed native exports passed direct and Python bridge checks",
        flush=True,
    )
    subprocess.run(
        ["node", "connectors.mjs"], input=json.dumps(checks), text=True, check=True
    )


if __name__ == "__main__":
    main()
