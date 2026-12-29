"""Thin bindings for Blood Stats ABI 1. No implicit compilation or fallback."""

import ctypes as ct
from pathlib import Path
import numpy as np

_SLICE = [ct.c_void_p, ct.c_size_t]
_ERRORS = {
    -1: "invalid length or window",
    -2: "nonfinite value or unsupported range",
    -3: "undefined statistic or probability outside domain",
}


def _input(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError("expected a one-dimensional vector")
    return np.require(a, requirements=["C", "A"])


def _slice(a):
    return a.ctypes.data, a.size


class Stats:
    def __init__(self, library):
        lib = ct.CDLL(str(Path(library).resolve()))
        lib.bs_abi_version.argtypes = []
        if lib.bs_abi_version() != 1:
            raise RuntimeError("Blood Stats ABI 1 required")
        lib.blood_last_trap_code.argtypes = []
        for symbol, args in {
            "bs_describe": _SLICE * 2,
            "bs_normal_ppf": _SLICE * 2,
            "bs_pair": _SLICE * 3,
            "tails_select": _SLICE * 2,
            "bs_quantile": _SLICE + [ct.c_double] + _SLICE,
            "bs_rolling": _SLICE + [ct.c_uint32] + _SLICE,
            "variance_fast": _SLICE,
            "bs_normal_cdf": [ct.c_double],
        }.items():
            fn = getattr(lib, symbol)
            fn.argtypes = args
            fn.restype = (
                ct.c_double
                if symbol in ("variance_fast", "bs_normal_cdf")
                else ct.c_int32
            )
        self.lib = lib

    def _call(self, fn, *args):
        result = fn(*args)
        if self.lib.blood_last_trap_code():
            raise RuntimeError("Blood runtime trap")
        return result

    def _output(self, fn, size, *args):
        out = np.empty(size, dtype=np.float64)
        status = self._call(fn, *args, *_slice(out))
        if status != 1:
            raise ValueError(_ERRORS.get(status, "unexpected library status"))
        return out

    def variance(self, x):
        a = _input(x)
        value = self._call(self.lib.variance_fast, *_slice(a))
        if value < 0:
            raise ValueError(_ERRORS[value])
        return value

    def describe(self, x):
        a = _input(x)
        result = self._output(self.lib.bs_describe, 6, *_slice(a))
        return dict(
            zip(("sum", "mean", "min", "max", "variance", "std"), result.tolist())
        )

    def pair(self, x, y):
        a, b = _input(x), _input(y)
        return self._output(self.lib.bs_pair, 2, *_slice(a), *_slice(b))

    def quantile(self, x, p):
        a = _input(x)
        return float(self._output(self.lib.bs_quantile, a.size, *_slice(a), p)[0])

    def tails(self, x):
        a = _input(x)
        return self._output(self.lib.tails_select, a.size, *_slice(a))[:2].copy()

    def rolling(self, x, width):
        a = _input(x)
        if not isinstance(width, (int, np.integer)) or not 2 <= width <= min(
            a.size, 2**32 - 1
        ):
            raise ValueError("invalid window")
        return self._output(
            self.lib.bs_rolling, 2 * (a.size - int(width) + 1), *_slice(a), int(width)
        ).reshape(-1, 2)

    def normal_cdf(self, z):
        return self._call(self.lib.bs_normal_cdf, z)

    def normal_ppf(self, p):
        a = _input(p)
        return self._output(self.lib.bs_normal_ppf, a.size, *_slice(a))
