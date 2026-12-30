# Blood Stats

[![Check](https://github.com/orloworks/blood-stats/actions/workflows/check.yml/badge.svg)](https://github.com/orloworks/blood-stats/actions/workflows/check.yml)

Descriptive statistics, rolling windows and normal probabilities for contiguous
binary64 data. The [Blood package](stats) needs no system capabilities, foreign
functions or third-party libraries. A separate [bridge](bridge) exports the
same functions to native code and WebAssembly.

Experimental. Blood 0.0.25 and 0.0.26 are the first compatibility targets. Pin
a commit when using this project. The code is designed for finite analytical
data. No financial decision should depend on an unverified pre-alpha build.

## Use from Blood

Install the first tested revision from the directory of a consuming package.

```sh
blood pkg add github:orloworks/blood-stats@e193bd5add3c348d6d51c0eab8211d5b54ab5cc7 --path=stats --name=stats
```

This example uses the package namespace `demo`. Change it to your own
namespace before running `blood test`.

```blood
namespace demo

test "sample variance" {
    assert stats.variance_fast([1.0, 2.0, 3.0]) == 1.0
    let summary: [f64; 6] = [0.0; 6]
    assert stats.describe([1.0, 2.0, 3.0], mut summary) == 1
    assert summary[1] == 2.0
}
```

## Build and verify

Use macOS arm64 or Linux x86-64 with Python 3.13, Node 24+, Clang with
wasm32 support and wasm-ld on PATH. Set BLOOD_WASM_LD to the linker if needed.
The helper installs a checksum-verified compiler under .toolchains and leaves
the user's default alone. An existing absolute BLOOD path works too.

```sh
export BLOOD="$(scripts/compiler.sh 0.0.26)"
scripts/build.sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python tests/check.py
```

The build runs the Blood checks and release tests, then writes the shared
library, generated C header, Wasm module and compiler identity to build/.
The binding checks exercise both targets against NumPy and SciPy including
tiny probabilities, repeated ranks, offset data and invalid inputs.

### Python

```python
from bindings.blood_stats import Stats
import sys
s = Stats("build/stats.dylib" if sys.platform == "darwin" else "build/stats.so")
print(s.describe([1, 2, 3]))
print(s.rolling([1, 2, 3, 4], 3))
```

A one-dimensional, aligned, contiguous NumPy float64 array can be borrowed
directly. Other inputs may allocate. Keep inputs unchanged during each call.

### JavaScript and TypeScript

```js
import { readFileSync } from "node:fs";
import { createStats } from "./bindings/stats.mjs";
const stats = createStats(new WebAssembly.Module(readFileSync("build/stats.wasm")));
console.log(stats.quantile([1, 5, 9, 3], 0.5));
stats.dispose();
```

For Workers import the compiled .wasm asset as a module and pass it to
createStats. A Stats instance owns reusable scratch. Results are copied out
before returning. Prefer Float64Array over number arrays. Calling dispose
releases scratch to the module allocator. Dropping the instance permits its
linear memory to be collected. Type declarations accompany the ES module.

## Numerical contract

| Function | Meaning |
| --- | --- |
| variance_fast | Sample variance with a three-point median anchor, independent accumulators and a centered fallback |
| variance_two_pass | Centered reference path for comparison |
| describe | Compensated total, mean, min, max, sample variance and sample standard deviation |
| quantile | Linear interpolation at (n−1)p for p in [0,1]. Includes the median at 0.5 |
| tails_select, tails_sort | 5th and 95th percentiles using bounded selection or full sorting |
| pair | Sample covariance and Pearson correlation of two equal-length vectors |
| rolling | Mean and sample variance for complete windows in order, including the last one |
| normal_cdf, normal_ppf | Standard normal CDF and batched inverse for 1e−300 ≤ p < 1 |

Sample statistics require two observations. Quantile accepts a singleton.
Paired correlation rejects constant vectors. No function silently discards
missing values. The normal CDF follows IEEE behavior for infinity and NaN.
Rolling results are interleaved pairs in JS, or a two-column array in Python.
The rolling algorithm merges prefix and suffix moments within each block in
linear time, using the output itself for intermediate storage.

**ABI 1.** Check bs_abi_version before dispatch. The generated header defines
pointer sizes and ordering. Input and output buffers must be disjoint.
Output functions return 1 on success, −1 for size, −2 for nonfinite data or
unsupported arithmetic, and −3 for domain errors. Discard output after any
failure. Variance returns a nonnegative result or a negative status. The
normal CDF returns a scalar. Check runtime traps separately. Provide n doubles
of scratch for quantile and tails, six for describe, two for pair, n for
normal_ppf and 2(n−width+1) for rolling. Quantile and tails place results
at the start of scratch.

Rounding can differ from Polars and other libraries that use a particular
reduction order. Cancellation detection is heuristic. Very large or small
magnitudes can overflow or underflow intermediate computations. Extreme
exponents and adversarial inputs have no uniform error guarantee.

## Development

[Blood Analytics Benchmarks](https://github.com/orloworks/blood-analytics-benchmarks)
compares a pinned version of this library with independent references. It can
also test an uncommitted checkout. Include an input that reproduces the issue
and the compiler version with numerical bug reports. See [NOTICE](NOTICE)
for source acknowledgments.

## Bridge coverage and optional scikit-learn support

The build stages a checksum-pinned [Blood Bridge](https://github.com/orloworks/blood-bridge/commit/f80f3f7dc7fe0a953e502faee6e9f314567ab8c9)
runtime in `bindings/_blood_bridge`. The first build downloads the archive.
Later builds reuse it. Set `BLOOD_BRIDGE_SRC` to a local checkout to build
offline. Native callers need the generated header alongside the library.
The existing Stats entry points include both variance and tail algorithms.
The learning entry points are `Learning` in Python and `createLearning` in JS.
The inventory test checks all 14 numerical exports against the C header.

Run the following commands from this checkout after the normal build.
Only the Python integration and its tests require scikit-learn.

```sh
.venv/bin/python -m pip install -r requirements-ml.txt
.venv/bin/python tests/learning.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/bench_learning.py
```

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from blood_sklearn import config_context
from blood_sklearn.preprocessing import StandardScaler

X = np.array([[1., 3.], [2., 7.], [4., 2.]])
model = make_pipeline(StandardScaler(), Ridge()).fit(X, [1., 2., 3.])
with config_context(mode="audit"):
    print(model.predict(X))
```

These imports are selective. Existing sklearn imports and class definitions
stay unchanged. Scikit-learn 1.8.0 owns fitting, incremental training,
parameter validation, cloning and pipeline orchestration. The optional
Python namespace uses Blood for the following operations.

| Module | Classes or functions | Blood work |
| --- | --- | --- |
| `blood_sklearn.preprocessing` | StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler | Transform and inverse transform |
| `blood_sklearn.preprocessing` | Normalizer, Binarizer | Row norms and thresholding |
| `blood_sklearn.linear_model` | LinearRegression, Ridge, Lasso, ElasticNet | Dense prediction, including multiple targets |
| `blood_sklearn.linear_model` | LogisticRegression | Binary and multiclass decision scores used by predict and predict_proba |
| `blood_sklearn.metrics` | mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score | Unweighted, single-output scores for at least two observations |

Use finite C-contiguous NumPy float64 arrays. The default `hybrid` mode sends
unsupported inputs such as sparse matrices, float32, named columns, weights
on metrics and in-place transforms to sklearn. `strict` refuses unsupported
calls. `audit` requires a Blood result and compares it with sklearn.
`sklearn` selects the reference implementation. Use `BLOOD_STATS_LIBRARY`
to select another compiled library with its matching header. A missing
build, ABI error, kernel failure or audit mismatch surfaces as an error.

For Wasm the learning API takes row-major vectors. `affine(x, offset, scale, mode)`
uses one offset and scale per feature. Modes 0, 1 and 2 center then divide,
multiply then shift, and compare against the offset. `normalize(x, width, norm)`
accepts 0, 1 or 2 for L1, L2 or maximum norm. For `linear(x, weights, bias, layout)`
the weights have one row per output and the bias has one element per output.
Pass `{capacity: n, length: n}` for n equal to rows times outputs and check
status 1 before reading values. `regression(actual, predicted)` returns
`mae`, `mse`, `rmse` and `r2`. The Wasm API only supplies kernels.

The tests run scikit-learn's estimator checks for all 11 classes. For Ridge
they select the iterative `lsqr` solver only for the iteration-count check,
which requires an integer. Default dense Ridge returns `n_iter_ = None` in both
implementations. The prediction and pipeline tests cover that default.

The benchmark compares fitted estimators with identical inputs, checks
outputs and writes 15 paired samples per case to `build/learning-timings.json`.
Training is excluded. Benchmark your workload before selecting imports.
A BLAS-backed sklearn prediction can be faster than the Blood loop.
