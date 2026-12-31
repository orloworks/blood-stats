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

## Scikit-learn 1.8.0 compatibility

Use `blood_sklearn` in place of `sklearn` in Python imports. Both namespaces
can coexist. The [inventory](blood_sklearn/api.json) covers 573 entries from
the [1.8 API reference](https://scikit-learn.org/1.8/api/index.html) and
96 additional public exports, including modules. The tests resolve all 669
paths and check callable signatures where available. They construct, clone and
pickle 208 stable estimators and three experimental ones. Follow the upstream
opt-in imports for IterativeImputer and the two halving search estimators.

```python
import numpy as np
import blood_sklearn as bs
from blood_sklearn.pipeline import make_pipeline
from blood_sklearn.linear_model import Ridge
from blood_sklearn.preprocessing import StandardScaler
from blood_sklearn.metrics import accuracy_score

X = np.array([[1., 3.], [2., 7.], [4., 2.]])
model = make_pipeline(StandardScaler(), Ridge()).fit(X, [1., 2., 3.])
with bs.config_context(mode="audit"):
    print(model.predict(X))
print(bs.coverage()["linear_model.Ridge"])  # linear
print(bs.coverage()["metrics.accuracy_score"])  # sklearn
with bs.config_context(on_fallback=print):
    accuracy_score([1, 0], [1, 1])  # reports metrics.accuracy_score
```

### Which calls use Blood?

`coverage()` maps each public path to its eligible kernel or `"sklearn"`.
Eleven classes and four metric functions use four Blood kernels. Fitting,
incremental training, parameter validation, cloning, model selection, data
loading and pipeline orchestration remain in scikit-learn. The other 654
paths delegate to scikit-learn, including APIs for which there is no numerical
kernel. Standalone Wasm exposes the kernels only.

| Module | Classes or functions | Blood work |
| --- | --- | --- |
| `blood_sklearn.preprocessing` | StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler | Transform and inverse transform |
| `blood_sklearn.preprocessing` | Normalizer, Binarizer | Row norms and thresholding |
| `blood_sklearn.linear_model` | LinearRegression, Ridge, Lasso, ElasticNet | Dense prediction, including multiple targets |
| `blood_sklearn.linear_model` | LogisticRegression | Binary and multiclass decision scores used by predict and predict_proba |
| `blood_sklearn.metrics` | mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score | Unweighted, single-output scores for at least two observations |

Use finite C-contiguous NumPy float64 arrays. The default `hybrid` mode sends
unsupported inputs such as sparse matrices, float32, named columns, weights
on metrics and in-place transforms to sklearn. Set `on_fallback` to a callback
to observe these decisions and calls to delegated estimator methods and
numerical functions. Nested methods can produce several events. `strict`
raises `Unsupported` for guarded calls that need sklearn. `audit` also requires a
Blood result and compares it with sklearn. `sklearn` selects the reference
implementation. A missing build, ABI error, kernel failure or audit mismatch
surfaces as an error.

These controls apply to numerical calls made through this namespace in the
current execution context. They leave the host operations listed above,
base classes, inspection of estimator metadata, displays and ordinary sklearn
imports alone. Use `coverage()` for the complete inventory. Worker processes
need their own configuration.

### Build, test and install

Run from this checkout after the normal build. The Python integration needs
scikit-learn. Packaging also needs npm and TypeScript 5.9 (`tsc` on PATH).

```sh
source .venv/bin/activate
python -m pip install -r requirements-ml.txt
python tests/learning.py
python tests/sklearn_api.py
scripts/package.sh
```

The package check installs both archives into a temporary directory,
repeats the Python API tests, type-checks the JS bindings, then exercises
all 14 exports through direct native calls, Python, direct Wasm and JS.
CI retains the verified packages for each compiler. Use the wheel on the
platform where it was built. The Wasm package works independently of Python.

```sh
python -m pip install build/packages/blood_sklearn-*.whl
npm install ./build/packages/orloworks-blood-stats-*.tgz
```

The wheel includes the library, matching C header and Python Blood Bridge
bindings. From outside the checkout, import `Stats`, `Learning` and
`library_path` from `blood_sklearn.kernels` and use `Stats(library_path())`
or `Learning(library_path())`. Set `BLOOD_STATS_LIBRARY` to use another
trusted build with its matching header. The npm package exports `createStats`
and `createLearning` from `@orloworks/blood-stats`. Load the Wasm bytes from
`@orloworks/blood-stats/wasm` and pass a compiled `WebAssembly.Module` to either
factory.

To compare the inventory with the official documentation and pinned sklearn
wheel, run `python scripts/sklearn_inventory.py --check`. Add `--html PATH`
to use a saved API index offline. Run without `--check` to regenerate the
inventory when reviewing an upstream change.

### Connectors and numerical tests

The build verifies the pinned [Blood Bridge](https://github.com/orloworks/blood-bridge)
generator in `vendor/` and discovers both interfaces in
[`bridge/exports.blood`](bridge/exports.blood). Each `/// @bridge` comment
names the interface and any output layout or host aliases. Both interfaces
share the ABI version probe. The build checks native and Wasm headers before
generating Python and typed JS bindings in `bindings/_blood_bridge`.
Set `BLOOD_BRIDGE_SRC` to test a local checkout with discovery support.
Native callers need the generated header alongside the library.
The Stats entry points include both variance and tail algorithms.
The learning entry points are `Learning` in Python and `createLearning` in JS.
The inventory test checks all 14 numerical exports against the C header.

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

Run the benchmark with the same reference environment.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python scripts/bench_learning.py
```

The benchmark compares fitted estimators with identical inputs, checks
outputs and writes 15 paired samples per case to `build/learning-timings.json`.
Training is excluded. Benchmark your workload before selecting imports.
A BLAS-backed sklearn prediction can be faster than the Blood loop.
