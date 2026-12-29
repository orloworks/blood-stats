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
