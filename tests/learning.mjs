import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createLearning } from "../bindings/stats.mjs";

const s = createLearning(new WebAssembly.Module(readFileSync(process.argv[2])));
const cases = JSON.parse(readFileSync(0, "utf8"));
for (const { method, args, expected } of cases) {
  let output = s[method](...args);
  if (method === "linear") {
    assert.equal(output.status, 1);
    output = output.values;
  }
  const values = Object.values(output);
  assert.equal(values.length, expected.length);
  for (const [i, v] of values.entries())
    assert.ok(
      Math.abs(v - expected[i]) <= 1e-12 + 1e-9 * Math.abs(expected[i]),
      method + " element " + i,
    );
}
assert.throws(() => s.affine([1], [0], [0], 0), RangeError);
assert.throws(() => s.normalize([1, 2, 3], 2, 0), RangeError);
assert.throws(() => s.regression([1], [1]), RangeError);
assert.equal(s.linear([1, 2], [1], [0], { capacity: 1, length: 1 }).status, -1);
s.dispose();
console.log(cases.length, "Wasm learning comparisons passed");
