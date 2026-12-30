import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createLearning, createStats } from "@orloworks/blood-stats";

const input = JSON.parse(readFileSync(0, "utf8"));
const binary = new URL(import.meta.resolve("@orloworks/blood-stats/wasm"));
const module = new WebAssembly.Module(readFileSync(binary));
assert.deepEqual(WebAssembly.Module.imports(module), []);
const e = new WebAssembly.Instance(module).exports;
e.__wasm_call_ctors();
assert.equal(e.bs_abi_version(), 1);
assert.deepEqual(
  Object.keys(e)
    .filter((name) => /^(bs_|tails_|variance_)/.test(name))
    .sort(),
  ["bs_abi_version", ...input.map((c) => c.symbol)].sort(),
);
const adapters = {
  Stats: createStats(module),
  Learning: createLearning(module),
};

function direct({ args, symbol, capacity, expected }) {
  const size =
    8 *
    (capacity +
      args.reduce((n, x) => n + (Array.isArray(x) ? x.length : 0), 0));
  if (!size) return [e[symbol](...args)];
  const base = e.blood_alloc(size, 16);
  assert.ok(base);
  try {
    let ptr = base;
    const params = [];
    for (const arg of args) {
      if (!Array.isArray(arg)) params.push(arg);
      else {
        new Float64Array(e.memory.buffer, ptr, arg.length).set(arg);
        params.push(ptr, arg.length);
        ptr += 8 * arg.length;
      }
    }
    if (!capacity) return [e[symbol](...params)];
    assert.equal(e[symbol](...params, ptr, capacity), 1, symbol);
    return Array.from(new Float64Array(e.memory.buffer, ptr, expected.length));
  } finally {
    e.blood_free(base, size);
  }
}

for (const c of input) {
  const method = c.name.replace(/_(.)/g, (_, v) => v.toUpperCase());
  const raw = direct(c);
  let result = adapters[c.group][method](...c.args, ...c.layout);
  if (c.layout.length) {
    assert.equal(result.status, 1);
    result = result.values;
  }
  const wrapped = typeof result === "number" ? [result] : Object.values(result);
  for (const actual of [raw, wrapped]) {
    assert.equal(actual.length, c.expected.length);
    for (const [i, v] of c.expected.entries()) {
      assert.ok(
        Math.abs(actual[i] - v) <= 1e-14 + 1e-12 * Math.abs(v),
        c.symbol + "[" + i + "]",
      );
    }
  }
}
for (const bridge of Object.values(adapters)) bridge.dispose();
console.log(
  input.length,
  "installed Wasm exports passed direct and JavaScript bridge checks",
);
