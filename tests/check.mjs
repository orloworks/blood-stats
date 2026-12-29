import { readFileSync } from 'node:fs';
import { strict as assert } from 'node:assert';
import { createStats } from '../bindings/stats.mjs';

const mod = new WebAssembly.Module(readFileSync(process.argv[2]));
assert.deepEqual(WebAssembly.Module.imports(mod), []);
const stats = createStats(mod);
const cases = JSON.parse(readFileSync(0, 'utf8'));
for (const {name,args,expected,rtol,atol} of cases) {
  const method = name.replace(/_(.)/g, (_,c) => c.toUpperCase());
  const res = stats[method](...args);
  const values = typeof res === 'number' ? [res] : Object.values(res);
  assert.equal(values.length, expected.length);
  for (const [i,v] of values.entries()) {
    assert(Math.abs(v-expected[i]) <= atol + rtol*Math.abs(expected[i]),
      method+'['+i+'] '+v+' vs '+expected[i]);
  }
}
for (const bad of [
  () => stats.describe([1,NaN]), () => stats.variance([]),
  () => stats.tails([1,Infinity]), () => stats.normalPpf([0]),
  () => stats.pair([1,1],[1,2]), () => stats.rolling([1,2],1),
  () => stats.quantile([1,2],1.1), () => stats.normalPpf([1])
]) assert.throws(bad,RangeError);
assert.throws(()=>stats.variance([1,null]),TypeError);
const x = Float64Array.of(1,2,3);
const old = stats.rolling(x,2);
assert.equal(stats.variance(new Float64Array(200000)),0);
stats.dispose();
assert.equal(stats.variance(x),1);
assert.deepEqual(old,Float64Array.of(1.5,.5,2.5,.5));
stats.dispose();
console.log(cases.length,'Wasm comparisons and memory reuse passed');
