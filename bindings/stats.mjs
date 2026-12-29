// Import a precompiled module on Workers. Never retain a view after a call.
export function createStats(module) {
  const e = new WebAssembly.Instance(module).exports;
  e.__wasm_call_ctors();
  if (e.bs_abi_version() !== 1) throw Error("Blood Stats ABI 1 required");
  let base = 0, bytes = 0;
  function allocate(n) {
    const size = Math.max(n, 1) * 8;
    if (!Number.isSafeInteger(size) || size >= 2**31) throw RangeError("Wasm capacity");
    if (size > bytes) {
      dispose();
      base = e.blood_alloc(size, 16) >>> 0;
      if (!base) throw RangeError("allocation failed");
      bytes = size;
    }
    return base;
  }
  function dispose() {
    if (base) e.blood_free(base, bytes);
    base = bytes = 0;
  }
  function vector(a) {
    if (a instanceof Float64Array) return a;
    if (!Array.isArray(a)) throw TypeError("expected Float64Array or number[]");
    for (const v of a) if (typeof v !== "number") throw TypeError("expected numbers");
    return Float64Array.from(a);
  }
  function check(status) {
    if (status === 1) return;
    const why = {"-1":"invalid length or window","-2":"nonfinite value or unsupported range","-3":"undefined statistic or invalid probability"};
    throw RangeError(why[status] ?? "unexpected library status");
  }
  function run(x, outSize, take, fn, ...params) {
    const a = vector(x);
    const p = allocate(a.length + outSize);
    new Float64Array(e.memory.buffer, p, a.length).set(a);
    const out = p + 8*a.length;
    check(fn(p,a.length,...params,out,outSize));
    return new Float64Array(e.memory.buffer,out,take).slice();
  }
  return {
    dispose,
    variance(x) {
      const a = vector(x);
      const p = allocate(a.length);
      new Float64Array(e.memory.buffer,p,a.length).set(a);
      const v = e.variance_fast(p,a.length);
      if (v < 0) check(v);
      return v;
    },
    describe(x) {
      const [sum, mean, min, max, variance, std] = run(x,6,6,e.bs_describe);
      return {sum,mean,min,max,variance,std};
    },
    pair(x,y) {
      const a = vector(x), b = vector(y);
      const p = allocate(a.length+b.length+2);
      const q = p+8*a.length, out = q+8*b.length;
      new Float64Array(e.memory.buffer,p,a.length).set(a);
      new Float64Array(e.memory.buffer,q,b.length).set(b);
      check(e.bs_pair(p,a.length,q,b.length,out,2));
      return new Float64Array(e.memory.buffer,out,2).slice();
    },
    quantile(x,p) {
      if (typeof p !== "number") throw TypeError("expected numeric probability");
      return run(x,x.length,1,e.bs_quantile,p)[0];
    },
    tails(x) { return run(x,x.length,2,e.tails_select); },
    rolling(x,width) {
      if (!Number.isInteger(width) || width<2 || width>x.length) throw RangeError("invalid window");
      const size=2*(x.length-width+1);
      return run(x,size,size,e.bs_rolling,width);
    },
    normalCdf(z) {
      if (typeof z !== "number") throw TypeError("expected number");
      return e.bs_normal_cdf(z);
    },
    normalPpf(p) {return run(p,p.length,p.length,e.bs_normal_ppf);}
  };
}
