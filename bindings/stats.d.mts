type Input = readonly number[] | Float64Array;
export declare function createStats(module: WebAssembly.Module): {
  dispose(): void;
  variance(x: Input): number;
  describe(x: Input): {sum: number; mean: number; min: number; max: number; variance: number; std: number};
  pair(x: Input, y: Input): Float64Array;
  quantile(x: Input, p: number): number;
  tails(x: Input): Float64Array;
  rolling(x: Input, width: number): Float64Array;
  normalCdf(z: number): number;
  normalPpf(p: Input): Float64Array;
};
