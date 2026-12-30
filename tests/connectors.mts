import {
  createStats,
  createLearning,
  type Stats,
  type Learning,
} from "@orloworks/blood-stats";

declare const module: WebAssembly.Module;
const stats: Stats = createStats(module);
const ml: Learning = createLearning(module);
const x = new Float64Array([1, 2, 3, 4]);
const prediction = ml.linear(x, [1, 2], [0], { capacity: 2, length: 2 });
const result: number[] = [
  stats.variance(x),
  stats.varianceTwoPass(x),
  stats.tailsSort(x)[0],
  stats.describe(x).std,
  stats.pair(x, x)[1],
  stats.quantile(x, 0.3),
  stats.tails(x)[0],
  stats.rolling(x, 2)[0],
  stats.normalPpf([0.5])[0],
  stats.normalCdf(0),
  ml.affine(x, [0], [1], 0)[0],
  ml.normalize(x, 2, 1)[0],
  prediction.values[0],
  ml.regression(x, x).mse,
];
console.log(result);
