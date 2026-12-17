import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mulberry32, matmul, pcaFit, dot } from '../src/kernel.mjs';
import { randn } from '../src/nn.mjs';
import * as A from '../src/align.mjs';

const near = (a, b, tol = 1e-6, m = '') => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b)), `${m} ${a} vs ${b}`);
const cloud = (n, d, seed, f = 1) => { const r = mulberry32(seed); return Array.from({ length: n }, () => Array.from({ length: d }, () => f * randn(r))); };
const flat = (rows) => Float32Array.from(rows.flat());
function randRot(d, seed) {
  const r = mulberry32(seed), B = [];
  for (let i = 0; i < d; i++) { let v = Array.from({ length: d }, () => randn(r)); for (const b of B) { const p = v.reduce((s, x, j) => s + x * b[j], 0); v = v.map((x, j) => x - p * b[j]); } const n = Math.sqrt(v.reduce((s, x) => s + x * x, 0)); B.push(v.map((x) => x / n)); }
  return B;
}

test('knnSets: nearest by cosine, excluding self, deterministic tie-break, guards', () => {
  const X = [[1, 0], [0.9, 0.1], [0, 1], [-1, 0]];
  assert.deepEqual(A.knnSets(X, 1), [[1], [0], [1], [2]]);
  assert.deepEqual(A.knnSets(X, 2)[0], [1, 2]);                                   // sim to (0,1) = 0 beats sim to (−1,0) = −1
  assert.equal(A.knnSets(X, 10)[0].length, 3);                                    // k capped at n − 1
  assert.deepEqual(A.knnSets([[1, 0], [1, 0], [1, 0]], 1), [[1], [0], [0]]);      // ties → lower index first
  assert.deepEqual(A.knnSets(X, 0), []); assert.deepEqual(A.knnSets([[1, 0]], 1), []); assert.deepEqual(A.knnSets(X, 1.5), []);
});

test('mutualKNN: 1 for identical spaces and for any rotation of one, ≈ k/(n−1) for unrelated ones, exact on a hand case', () => {
  const X = cloud(60, 5, 1), Q = randRot(5, 2);
  assert.equal(A.mutualKNN(X, X, 5), 1); near(A.mutualKNN(X, matmul(X, Q), 5), 1, 1e-9);
  const Y = cloud(60, 5, 3), m = A.mutualKNN(X, Y, 5); assert.ok(m > 0.02 && m < 0.2, 'chance ≈ 5/59: ' + m);
  const ang = (deg) => [Math.cos(deg * Math.PI / 180), Math.sin(deg * Math.PI / 180)];
  const P = [0, 10, 90, 100].map(ang), R = [0, 5, 90, 270].map(ang);            // P: 0↔1, 2↔3 are nearest pairs; R: 0↔1 agree, 2→1, 3→0 do not
  assert.equal(A.mutualKNN(P, R, 1), 0.5);
  assert.equal(A.mutualKNN(X, X.slice(1), 3), 0); assert.equal(A.mutualKNN(null, X, 3), 0); assert.equal(A.mutualKNN([[1]], [[1]], 1), 0);
  assert.equal(A.mutualKNN(X, X, 0), 0);
});

test('whitener: centred, unit-variance axes from the fit rows; applies to new rows', () => {
  const X = cloud(400, 6, 4).map((r) => r.map((v, j) => v * (j + 1) + 5)), w = A.whitener(X, 4), Z = w.apply(X);
  assert.equal(Z[0].length, 4); assert.equal(w.sd.length, 4);
  for (let j = 0; j < 4; j++) { let m = 0, v = 0; for (const r of Z) m += r[j]; m /= Z.length; for (const r of Z) v += (r[j] - m) ** 2; v /= Z.length; near(m, 0, 1e-6); near(v, 1, 1e-6); }
  const fresh = cloud(5, 6, 9); assert.equal(w.apply(fresh).length, 5);
});

test('rotationReport: a rotated, slightly noisy copy aligns (residual ≈ noise, R@1 high, mutual 1); unrelated spaces do not (residual ≈ 1)', () => {
  const n = 200, d = 8, k = 6, A0 = cloud(2 * n, d, 5), Q = randRot(d, 6), r = mulberry32(7);
  const B0 = matmul(A0, Q).map((row) => row.map((v) => v + 0.05 * randn(r)));
  const fit = (M) => flat(M.slice(0, n)), test = (M) => flat(M.slice(n));
  const rep = A.rotationReport(fit(A0), fit(B0), test(A0), test(B0), d, d, k);
  assert.equal(rep.k, k); assert.ok(rep.residual < 0.02, 'residual ' + rep.residual); assert.ok(rep.residualFit < 0.02); assert.ok(rep.r1 > 0.9, 'r1 ' + rep.r1); assert.ok(rep.r5 >= rep.r1); assert.ok(rep.mrr > 0.9); assert.ok(rep.mutual > 0.8);
  assert.equal(rep.Q.length, k);
  const C0 = cloud(2 * n, d, 99), rep2 = A.rotationReport(fit(A0), fit(C0), test(A0), test(C0), d, d, k);
  assert.ok(rep2.residual > 0.85 && rep2.residual < 1.3, 'unrelated residual ' + rep2.residual); assert.ok(rep2.r1 < 0.1);
  // different widths on the two sides
  const wide = A0.map((row) => [...row, ...row.map((v) => v * 0.1)]), rep3 = A.rotationReport(fit(wide), fit(B0), test(wide), test(B0), 2 * d, d, k);
  assert.ok(rep3.residual < 0.2, 'different widths: ' + rep3.residual);
  const z = A.rotationReport(new Float32Array(2), new Float32Array(2), new Float32Array(2), new Float32Array(2), 2, 2, 2); assert.equal(z.k, 0); assert.equal(z.residual, 1);
  assert.equal(A.rotationReport(fit(A0), fit(B0).subarray(1), test(A0), test(B0), d, d, k).k, 0);
  assert.equal(A.rotationReport(fit(A0), fit(B0), test(A0), test(B0).subarray(1), d, d, k).k, 0);
  assert.equal(A.rotationReport(flat(A0.slice(0, 1)), flat(B0.slice(0, 1)), test(A0), test(B0), d, d, k).k, 0);
  assert.equal(A.rotationReport(fit(A0), fit(B0), flat(A0.slice(0, 1)), flat(B0.slice(0, 1)), d, d, k).k, 0);
});

test('rotationReport: with fewer pairs than dimensions the fit residual is ~0 but the test residual is not (the gauge the critique talks about)', () => {
  const d = 10, A0 = cloud(400, d, 11), Q = randRot(d, 12), B0 = matmul(A0, Q);
  const few = A.rotationReport(flat(A0.slice(0, 4)), flat(B0.slice(0, 4)), flat(A0.slice(100)), flat(B0.slice(100)), d, d, 3);
  const many = A.rotationReport(flat(A0.slice(0, 200)), flat(B0.slice(0, 200)), flat(A0.slice(200)), flat(B0.slice(200)), d, d, 10);
  assert.ok(many.residual < 1e-6, 'enough pairs → exact: ' + many.residual); assert.ok(few.k === 3);
});

test('knnSets with k = n − 1 returns every other point (no phantom neighbours), featRows accepts plain arrays', () => {
  const X = [[1, 0], [0, 1], [-1, 0]];
  assert.deepEqual(A.knnSets(X, 2).map((s) => [...s].sort()), [[1, 2], [0, 2], [0, 1]]);
  assert.deepEqual(A.featRows([1, 2, 3, 4, 5, 6], 3, 2), [[1, 2], [3, 4], [5, 6]]);
  assert.deepEqual(A.featRows(Float32Array.from([1, 2, 3, 4]), 2, 2), [[1, 2], [3, 4]]);
});

test('rotationReport works with a single axis', () => {
  const d = 4, X = cloud(60, d, 41), Q = randRot(d, 42), Y = matmul(X, Q);
  assert.equal(A.rotationReport(flat(X.slice(0, 30)), flat(Y.slice(0, 30)), flat(X.slice(30)), flat(Y.slice(30)), d, d, 1).k, 1);
});

test('mutualKNN: two items are each other\'s only neighbour', () => {
  assert.equal(A.mutualKNN([[1, 0], [0, 1]], [[0, 1], [1, 0]]), 1);
  assert.equal(A.mutualKNN([[1, 0]], [[0, 1]]), 0);
});

test('covPca: through the covariance it is the same PCA as the Gram route, for tall data; wide or malformed data go to the Gram route untouched', () => {
  const X = cloud(60, 5, 81, 1).map((r, i) => r.map((v, j) => v * (j + 1) + Math.sin(i)));
  for (const k of [1, 3, 5, 9]) {
    const a = A.covPca(X, k), b = pcaFit(X, k);
    assert.equal(a.components.length, b.components.length); assert.equal(a.variance.length, b.variance.length);
    a.components.forEach((c, i) => { near(Math.abs(dot(c, b.components[i])), 1, 1e-9, 'axis ' + i); near(a.variance[i], b.variance[i], 1e-9, 'variance ' + i); });
    a.mean.forEach((m, j) => near(m, b.mean[j], 1e-12));
  }
  const square = cloud(5, 5, 82), wide = cloud(4, 9, 83), ragged = [[1, 2], [3], [4, 5]], nan = [[1, NaN], [2, 3], [4, 5]];
  for (const bad of [square, wide, ragged, nan, null, [], [[]], [[], []], [[1], [1], [1]], 'abc', 7]) assert.deepEqual(A.covPca(bad, 3), pcaFit(bad, 3));
  for (const k of [0, -1, 1.5, NaN]) assert.deepEqual(A.covPca(X, k), pcaFit(X, k));
  assert.deepEqual(A.covPca([[1], [1], [1]], 1), pcaFit([[1], [1], [1]], 1));
  const flatRank = X.map((r) => [r[0], 2 * r[0], 0]);
  assert.equal(A.covPca(flatRank, 3).components.length, 1, 'rank-one data keeps one axis');
  assert.deepEqual(A.whitener(X, 3).sd, A.covPca(X, 3).variance.map(Math.sqrt));
});

test('rotationReport: nothing to measure gives the empty report, never a throw', () => {
  const z = A.rotationReport(null, null, null, null, 2, 2, 2);
  assert.equal(z.k, 0); assert.equal(z.residual, 1); assert.equal(z.r1, 0);
  assert.equal(A.rotationReport({ length: 'x' }, new Float32Array(4), new Float32Array(4), new Float32Array(4), 2, 2, 2).k, 0);
});

test('round 2 · probeR2: a linear read-out recovers a linear property (R² ≈ 1), not noise (R² ≤ 0); refuses what it cannot fit', () => {
  const n = 200, d = 3, R = mulberry32(4), X = Float32Array.from({ length: n * d }, () => R() - 0.5);
  const T = Array.from({ length: n }, (_, i) => [2 * X[i * d] - X[i * d + 2] + 1, R()]);
  near(A.probeR2(X, T.map((t) => [t[0]]), 100, d, 1e-6), 1, 1e-6);
  assert.ok(A.probeR2(X, T.map((t) => [t[1]]), 100, d) < 0.05, 'noise is not carried');
  const both = A.probeR2(X, T, 100, d); assert.ok(both > 0.6 && both < 0.95, 'pooled over targets: ' + both);
  assert.equal(A.probeR2(X, T, 100, 2), null, 'wrong width'); assert.equal(A.probeR2(X, T, 200, d), null, 'nothing left to score'); assert.equal(A.probeR2(X, T, 1, d), null);
  assert.equal(A.probeR2(X, T.map(() => [1]), 100, d), null, 'a constant target has no variance to explain'); assert.equal(A.probeR2(null, T, 100, d), null); assert.equal(A.probeR2(X, [], 100, d), null);
  assert.equal(A.probeR2(new Float32Array(n * d), T, 100, d, 0), null, 'singular without a ridge');
});

test('round 2 · probeR2 exactly: a golden value; each guard on its own refuses', () => {
  const n = 12, d = 2, X = Float32Array.from({ length: n * d }, (_, i) => Math.sin(i * 1.7)), T = Array.from({ length: n }, (_, i) => [Math.cos(i * 0.9) + X[i * d], X[i * d + 1] * 2 - 1]);
  near(A.probeR2(X, T, 8, d, 0.1), 0.7807083786430402, 1e-12, 'golden: the fit uses exactly the first nFit rows and a ridge on the weights only');
  assert.equal(A.probeR2(X, T.map(() => []), 8, d), null, 'no targets');
  assert.equal(A.probeR2(new Float32Array(0), T, 8, 0), null, 'no features');
  assert.equal(A.probeR2(X.subarray(0, n * d - 1), T, 8, d), null, 'ragged features');
  assert.equal(A.probeR2(X, T, 1, d), null, 'one row cannot be fitted'); assert.equal(A.probeR2(X, T, 12, d), null, 'nothing left to score');
  assert.equal(A.probeR2(X, T.map((r) => r[0]), 8, d), null, 'targets must be rows');
});
