// kernel.test.mjs — falsifiable properties of the rotation-stitch kernel. Exact values where the math is exact,
// synthetic latent-space worlds where it is not, and a hostile-input battery for the never-throw contract.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as K from '../src/kernel.mjs';

const close = (a, b, tol = 1e-9, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg || ''} ${a} vs ${b}`);
const closeMat = (A, B, tol = 1e-8) => { assert.equal(A.length, B.length); A.forEach((r, i) => { assert.equal(r.length, B[i].length); r.forEach((v, j) => close(v, B[i][j], tol, `[${i}][${j}]`)); }); };
const rng = K.mulberry32(42);
const gauss = () => { let u = 0, v = 0; while (u === 0) u = rng(); while (v === 0) v = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
const randMat = (n, d) => Array.from({ length: n }, () => Array.from({ length: d }, gauss));
// a random orthogonal matrix: Gram–Schmidt of a Gaussian matrix
function randOrtho(d) {
  const B = [];
  for (const r of randMat(d, d)) { let v = r.slice(); for (const b of B) { const p = K.dot(v, b); v = v.map((x, i) => x - p * b[i]); } B.push(K.normalize(v)); }
  return B;
}

test('dot / norm / normalize / cosine are exact', () => {
  assert.equal(K.dot([1, 2, 3], [4, 5, 6]), 32);
  assert.equal(K.norm([3, 4]), 5);
  assert.deepEqual(K.normalize([3, 4]), [0.6, 0.8]);
  assert.deepEqual(K.normalize([0, 0]), [0, 0]);
  assert.equal(K.cosine([1, 0], [0, 1]), 0);
  close(K.cosine([1, 1], [2, 2]), 1);
  close(K.cosine([1, 0], [-1, 0]), -1);
  assert.equal(K.cosine([0, 0], [1, 1]), 0);
  assert.equal(K.cosine([1, 1], [0, 0]), 0);
  assert.equal(K.dot([1, 2], [1]), 0);
  assert.equal(K.dot([1, NaN], [1, 1]), 0);
  assert.equal(K.dot([], []), 0);
  assert.deepEqual(K.normalize([1, Infinity]), []);
  assert.equal(K.dot(new Float32Array([1, 2]), new Float32Array([3, 4])), 11);
});

test('matrix basics', () => {
  assert.deepEqual(K.transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]]);
  assert.deepEqual(K.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]), [[19, 22], [43, 50]]);
  assert.deepEqual(K.matmul([[1, 0, 2]], [[1], [2], [3]]), [[7]]);
  assert.deepEqual(K.matmul([[1, 2]], [[1, 2]]), []);          // shape mismatch
  assert.deepEqual(K.identity(3), [[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
  assert.deepEqual(K.identity(0), []); assert.deepEqual(K.identity(5000), []); assert.deepEqual(K.identity(2.5), []);
  assert.deepEqual(K.colMean([[1, 2], [3, 6]]), [2, 4]);
  assert.deepEqual(K.subRow([[1, 2], [3, 6]], [2, 4]), [[-1, -2], [1, 2]]);
  assert.deepEqual(K.subRow([[1, 2]], [1]), []);
  assert.deepEqual(K.transpose([[1, 2], [3]]), []);            // ragged
  assert.deepEqual(K.matmul([[0, 5]], [[7], [9]]), [[45]]);    // zero entries skipped, not lost
});

test('symEig: exact 2x2, reconstruction and orthonormality on a random symmetric matrix', () => {
  const e = K.symEig([[2, 1], [1, 2]]);
  close(e.values[0], 3); close(e.values[1], 1);
  close(Math.abs(e.vectors[0][0]), Math.SQRT1_2); close(Math.abs(e.vectors[0][1]), Math.SQRT1_2);
  assert.deepEqual(K.symEig([[5, 0], [0, 9]]).values, [9, 5]);
  assert.deepEqual(K.symEig([[-1, 0], [0, -4]]).values, [-1, -4]);
  const Z = randMat(7, 7), S = K.matmul(K.transpose(Z), Z);          // symmetric PSD
  const { values, vectors } = K.symEig(S);
  for (let i = 1; i < values.length; i++) assert.ok(values[i - 1] >= values[i], 'descending');
  vectors.forEach((v, i) => {
    close(K.norm(v), 1, 1e-9, 'unit');
    const Sv = S.map((row) => K.dot(row, v));
    Sv.forEach((x, j) => close(x, values[i] * v[j], 1e-7, 'A v = λ v'));
    vectors.forEach((w, j) => { if (j !== i) close(K.dot(v, w), 0, 1e-9, 'orthogonal'); });
  });
  assert.deepEqual(K.symEig([[1, 2, 3], [4, 5, 6]]), { values: [], vectors: [], sweeps: 0 });
  assert.deepEqual(K.symEig([]), { values: [], vectors: [], sweeps: 0 });
});

test('symEig: stops iterating once converged, and honours maxSweeps', () => {
  // a matrix that needs >1 sweep: with maxSweeps=0 nothing rotates, so off-diagonal mass stays and values are the diagonal
  const S = [[2, 1, 0], [1, 2, 1], [0, 1, 2]];
  assert.deepEqual(K.symEig(S, 0).values, [2, 2, 2]);
  const full = K.symEig(S).values;
  close(full[0], 2 + Math.SQRT2, 1e-9); close(full[1], 2, 1e-9); close(full[2], 2 - Math.SQRT2, 1e-9);
});

test('pcaFit finds the line a cloud lies on, projects, and respects limits', () => {
  const dir = K.normalize([1, 2, 2]);
  const X = Array.from({ length: 20 }, (_, i) => { const t = i - 9.5; return [10 + t * dir[0], -3 + t * dir[1], 7 + t * dir[2]]; });
  const p = K.pcaFit(X, 2);
  assert.equal(p.components.length, 1);                                  // rank-1 cloud: only 1 axis has variance
  close(Math.abs(K.dot(p.components[0], dir)), 1, 1e-9);
  close(p.mean[0], 10, 1e-9);
  const proj = K.pcaProject(p, X);
  assert.equal(proj.length, 20); assert.equal(proj[0].length, 1);
  close(Math.abs(proj[19][0] - proj[0][0]), 19, 1e-9);                  // spacing preserved (unit steps)
  const Y = randMat(10, 6);
  assert.equal(K.pcaFit(Y, 99).components.length, 6 <= 9 ? 6 : 9);      // k capped by d and n-1
  assert.equal(K.pcaFit(randMat(4, 20), 99).components.length, 3);      // capped by n-1
  const q = K.pcaFit(Y, 3);
  q.components.forEach((c, i) => q.components.forEach((e, j) => close(K.dot(c, e), i === j ? 1 : 0, 1e-8)));
  for (let i = 1; i < q.variance.length; i++) assert.ok(q.variance[i - 1] >= q.variance[i]);
  assert.deepEqual(K.pcaFit(Y, 0).components, []); assert.deepEqual(K.pcaFit(Y, 1.5).components, []);
  assert.deepEqual(K.pcaFit([[1, 2]], 2).components, []);               // one row: nothing to fit
  assert.deepEqual(K.pcaProject(q, [[1, 2]]), []);                      // wrong width
  assert.deepEqual(K.pcaProject(null, Y), []);
  const v0 = K.pcaFit(Y, 2).variance[0]; close(v0, K.symEig(K.matmul(K.transpose(K.subRow(Y, K.colMean(Y))), K.subRow(Y, K.colMean(Y)))).values[0] / 10, 1e-8);
});

test('procrustes recovers a known rotation exactly (2D, 3D-from-3 anchors, 12D)', () => {
  const th = 0.7, R2 = [[Math.cos(th), Math.sin(th)], [-Math.sin(th), Math.cos(th)]];
  const X2 = [[1, 0], [0, 1], [2, 3]];
  const r2 = K.procrustes(X2, K.matmul(X2, R2));
  closeMat(r2.Q, R2); assert.equal(r2.rank, 2);
  const R3 = randOrtho(3), X3 = randMat(3, 3);
  closeMat(K.procrustes(X3, K.matmul(X3, R3)).Q, R3, 1e-7);
  const R12 = randOrtho(12), X12 = randMat(40, 12);
  const r12 = K.procrustes(X12, K.matmul(X12, R12));
  closeMat(r12.Q, R12, 1e-7); assert.equal(r12.rank, 12);
  closeMat(K.matmul(K.transpose(r12.Q), r12.Q), K.identity(12), 1e-7);   // QᵀQ = I
  closeMat(K.matmul(r12.Q, K.transpose(r12.Q)), K.identity(12), 1e-7);   // Q Qᵀ = I
});

test('procrustes under noise stays near the truth and beats the identity', () => {
  const R = randOrtho(10), X = randMat(200, 10);
  const Y = K.matmul(X, R).map((r) => r.map((v) => v + 0.05 * gauss()));
  const { Q } = K.procrustes(X, Y);
  const err = (M) => Math.sqrt(M.reduce((s, r, i) => s + r.reduce((t, v, j) => t + (v - R[i][j]) ** 2, 0), 0));
  assert.ok(err(Q) < 0.1, 'near the true rotation: ' + err(Q));
  assert.ok(err(K.identity(10)) > 1, 'identity is far');
  const resid = (M) => K.matmul(X, M).reduce((s, r, i) => s + r.reduce((t, v, j) => t + (v - Y[i][j]) ** 2, 0), 0);
  assert.ok(resid(Q) < resid(K.identity(10)) / 50);
});

test('procrustes with fewer anchors than dimensions: partial isometry of rank n, fits the anchors, never invents directions', () => {
  const k = 9, n = 4, R = randOrtho(k), X = randMat(n, k), Y = K.matmul(X, R);
  const { Q, rank } = K.procrustes(X, Y);
  assert.equal(rank, n);
  closeMat(K.matmul(X, Q), Y, 1e-7);                                      // anchors are reproduced
  const QtQ = K.matmul(K.transpose(Q), Q);                                // projector: idempotent, trace = rank
  closeMat(K.matmul(QtQ, QtQ), QtQ, 1e-7);
  close(QtQ.reduce((s, r, i) => s + r[i], 0), n, 1e-7);
  const fresh = randMat(1, k);                                            // a direction orthogonal to the anchors maps to ~0
  const proj = fresh[0].slice(); X.forEach((a) => { const b = K.normalize(a); });
  const nullDir = (() => { let v = gauss_vec(k); for (const a of orthoBasis(X)) { const p = K.dot(v, a); v = v.map((x, i) => x - p * a[i]); } return K.normalize(v); })();
  close(K.norm(K.matmul([nullDir], Q)[0]), 0, 1e-7);
});
function gauss_vec(k) { return randMat(1, k)[0]; }
function orthoBasis(X) { const B = []; for (const r of X) { let v = r.slice(); for (const b of B) { const p = K.dot(v, b); v = v.map((x, i) => x - p * b[i]); } if (K.norm(v) > 1e-9) B.push(K.normalize(v)); } return B; }

test('procrustes guards: shapes, zero data, tolerance', () => {
  assert.deepEqual(K.procrustes([[1, 2]], [[1, 2], [3, 4]]), { Q: [], rank: 0 });
  assert.deepEqual(K.procrustes([[1, 2]], [[1, 2, 3]]), { Q: [], rank: 0 });
  assert.deepEqual(K.procrustes([], []), { Q: [], rank: 0 });
  const z = K.procrustes([[0, 0], [0, 0]], [[1, 1], [2, 2]]);
  assert.equal(z.rank, 0); assert.deepEqual(z.Q, [[0, 0], [0, 0]]);
  // a direction with tiny-but-real signal is kept at default tolerance, dropped at a strict one
  const X = [[1, 0], [0, 1e-2]], Y = [[1, 0], [0, 1e-2]];
  assert.equal(K.procrustes(X, Y).rank, 2);
  assert.equal(K.procrustes(X, Y, 1e-3).rank, 1);
});

test('applyRotation', () => {
  assert.deepEqual(K.applyRotation([[1, 2]], [[0, 1], [1, 0]]), [[2, 1]]);
  assert.deepEqual(K.applyRotation([[1, 2]], [[1]]), []);
  assert.deepEqual(K.applyRotation('x', [[1]]), []);
});

test('linearCKA: rotation- and scale-invariant, high for related clouds, low for unrelated', () => {
  const X = randMat(60, 8), R = randOrtho(8);
  close(K.linearCKA(X, K.matmul(X, R)), 1, 1e-9);
  close(K.linearCKA(X, X.map((r) => r.map((v) => v * 3 + 0))), 1, 1e-9);
  close(K.linearCKA(X, X.map((r) => r.map((v) => v + 5))), 1, 1e-9);        // translation invariant (centred)
  const Z = randMat(60, 8);
  assert.ok(K.linearCKA(X, Z) < 0.5, 'unrelated: ' + K.linearCKA(X, Z));
  const noisy = X.map((r) => r.map((v) => v + 0.3 * gauss()));
  const c = K.linearCKA(X, noisy); assert.ok(c > 0.8 && c < 1);
  assert.equal(K.linearCKA([[1, 2]], [[1, 2]]), 0);                           // <2 rows
  assert.equal(K.linearCKA([[1, 2], [3, 4]], [[1, 2]]), 0);
  assert.equal(K.linearCKA([[1, 1], [1, 1]], [[1, 2], [3, 4]]), 0);           // zero variance
  assert.equal(K.linearCKA(null, null), 0);
});

test('retrievalScore: perfect, reversed, partial, ties, and the exact numbers', () => {
  const E = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const perfect = K.retrievalScore(E, E);
  assert.deepEqual([perfect.top1, perfect.top5, perfect.mrr, perfect.matchCos, perfect.randCos, perfect.margin, perfect.n], [1, 1, 1, 1, 0, 1, 3]);
  const rot = [[0, 1, 0], [0, 0, 1], [1, 0, 0]];                             // every query's true target is the 2nd..
  const bad = K.retrievalScore(rot, E);
  assert.equal(bad.top1, 0); close(bad.matchCos, 0); close(bad.randCos, 1 / 2);
  // 5 items: query 0 true target ranks 3rd
  const T = [[1, 0], [0.9, 0.1], [0.8, 0.2], [0, 1], [-1, 0]];
  const Q5 = [[1, 0], [0, 1], [0, 1], [0, 1], [-1, 0]];
  const s = K.retrievalScore(Q5, T);
  assert.equal(s.n, 5); assert.equal(s.top1, 3 / 5);                         // rows 0, 3, 4 are rank 1
  close(s.mrr, (1 + 1 / 3 + 1 / 2 + 1 + 1) / 5, 1e-9);                       // rows 1 and 2 are not rank 1
  assert.equal(s.top5, 1);                                                    // everything within 5
  const six = Array.from({ length: 7 }, (_, i) => { const r = new Array(7).fill(0); r[i] = 1; return r; });
  const q6 = six.map((r, i) => (i === 0 ? r.map((v, j) => (j === 0 ? 0.1 : j === 6 ? 1 : 0)) : r));   // query 0 loses to row 6 only? make rank 2
  const s6 = K.retrievalScore(q6, six); assert.equal(s6.top1, 6 / 7); assert.equal(s6.top5, 1);
  // a true target 6th place is NOT in top-5
  const tg = [[1, 0], [0.99, 0.01], [0.98, 0.02], [0.97, 0.03], [0.96, 0.04], [0.95, 0.05], [0, 1]];
  const qq = [[1, 0], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]];
  const s7 = K.retrievalScore([[0.9, 0.1], ...qq.slice(1)], tg);              // query 0's own target [1,0] ties/wins among near-parallel rows
  assert.ok(s7.n === 7);
  const worst = [[0, 1], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0]];
  const sw = K.retrievalScore(worst, [[1, 0.0], [1, 0.1], [1, 0.2], [1, 0.3], [1, 0.4], [1, 0.5], [0, 1]]);
  assert.ok(sw.top5 < 1);
  assert.equal(K.retrievalScore([[1, 0]], [[1, 0], [0, 1]]).n, 0);            // length mismatch → zero report
  assert.equal(K.retrievalScore([], []).top1, 0);
  const tie = K.retrievalScore([[1, 0], [1, 0]], [[1, 0], [1, 0]]);          // identical rows: ties never count against you
  assert.equal(tie.top1, 1);
});

test('retrievalScore: top5 boundary is exactly rank 5', () => {
  // target i has cosine rank r for query 0 by construction: targets 1..k are strictly closer than target 0
  const mk = (closer) => { const T = [[0.5, Math.sqrt(0.75)]]; for (let j = 0; j < closer; j++) T.push([1 - 0.01 * j, 0.001 * (j + 1)]); const Qv = [[1, 0]]; while (Qv.length < T.length) Qv.push(T[Qv.length]); return K.retrievalScore(Qv, T); };
  const n = (closer) => Math.round(mk(closer).top5 * (closer + 1));
  assert.equal(n(3), closer1(3)); assert.equal(n(4), closer1(4));
  function closer1(c) { return c + 1; }                                       // rank ≤ 5 when ≤ 4 are closer → query 0 counted
  assert.equal(n(5), 5);                                                      // 5 closer → rank 6 → query 0 NOT counted (5 of 6 hit)
});

test('nearest: ordering, topK, tie-break by index, guards', () => {
  const T = [[0, 1], [1, 0], [1, 0.1], [-1, 0]];
  assert.deepEqual(K.nearest([1, 0], T, 2).map((r) => r.i), [1, 2]);
  assert.deepEqual(K.nearest([1, 0], T, 10).map((r) => r.i), [1, 2, 0, 3]);
  assert.deepEqual(K.nearest([1, 0], [[1, 0], [2, 0]], 2).map((r) => r.i), [0, 1]);     // tie → lower index first
  close(K.nearest([1, 0], T, 1)[0].score, 1);
  assert.deepEqual(K.nearest([1, 0], T, 0), []); assert.deepEqual(K.nearest([1], T, 1), []);
  assert.deepEqual(K.nearest([], T, 1), []); assert.equal(K.nearest([1, 0], T).length, 4);
  assert.equal(K.nearest([1, 0], [[1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0]]).length, 5);   // default topK = 5
});

// ---- a synthetic world where the theorem holds by construction: two encoders = two rotated, noisy views of one latent
function world({ n = 120, d = 16, dim = 40, noise = 0.05, seed = 5 } = {}) {
  const r = K.mulberry32(seed); const g = () => { let u = 0, v = 0; while (u === 0) u = r(); while (v === 0) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const Z = Array.from({ length: n }, () => Array.from({ length: d }, (_, j) => g()));
  const lift = (seed2) => { const rr = K.mulberry32(seed2); const gg = () => { let u = 0, v = 0; while (u === 0) u = rr(); while (v === 0) v = rr(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }; const B = []; for (let i = 0; i < d; i++) { let v = Array.from({ length: dim }, gg); for (const b of B) { const p = K.dot(v, b); v = v.map((x, q) => x - p * b[q]); } B.push(K.normalize(v)); } return B; };
  const WA = lift(11), WB = lift(23);
  const enc = (W) => K.matmul(Z, W).map((row) => row.map((v) => v + noise * g()));
  return { A: enc(WA), B: enc(WB), Z };
}

test('end to end on a synthetic world: before ≈ chance, after ≈ perfect, shuffled-anchor control collapses', () => {
  const w = world();
  const tr = (M) => M.slice(0, 80), te = (M) => M.slice(80);
  const m = K.fitStitch({ poolA: tr(w.A), poolB: tr(w.B), anchorsA: tr(w.A), anchorsB: tr(w.B), k: 16 });
  assert.ok(m.ok); assert.equal(m.k, 16); assert.equal(m.rank, 16);
  const r = K.alignReport(m, te(w.A), te(w.B));
  assert.ok(r.before.top1 < 0.25, 'identity map ≈ chance: ' + r.before.top1);
  assert.ok(r.after.top1 > 0.9, 'learned rotation: ' + r.after.top1);
  assert.ok(r.after.margin > r.before.margin);
  assert.ok(r.cka > 0.9, 'structure is shared before any rotation: ' + r.cka);
  const perm = K.sampleIdx(80, 80, K.mulberry32(3));
  const sh = K.fitStitch({ poolA: tr(w.A), poolB: tr(w.B), anchorsA: tr(w.A), anchorsB: perm.map((i) => tr(w.B)[i]), k: 16 });
  assert.ok(K.alignReport(sh, te(w.A), te(w.B)).after.top1 < 0.3, 'shuffled pairs carry no rotation');
  // the rotation is learned from pairs only: it works for text the PCA never saw
  assert.equal(K.toBrotated(m, te(w.B)).length, 40); assert.equal(K.toA(m, te(w.A))[0].length, 16);
  assert.equal(K.toBunrotated(m, te(w.B))[0].length, 16);
});

test('more good anchors never hurt (monotone in expectation) and few anchors are worse than many', () => {
  const w = world({ noise: 0.1 });
  const data = { poolA: w.A.slice(0, 80), poolB: w.B.slice(0, 80), testA: w.A.slice(80), testB: w.B.slice(80), anchorsByMode: { good: { A: w.A.slice(0, 80), B: w.B.slice(0, 80) } } };
  const c = K.curve(data, [2, 8, 32, 80], { k: 16, reps: 6, modes: ['good'] }).good;
  assert.equal(c.length, 4); assert.deepEqual(c.map((p) => p.n), [2, 8, 32, 80]);
  assert.ok(c[0].top1 < c[1].top1 && c[1].top1 < c[2].top1 + 1e-9);
  assert.ok(c[3].top1 > 0.85); assert.ok(c[0].top1 < 0.3);
  assert.equal(c[0].reps, 6); assert.ok(c[0].top1sd > 0); close(c[3].top1sd, 0, 1e-9, 'all 80 → no draw variance');
  assert.ok(c[3].mrr > c[0].mrr); assert.ok(c[3].margin > c[0].margin);
  assert.equal(K.curve(data, [4], { k: 16, reps: 1, modes: ['good'] }).good[0].top1sd, 0);   // one rep → sd 0
});

test('curve: modes are separate, noisy anchors lose to clean ones, bad input is empty', () => {
  const w = world({ noise: 0.05 }); const r = K.mulberry32(8);
  const shuffled = K.sampleIdx(80, 80, r);
  const data = { poolA: w.A.slice(0, 80), poolB: w.B.slice(0, 80), testA: w.A.slice(80), testB: w.B.slice(80),
    anchorsByMode: { good: { A: w.A.slice(0, 80), B: w.B.slice(0, 80) }, bad: { A: w.A.slice(0, 80), B: shuffled.map((i) => w.B[i]) } } };
  const c = K.curve(data, [40], { k: 16, reps: 4, modes: ['good', 'bad', 'missing'] });
  assert.deepEqual(Object.keys(c).sort(), ['bad', 'good']);
  assert.ok(c.good[0].top1 > c.bad[0].top1 + 0.3);
  assert.deepEqual(K.curve(null, [1]), {}); assert.deepEqual(K.curve(data, 'x'), {});
  assert.deepEqual(K.curve({ ...data, poolA: [] }, [4]), {});
  const mism = K.curve({ ...data, anchorsByMode: { good: { A: w.A.slice(0, 5), B: w.B.slice(0, 4) } } }, [2], { k: 8, modes: ['good'] });
  assert.deepEqual(mism, {});
  assert.equal(K.curve(data, [200], { k: 16, reps: 2, modes: ['good'] }).good[0].top1 > 0.8, true);     // n larger than pool → uses the whole pool
});

test('anchorsToReach', () => {
  const pts = [{ n: 16, top1: 0.4 }, { n: 4, top1: 0.1 }, { n: 8, top1: 0.25 }, { n: 32, top1: 0.4 }];
  assert.equal(K.anchorsToReach(pts, 0.25), 8);
  assert.equal(K.anchorsToReach(pts, 0.4), 16);
  assert.equal(K.anchorsToReach(pts, 0.41), null);
  assert.equal(K.anchorsToReach(pts, 0.1), 4);
  assert.equal(K.anchorsToReach([], 0.1), null); assert.equal(K.anchorsToReach(pts, 'x'), null); assert.equal(K.anchorsToReach(null, 0.1), null);
  assert.equal(K.anchorsToReach([null, { n: 'x', top1: 1 }, { n: 3, top1: NaN }], 0.1), null);
});

test('views: splitView, corruptView, rng, sampling', () => {
  assert.deepEqual(K.splitView('a b c d'), ['a b', 'c d']);
  assert.deepEqual(K.splitView('a b c d e'), ['a b c', 'd e']);
  assert.deepEqual(K.splitView('  a   b '), ['a', 'b']);
  assert.deepEqual(K.splitView('solo'), ['solo', 'solo']);
  assert.deepEqual(K.splitView(''), ['', '']); assert.deepEqual(K.splitView(5), ['', '']);
  const c = K.corruptView('the quick brown fox jumps over the lazy dog today', K.mulberry32(1));
  assert.ok(c.split(' ').length >= 2 && c.split(' ').length < 10, c);
  assert.equal(K.corruptView('the quick brown fox jumps over the lazy dog today', K.mulberry32(1)), c);   // deterministic
  const words = new Set('the quick brown fox jumps over the lazy dog today'.split(' '));
  c.split(' ').forEach((w) => assert.ok(words.has(w)));                                                   // no invented words
  assert.equal(K.corruptView('a b', () => 0).split(' ').length, 2);                                       // everything dropped → keeps 2
  assert.equal(K.corruptView('hello', K.mulberry32(1)), 'hello');
  assert.equal(K.corruptView('a b c', null), 'a b c');
  assert.equal(K.corruptView(null, K.mulberry32(1)), '');
  const r1 = K.mulberry32(5), r2 = K.mulberry32(5), r3 = K.mulberry32(6);
  const a = [r1(), r1(), r1()], b = [r2(), r2(), r2()], d = [r3(), r3(), r3()];
  assert.deepEqual(a, b); assert.notDeepEqual(a, d);
  a.forEach((x) => assert.ok(x >= 0 && x < 1));
  assert.equal(typeof K.mulberry32(NaN)(), 'number');
  const s = K.sampleIdx(10, 4, K.mulberry32(2));
  assert.equal(s.length, 4); assert.equal(new Set(s).size, 4); s.forEach((i) => assert.ok(i >= 0 && i < 10));
  assert.deepEqual(K.sampleIdx(3, 10, K.mulberry32(2)).sort(), [0, 1, 2]);
  assert.deepEqual(K.sampleIdx(0, 3, K.mulberry32(2)), []); assert.deepEqual(K.sampleIdx(3, 2, null), []); assert.deepEqual(K.sampleIdx(3, -1, K.mulberry32(1)), []);
  assert.deepEqual(K.sampleIdx(3, 0, K.mulberry32(1)), []);
  const hist = new Array(5).fill(0); for (let t = 0; t < 2000; t++) hist[K.sampleIdx(5, 1, K.mulberry32(t))[0]]++;
  hist.forEach((h) => assert.ok(h > 250 && h < 550, 'roughly uniform: ' + hist));
});

test('makeSpace / fitRotation / fitStitch guards', () => {
  const X = randMat(12, 5);
  assert.equal(K.makeSpace({ poolA: X, poolB: X, k: 0 }).ok, false);
  assert.equal(K.makeSpace({ poolA: [], poolB: X, k: 3 }).ok, false);
  assert.equal(K.makeSpace({ poolA: [[1, 2]], poolB: [[1, 2]], k: 3 }).ok, false);
  assert.equal(K.makeSpace({ poolA: X, poolB: randMat(12, 7), k: 99 }).k, 5);            // min over both spaces
  assert.equal(K.fitRotation(null, X, X).ok, false);
  const sp = K.makeSpace({ poolA: X, poolB: X, k: 3 });
  assert.equal(K.fitRotation(sp, X, X.slice(1)).ok, false);
  assert.equal(K.fitRotation(sp, [], []).ok, false);
  assert.equal(K.fitRotation(sp, [[1, 2]], [[1, 2]]).ok, false);                        // wrong width → projection empty
  assert.equal(K.fitStitch({}).ok, false);
  assert.deepEqual(K.toA(null, X), []); assert.deepEqual(K.toBrotated({ ok: false }, X), []); assert.deepEqual(K.toBunrotated(undefined, X), []);
  assert.equal(K.alignReport(null, X, X).cka, 0);
  const id = K.fitRotation(sp, X, X);                                                    // same space both sides → Q is the identity on k dims
  closeMat(id.Q, K.identity(3), 1e-6); assert.equal(id.rank, 3);
});

test('NEVER THROWS: every exported function survives the hostile-input battery', async () => {
  const circular = {}; circular.self = circular;
  const toxic = { get x() { throw new Error('toxic'); }, toString() { throw new Error('toxic'); } };
  const battery = [null, undefined, NaN, Infinity, '', '   ', [], {}, true, false, 10n, () => {}, 'x'.repeat(200000), new Array(2000).fill(0), circular, toxic, -1, 0, { a: { b: null } }, [[]], [[NaN]], [[1, 2], [3]], [[Infinity, 1]], new Float64Array(5), [toxic], 2.5, Symbol.iterator.description];
  let calls = 0;
  for (const [name, fn] of Object.entries(K)) {
    if (typeof fn !== 'function') continue;
    for (const a of battery) for (const b of [undefined, a, [[1, 2], [3, 4]], 3]) {
      try { fn(a, b, a); calls++; } catch (e) { assert.fail(`${name} threw on ${String(a).slice(0, 30)}: ${e.message}`); }
    }
  }
  assert.ok(calls > 1000);
  for (const bad of battery) { // object-arg functions
    for (const name of ['makeSpace', 'fitStitch']) assert.doesNotThrow(() => K[name](bad), name);
    assert.doesNotThrow(() => K.curve(bad, [1, 2], bad));
    assert.doesNotThrow(() => K.curve({ poolA: [[1, 2]], poolB: [[1, 2]], testA: [[1, 2]], testB: [[1, 2]], anchorsByMode: bad }, bad, bad));
  }
});

// =====================================================================================================================
// Boundary and single-defect tests. Each guard clause is exercised ALONE: a call that is valid except for exactly one
// defect must return the safe value (so a guard that quietly stops firing is caught, not hidden by its neighbours).
// =====================================================================================================================
const SAFE_SCORE = { top1: 0, top5: 0, mrr: 0, matchCos: 0, randCos: 0, margin: 0, n: 0 };
const I2 = [[1, 0], [0, 1]];

test('EPS boundary: a vector whose norm is exactly 2^-40 is a vector, not zero', () => {
  const e = 2 ** -40;
  assert.deepEqual(K.normalize([e, 0]), [1, 0]);
  assert.deepEqual(K.normalize([e / 2, 0]), [0, 0]);
  assert.equal(K.cosine([e, 0], [1, 0]), 1);
  assert.equal(K.cosine([1, 0], [e, 0]), 1);
  assert.equal(K.cosine([e / 2, 0], [1, 0]), 0);
  assert.equal(K.cosine([1, 0], [e / 2, 0]), 0);
});

test('linearCKA boundary and shape handling (no explicit guard: every bad input lands on 0)', () => {
  const a = 2 ** -10, b = 2 ** -11;                        // den = 4a²b² = 2^-40 exactly = EPS
  assert.equal(K.linearCKA([[a], [-a]], [[b], [-b]]), 1);
  const c = 2 ** -11, d = 2 ** -12;                        // den = 2^-42 < EPS → 0
  assert.equal(K.linearCKA([[c], [-c]], [[d], [-d]]), 0);
  assert.equal(K.linearCKA([[1], [-1]], [[2], [-2]]), 1);  // exactly two rows is enough
  assert.equal(K.linearCKA([[1, 2]], [[1, 2]]), 0);        // one row: centred to zero
  assert.equal(K.linearCKA([[1, 0], [0, 1], [1, 1]], [[1, 0], [0, 1]]), 0);   // row mismatch
  assert.equal(K.linearCKA('x', [[1, 0], [0, 1]]), 0); assert.equal(K.linearCKA([[1, 0], [0, 1]], null), 0);
  assert.equal(K.linearCKA([[NaN, 0], [0, 1]], [[1, 0], [0, 1]]), 0);
});

test('vecOk/matOk: empty rows are not data', () => {
  assert.deepEqual(K.subRow([[]], []), []);
  assert.deepEqual(K.colMean([[]]), []);
  assert.deepEqual(K.transpose([[]]), []);
});

test('identity and symEig size caps are exact', () => {
  assert.equal(K.identity(1).length, 1); assert.equal(K.identity(512).length, 512); assert.deepEqual(K.identity(513), []); assert.deepEqual(K.identity(0), []);
  const diag = (n) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? n - i : 0)));
  assert.equal(K.symEig(diag(512)).values.length, 512);
  assert.deepEqual(K.symEig(diag(513)), { values: [], vectors: [], sweeps: 0 });
});

test('symEig: an already-diagonal matrix needs zero sweeps; a full one needs some but never more than maxSweeps', () => {
  assert.equal(K.symEig([[3, 0, 0], [0, 2, 0], [0, 0, 1]]).sweeps, 0);
  const S = [[4, 1, 2], [1, 3, 0.5], [2, 0.5, 5]];
  const r = K.symEig(S); assert.ok(r.sweeps >= 1 && r.sweeps < 60, 'converges: ' + r.sweeps);
  assert.equal(K.symEig(S, 0).sweeps, 0);
  assert.equal(K.symEig(S, 1).sweeps, 1);
  assert.equal(K.symEig(S, 2).sweeps >= 1, true);
  assert.deepEqual(K.symEig([[0, 0], [0, 0]]).values, [0, 0]);      // zero off-diagonal element is skipped, not divided by
  const t = K.symEig([[1, 1e-200], [1e-200, 2]]); assert.deepEqual(t.values, [2, 1]);    // tiny but non-zero off-diagonal: handled
});

test('pcaFit: k = 1, k = rank, single-row, scale-robust component count, and bad inputs return the empty fit', () => {
  const Y = randMat(10, 6), empty = { mean: [], components: [], variance: [] };
  assert.equal(K.pcaFit(Y, 1).components.length, 1);
  assert.equal(K.pcaFit([[0, 0], [2, 2]], 5).components.length, 1);          // two rows → one axis
  assert.equal(K.pcaFit([[1], [2], [3]], 3).components.length, 1);           // one column → one axis
  assert.equal(K.pcaFit(Y.map((r) => r.map((v) => v * 1e6)), 99).components.length, 6);   // huge scale: no spurious extra axis
  assert.equal(K.pcaFit(randMat(4, 20).map((r) => r.map((v) => v * 1e6)), 99).components.length, 3);   // n−1 cap holds at any scale
  for (let seed = 1; seed <= 16; seed++) {             // the n−1 cap holds whatever sign the numerical noise on the null axis takes
    const r2 = K.mulberry32(seed), g2 = () => { let u = 0, v = 0; while (u === 0) u = r2(); while (v === 0) v = r2(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    const M = Array.from({ length: 4 }, () => Array.from({ length: 12 }, () => 1e8 * g2()));
    assert.equal(K.pcaFit(M, 99).components.length, 3, 'seed ' + seed);
  }
  assert.deepEqual(K.pcaFit(null, 2), empty); assert.deepEqual(K.pcaFit('x', 2), empty); assert.deepEqual(K.pcaFit([[NaN, 1], [2, 3]], 2), empty);
  assert.deepEqual(K.pcaFit(Y, 1.5), empty); assert.deepEqual(K.pcaFit(Y, 0), empty); assert.deepEqual(K.pcaFit(Y, -3), empty); assert.deepEqual(K.pcaFit(Y, '2'), empty);
  assert.equal(K.pcaFit([[1, 2]], 2).components.length, 0);
});

test('pcaProject / subRow: each defect alone returns []', () => {
  const p = K.pcaFit(randMat(8, 3), 2), X = [[1, 2, 3]];
  assert.equal(K.pcaProject(p, X).length, 1);
  assert.deepEqual(K.pcaProject(null, X), []);
  assert.deepEqual(K.pcaProject(p, [[NaN, 1, 2]]), []);
  assert.deepEqual(K.pcaProject({ ...p, components: [] }, X), []);
  assert.deepEqual(K.pcaProject({ ...p, mean: [NaN, 0, 0] }, X), []);
  assert.deepEqual(K.pcaProject({ ...p, mean: [0, 0] }, X), []);
  assert.deepEqual(K.pcaProject({ ...p, components: [[1, 0]] }, X), []);
  assert.deepEqual(K.subRow([[NaN, 1]], [0, 0]), []);
  assert.deepEqual(K.subRow([[1, 2]], [NaN, 0]), []);
  assert.deepEqual(K.subRow([[1, 2]], [0]), []);
  assert.deepEqual(K.subRow([[1, 2]], [0, 1]), [[1, 1]]);
});

test('sameShape guards (procrustes, retrievalScore): each defect alone returns the safe value', () => {
  const good = [[1, 0], [0, 1]];
  const defects = [['X not a matrix', [[NaN, 0], [0, 1]], good], ['Y not a matrix', good, [[0, 1], [NaN, 1]]], ['row mismatch', [[1, 0], [0, 1], [1, 1]], good], ['width mismatch', [[1, 0, 0], [0, 1, 0]], good]];
  for (const [label, X, Y] of defects) {
    assert.deepEqual(K.procrustes(X, Y), { Q: [], rank: 0 }, 'procrustes: ' + label);
    assert.deepEqual(K.retrievalScore(X, Y), SAFE_SCORE, 'retrievalScore: ' + label);
  }
  assert.equal(K.retrievalScore(good, good).n, 2);
  assert.equal(K.procrustes(good, good).rank, 2);
});

test('nearest: each defect alone returns []', () => {
  const T = [[1, 0], [0, 1]];
  assert.equal(K.nearest([1, 0], T, 2).length, 2);
  assert.deepEqual(K.nearest([NaN, 0], T, 2), []);
  assert.deepEqual(K.nearest([1, 0], [[NaN, 0], [0, 1]], 2), []);
  assert.deepEqual(K.nearest([1, 0, 0], T, 2), []);
  assert.deepEqual(K.nearest([1, 0], T, 1.5), []);
  assert.deepEqual(K.nearest([1, 0], T, 0), []);
  assert.deepEqual(K.nearest([1, 0], T, '2'), []);
  assert.equal(K.nearest([1, 0], T, 1).length, 1);
});

test('makeSpace / fitRotation: each defect alone is refused; k = 1 works', () => {
  const X = randMat(12, 5), Z = randMat(12, 5);
  const sp = K.makeSpace({ poolA: X, poolB: Z, k: 1 }); assert.equal(sp.ok, true); assert.equal(sp.k, 1);
  assert.equal(K.makeSpace({ poolA: [[NaN, 1]], poolB: Z, k: 3 }).ok, false);
  assert.equal(K.makeSpace({ poolA: X, poolB: [[NaN, 1]], k: 3 }).ok, false);
  assert.equal(K.makeSpace({ poolA: X, poolB: Z, k: 2.5 }).ok, false);
  assert.equal(K.makeSpace({ poolA: X, poolB: Z, k: 0 }).ok, false);
  assert.equal(K.makeSpace({ poolA: X, poolB: Z, k: -1 }).ok, false);
  assert.equal(K.makeSpace({ poolA: [[1, 2]], poolB: Z, k: 3 }).ok, false);
  const sp3 = K.makeSpace({ poolA: X, poolB: Z, k: 3 });
  assert.equal(K.fitRotation(sp3, X.slice(0, 4), Z.slice(0, 4)).ok, true);
  assert.equal(K.fitRotation({ ...sp3, ok: false }, X.slice(0, 4), Z.slice(0, 4)).ok, false);
  assert.equal(K.fitRotation(sp3, [[NaN, 1, 2, 3, 4]], Z.slice(0, 1)).ok, false);
  assert.equal(K.fitRotation(sp3, X.slice(0, 1), [[NaN, 1, 2, 3, 4]]).ok, false);
  assert.equal(K.fitRotation(sp3, X.slice(0, 4), Z.slice(0, 3)).ok, false);
  assert.equal(K.fitRotation(sp3, [[1, 2]], [[1, 2]]).ok, false);
  assert.deepEqual(K.fitRotation(sp3, null, null), { ok: false, k: 0, rank: 0, Q: [], pcaA: null, pcaB: null });
  assert.deepEqual(K.applyRotation('x', [[1]]), []); assert.deepEqual(K.applyRotation([[1]], 'x'), []);
});

test('sampleIdx / corruptView boundaries', () => {
  assert.deepEqual(K.sampleIdx(1, 1, K.mulberry32(1)), [0]);
  assert.deepEqual(K.sampleIdx(0, 3, K.mulberry32(1)), []);
  assert.deepEqual(K.sampleIdx(2.5, 1, K.mulberry32(1)), []);
  assert.deepEqual(K.sampleIdx(3, 1.5, K.mulberry32(1)), []);
  assert.deepEqual(K.sampleIdx(3, 2, 'rng'), []);
  assert.equal(K.sampleIdx(1e6, 2, K.mulberry32(1)).length, 2);
  assert.deepEqual(K.sampleIdx(1e6 + 1, 2, K.mulberry32(1)), []);
  const seq = (...v) => { let i = 0; return () => v[i++ % v.length]; };
  assert.equal(K.corruptView('a b c d', seq(0.1, 0.1, 0.9, 0.9, 0.9)), 'd c');         // keeps exactly two words (c, d); both survive the >= 2 test
  assert.equal(K.corruptView('a b c d', () => 0.4), 'b a');                              // rng() = 0.4 is NOT > 0.4 → all dropped → falls back to the first two
  assert.equal(K.corruptView('a b', () => 0.9), 'b a');                                  // exactly two words still gets shuffled
  assert.equal(K.corruptView('a b', () => 0.1), 'b a');                                  // all dropped → first two → shuffled
  assert.equal(K.corruptView('a', () => 0.9), 'a');
});

test('curve: defaults (k = 24, reps = 8, seed = 7) and explicit options are each honoured', () => {
  const w = world({ n: 100, d: 30, dim: 40, noise: 0.1 });
  const data = { poolA: w.A.slice(0, 70), poolB: w.B.slice(0, 70), testA: w.A.slice(70), testB: w.B.slice(70), anchorsByMode: { good: { A: w.A.slice(0, 70), B: w.B.slice(0, 70) } } };
  const dflt = K.curve(data, [10], { modes: ['good'] }).good[0];
  assert.equal(dflt.reps, 8);
  const explicitDefaults = K.curve(data, [10], { k: 24, reps: 8, seed: 7, modes: ['good'] }).good[0];
  assert.deepEqual(dflt, explicitDefaults);
  assert.notDeepEqual(dflt, K.curve(data, [10], { k: 24, reps: 8, seed: 8, modes: ['good'] }).good[0]);
  assert.notDeepEqual(dflt, K.curve(data, [10], { k: 6, reps: 8, seed: 7, modes: ['good'] }).good[0]);
  assert.equal(K.curve(data, [10], { reps: 3, modes: ['good'] }).good[0].reps, 3);
  assert.equal(K.curve(data, [10], { reps: 0, modes: ['good'] }).good[0].reps, 1);    // at least one draw
  assert.deepEqual(Object.keys(K.curve(data, [10])), ['good']);                        // default modes, only the one present is returned
});

test('curve: sd and mean are the textbook ones (two draws reproduced by hand)', () => {
  const w = world({ n: 100, d: 30, dim: 40, noise: 0.3 });
  const data = { poolA: w.A.slice(0, 70), poolB: w.B.slice(0, 70), testA: w.A.slice(70), testB: w.B.slice(70), anchorsByMode: { good: { A: w.A.slice(0, 70), B: w.B.slice(0, 70) } } };
  const one = (seed) => K.curve(data, [6], { k: 12, reps: 1, seed, modes: ['good'] }).good[0];
  const a = one(5), b = one(5.031);                       // seed·1000 + r·31 + n: draw r = 1 at seed 5 ≡ draw r = 0 at seed 5.031
  const two = K.curve(data, [6], { k: 12, reps: 2, seed: 5, modes: ['good'] }).good[0];
  assert.notEqual(a.top1, b.top1, 'the two draws must differ for this check to mean anything');
  close(two.top1, (a.top1 + b.top1) / 2, 1e-12); close(two.mrr, (a.mrr + b.mrr) / 2, 1e-12); close(two.margin, (a.margin + b.margin) / 2, 1e-12);
  close(two.top1sd, Math.abs(a.top1 - b.top1) / Math.SQRT2, 1e-12);
  assert.equal(two.reps, 2); assert.equal(a.top1sd, 0);
});

test('curve: each defect alone yields no result for that mode (or none at all)', () => {
  const w = world({ n: 100, d: 30, dim: 40, noise: 0.1 }), ok = { A: w.A.slice(0, 70), B: w.B.slice(0, 70) };
  const base = { poolA: w.A.slice(0, 70), poolB: w.B.slice(0, 70), testA: w.A.slice(70), testB: w.B.slice(70), anchorsByMode: { good: ok } };
  const run = (patch) => Object.keys(K.curve({ ...base, ...patch }, [5], { k: 8, reps: 1, modes: ['good'] }));
  assert.deepEqual(run({}), ['good']);
  assert.deepEqual(run({ poolA: [[NaN, 1]] }), []); assert.deepEqual(run({ poolB: null }), []);
  assert.deepEqual(run({ testA: [[NaN, 1]] }), []); assert.deepEqual(run({ testB: [] }), []);
  assert.deepEqual(run({ anchorsByMode: { good: { A: [[NaN, 1]], B: ok.B } } }), []);
  assert.deepEqual(run({ anchorsByMode: { good: { A: ok.A, B: [[NaN, 1]] } } }), []);
  assert.deepEqual(run({ anchorsByMode: { good: { A: ok.A, B: ok.B.slice(0, 60) } } }), []);
  assert.deepEqual(run({ anchorsByMode: {} }), []); assert.deepEqual(run({ anchorsByMode: null }), []);
  assert.deepEqual(Object.keys(K.curve(base, 'x', { modes: ['good'] })), []);
});
