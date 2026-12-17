import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mulberry32 } from '../src/kernel.mjs';
import * as N from '../src/nn.mjs';

const be = N.cpuBackend;
const near = (a, b, tol = 1e-4, m = '') => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b)), `${m} ${a} vs ${b}`);
const rnd = (n, seed) => { const r = mulberry32(seed); return Float32Array.from({ length: n }, () => r() * 2 - 1); };

test('gemm: all four transpose layouts equal a naive reference', () => {
  const M = 5, K = 7, Nn = 4, A = rnd(M * K, 1), Bm = rnd(K * Nn, 2);
  const At = new Float32Array(K * M), Bt = new Float32Array(Nn * K);
  for (let i = 0; i < M; i++) for (let k = 0; k < K; k++) At[k * M + i] = A[i * K + k];
  for (let k = 0; k < K; k++) for (let j = 0; j < Nn; j++) Bt[j * K + k] = Bm[k * Nn + j];
  const ref = new Float32Array(M * Nn);
  for (let i = 0; i < M; i++) for (let j = 0; j < Nn; j++) { let s = 0; for (let k = 0; k < K; k++) s += A[i * K + k] * Bm[k * Nn + j]; ref[i * Nn + j] = s; }
  for (const [a, b, ta, tb] of [[A, Bm, false, false], [At, Bm, true, false], [A, Bt, false, true], [At, Bt, true, true]]) {
    const c = N.gemmCPU(a, b, M, K, Nn, ta, tb); assert.equal(c.length, M * Nn);
    for (let i = 0; i < c.length; i++) near(c[i], ref[i], 1e-5, `tA=${ta} tB=${tb} [${i}]`);
  }
  const z = N.gemmCPU(new Float32Array(6), rnd(6, 3), 2, 3, 2); assert.deepEqual(Array.from(z), [0, 0, 0, 0]);       // zero entries skipped, result still exact
  const mixed = N.gemmCPU(Float32Array.from([0, 2]), Float32Array.from([5, 7, 11, 13]), 1, 2, 2); assert.deepEqual(Array.from(mixed), [22, 26]);
});

test('gemm backend is async and matches', async () => {
  const c = await be.gemm(Float32Array.from([1, 2, 3, 4]), Float32Array.from([1, 0, 0, 1]), 2, 2, 2, false, false);
  assert.deepEqual(Array.from(c), [1, 2, 3, 4]); assert.equal(be.name, 'cpu');
});

test('init: He scale, determinism, zero bias', () => {
  const L = N.initLinear(mulberry32(1), 400, 50), L2 = N.initLinear(mulberry32(1), 400, 50);
  assert.deepEqual(L.W, L2.W); assert.equal(L.W.length, 20000); assert.equal(L.b.length, 50);
  let s = 0; for (const w of L.W) s += w * w; near(Math.sqrt(s / L.W.length), Math.sqrt(2 / 400), 0.1);
  assert.ok(L.b.every((x) => x === 0) && L.gW.every((x) => x === 0));
  let mean = 0, sq = 0; const r = mulberry32(4); for (let i = 0; i < 5000; i++) { const g = N.randn(r); mean += g; sq += g * g; } near(mean / 5000, 0, 0.05); near(sq / 5000, 1, 0.1);
});

test('linear layer: forward exact, backward = finite differences', async () => {
  const L = N.initLinear(mulberry32(2), 3, 2); L.W.set([1, 2, 3, 4, 5, 6]); L.b.set([0.5, -0.5]);
  const x = Float32Array.from([1, 0, -1, 2, 1, 1]);
  const y = await N.linearForward(be, L, x, 2); assert.deepEqual(Array.from(y), [1 - 5 + 0.5, 2 - 6 - 0.5, 2 + 3 + 5 + 0.5, 4 + 4 + 6 - 0.5]);
  const dy = Float32Array.from([1, -1, 0.5, 2]);
  const dx = await N.linearBackward(be, L, x, dy, 2, true);
  const f = async (xx) => { const o = await N.linearForward(be, L, xx, 2); let s = 0; for (let i = 0; i < 4; i++) s += o[i] * dy[i]; return s; };
  for (let i = 0; i < 6; i++) { const e = 1e-2, p = Float32Array.from(x), q = Float32Array.from(x); p[i] += e; q[i] -= e; near(dx[i], (await f(p) - await f(q)) / (2 * e), 1e-3, 'dx' + i); }
  for (let i = 0; i < 6; i++) { const e = 1e-2, o = L.W[i]; L.W[i] = o + e; const a = await f(x); L.W[i] = o - e; const b = await f(x); L.W[i] = o; near(L.gW[i], (a - b) / (2 * e), 1e-3, 'dW' + i); }
  near(L.gb[0], 1.5, 1e-6); near(L.gb[1], 1, 1e-6);
  const before = Array.from(L.gW); await N.linearBackward(be, L, x, dy, 2, false); for (let i = 0; i < 6; i++) near(L.gW[i], 2 * before[i], 1e-5, 'accumulates');
  assert.equal(await N.linearBackward(be, L, x, dy, 2, false), null);
});

test('relu and its backward', () => {
  assert.deepEqual(Array.from(N.relu(Float32Array.from([-1, 0, 2]))), [0, 0, 2]);
  assert.deepEqual(Array.from(N.reluBackward(Float32Array.from([5, 5, 5]), Float32Array.from([-1, 0, 2]))), [0, 0, 5]);
});

test('MLP: forward shapes, last-layer ReLU switch, full backward = finite differences', async () => {
  for (const lastRelu of [false, true]) {
    const mlp = N.makeMLP(mulberry32(5), [4, 6, 3], lastRelu), x = rnd(3 * 4, 6), B = 3, dOut = rnd(3 * 3, 7);
    const c = await N.mlpForward(be, mlp, x, B); assert.equal(c.out.length, 9); assert.equal(c.ins.length, 2); assert.equal(c.pres.length, 2);
    assert.equal(lastRelu ? c.out.every((v) => v >= 0) : c.out.some((v) => v < 0), true);
    for (const L of mlp.layers) { L.gW.fill(0); L.gb.fill(0); }
    const dX = await N.mlpBackward(be, mlp, c, dOut, B, true);
    const f = async () => { const o = (await N.mlpForward(be, mlp, x, B)).out; let s = 0; for (let i = 0; i < 9; i++) s += o[i] * dOut[i]; return s; };
    for (const L of mlp.layers) for (const [arr, g] of [[L.W, L.gW], [L.b, L.gb]]) for (const i of [0, arr.length - 1]) {
      const e = 1e-2, o = arr[i]; arr[i] = o + e; const a = await f(); arr[i] = o - e; const b = await f(); arr[i] = o; near(g[i], (a - b) / (2 * e), 2e-2, 'param');
    }
    const i = 1, e = 1e-2, o = x[i]; x[i] = o + e; const a = await f(); x[i] = o - e; const b = await f(); x[i] = o; near(dX[i], (a - b) / (2 * e), 2e-2, 'input');
    assert.equal(await N.mlpBackward(be, mlp, c, dOut, B, false), null);
  }
});

test('embedding: lookup layout, backward scatter-adds repeated tokens', () => {
  const emb = N.makeEmbedding(mulberry32(1), 5, 3); emb.E.set([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]);
  const ids = Int32Array.from([1, 2, 1, 4]); const X = N.embedLookup(emb, ids, 2, 2);
  assert.deepEqual(Array.from(X), [1, 1, 1, 2, 2, 2, 1, 1, 1, 4, 4, 4]);
  N.embedBackward(emb, ids, Float32Array.from({ length: 12 }, (_, i) => i), 2, 2);
  assert.deepEqual(Array.from(emb.gE.slice(3, 6)), [0 + 6, 1 + 7, 2 + 8]);        // token 1 used at rows 0 and 2
  assert.deepEqual(Array.from(emb.gE.slice(6, 9)), [3, 4, 5]); assert.deepEqual(Array.from(emb.gE.slice(12, 15)), [9, 10, 11]); assert.deepEqual(Array.from(emb.gE.slice(0, 3)), [0, 0, 0]);
});

test('encoders: shapes for image and text, deterministic init, gradients of a text encoder match finite differences', async () => {
  const img = N.makeEncoder({ kind: 'image', inDim: 12, hidden: 8, feat: 6, projHidden: 6, k: 3 }, 1), txt = N.makeEncoder({ kind: 'text', vocab: 9, seqLen: 4, embDim: 3, hidden: 8, feat: 6, projHidden: 6, k: 3 }, 1);
  assert.equal(img.inDim, 12); assert.equal(txt.inDim, 12); assert.equal(txt.emb.E.length, 27);
  const fi = await N.encoderForward(be, img, rnd(5 * 12, 2), 5, true); assert.equal(fi.h.length, 30); assert.equal(fi.z.length, 15);
  assert.equal((await N.encoderForward(be, img, rnd(5 * 12, 2), 5, false)).z, undefined);
  const again = N.makeEncoder({ kind: 'text', vocab: 9, seqLen: 4, embDim: 3, hidden: 8, feat: 6, projHidden: 6, k: 3 }, 1); assert.deepEqual(again.emb.E, txt.emb.E);
  const ids = Int32Array.from([1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3]), B = 3, dz = rnd(9, 9);
  const params = N.encoderParams(txt); N.zeroGrads(params);
  const f = await N.encoderForward(be, txt, ids, B, true); await N.encoderBackward(be, txt, ids, f, dz, null, B);
  const loss = async () => { const o = (await N.encoderForward(be, txt, ids, B, true)).z; let s = 0; for (let i = 0; i < 9; i++) s += o[i] * dz[i]; return s; };
  let checked = 0;
  for (const p of params) for (const i of [0, p.w.length >> 1, p.w.length - 1]) {
    const e = 5e-3, o = p.w[i]; p.w[i] = o + e; const a = await loss(); p.w[i] = o - e; const b = await loss(); p.w[i] = o;
    const num = (a - b) / (2 * e); if (Math.abs(num) > 1e-3 || Math.abs(p.g[i]) > 1e-3) { near(p.g[i], num, 5e-2, 'enc'); checked++; }
  }
  assert.ok(checked > 8);
  // with an extra feature-gradient path (the next-token head uses it)
  N.zeroGrads(params); const f2 = await N.encoderForward(be, txt, ids, B, false); const dh = rnd(18, 10);
  await N.encoderBackward(be, txt, ids, f2, null, dh, B); assert.ok(params.some((p) => p.g.some((g) => g !== 0)));
});

test('encoderParams: decay flags (weights decay, biases and embeddings do not), head included when present', () => {
  const t = N.makeEncoder({ kind: 'text', vocab: 5, seqLen: 3, embDim: 2, hidden: 4, feat: 4, projHidden: 4, k: 2 }, 1);
  const ps = N.encoderParams(t); assert.equal(ps.length, 4 * 2 + 1); assert.equal(ps.filter((p) => p.decay).length, 4);
  t.head = N.initLinear(mulberry32(1), 4, 2); assert.equal(N.encoderParams(t).length, 4 * 2 + 1 + 2);
  const im = N.makeEncoder({ kind: 'image', inDim: 6, hidden: 4, feat: 4, projHidden: 4, k: 2 }, 1); assert.equal(N.encoderParams(im).length, 8);
  for (const p of ps) p.g.fill(3); N.zeroGrads(ps); assert.ok(ps.every((p) => p.g.every((g) => g === 0)));
});

test('AdamW: first step is exactly lr·sign-ish, decay only on flagged params, clipping scales the gradient, state persists', () => {
  const w = Float32Array.from([1, -2]), g = Float32Array.from([0.5, -0.25]), p = { w, g, decay: true };
  const gn = N.adamStep([p], 1, { lr: 0.1, wd: 0, clip: 0 });
  near(gn, Math.sqrt(0.3125), 1e-6); near(w[0], 1 - 0.1, 1e-4); near(w[1], -2 + 0.1, 1e-4);        // m̂ = g, v̂ = g² → step = lr·g/(|g|+eps) = ±lr
  assert.ok(p.m && p.v); near(p.m[0], 0.05, 1e-6); near(p.v[0], 0.001 * 0.25, 1e-9);
  const w2 = Float32Array.from([1]), p2 = { w: w2, g: Float32Array.from([0]), decay: true }, p3 = { w: Float32Array.from([1]), g: Float32Array.from([0]), decay: false };
  N.adamStep([p2, p3], 1, { lr: 0.1, wd: 0.5, clip: 0 }); near(w2[0], 1 - 0.1 * 0.5, 1e-6); assert.equal(p3.w[0], 1);
  const a = { w: Float32Array.from([0]), g: Float32Array.from([30, 40]).subarray(0, 1), decay: false }, b = { w: Float32Array.from([0]), g: Float32Array.from([40]), decay: false };
  const g2 = N.adamStep([a, b], 1, { lr: 0.1, wd: 0, clip: 1 }); near(g2, 50, 1e-6);            // returns the pre-clip norm
  near(a.m[0], 0.1 * 30 * (1 / 50), 1e-5); near(b.m[0], 0.1 * 40 * (1 / 50), 1e-5);              // gradients were scaled by clip/‖g‖
  const c = { w: Float32Array.from([0]), g: Float32Array.from([0.5]), decay: false }; N.adamStep([c], 1, { clip: 1, lr: 0 }); near(c.m[0], 0.05, 1e-6);   // below the clip: untouched
  const d = { w: Float32Array.from([0]), g: Float32Array.from([1]), decay: false }; N.adamStep([d], 1, { clip: 1, lr: 0 }); near(d.m[0], 0.1, 1e-6);       // exactly at the clip: untouched
  const e = { w: Float32Array.from([0]), g: Float32Array.from([1]), decay: false }; N.adamStep([e], 1, { lr: 0.1, wd: 0 }); N.adamStep([e], 2, { lr: 0.1, wd: 0 }); assert.ok(e.w[0] < -0.15);
});

test('lrAt: warm-up, cosine decay to 5 % of base, guards', () => {
  near(N.lrAt(0, 1000, 1, 50), 1 / 50, 1e-9); near(N.lrAt(49, 1000, 1, 50), 1, 1e-9);
  near(N.lrAt(50, 1000, 1, 50), 1, 1e-9); near(N.lrAt(1000, 1000, 1, 50), 0.05, 1e-9);
  near(N.lrAt(525, 1000, 1, 50), 0.05 + 0.95 * 0.5, 1e-3);
  assert.ok(N.lrAt(300, 1000, 1, 50) > N.lrAt(600, 1000, 1, 50));
  assert.equal(N.lrAt(5, 0, 1), 0); assert.equal(N.lrAt(5, 100, 0), 0); assert.equal(N.lrAt(5, -1, 1), 0);
  near(N.lrAt(2000, 1000, 1, 50), 0.05, 1e-9);                                                  // never below the floor
  near(N.lrAt(10, 1000, 2), 2 * 11 / 50, 1e-9);
});

const toxic = (fatal) => new Proxy({}, { get() { throw Object.assign(new Error('boom'), { fatal }); } });
test('the exported edge: a malformed argument gives null, never an exception', async () => {
  assert.equal(N.relu(null), null);
  assert.equal(N.relu(toxic(false)), null);
  assert.equal(N.randn(null), null);
  assert.equal(N.makeMLP(null), null);
  assert.equal(N.encoderParams(null), null);
  assert.equal(N.adamStep(null), null);
  assert.equal(await N.linearForward(toxic(false), null, null, 1), null);
  assert.equal(await N.mlpForward(null, null, null, 1), null);
});
test('the exported edge: a function that returns nothing still returns nothing', () => {
  assert.equal(N.zeroGrads([]), undefined);
});
test('the exported edge: an error marked fatal still propagates, sync and async', async () => {
  assert.throws(() => N.relu(toxic(true)), /boom/);
  await assert.rejects(N.linearForward(toxic(true), { nIn: 1, nOut: 1, W: new Float32Array(1), b: new Float32Array(1) }, new Float32Array(1), 1), /boom/);
  const lost = { gemm: async () => { throw Object.assign(new Error('gpu lost'), { fatal: true }); } };
  await assert.rejects(N.linearForward(lost, { nIn: 1, nOut: 1, W: new Float32Array(1), b: new Float32Array(1) }, new Float32Array(1), 1), /gpu lost/);
  const flaky = { gemm: async () => { throw new Error('plain'); } };
  assert.equal(await N.linearForward(flaky, { nIn: 1, nOut: 1, W: new Float32Array(1), b: new Float32Array(1) }, new Float32Array(1), 1), null);
});
