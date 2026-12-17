import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mulberry32 } from '../src/kernel.mjs';
import * as J from '../src/jepa.mjs';
import { randn } from '../src/nn.mjs';

const near = (a, b, tol = 1e-6, m = '') => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b)), `${m} ${a} vs ${b}`);
const gaussArr = (n, seed, sc = 1, off = 0) => { const r = mulberry32(seed); return Float64Array.from({ length: n }, () => off + sc * randn(r)); };

test('Epps–Pulley grid: half-line knots, doubled trapezoid weights, Gaussian window', () => {
  const g = J.epGrid();
  assert.equal(g.t.length, 8); assert.equal(g.w.length, 8); assert.equal(g.phi0.length, 8);
  near(g.t[0], 0.625); near(g.t[7], 5);
  g.t.forEach((t, j) => { near(g.phi0[j], Math.exp(-t * t / 2)); });
  near(g.w[0], 2 * 0.625 * Math.exp(-(0.625 ** 2) / 2)); near(g.w[7], 2 * 0.3125 * Math.exp(-25 / 2));      // last knot has half weight
  let integral = 0; for (const w of g.w) integral += w;       // ∫_{−5}^{5} e^{−t²/2} dt ≈ √(2π), minus the dropped t = 0 knot (weight dt, integrand 0 there)
  near(integral + 0.625, Math.sqrt(2 * Math.PI), 0.05);
  const fine = J.epGrid(201, 5); let I = 0; for (const w of fine.w) I += w; near(I + 0.05, Math.sqrt(2 * Math.PI), 1e-3);
  assert.equal(J.epGrid(5, 2).t.length, 2); near(J.epGrid(5, 2).t[1], 2);
});

test('epStat: ≈0 on Gaussian samples, large on shifted/scaled/two-point data, and its gradient matches finite differences', () => {
  const grid = J.epGrid(), N = 2000;
  const gauss = J.epStat(gaussArr(N, 1), grid).stat, shifted = J.epStat(gaussArr(N, 1, 1, 1.5), grid).stat, wide = J.epStat(gaussArr(N, 1, 3), grid).stat, narrow = J.epStat(gaussArr(N, 1, 0.2), grid).stat;
  const twoPoint = J.epStat(Float64Array.from({ length: N }, (_, i) => (i % 2 ? 1 : -1)), grid).stat;
  assert.ok(gauss < 3, 'gaussian ' + gauss); for (const s of [shifted, wide, narrow, twoPoint]) assert.ok(s > 10 * gauss + 15, 'non-gaussian ' + s);
  const p = gaussArr(12, 4, 1.3, 0.4), { grad } = J.epStat(p, grid);
  for (let i = 0; i < 12; i++) { const e = 1e-5, q = Float64Array.from(p), r = Float64Array.from(p); q[i] += e; r[i] -= e; near(grad[i], (J.epStat(q, grid).stat - J.epStat(r, grid).stat) / (2 * e), 1e-4, 'ep grad ' + i); }
  const z = J.epStat(new Float64Array(0), grid); assert.equal(z.stat, 0); assert.equal(z.grad.length, 0);
  const one = J.epStat(Float64Array.from([0]), grid); assert.ok(one.stat > 0);
});

test('slice directions are unit vectors, deterministic, and cover the sphere', () => {
  const D = J.sliceDirs(mulberry32(1), 50, 8); assert.equal(D.length, 400);
  for (let s = 0; s < 50; s++) { let n = 0; for (let j = 0; j < 8; j++) n += D[s * 8 + j] ** 2; near(n, 1, 1e-9); }
  assert.deepEqual(J.sliceDirs(mulberry32(1), 5, 3), J.sliceDirs(mulberry32(1), 5, 3)); assert.notDeepEqual(J.sliceDirs(mulberry32(1), 5, 3), J.sliceDirs(mulberry32(2), 5, 3));
  let mean = 0; for (let i = 0; i < D.length; i++) mean += D[i]; assert.ok(Math.abs(mean / D.length) < 0.05);
});

test('invariance: exact value, zero iff all views agree, gradient = 2(z − mean)/n and sums to zero per item', () => {
  // B=2 items, V=2 views, k=2. view-major: rows [v0b0, v0b1, v1b0, v1b1]
  const Z = Float32Array.from([1, 0, 0, 0, 3, 2, 0, 4]);   // item0: (1,0) vs (3,2); item1: (0,0) vs (0,4)
  const { loss, grad } = J.invariance(Z, 2, 2, 2);
  // item0 mean (2,1): deviations (-1,-1),(1,1) → 4 ; item1 mean (0,2): (0,-2),(0,2) → 8 ; total 12 / (B V k = 8)
  near(loss, 12 / 8);
  [-1, -1, 0, -2, 1, 1, 0, 2].forEach((x, i) => near(grad[i], (2 * x) / 8, 1e-6, 'inv grad exact'));
  for (let j = 0; j < 2; j++) near(grad[0 * 2 + j] + grad[2 * 2 + j], 0, 1e-9);
  const same = Float32Array.from([1, 2, 3, 4, 1, 2, 3, 4]); assert.equal(J.invariance(same, 2, 2, 2).loss, 0);
  const three = Float32Array.from([0, 3, 6]); near(J.invariance(three, 1, 3, 1).loss, (9 + 0 + 9) / 3);    // V = 3 views
  assert.equal(J.invariance(Z, 2, 2, 3).loss, 0); assert.equal(J.invariance(Z, 0, 2, 2).loss, 0); assert.equal(J.invariance(Z, 2, 0, 2).loss, 0); assert.equal(J.invariance(Z, 2, 2, 0).loss, 0);
  const fd = (i) => { const e = 1e-3, a = Float32Array.from(Z), b = Float32Array.from(Z); a[i] += e; b[i] -= e; return (J.invariance(a, 2, 2, 2).loss - J.invariance(b, 2, 2, 2).loss) / (2 * e); };
  for (let i = 0; i < 8; i++) near(grad[i], fd(i), 1e-3, 'inv grad');
});

test('SIGReg: small for isotropic Gaussian embeddings, huge for collapsed / low-rank ones, averaged over views and slices, gradient correct', () => {
  const B = 256, V = 2, k = 4, grid = J.epGrid(), dirs = J.sliceDirs(mulberry32(3), 16, k);
  const mk = (f) => { const r = mulberry32(5), Z = new Float32Array(V * B * k); for (let i = 0; i < Z.length; i++) Z[i] = f(r, i); return Z; };
  const good = J.sigreg(mk((r) => randn(r)), B, V, k, dirs, grid).loss;
  const collapsed = J.sigreg(mk(() => 0.3), B, V, k, dirs, grid).loss;
  const lowrank = J.sigreg(mk((r, i) => (i % k === 0 ? randn(r) : 0)), B, V, k, dirs, grid).loss;
  const scaled = J.sigreg(mk((r) => 3 * randn(r)), B, V, k, dirs, grid).loss;
  assert.ok(good < 3, 'good ' + good); for (const x of [collapsed, lowrank, scaled]) assert.ok(x > 5 * good + 20, 'bad ' + x);
  // average over views: identical views → same loss as one view
  const one = mk((r) => randn(r)).subarray(0, B * k); const dbl = new Float32Array(2 * B * k); dbl.set(one, 0); dbl.set(one, B * k);
  near(J.sigreg(dbl, B, 2, k, dirs, grid).loss, J.sigreg(one, B, 1, k, dirs, grid).loss, 1e-9);
  // average over slices: loss with 2 slices is the mean of the two single-slice losses
  const d2 = J.sliceDirs(mulberry32(8), 2, k), Z = mk((r) => randn(r) * 1.4);
  near(J.sigreg(Z, B, V, k, d2, grid).loss, (J.sigreg(Z, B, V, k, d2.slice(0, k), grid).loss + J.sigreg(Z, B, V, k, d2.slice(k), grid).loss) / 2, 1e-9);
  // gradient
  const b = 8, kk = 3, Zs = Float32Array.from({ length: 2 * b * kk }, (_, i) => 0.7 * Math.sin(i * 1.7) + 0.3), ds = J.sliceDirs(mulberry32(2), 5, kk);
  const { grad } = J.sigreg(Zs, b, 2, kk, ds, grid);
  for (const i of [0, 5, 17, 30, 47]) { const e = 1e-3, p = Float32Array.from(Zs), q = Float32Array.from(Zs); p[i] += e; q[i] -= e; near(grad[i], (J.sigreg(p, b, 2, kk, ds, grid).loss - J.sigreg(q, b, 2, kk, ds, grid).loss) / (2 * e), 2e-2, 'sig grad ' + i); }
  assert.equal(J.sigreg(Zs, 0, 2, kk, ds, grid).loss, 0); assert.equal(J.sigreg(Zs, b, 2, kk, new Float64Array(0), grid).loss, 0); assert.equal(J.sigreg(Zs.subarray(1), b, 2, kk, ds, grid).loss, 0); assert.equal(J.sigreg(Zs, b, 0, kk, ds, grid).loss, 0); assert.equal(J.sigreg(Zs, b, 2, 0, ds, grid).loss, 0);
});

test('LeJEPA: (1−λ)·invariance + λ·SIGReg, with the combined gradient', () => {
  const B = 16, V = 2, k = 3, r = mulberry32(2), Z = Float32Array.from({ length: V * B * k }, () => randn(r) * 1.2);
  const grid = J.epGrid(), lam = 0.3;
  const out = J.lejepa(Z, B, V, k, { lambda: lam, rng: mulberry32(7), slices: 6, grid });
  const inv = J.invariance(Z, B, V, k), sg = J.sigreg(Z, B, V, k, J.sliceDirs(mulberry32(7), 6, k), grid);
  near(out.inv, inv.loss, 1e-9); near(out.sig, sg.loss, 1e-6); near(out.loss, 0.7 * inv.loss + 0.3 * sg.loss, 1e-6);
  for (let i = 0; i < Z.length; i += 7) near(out.grad[i], 0.7 * inv.grad[i] + 0.3 * sg.grad[i], 1e-5, 'combined grad');
  const dflt = J.lejepa(Z, B, V, k, { rng: mulberry32(7) }); near(dflt.loss, 0.98 * dflt.inv + 0.02 * dflt.sig, 1e-9);     // λ = 0.02 by default, 64 slices
  const fd = (i) => { const e = 1e-3, a = Float32Array.from(Z), b2 = Float32Array.from(Z); a[i] += e; b2[i] -= e; const f = (z) => J.lejepa(z, B, V, k, { lambda: lam, rng: mulberry32(7), slices: 6, grid }).loss; return (f(a) - f(b2)) / (2 * e); };
  for (const i of [0, 9, 40, 90]) near(out.grad[i], fd(i), 2e-2, 'lejepa grad');
});

test('SIGReg is what prevents collapse: the invariance term alone is minimised by a constant, LeJEPA is not', () => {
  const B = 32, V = 2, k = 4, Zc = new Float32Array(V * B * k).fill(0.5), r = mulberry32(1), Zr = Float32Array.from({ length: V * B * k }, () => randn(r));
  assert.equal(J.invariance(Zc, B, V, k).loss, 0);
  const a = J.lejepa(Zc, B, V, k, { rng: mulberry32(1) }), b = J.lejepa(Zr, B, V, k, { rng: mulberry32(1) });
  assert.ok(a.sig > 10 * b.sig);
});

test('softmaxCE: exact value, gradient rows sum to zero and match finite differences, stable for huge logits', () => {
  const logits = Float32Array.from([0, 0, 0, 0, 2, 0]), t = Int32Array.from([1, 0]);
  const { loss, dlogits } = J.softmaxCE(logits, t, 2, 3);
  const l0 = Math.log(3), l1 = Math.log(Math.exp(2) + 2);
  near(loss, (l0 + l1) / 2, 1e-6);
  near(dlogits[0], (1 / 3) / 2, 1e-6); near(dlogits[1], (1 / 3 - 1) / 2, 1e-6);
  for (let b = 0; b < 2; b++) near(dlogits[b * 3] + dlogits[b * 3 + 1] + dlogits[b * 3 + 2], 0, 1e-6);
  for (let i = 0; i < 6; i++) { const e = 1e-2, p = Float32Array.from(logits), q = Float32Array.from(logits); p[i] += e; q[i] -= e; near(dlogits[i], (J.softmaxCE(p, t, 2, 3).loss - J.softmaxCE(q, t, 2, 3).loss) / (2 * e), 1e-3, 'ce grad'); }
  const big = J.softmaxCE(Float32Array.from([1000, 0, 0]), Int32Array.from([0]), 1, 3); assert.ok(Math.abs(big.loss) < 1e-6 && Number.isFinite(big.loss));
  const bigWrong = J.softmaxCE(Float32Array.from([1000, 0, 0]), Int32Array.from([1]), 1, 3); near(bigWrong.loss, 1000, 1e-6);
  assert.equal(J.softmaxCE(logits, t, 0, 3).loss, 0); assert.equal(J.softmaxCE(logits, t, 2, 0).loss, 0); assert.equal(J.softmaxCE(logits, Int32Array.from([1]), 2, 3).loss, 0); assert.equal(J.softmaxCE(logits.subarray(1), t, 2, 3).loss, 0);
});

test('NEVER THROWS on hostile input', () => {
  const bad = [null, undefined, NaN, 'x', {}, [], -1, 1e9, () => {}, [[]], new Float32Array(3), new Float32Array(0)];
  const grid = J.epGrid();
  for (const b of bad) {
    assert.doesNotThrow(() => J.invariance(b, b, b, b)); assert.doesNotThrow(() => J.sigreg(b, 1, 1, 1, new Float64Array(1), grid));
    assert.doesNotThrow(() => J.softmaxCE(b, b, 1, 1)); assert.doesNotThrow(() => J.sigreg(new Float32Array(1), 1, 1, 1, b, grid));
  }
});

const toxic = (fatal) => new Proxy({}, { get() { throw Object.assign(new Error('boom'), { fatal }); } });
test('the exported edge: a malformed argument gives null, never an exception', () => {
  assert.equal(J.lejepa(null), null);
  assert.equal(J.lejepa(toxic(false)), null);
  assert.equal(J.epStat(null), null);
  assert.equal(J.epGrid(1n), null);
});
test('the exported edge: an error marked fatal still propagates', () => {
  assert.throws(() => J.lejepa(toxic(true)), /boom/);
});
