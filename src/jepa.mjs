// jepa.mjs — the objectives. LeJEPA (the objective the experiments of Balestriero & LeCun, arXiv 2610.39302, train with):
// invariance of the V view embeddings of an item to their mean + SIGReg, the sketched isotropic-Gaussian regulariser
// (Epps–Pulley characteristic-function test on random 1-D slices). Plus the next-token loss with a tied softmax head, which the
// paper shows is a JEPA with bad views and the log-partition as its anti-collapse term (their Proposition 4). Every function
// returns the loss AND its analytic gradient with respect to the embeddings, so training needs no autodiff.
// Z layout: view-major — row v·B + b is view v of item b; k columns.
import { randn } from './nn.mjs';

const len = (x) => (x && typeof x.length === 'number' ? x.length : -1);

// Quadrature for the Epps–Pulley integral ∫ |φ_N(t) − e^{−t²/2}|² e^{−t²/2} dt over t ∈ [−tMax, tMax] with nKnots (odd) trapezoid knots.
// The integrand is even in t and vanishes at t = 0, so only the positive knots are kept, with doubled weight: identical value, half the work.
function epGrid(nKnots = 17, tMax = 5) {
  const t = [], w = [], dt = (2 * tMax) / (nKnots - 1), mid = (nKnots - 1) / 2;
  for (let j = mid + 1; j < nKnots; j++) { const tj = -tMax + j * dt; t.push(tj); w.push(2 * (j === nKnots - 1 ? dt / 2 : dt) * Math.exp(-tj * tj / 2)); }
  return { t, w, phi0: t.map((x) => Math.exp(-x * x / 2)) };
}
// Epps–Pulley statistic of N scalars p against N(0,1), and its gradient wrt each p_n.
function epStat(p, grid) {
  const N = Math.max(0, len(p)), { t, w, phi0 } = grid, grad = new Float64Array(N);
  if (N === 0) return { stat: 0, grad };
  let stat = 0;
  const cs = new Float64Array(N), sn = new Float64Array(N);
  for (let j = 0; j < t.length; j++) {
    let C = 0, S = 0;
    for (let n = 0; n < N; n++) { const a = t[j] * p[n]; cs[n] = Math.cos(a); sn[n] = Math.sin(a); C += cs[n]; S += sn[n]; }
    C /= N; S /= N;
    stat += N * w[j] * ((C - phi0[j]) * (C - phi0[j]) + S * S);
    const k1 = -2 * w[j] * t[j] * (C - phi0[j]), k2 = 2 * w[j] * t[j] * S;
    for (let n = 0; n < N; n++) grad[n] += k1 * sn[n] + k2 * cs[n];
  }
  return { stat, grad };
}
// SIGReg: mean over views and over random unit slices of the Epps–Pulley statistic. dirs: S×k unit rows (pass your own for tests).
export function sliceDirs(rng, S, k) {
  const D = new Float64Array(S * k);
  for (let s = 0; s < S; s++) { let n = 0; for (let j = 0; j < k; j++) { D[s * k + j] = randn(rng); n += D[s * k + j] ** 2; } n = Math.sqrt(n) || 1; for (let j = 0; j < k; j++) D[s * k + j] /= n; }
  return D;
}
export function sigreg(Z, B, V, k, dirs, grid) {
  const S = len(dirs) / k, grad = new Float32Array(Math.max(0, len(Z)));
  if (!(len(Z) > 0) || len(Z) !== B * V * k) return { loss: 0, grad };
  let loss = 0;
  const p = new Float64Array(B);
  for (let v = 0; v < V; v++) for (let s = 0; s < S; s++) {
    for (let b = 0; b < B; b++) { let a = 0; const o = (v * B + b) * k; for (let j = 0; j < k; j++) a += Z[o + j] * dirs[s * k + j]; p[b] = a; }
    const { stat, grad: g } = epStat(p, grid);
    loss += stat / (V * S);
    for (let b = 0; b < B; b++) { const o = (v * B + b) * k, c = g[b] / (V * S); for (let j = 0; j < k; j++) grad[o + j] += c * dirs[s * k + j]; }
  }
  return { loss, grad };
}
// Invariance to the mean of the views: mean over (item, view, dim) of (z − mean_v z)².
export function invariance(Z, B, V, k) {
  const grad = new Float32Array(Math.max(0, len(Z)));
  if (!(len(Z) > 0) || len(Z) !== B * V * k) return { loss: 0, grad };
  let loss = 0; const n = B * V * k;
  for (let b = 0; b < B; b++) for (let j = 0; j < k; j++) {
    let mu = 0; for (let v = 0; v < V; v++) mu += Z[(v * B + b) * k + j]; mu /= V;
    for (let v = 0; v < V; v++) { const d = Z[(v * B + b) * k + j] - mu; loss += d * d / n; grad[(v * B + b) * k + j] = 2 * d / n; }
  }
  return { loss, grad };
}
function lejepa(Z, B, V, k, { lambda = 0.02, rng, slices = 64, grid } = {}) {
  const inv = invariance(Z, B, V, k), dirs = sliceDirs(rng, slices, k), sg = sigreg(Z, B, V, k, dirs, grid || epGrid());
  const grad = new Float32Array(Z.length);
  for (let i = 0; i < grad.length; i++) grad[i] = (1 - lambda) * inv.grad[i] + lambda * sg.grad[i];
  return { loss: (1 - lambda) * inv.loss + lambda * sg.loss, inv: inv.loss, sig: sg.loss, grad };
}
// Next-token cross-entropy: logits (B×V), targets (B). Returns mean loss and dlogits.
export function softmaxCE(logits, targets, B, V) {
  if (!(len(logits) > 0) || len(logits) !== B * V || len(targets) !== B) return { loss: 0, dlogits: new Float32Array(0) };
  const dl = new Float32Array(B * V);
  let loss = 0;
  for (let b = 0; b < B; b++) {
    let mx = -Infinity; for (let v = 0; v < V; v++) if (logits[b * V + v] > mx) mx = logits[b * V + v];
    let z = 0; for (let v = 0; v < V; v++) z += Math.exp(logits[b * V + v] - mx);
    const lz = Math.log(z) + mx;
    loss += (lz - logits[b * V + targets[b]]) / B;
    for (let v = 0; v < V; v++) dl[b * V + v] = (Math.exp(logits[b * V + v] - lz) - (v === targets[b] ? 1 : 0)) / B;
  }
  return { loss, dlogits: dl };
}

// ---- the public boundary --------------------------------------------------------------------------------------
// Malformed input (null, a BigInt, a hostile getter…) yields null at the exported edge instead of an exception. Inside the module the
// plain functions run untouched, so the maths is exactly what it was. An error a backend marks `fatal` (a lost GPU) still propagates.
const safe = (fn) => (...a) => {
  const bad = (e) => { if (e && e.fatal === true) throw e; return null; };
  try { const r = fn(...a); return r && typeof r.then === 'function' ? r.then(undefined, bad) : r; } catch (e) { return bad(e); }
};
const epGridSafe = safe(epGrid);
const epStatSafe = safe(epStat);
const lejepaSafe = safe(lejepa);
export { epGridSafe as epGrid, epStatSafe as epStat, lejepaSafe as lejepa };
