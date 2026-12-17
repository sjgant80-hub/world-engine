// align.mjs — how aligned are two separately trained encoders? Forked from platonic-stitch (the measurement half; its
// captioner and pair-free rotation stay there). Measured the way Balestriero & LeCun (arXiv 2610.39302) measure it:
//  · mutual k-NN (Huh et al.): overlap of each item's k nearest neighbours in the two spaces — fits nothing, needs no rotation;
//  · ONE orthogonal rotation fitted on validation pairs (Procrustes), then retrieval R@1/R@5 on held-out test pairs;
//  · the Procrustes residual of whitened embeddings, E‖Q a − b‖² / (2k): 0 = identical up to one rotation, 1 = unrelated.
// Here it asks W4's question: after both world models trained on TRANSITIONS, does one rotation still join image and text?
import { dot, normalize, subRow, colMean, matmul, transpose, pcaFit, pcaProject, procrustes, retrievalScore, symEig } from './kernel.mjs';


const len = (x) => (x && typeof x.length === 'number' ? x.length : -1);
const rows = (flat, n, d) => Array.from({ length: n }, (_, i) => Array.from(flat.subarray ? flat.subarray(i * d, (i + 1) * d) : flat.slice(i * d, (i + 1) * d)));

// k nearest neighbours (cosine), excluding the item itself; returns an array of index arrays.
export function knnSets(X, k) {
  const out = [];
  if (!Array.isArray(X) || !(X.length > 1) || !Number.isInteger(k) || k < 1) return out;
  const U = X.map(normalize);
  U.forEach((u, i) => {
    const sims = U.map((v, j) => [dot(u, v), j]).filter((s) => s[1] !== i);
    sims.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    out.push(sims.slice(0, k).map((s) => s[1]));
  });
  return out;
}
export function mutualKNN(A, B, k = 10) {
  if (!Array.isArray(A) || !Array.isArray(B) || A.length !== B.length || A.length < 2) return 0;
  const a = knnSets(A, k), b = knnSets(B, k);
  if (!a.length) return 0;
  let tot = 0;
  for (let i = 0; i < a.length; i++) { const s = new Set(b[i]); let c = 0; for (const j of a[i]) if (s.has(j)) c++; tot += c / a[i].length; }
  return tot / a.length;
}
// PCA-whiten to k dims using statistics of the FIT rows: centred, projected, each axis scaled to unit variance.
// PCA through the d×d covariance when there are more rows than dimensions. kernel.pcaFit takes the n×n Gram route, the smaller problem only
// while n is below d (a few anchors on wide sentence encoders); with 300 rows of 64 features that is a 300×300 eigenproblem, seconds per fit
// instead of milliseconds. Anything else (wide data, ragged rows, non-finite numbers, a bad k) goes to pcaFit unchanged.
export function covPca(X, k) {
  const n = Array.isArray(X) && Array.isArray(X[0]) ? X.length : 0, d = n ? X[0].length : 0;
  if (!(n > d) || !Number.isInteger(k) || !(k > 0)) return pcaFit(X, k);
  const mean = colMean(X), Xc = subRow(X, mean), { values, vectors } = symEig(matmul(transpose(Xc), Xc)), keep = values.slice(0, k).filter((v) => v > 2 ** -40);
  return { mean, components: keep.map((_, r) => normalize(vectors[r])), variance: keep.map((v) => v / n) };
}
export function whitener(X, k) {
  const p = covPca(X, k), sd = p.variance.map((v) => Math.sqrt(v));
  return { pca: p, sd, apply: (Y) => pcaProject(p, Y).map((r) => r.map((v, j) => v / sd[j])) };
}
// Fit whitening + ONE rotation on (fitA, fitB) pairs, evaluate on (testA, testB). Inputs are flat Float32Arrays n×dA / n×dB.
export function rotationReport(fitA, fitB, testA, testB, dA, dB, k = 32) {
  const z = { k: 0, residualFit: 1, residual: 1, r1: 0, r5: 0, mrr: 0, mutual: 0, Q: [] };
  const nF = len(fitA) / dA, nT = len(testA) / dA;
  if (!(nF > 1 && nT > 1) || len(fitB) / dB !== nF || len(testB) / dB !== nT) return z;
  const FA = rows(fitA, nF, dA), FB = rows(fitB, nF, dB), TA = rows(testA, nT, dA), TB = rows(testB, nT, dB);
  const wa = whitener(FA, k), wb = whitener(FB, k), kk = Math.min(wa.sd.length, wb.sd.length);
  if (kk < 1) return z;
  const cut = (w, Y) => w.apply(Y).map((r) => r.slice(0, kk));
  const fa = cut(wa, FA), fb = cut(wb, FB), ta = cut(wa, TA), tb = cut(wb, TB);
  const { Q } = procrustes(fb, fa);                                  // B → A
  if (!Q.length) return z;
  const res = (X, Y) => { const R = matmul(X, Q); let s = 0; for (let i = 0; i < R.length; i++) for (let j = 0; j < kk; j++) s += (R[i][j] - Y[i][j]) ** 2; return s / R.length / (2 * kk); };
  const ret = retrievalScore(matmul(tb, Q), ta);
  return { k: kk, residualFit: res(fb, fa), residual: res(tb, ta), r1: ret.top1, r5: ret.top5, mrr: ret.mrr, mutual: mutualKNN(TA, TB, 10), Q };
}
export const featRows = rows;

// probeR2(flat n×d features, targets rows, nFit, d, lambda) → R² of a ridge read-out fitted on the first nFit rows and scored on the rest:
// how much of a property (the agent's cell, the box layout) an encoder carries LINEARLY, the only way a rotation can carry it. Reported, no bar.
export function probeR2(flat, T, nFit, d, lambda = 0.1) {
  const n = Array.isArray(T) ? T.length : 0, t = n && Array.isArray(T[0]) ? T[0].length : 0;
  if (!(len(flat) === n * d) || !(nFit > 1) || !(n > nFit) || !(t > 0) || !(d > 0)) return null;
  const D = d + 1, X = rows(flat, n, d).map((r) => [...r, 1]), A = Array.from({ length: D }, () => new Float64Array(D)), B = Array.from({ length: D }, () => new Float64Array(t));
  for (let i = 0; i < nFit; i++) for (let a = 0; a < D; a++) { const xa = X[i][a]; for (let b = 0; b < D; b++) A[a][b] += xa * X[i][b]; for (let c = 0; c < t; c++) B[a][c] += xa * T[i][c]; }
  for (let a = 0; a < d; a++) A[a][a] += lambda;
  for (let c = 0; c < D; c++) {                                   // Gauss–Jordan, partial pivoting
    let p = c; for (let r = c + 1; r < D; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [B[c], B[p]] = [B[p], B[c]];
    const v = A[c][c]; if (Math.abs(v) < 1e-12) return null;
    for (let j = 0; j < D; j++) A[c][j] /= v; for (let j = 0; j < t; j++) B[c][j] /= v;
    for (let r = 0; r < D; r++) if (r !== c) { const f = A[r][c]; if (f === 0) continue; for (let j = 0; j < D; j++) A[r][j] -= f * A[c][j]; for (let j = 0; j < t; j++) B[r][j] -= f * B[c][j]; }
  }
  const mu = new Float64Array(t); for (let i = nFit; i < n; i++) for (let c = 0; c < t; c++) mu[c] += T[i][c] / (n - nFit);
  let ss = 0, st = 0;
  for (let i = nFit; i < n; i++) for (let c = 0; c < t; c++) { let y = 0; for (let a = 0; a < D; a++) y += X[i][a] * B[a][c]; ss += (y - T[i][c]) ** 2; st += (T[i][c] - mu[c]) ** 2; }
  return st > 1e-9 * (n - nFit) * t ? 1 - ss / st : null;
}
