// platonic-stitch kernel — the pure math of the rotation-stitch. No DOM, no network, no model: arrays in, numbers out.
// The live page inlines THIS file byte-for-byte (scripts/build.mjs + test/page.test.mjs prove it), so the code the
// mutation gate attacks is the code that runs in your browser. Never throws on garbage input: bad input → safe value.
//
// Idea (Balestriero & LeCun, 2026): two encoders trained separately on genuine "good views" of the same scenes agree
// up to ONE rotation. So: centre + PCA each encoder's space on its own unlabeled texts, then learn ONE orthogonal map
// from a handful of anchor pairs (orthogonal Procrustes) and use it to carry encoder B's vectors into encoder A's space.

// A power of two on purpose: exact in floating point, so a vector of norm exactly EPS can be built (and tested) exactly.
const EPS = 2 ** -40;
const isNum = (x) => typeof x === 'number' && Number.isFinite(x);
const vecOk = (v) => (Array.isArray(v) || ArrayBuffer.isView(v)) && v.length > 0 && Array.prototype.every.call(v, isNum);
const matOk = (M) => Array.isArray(M) && M.length > 0 && M.every(vecOk) && M.every((r) => r.length === M[0].length);
const sameShape = (A, B) => matOk(A) && matOk(B) && A.length === B.length && A[0].length === B[0].length;

export function dot(a, b) {
  if (!vecOk(a) || !vecOk(b) || a.length !== b.length) return 0;
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
export function norm(a) { return Math.sqrt(dot(a, a)); }
export function normalize(a) {
  if (!vecOk(a)) return [];
  const n = norm(a);
  const out = new Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = n < EPS ? 0 : a[i] / n;
  return out;
}
export function cosine(a, b) {
  const na = norm(a), nb = norm(b);
  if (na < EPS || nb < EPS) return 0;
  return dot(a, b) / (na * nb);
}

export function transpose(M) {
  if (!matOk(M)) return [];
  const r = M.length, c = M[0].length, T = [];
  for (let j = 0; j < c; j++) { const row = new Array(r); for (let i = 0; i < r; i++) row[i] = M[i][j]; T.push(row); }
  return T;
}
export function matmul(A, B) {
  if (!matOk(A) || !matOk(B) || A[0].length !== B.length) return [];
  const n = A.length, m = B[0].length, p = B.length, C = [];
  for (let i = 0; i < n; i++) {
    const row = new Array(m).fill(0);
    for (let k = 0; k < p; k++) { const a = A[i][k]; if (a === 0) continue; const Bk = B[k]; for (let j = 0; j < m; j++) row[j] += a * Bk[j]; }
    C.push(row);
  }
  return C;
}
export function identity(k) {
  const n = Number.isInteger(k) && k >= 1 && k <= 512 ? k : 0;
  const I = [];
  for (let i = 0; i < n; i++) { const r = new Array(n).fill(0); r[i] = 1; I.push(r); }
  return I;
}
export function colMean(X) {
  if (!matOk(X)) return [];
  const d = X[0].length, mu = new Array(d).fill(0);
  for (const r of X) for (let j = 0; j < d; j++) mu[j] += r[j];
  for (let j = 0; j < d; j++) mu[j] /= X.length;
  return mu;
}
export function subRow(X, mu) {
  if (!matOk(X) || !vecOk(mu) || mu.length !== X[0].length) return [];
  return X.map((r) => r.map((v, j) => v - mu[j]));
}

// Symmetric eigendecomposition by cyclic Jacobi. S: n×n symmetric. Returns eigenvalues descending + eigenvectors as ROWS.
export function symEig(S, maxSweeps = 60) {
  if (!matOk(S) || S.length !== S[0].length || S.length > 512) return { values: [], vectors: [], sweeps: 0 };
  const n = S.length;
  const A = S.map((r) => Array.from(r));
  const V = identity(n);
  let sweeps = 0;
  for (; sweeps < maxSweeps; sweeps++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < 1e-22) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => A[j][j] - A[i][i]);
  return { values: order.map((i) => A[i][i]), vectors: order.map((i) => V.map((row) => row[i])), sweeps };
}

// PCA fitted on UNLABELED rows (no pairing used). Gram trick: eigen of the n×n Gram matrix, so d=384 costs nothing.
// Returns { mean, components (k×d, orthonormal rows), variance }.
export function pcaFit(X, k) {
  if (!matOk(X) || !Number.isInteger(k) || k < 1) return { mean: [], components: [], variance: [] };
  const n = X.length, d = X[0].length;
  const mean = colMean(X), Xc = subRow(X, mean);
  const kk = Math.min(k, n - 1, d);
  if (kk < 1) return { mean, components: [], variance: [] };
  const G = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (j < i ? 0 : dot(Xc[i], Xc[j]))));
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) G[i][j] = G[j][i];
  const { values, vectors } = symEig(G);
  const components = [], variance = [];
  for (let r = 0; r < kk; r++) {
    if (!(values[r] > EPS)) break;
    const comp = new Array(d).fill(0);
    for (let i = 0; i < n; i++) { const w = vectors[r][i]; for (let j = 0; j < d; j++) comp[j] += w * Xc[i][j]; }
    components.push(normalize(comp));
    variance.push(values[r] / n);
  }
  return { mean, components, variance };
}
export function pcaProject(p, X) {
  if (!p || !matOk(X) || !matOk(p.components) || !vecOk(p.mean) || p.mean.length !== X[0].length || p.components[0].length !== X[0].length) return [];
  return X.map((r) => p.components.map((c) => { let s = 0; for (let j = 0; j < c.length; j++) s += c[j] * (r[j] - p.mean[j]); return s; }));
}

// Orthogonal Procrustes. X (n×k, source = encoder B), Y (n×k, target = encoder A). Finds the orthogonal Q minimising
// ||X Q − Y||_F: SVD of M = XᵀY = U Σ Vᵀ, Q = U Vᵀ. With fewer anchors than dimensions M is rank-deficient; we then
// return the partial isometry Σ uᵢvᵢᵀ over the directions the anchors actually reveal (rank r ≤ n) — Q is exactly
// orthogonal on that span and zero elsewhere. We never invent directions we have no evidence for.
export function procrustes(X, Y, rankTol = 1e-6) {
  if (!sameShape(X, Y)) return { Q: [], rank: 0 };
  const k = X[0].length;
  const M = matmul(transpose(X), Y);
  const MtM = matmul(transpose(M), M);
  const { values, vectors } = symEig(MtM);
  const smax = Math.sqrt(Math.max(values[0] || 0, 0));
  const Q = Array.from({ length: k }, () => new Array(k).fill(0));
  let rank = 0;
  for (let r = 0; r < k; r++) {
    const s = Math.sqrt(Math.max(values[r] || 0, 0));
    if (!(s > rankTol * Math.max(smax, 1e-300)) || s < 1e-12) break;
    const v = vectors[r];
    const u = new Array(k).fill(0);
    for (let i = 0; i < k; i++) { let a = 0; for (let j = 0; j < k; j++) a += M[i][j] * v[j]; u[i] = a / s; }
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) Q[i][j] += u[i] * v[j];
    rank++;
  }
  return { Q, rank };
}
export function applyRotation(X, Q) { return matmul(X, Q); }

// Rotation-invariant structural similarity of two point clouds (same n rows, paired). Linear CKA ∈ [0,1].
export function linearCKA(X, Y) {
  // no guard: subRow/matmul return [] on bad or mismatched input, so num = 0 or den = 0 and the answer is 0
  const Xc = subRow(X, colMean(X)), Yc = subRow(Y, colMean(Y));
  const fro2 = (M) => { let s = 0; for (const r of M) for (const v of r) s += v * v; return s; };
  const num = fro2(matmul(transpose(Yc), Xc));
  const den = Math.sqrt(fro2(matmul(transpose(Xc), Xc)) * fro2(matmul(transpose(Yc), Yc)));
  return den < EPS ? 0 : num / den;
}

// Retrieval score of Q-vectors (queries, n×k) against T-vectors (targets, n×k): query i's true target is row i.
export function retrievalScore(Qv, T) {
  const z = { top1: 0, top5: 0, mrr: 0, matchCos: 0, randCos: 0, margin: 0, n: 0 };
  if (!sameShape(Qv, T)) return z;
  const n = Qv.length, Qn = Qv.map(normalize), Tn = T.map(normalize);
  let t1 = 0, t5 = 0, rr = 0, mc = 0, rc = 0, rcN = 0;
  for (let i = 0; i < n; i++) {
    const sims = Tn.map((t) => dot(Qn[i], t));
    const own = sims[i];
    let rank = 1;
    for (let j = 0; j < n; j++) if (j !== i && sims[j] > own) rank++;
    if (rank === 1) t1++;
    if (rank <= 5) t5++;
    rr += 1 / rank;
    mc += own;
    for (let j = 0; j < n; j++) if (j !== i) { rc += sims[j]; rcN++; }
  }
  const matchCos = mc / n, randCos = rcN ? rc / rcN : 0;
  return { top1: t1 / n, top5: t5 / n, mrr: rr / n, matchCos, randCos, margin: matchCos - randCos, n };
}

export function nearest(query, targets, topK = 5) {
  if (!vecOk(query) || !matOk(targets) || targets[0].length !== query.length || !Number.isInteger(topK) || topK < 1) return [];
  const q = normalize(query);
  return targets.map((t, i) => ({ i, score: dot(q, normalize(t)) })).sort((a, b) => b.score - a.score || a.i - b.i).slice(0, topK);
}

// ---- the stitch: PCA each space on its own unlabeled rows, then ONE rotation from anchor pairs --------------------
// makeSpace: the part that needs NO pairs at all — each encoder's own centre + principal axes from its own unlabeled rows.
export function makeSpace(o) {
  const { poolA, poolB, k } = o && typeof o === 'object' ? o : {};
  const bad = { ok: false, k: 0, pcaA: null, pcaB: null };
  const pcaA = pcaFit(poolA, k), pcaB = pcaFit(poolB, k);
  const kk = Math.min(pcaA.components.length, pcaB.components.length);
  if (kk < 1) return bad;
  const cut = (P) => ({ mean: P.mean, components: P.components.slice(0, kk), variance: P.variance.slice(0, kk) });
  return { ok: true, k: kk, pcaA: cut(pcaA), pcaB: cut(pcaB) };
}
// fitRotation: the part that needs the pairs — ONE orthogonal Q from anchor pairs (rows of A and B raw embeddings).
export function fitRotation(space, anchorsA, anchorsB) {
  const bad = { ok: false, k: 0, rank: 0, Q: [], pcaA: null, pcaB: null };
  if (!space || !space.ok) return bad;
  const { Q, rank } = procrustes(pcaProject(space.pcaB, anchorsB), pcaProject(space.pcaA, anchorsA));   // bad/mismatched anchors → Q = []
  if (!Q.length) return bad;
  return { ok: true, k: space.k, rank, Q, pcaA: space.pcaA, pcaB: space.pcaB };
}
export function fitStitch(o) { const { poolA, poolB, anchorsA, anchorsB, k } = o && typeof o === 'object' ? o : {}; return fitRotation(makeSpace({ poolA, poolB, k }), anchorsA, anchorsB); }
export const toA = (m, rowsA) => (m && m.ok ? pcaProject(m.pcaA, rowsA) : []);
export const toBrotated = (m, rowsB) => (m && m.ok ? applyRotation(pcaProject(m.pcaB, rowsB), m.Q) : []);
export const toBunrotated = (m, rowsB) => (m && m.ok ? pcaProject(m.pcaB, rowsB) : []);

// alignment before/after on held-out paired rows (testA[i] and testB[i] are two views of scene i).
export function alignReport(m, testA, testB) {
  const z = { before: retrievalScore([], []), after: retrievalScore([], []), cka: 0 };
  if (!m || !m.ok) return z;
  const tA = toA(m, testA), bU = toBunrotated(m, testB), bR = toBrotated(m, testB);
  return { before: retrievalScore(bU, tA), after: retrievalScore(bR, tA), cka: linearCKA(bU, tA) };
}

// ---- views -------------------------------------------------------------------------------------------------
export function mulberry32(seed) {
  let a = (Number.isFinite(seed) ? seed : 1) >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
export function sampleIdx(n, m, rng) {
  if (!Number.isInteger(n) || n > 1e6 || !Number.isInteger(m) || m < 0 || typeof rng !== 'function') return [];
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  return idx.slice(0, Math.min(m, n));
}
// BAD view #1 — prefix → continuation of ONE text (what next-token prediction does: parts of a single document).
export function splitView(text) {
  const w = typeof text === 'string' ? text.trim().split(/\s+/).filter(Boolean) : [];
  if (w.length < 2) return [w.join(' '), w.join(' ')];
  const h = Math.ceil(w.length / 2);
  return [w.slice(0, h).join(' '), w.slice(h).join(' ')];
}
// BAD view #2 — a corruption of the SAME single observation (word dropout + local shuffle): not a second observation.
export function corruptView(text, rng) {
  const w = typeof text === 'string' ? text.trim().split(/\s+/).filter(Boolean) : [];
  if (w.length < 2 || typeof rng !== 'function') return w.join(' ');
  const keep = w.filter(() => rng() > 0.4);
  const out = keep.length >= 2 ? keep : w.slice(0, 2);
  for (let i = out.length - 1; i > 0; i--) { const j = Math.max(0, i - 1 - Math.floor(rng() * 2)); [out[i], out[j]] = [out[j], out[i]]; }
  return out.join(' ');
}

// The curve: for each anchor count n, average over `reps` random draws of n scenes from the pool.
// data = { poolA, poolB, testA, testB, anchorsByMode: { good:{A,B}, split:{A,B}, corrupt:{A,B} } }  (rows indexed by pool scene)
export function curve(data, counts, opts) {
  const o = opts && typeof opts === 'object' ? opts : {};
  const k = o.k === undefined ? 24 : o.k, reps = o.reps === undefined ? 8 : o.reps, seed = o.seed === undefined ? 7 : o.seed;
  const modes = Array.isArray(o.modes) ? o.modes : ['good', 'split', 'corrupt'];
  const out = {};
  if (!data || !Array.isArray(counts)) return out;
  const space = makeSpace({ poolA: data.poolA, poolB: data.poolB, k });
  const tA = toA(space, data.testA), tB = pcaProject(space.pcaB, data.testB);
  if (!space.ok || !tA.length || !tB.length) return out;
  for (const mode of modes) {
    const a = data.anchorsByMode && data.anchorsByMode[mode];
    const pa = a ? pcaProject(space.pcaA, a.A) : [], pb = a ? pcaProject(space.pcaB, a.B) : [];
    if (!pa.length || pa.length !== pb.length) continue;
    out[mode] = counts.map((n) => {
      const vals = [];
      for (let r = 0; r < Math.max(1, reps); r++) {
        const rng = mulberry32(seed * 1000 + r * 31 + n);
        const idx = sampleIdx(pa.length, n, rng);
        if (!idx.length) continue;
        const { Q } = procrustes(idx.map((i) => pb[i]), idx.map((i) => pa[i]));
        vals.push(retrievalScore(applyRotation(tB, Q), tA));
      }
      const mean = (f) => vals.length ? vals.reduce((s, v) => s + f(v), 0) / vals.length : 0;
      const sd = (f) => { if (vals.length < 2) return 0; const mu = mean(f); return Math.sqrt(vals.reduce((s, v) => s + (f(v) - mu) ** 2, 0) / (vals.length - 1)); };
      return { n, top1: mean((v) => v.top1), top1sd: sd((v) => v.top1), mrr: mean((v) => v.mrr), margin: mean((v) => v.margin), reps: vals.length };
    });
  }
  return out;
}
// Smallest anchor count whose mean top-1 reaches `level` (null if the curve never gets there).
export function anchorsToReach(points, level) {
  if (!Array.isArray(points) || !isNum(level)) return null;
  const hit = points.filter((p) => p && isNum(p.n) && isNum(p.top1) && p.top1 >= level).sort((a, b) => a.n - b.n)[0];
  return hit ? hit.n : null;
}
