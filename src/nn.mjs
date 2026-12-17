// nn.mjs — a small neural-network engine with HAND-WRITTEN backprop, so the exact same training code runs in Node (CPU) and in the
// browser (CPU worker, or WebGPU for the matrix multiplies). Everything heavy goes through ONE primitive, gemm(); a backend supplies
// it: cpuBackend below, or a WebGPU backend in the page. Float32 throughout. Pure: no DOM, no I/O.
import { mulberry32 } from './kernel.mjs';

// C (M×N) = op(A) (M×K) · op(B) (K×N); with tA, A is stored K×M; with tB, B is stored N×K. Row-major Float32Arrays.
export function gemmCPU(A, B, M, K, N, tA = false, tB = false) {
  const C = new Float32Array(M * N);
  if (!tA && !tB) {
    for (let i = 0; i < M; i++) { const ci = i * N; for (let k = 0; k < K; k++) { const a = A[i * K + k]; if (a === 0) continue; const bk = k * N; for (let j = 0; j < N; j++) C[ci + j] += a * B[bk + j]; } }
  } else if (tA && !tB) {
    for (let k = 0; k < K; k++) { const bk = k * N, ak = k * M; for (let i = 0; i < M; i++) { const a = A[ak + i]; if (a === 0) continue; const ci = i * N; for (let j = 0; j < N; j++) C[ci + j] += a * B[bk + j]; } }
  } else if (!tA && tB) {
    for (let i = 0; i < M; i++) for (let j = 0; j < N; j++) { let s = 0; const ai = i * K, bj = j * K; for (let k = 0; k < K; k++) s += A[ai + k] * B[bj + k]; C[i * N + j] = s; }
  } else {
    for (let i = 0; i < M; i++) for (let j = 0; j < N; j++) { let s = 0; const bj = j * K; for (let k = 0; k < K; k++) s += A[k * M + i] * B[bj + k]; C[i * N + j] = s; }
  }
  return C;
}
export const cpuBackend = { name: 'cpu', async gemm(A, B, M, K, N, tA, tB) { return gemmCPU(A, B, M, K, N, tA, tB); } };

function randn(rng) { let u = 0; while (u === 0) u = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng()); }
export function initLinear(rng, nIn, nOut) {
  const W = new Float32Array(nIn * nOut), s = Math.sqrt(2 / nIn);
  for (let i = 0; i < W.length; i++) W[i] = randn(rng) * s;
  return { nIn, nOut, W, b: new Float32Array(nOut), gW: new Float32Array(nIn * nOut), gb: new Float32Array(nOut) };
}
async function linearForward(be, L, x, B) {
  const y = await be.gemm(x, L.W, B, L.nIn, L.nOut, false, false);
  for (let i = 0; i < B; i++) for (let j = 0; j < L.nOut; j++) y[i * L.nOut + j] += L.b[j];
  return y;
}
// accumulates into L.gW / L.gb; returns dX when wanted
async function linearBackward(be, L, x, dy, B, wantDx = true) {
  const gW = await be.gemm(x, dy, L.nIn, B, L.nOut, true, false);
  for (let i = 0; i < gW.length; i++) L.gW[i] += gW[i];
  for (let i = 0; i < B; i++) for (let j = 0; j < L.nOut; j++) L.gb[j] += dy[i * L.nOut + j];
  return wantDx ? be.gemm(dy, L.W, B, L.nOut, L.nIn, false, true) : null;
}
function relu(x) { const y = new Float32Array(x.length); for (let i = 0; i < x.length; i++) y[i] = x[i] > 0 ? x[i] : 0; return y; }
function reluBackward(dy, pre) { const dx = new Float32Array(dy.length); for (let i = 0; i < dy.length; i++) dx[i] = pre[i] > 0 ? dy[i] : 0; return dx; }

// MLP = list of Linear layers with ReLU after every layer except (optionally) the last.
function makeMLP(rng, dims, lastRelu) { return { layers: dims.slice(1).map((d, i) => initLinear(rng, dims[i], d)), lastRelu: !!lastRelu }; }
async function mlpForward(be, mlp, x, B) {
  const ins = [], pres = []; let cur = x;
  for (let i = 0; i < mlp.layers.length; i++) {
    ins.push(cur); const pre = await linearForward(be, mlp.layers[i], cur, B); pres.push(pre);
    cur = i < mlp.layers.length - 1 || mlp.lastRelu ? relu(pre) : pre;
  }
  return { out: cur, ins, pres };
}
async function mlpBackward(be, mlp, cache, dOut, B, wantDx = true) {
  let d = dOut;
  for (let i = mlp.layers.length - 1; i >= 0; i--) {
    if (i < mlp.layers.length - 1 || mlp.lastRelu) d = reluBackward(d, cache.pres[i]);
    d = await linearBackward(be, mlp.layers[i], cache.ins[i], d, B, i > 0 || wantDx);
  }
  return d;
}

// Token embedding table (V × d): ids (B × L, Int32Array) → B × (L·d)
export function makeEmbedding(rng, V, d) { const E = new Float32Array(V * d); for (let i = 0; i < E.length; i++) E[i] = randn(rng) * 0.3; return { V, d, E, gE: new Float32Array(V * d) }; }
function embedLookup(emb, ids, B, L) {
  const X = new Float32Array(B * L * emb.d);
  for (let i = 0; i < B * L; i++) { const t = ids[i], o = i * emb.d, s = t * emb.d; for (let j = 0; j < emb.d; j++) X[o + j] = emb.E[s + j]; }
  return X;
}
export function embedBackward(emb, ids, dX, B, L) {
  for (let i = 0; i < B * L; i++) { const t = ids[i], o = i * emb.d, s = t * emb.d; for (let j = 0; j < emb.d; j++) emb.gE[s + j] += dX[o + j]; }
}

// An encoder = [embedding] + backbone MLP (→ feature h) + projector MLP (→ embedding z of dimension k).
// kind 'image': input is a Float32Array (B × inDim). kind 'text': input is ids (B × seqLen).
function makeEncoder(spec, seed) {
  const rng = mulberry32(seed), s = { feat: 64, hidden: 128, projHidden: 64, k: 32, embDim: 12, ...spec };
  const enc = { spec: s };
  if (s.kind === 'text') { enc.emb = makeEmbedding(rng, s.vocab, s.embDim); enc.inDim = s.seqLen * s.embDim; } else enc.inDim = s.inDim;
  enc.backbone = makeMLP(rng, [enc.inDim, s.hidden, s.feat], true);
  enc.proj = makeMLP(rng, [s.feat, s.projHidden, s.k], false);
  return enc;
}
function encoderInput(enc, x, B) { return enc.spec.kind === 'text' ? embedLookup(enc.emb, x, B, enc.spec.seqLen) : x; }
async function encoderForward(be, enc, x, B, withProj = true) {
  const inp = encoderInput(enc, x, B), bb = await mlpForward(be, enc.backbone, inp, B);
  if (!withProj) return { h: bb.out, bb };
  const pj = await mlpForward(be, enc.proj, bb.out, B);
  return { h: bb.out, z: pj.out, bb, pj };
}
// dz: gradient wrt z (B×k); dh: optional extra gradient wrt the feature h (e.g. from a next-token head)
async function encoderBackward(be, enc, x, cache, dz, dh, B) {
  let dFeat = dh || null;
  if (dz) { const d = await mlpBackward(be, enc.proj, cache.pj, dz, B, true); if (dFeat) for (let i = 0; i < d.length; i++) dFeat[i] += d[i]; else dFeat = d; }
  const dIn = await mlpBackward(be, enc.backbone, cache.bb, dFeat, B, enc.spec.kind === 'text');
  if (enc.spec.kind === 'text') embedBackward(enc.emb, x, dIn, B, enc.spec.seqLen);
}
function encoderParams(enc) {
  const ps = [];
  for (const m of [enc.backbone, enc.proj]) for (const L of m.layers) { ps.push({ w: L.W, g: L.gW, decay: true }); ps.push({ w: L.b, g: L.gb, decay: false }); }
  if (enc.emb) ps.push({ w: enc.emb.E, g: enc.emb.gE, decay: false });
  if (enc.head) { ps.push({ w: enc.head.W, g: enc.head.gW, decay: true }); ps.push({ w: enc.head.b, g: enc.head.gb, decay: false }); }
  return ps;
}
function zeroGrads(params) { for (const p of params) p.g.fill(0); }

// AdamW with global-norm gradient clipping. State lives on the params list (m, v) so a run is resumable and deterministic.
function adamStep(params, step, opt) {
  const o = { lr: 1e-3, b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0.05, clip: 1, ...opt };
  let n2 = 0; for (const p of params) for (let i = 0; i < p.g.length; i++) n2 += p.g[i] * p.g[i];
  const scale = o.clip > 0 && Math.sqrt(n2) > o.clip ? o.clip / Math.sqrt(n2) : 1;
  const c1 = 1 - Math.pow(o.b1, step), c2 = 1 - Math.pow(o.b2, step);
  for (const p of params) {
    if (!p.m) { p.m = new Float32Array(p.w.length); p.v = new Float32Array(p.w.length); }
    for (let i = 0; i < p.w.length; i++) {
      const g = p.g[i] * scale;
      p.m[i] = o.b1 * p.m[i] + (1 - o.b1) * g; p.v[i] = o.b2 * p.v[i] + (1 - o.b2) * g * g;
      if (p.decay) p.w[i] -= o.lr * o.wd * p.w[i];
      p.w[i] -= o.lr * (p.m[i] / c1) / (Math.sqrt(p.v[i] / c2) + o.eps);
    }
  }
  return Math.sqrt(n2);
}
// cosine learning-rate schedule with linear warm-up
export function lrAt(step, total, base, warm = 50) {
  if (!(total > 0) || !(base > 0)) return 0;
  if (step < warm) return base * (step + 1) / warm;
  const p = Math.min(1, (step - warm) / Math.max(1, total - warm));
  return base * (0.05 + 0.95 * 0.5 * (1 + Math.cos(Math.PI * p)));
}

// ---- the public boundary --------------------------------------------------------------------------------------
// Malformed input (null, a BigInt, a hostile getter…) yields null at the exported edge instead of an exception. Inside the module the
// plain functions run untouched, so the maths is exactly what it was. An error a backend marks `fatal` (a lost GPU) still propagates.
const safe = (fn) => (...a) => {
  const bad = (e) => { if (e && e.fatal === true) throw e; return null; };
  try { const r = fn(...a); return r && typeof r.then === 'function' ? r.then(undefined, bad) : r; } catch (e) { return bad(e); }
};
const adamStepSafe = safe(adamStep);
const embedLookupSafe = safe(embedLookup);
const encoderBackwardSafe = safe(encoderBackward);
const encoderForwardSafe = safe(encoderForward);
const encoderInputSafe = safe(encoderInput);
const encoderParamsSafe = safe(encoderParams);
const linearBackwardSafe = safe(linearBackward);
const linearForwardSafe = safe(linearForward);
const makeEncoderSafe = safe(makeEncoder);
const makeMLPSafe = safe(makeMLP);
const mlpBackwardSafe = safe(mlpBackward);
const mlpForwardSafe = safe(mlpForward);
const randnSafe = safe(randn);
const reluSafe = safe(relu);
const reluBackwardSafe = safe(reluBackward);
const zeroGradsSafe = safe(zeroGrads);
export { adamStepSafe as adamStep, embedLookupSafe as embedLookup, encoderBackwardSafe as encoderBackward, encoderForwardSafe as encoderForward, encoderInputSafe as encoderInput, encoderParamsSafe as encoderParams, linearBackwardSafe as linearBackward, linearForwardSafe as linearForward, makeEncoderSafe as makeEncoder, makeMLPSafe as makeMLP, mlpBackwardSafe as mlpBackward, mlpForwardSafe as mlpForward, randnSafe as randn, reluSafe as relu, reluBackwardSafe as reluBackward, zeroGradsSafe as zeroGrads };
