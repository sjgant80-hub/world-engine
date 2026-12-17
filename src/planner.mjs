// planner.mjs — LATENT MODEL-PREDICTIVE CONTROL. To choose its next move the agent imagines: it samples whole sequences of
// actions, rolls every one forward INSIDE its world model, scores where each imagined future ends up against the goal, and
// refits its sampling distribution on the best (the Cross-Entropy Method). It takes the first action of the best plan,
// looks again, and plans again (receding horizon). The latent planner imagines in the 32-number latent space; the pixel
// planner, the baseline, has to imagine — draw — every whole frame. Same sampler, same budget, same goal.
// Pure: `be` supplies gemm; the page can run the same rollouts in one WebGPU kernel (page/rollout-gpu.js) and checks that
// it agrees with this file before trusting it.
import { mulberry32 } from './kernel.mjs';
import { mlpForward } from './nn.mjs';
import { step, renderImage, goalState, makeLook, N_ACTIONS } from './world.mjs';
import { encode, observe, withActions } from './predictor.mjs';

export const PLAN = { N: 256, H: 8, iters: 3, elites: 24, alpha: 0.75, early: 0.02 };

// THE SAMPLER'S DICE are a counter hash (PCG), not a stream: the draw for (plan key, CEM round, sequence n, step h) is the same
// number wherever it is computed, so the GPU planner (page/cem-gpu.js) and this file draw the SAME sequences and the page can
// check one against the other draw for draw. 24-bit uniforms in [0, 1), exact in f32.
const pcg = (v0) => { const v = (Math.imul(v0 >>> 0, 747796405) + 2891336453) >>> 0; const w = Math.imul(((v >>> ((v >>> 28) + 4)) ^ v) >>> 0, 277803737) >>> 0; return ((w >>> 22) ^ w) >>> 0; };
function hashU(key, it, n, h) { return (pcg((pcg((pcg((pcg(h) + n) >>> 0) + it) >>> 0) ^ key) >>> 0) >>> 8) / 16777216; }
// sampleKeyed(probs H×nA (f32), N, H, nA, key, it) → Int32Array N×H: one categorical draw per step, walked in f32 as the GPU walks it
function sampleKeyed(probs, N, H, nA, key, it) {
  const seqs = new Int32Array(N * H), f = Math.fround;
  for (let n = 0; n < N; n++) for (let h = 0; h < H; h++) {
    let u = hashU(key, it, n, h), a = 0;
    while (a < nA - 1 && u >= f(probs[h * nA + a])) { u = f(u - f(probs[h * nA + a])); a++; }
    seqs[n * H + h] = a;
  }
  return seqs;
}
// sample(probs H×nA, N, rng) → Int32Array N×H of actions, one categorical draw per step
function sample(probs, N, H, nA, rng) {
  const seqs = new Int32Array(N * H);
  for (let n = 0; n < N; n++) for (let h = 0; h < H; h++) {
    let u = rng(), a = 0;
    while (a < nA - 1 && u >= probs[h * nA + a]) { u -= probs[h * nA + a]; a++; }
    seqs[n * H + h] = a;
  }
  return seqs;
}
// refit(probs, seqs, costs) → new probs: the action frequencies of the elite sequences, smoothed into the old distribution
// Worked in f32 (alpha/E and 1 − alpha rounded once), as the GPU works it.
function refit(probs, seqs, costs, N, H, nA, elites, alpha) {
  const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => costs[a] - costs[b] || a - b).slice(0, Math.max(1, Math.min(N, elites)));
  const f = Math.fround, inv = f(alpha / order.length), keep = f(1 - alpha), out = new Float32Array(H * nA);
  for (let h = 0; h < H; h++) {
    const cnt = new Float64Array(nA);
    for (const i of order) cnt[seqs[i * H + h]] += 1;
    for (let a = 0; a < nA; a++) out[h * nA + a] = f(f(cnt[a] * inv) + f(keep * f(probs[h * nA + a])));
  }
  return { probs: out, best: order[0] };
}
function planKey(o) { if (Number.isInteger(o.key)) return o.key >>> 0; const rng = o.rng || mulberry32(o.seed || 1); return Math.floor(rng() * 4294967296) >>> 0; }
// cem(rollout, opts) → { seq, cost, probs, history }. rollout(seqs, N, H) → costs (lower is better). The plan's dice key is
// opts.key, or one draw from opts.rng / opts.seed.
async function cem(rollout, opts) {
  const o = { ...PLAN, ...(opts || {}) }, nA = N_ACTIONS, key = planKey(o);
  let probs = new Float32Array(o.H * nA).fill(1 / nA), best = { cost: Infinity, seq: new Int32Array(o.H) };
  const history = [];
  for (let it = 0; it < o.iters; it++) {
    const seqs = sampleKeyed(probs, o.N, o.H, nA, key, it), costs = await rollout(seqs, o.N, o.H);
    const r = refit(probs, seqs, costs, o.N, o.H, nA, o.elites, o.alpha);
    probs = r.probs;
    if (costs[r.best] < best.cost) best = { cost: costs[r.best], seq: seqs.slice(r.best * o.H, (r.best + 1) * o.H) };
    history.push({ iter: it, best: costs[r.best], mean: costs.reduce((a, c) => a + c, 0) / o.N });
  }
  return { seq: best.seq, cost: best.cost, probs, history };
}

// The rollouts. Every one of the N sequences is pushed through the predictor step by step, all N at once (one gemm per layer
// per step). The cost of a sequence is how close its imagined future comes to the goal, at the step it comes closest, plus a
// small charge per step so that sooner beats later.
async function residualStep(be, mlp, X, acts, N, d) {
  const f = await mlpForward(be, mlp, withActions(X, acts, N, d), N), out = new Float32Array(N * d);
  for (let i = 0; i < N * d; i++) out[i] = X[i] + f.out[i];
  return out;
}
async function rolloutCosts(be, mlp, start, goal, seqs, N, H, d, early, keep) {
  let X = new Float32Array(N * d);
  for (let n = 0; n < N; n++) X.set(start, n * d);
  const costs = new Float32Array(N).fill(Infinity), acts = new Int32Array(N), path = keep ? [] : null;
  for (let h = 0; h < H; h++) {
    for (let n = 0; n < N; n++) acts[n] = seqs[n * H + h];
    X = await residualStep(be, mlp, X, acts, N, d);
    if (path) path.push(X);
    for (let n = 0; n < N; n++) { let s = 0; for (let j = 0; j < d; j++) { const e = X[n * d + j] - goal[j]; s += e * e; } const c = s / d + early * (h + 1); if (c < costs[n]) costs[n] = c; }
  }
  return keep ? { costs, path } : costs;
}
// plan(be, model, startVec, goalVec, opts) → the CEM result over the model's own space (latent z, or pixels for the baseline)
async function plan(be, model, start, goal, opts) {
  const o = { ...PLAN, ...(opts || {}) }, d = start.length;
  // o.whole(start, goal, key): a planner that runs the WHOLE CEM itself (the page's GPU planner) — same dice, same answer shape
  if (typeof o.whole === 'function') return o.whole(start, goal, planKey(o));
  const rollout = o.rollout || ((seqs, N, H) => rolloutCosts(be, model.pred, start, goal, seqs, N, H, d, o.early, false));
  return cem(rollout, o);
}
// what the planner is given: the latent model sees z of one camera frame (and z of the goal frame); the pixel model sees the frames
async function views(be, model, m, s, goal, rng, look) {
  if (model.modality === 'pixel') return { start: renderImage(m, s, rng, look), goal: renderImage(m, goal, rng, look) };
  const a = observe(m, model, s, rng, look), b = observe(m, model, goal, rng, look), dim = a.length;
  const X = a instanceof Int32Array ? new Int32Array(2 * dim) : new Float32Array(2 * dim);
  X.set(a, 0); X.set(b, dim);
  const z = (await encode(be, model, X, 2)).z;
  return { start: z.slice(0, model.k), goal: z.slice(model.k, 2 * model.k) };
}
// One MPC episode: look, plan, take the first action, repeat, until the agent stands on the goal cell or the step budget is
// spent. One camera light for the whole episode (a video), fresh sensor noise every frame. → { success, steps, path, ms }
async function runEpisode(be, model, m, ep, opts) {
  const o = { budget: 24, ...PLAN, ...(opts || {}) }, rng = mulberry32(o.seed || 1), look = makeLook(rng);
  let s = Int16Array.from(ep.start);
  const g = goalState(ep.start, ep.gx, ep.gy), path = [[s[0], s[1]]], times = [];
  for (let t = 0; t < o.budget; t++) {
    if (s[0] === ep.gx && s[1] === ep.gy) return { success: true, steps: t, path, ms: times };
    const v = await views(be, model, m, s, g, rng, look), t0 = o.clock ? o.clock() : 0;
    const r = await plan(be, model, v.start, v.goal, { ...o, rng });
    if (o.clock) times.push(o.clock() - t0);
    s = step(m, s, r.seq[0]);
    path.push([s[0], s[1]]);
  }
  return { success: s[0] === ep.gx && s[1] === ep.gy, steps: o.budget, path, ms: times };
}

// ---- seeing what it imagines: a linear read-out from latent z to the agent's (x, y), fitted by ridge regression ------------
// Used only to DRAW the imagined futures on the grid; the planner never reads it.
function fitProbe(Z, targets, n, k, lambda) {
  const d = k + 1, A = Array.from({ length: d }, () => new Float64Array(d)), Bm = Array.from({ length: d }, () => new Float64Array(2));
  for (let i = 0; i < n; i++) {
    const r = [...Z.subarray(i * k, (i + 1) * k), 1];
    for (let a = 0; a < d; a++) { for (let b = 0; b < d; b++) A[a][b] += r[a] * r[b]; Bm[a][0] += r[a] * targets[2 * i]; Bm[a][1] += r[a] * targets[2 * i + 1]; }
  }
  for (let a = 0; a < k; a++) A[a][a] += lambda;
  for (let c = 0; c < d; c++) {                                   // Gauss–Jordan with partial pivoting
    let p = c; for (let r = c + 1; r < d; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [Bm[c], Bm[p]] = [Bm[p], Bm[c]];
    const v = A[c][c]; if (Math.abs(v) < 1e-12) return null;
    for (let j = 0; j < d; j++) A[c][j] /= v; Bm[c][0] /= v; Bm[c][1] /= v;
    for (let r = 0; r < d; r++) if (r !== c) { const f = A[r][c]; if (f === 0) continue; for (let j = 0; j < d; j++) A[r][j] -= f * A[c][j]; Bm[r][0] -= f * Bm[c][0]; Bm[r][1] -= f * Bm[c][1]; }
  }
  return { k, W: Float32Array.from(Bm.flatMap((r) => [r[0], r[1]])) };
}
function readProbe(p, z) { const k = p.k; let x = p.W[2 * k], y = p.W[2 * k + 1]; for (let j = 0; j < k; j++) { x += z[j] * p.W[2 * j]; y += z[j] * p.W[2 * j + 1]; } return [x, y]; }

// ---- the public boundary --------------------------------------------------------------------------------------
// Malformed input (null, a BigInt, a hostile getter…) yields null at the exported edge instead of an exception. Inside the module the
// plain functions run untouched, so the maths is exactly what it was. An error a backend marks `fatal` (a lost GPU) still propagates.
const safe = (fn) => (...a) => {
  const bad = (e) => { if (e && e.fatal === true) throw e; return null; };
  try { const r = fn(...a); return r && typeof r.then === 'function' ? r.then(undefined, bad) : r; } catch (e) { return bad(e); }
};
const sampleSafe = safe(sample);
const sampleKeyedSafe = safe(sampleKeyed);
const hashUSafe = safe(hashU);
const planKeySafe = safe(planKey);
const refitSafe = safe(refit);
const cemSafe = safe(cem);
const residualStepSafe = safe(residualStep);
const rolloutCostsSafe = safe(rolloutCosts);
const planSafe = safe(plan);
const viewsSafe = safe(views);
const runEpisodeSafe = safe(runEpisode);
const fitProbeSafe = safe(fitProbe);
const readProbeSafe = safe(readProbe);
export { sampleSafe as sample, sampleKeyedSafe as sampleKeyed, hashUSafe as hashU, planKeySafe as planKey, refitSafe as refit, cemSafe as cem, residualStepSafe as residualStep, rolloutCostsSafe as rolloutCosts, planSafe as plan, viewsSafe as views, runEpisodeSafe as runEpisode, fitProbeSafe as fitProbe, readProbeSafe as readProbe };
