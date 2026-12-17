import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as L from '../src/planner.mjs';
import * as P from '../src/predictor.mjs';
import * as W from '../src/world.mjs';
import { cpuBackend as be, makeMLP } from '../src/nn.mjs';
import { mulberry32 } from '../src/kernel.mjs';
import { createRequire } from 'node:module';
const require_ = () => createRequire(import.meta.url)('node:crypto');
const GOLD_DICE = 'f12be909a95d96d7';

const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b)), `${msg || ''} ${a} vs ${b}`);

test('the planner budget', () => { assert.deepEqual(L.PLAN, { N: 256, H: 8, iters: 3, elites: 24, alpha: 0.75, early: 0.02 }); });

test('sample: one categorical draw per step, following the probabilities', () => {
  const H = 2, probs = Float64Array.from([1, 0, 0, 0, 0, 0, 0, 0, 0.5, 0.5, 0, 0]), s = L.sample(probs, 4000, H, 6, mulberry32(1));
  assert.equal(s.length, 8000);
  for (let n = 0; n < 4000; n++) assert.equal(s[n * H], 0);
  const twos = Array.from({ length: 4000 }, (_, n) => s[n * H + 1]).filter((a) => a === 2).length;
  assert.ok(twos > 1850 && twos < 2150, 'half 2, half 3: ' + twos);
  assert.ok(Array.from({ length: 4000 }, (_, n) => s[n * H + 1]).every((a) => a === 2 || a === 3));
  const u = L.sample(new Float64Array(6).fill(1 / 6), 6000, 1, 6, mulberry32(2)), c = [0, 0, 0, 0, 0, 0]; for (const a of u) c[a]++;
  assert.ok(c.every((v) => v > 850 && v < 1150), c.join());
  assert.deepEqual(Array.from(L.sample(Float64Array.from([0, 0, 0, 0, 0, 0]), 3, 1, 6, mulberry32(3))), [5, 5, 5], 'all-zero mass falls to the last action');
});

test('the dice: a counter hash, the same draw wherever it is computed; uniform, independent across keys, rounds and steps', () => {
  const { createHash } = require_();
  const u = Array.from({ length: 8 }, (_, i) => L.hashU(7, i % 2, i, i % 3));
  assert.ok(u.every((v) => v >= 0 && v < 1 && Number.isInteger(v * 16777216)), '24-bit uniforms in [0, 1)');
  assert.equal(createHash('sha256').update(JSON.stringify([u, L.hashU(0, 0, 0, 0), L.hashU(4294967295, 2, 255, 7)])).digest('hex').slice(0, 16), GOLD_DICE, 'golden dice (the GPU kernel hashes the same way)');
  assert.notEqual(L.hashU(1, 0, 0, 0), L.hashU(2, 0, 0, 0)); assert.notEqual(L.hashU(1, 0, 0, 0), L.hashU(1, 1, 0, 0)); assert.notEqual(L.hashU(1, 0, 0, 0), L.hashU(1, 0, 1, 0)); assert.notEqual(L.hashU(1, 0, 0, 0), L.hashU(1, 0, 0, 1));
  const c = [0, 0, 0, 0, 0, 0]; for (const a of L.sampleKeyed(new Float32Array(6).fill(1 / 6), 30000, 1, 6, 99, 0)) c[a]++;
  assert.ok(c.every((v) => v > 4700 && v < 5300), c.join());
  const k = [0, 0, 0, 0, 0, 0]; for (let key = 0; key < 6000; key++) k[L.sampleKeyed(new Float32Array(6).fill(1 / 6), 1, 1, 6, key, 0)[0]]++;
  assert.ok(k.every((v) => v > 880 && v < 1120), 'across keys: ' + k.join());
  const p = Float32Array.from([0, 0, 0.25, 0.75, 0, 0, 1, 0, 0, 0, 0, 0]), s = L.sampleKeyed(p, 4000, 2, 6, 3, 1);
  const threes = Array.from({ length: 4000 }, (_, n) => s[n * 2]).filter((a) => a === 3).length;
  assert.ok(threes > 2850 && threes < 3150, 'follows the probabilities: ' + threes); assert.ok(Array.from({ length: 4000 }, (_, n) => s[n * 2 + 1]).every((a) => a === 0));
  assert.ok(Array.from({ length: 4000 }, (_, n) => s[n * 2]).every((a) => a === 2 || a === 3));
  assert.deepEqual(Array.from(L.sampleKeyed(new Float32Array(6), 3, 1, 6, 1, 0)), [5, 5, 5], 'all-zero mass falls to the last action');
  assert.deepEqual(Array.from(L.sampleKeyed(p, 50, 2, 6, 3, 1)), Array.from(s.slice(0, 100)), 'sequence n is the same draw however many are drawn');
  assert.equal(L.planKey({ key: -1 }), 4294967295); assert.equal(L.planKey({ key: 5 }), 5);
  assert.equal(L.planKey({ seed: 3 }), L.planKey({ rng: mulberry32(3) })); assert.notEqual(L.planKey({ seed: 3 }), L.planKey({ seed: 4 }));
  assert.equal(L.planKey({}), L.planKey({ seed: 1 }));
});

test('refit: elite frequencies smoothed into the old distribution; the best index is the lowest cost', () => {
  const seqs = Int32Array.from([0, 1, 2, 3, 0, 1, 4, 5]), costs = Float32Array.from([3, 1, 2, 9]);
  const r = L.refit(new Float64Array(12).fill(1 / 6), seqs, costs, 4, 2, 6, 2, 0.5);
  assert.equal(r.best, 1); assert.ok(r.probs instanceof Float32Array, 'worked in f32, as the GPU works it');
  near(r.probs[2], 0.5 * 0.5 + 0.5 / 6, 1e-6); near(r.probs[0], 0.25 + 0.5 / 6, 1e-6); near(r.probs[1], 0.5 / 6, 1e-6); near(r.probs[4], 0.5 / 6, 1e-6);
  near(r.probs[6 + 3], 0.25 + 0.5 / 6, 1e-6); near(r.probs[6 + 1], 0.25 + 0.5 / 6, 1e-6);
  near(r.probs.slice(0, 6).reduce((a, b) => a + b, 0), 1, 1e-6);
  const f = Math.fround; assert.equal(r.probs[0], f(f(1 * f(0.5 / 2)) + f(f(0.5) * f(1 / 6))), 'bit for bit: cnt·(α/E) + (1−α)·p, each rounded to f32');
  const tie = L.refit(new Float64Array(12).fill(1 / 6), seqs, Float32Array.from([1, 1, 5, 5]), 4, 2, 6, 1, 1);
  assert.equal(tie.best, 0, 'a tie goes to the lower index'); near(tie.probs[0], 1, 1e-6);
  const all = L.refit(new Float64Array(12).fill(1 / 6), seqs, costs, 4, 2, 6, 99, 1); near(all.probs[0], 0.5, 1e-6);
  const none = L.refit(new Float64Array(12).fill(1 / 6), seqs, costs, 4, 2, 6, 0, 1); assert.equal(none.best, 1); near(none.probs[2], 1, 1e-6);
});

test('cem: finds a hidden target sequence from cost alone, and keeps the best it ever saw', async () => {
  const target = [3, 3, 1, 0, 2, 5], H = target.length;
  const rollout = async (seqs, N) => Float32Array.from({ length: N }, (_, n) => target.reduce((a, t, h) => a + (seqs[n * H + h] === t ? 0 : 1), 0));
  const r = await L.cem(rollout, { N: 200, H, iters: 6, elites: 20, alpha: 0.8, seed: 3 });
  assert.deepEqual(Array.from(r.seq), target); assert.equal(r.cost, 0); assert.equal(r.history.length, 6);
  assert.ok(r.history[5].mean < r.history[0].mean, 'the sampling distribution moves toward the target');
  assert.ok(r.history.every((h) => h.best <= h.mean));
  const once = await L.cem(rollout, { N: 5, H, iters: 1, elites: 2, seed: 3 }); assert.equal(once.history.length, 1); assert.equal(once.seq.length, H);
  const twice = await L.cem(rollout, { N: 200, H, iters: 6, elites: 20, alpha: 0.8, seed: 3 }); assert.deepEqual(twice, r, 'deterministic per seed');
  let calls = 0; const worse = async (seqs, N) => { calls++; return Float32Array.from({ length: N }, () => calls); };
  const keep = await L.cem(worse, { N: 4, H: 2, iters: 3, seed: 1 }); assert.equal(keep.cost, 1, 'a later round with only worse plans does not replace the best');
  const def = await L.cem(rollout, { H, rng: mulberry32(9) }); assert.equal(def.history.length, L.PLAN.iters);
});

test('rolloutCosts: every sequence imagined step by step through the residual predictor; nearest approach plus a charge per step', async () => {
  const d = 3, mlp = makeMLP(mulberry32(4), [d + 6, 5, d], false), start = Float32Array.from([0.2, -0.1, 0.4]), goal = Float32Array.from([1, 0, -1]);
  const seqs = Int32Array.from([0, 1, 2, 5, 4, 3]), N = 2, H = 3;
  const out = await L.rolloutCosts(be, mlp, start, goal, seqs, N, H, d, 0.05, true);
  for (let n = 0; n < N; n++) {
    let x = Float32Array.from(start), best = Infinity;
    for (let h = 0; h < H; h++) {
      x = (await P.predict(be, mlp, x, [seqs[n * H + h]], 1, d)).out;
      for (let j = 0; j < d; j++) near(out.path[h][n * d + j], x[j], 1e-6);
      const c = x.reduce((a, v, j) => a + (v - goal[j]) ** 2, 0) / d + 0.05 * (h + 1); best = Math.min(best, c);
    }
    near(out.costs[n], best, 1e-6, 'sequence ' + n);
  }
  assert.equal(out.path.length, H);
  const plain = await L.rolloutCosts(be, mlp, start, goal, seqs, N, H, d, 0.05, false); assert.deepEqual(Array.from(plain), Array.from(out.costs));
  for (const Lr of mlp.layers) { Lr.W.fill(0); Lr.b.fill(0); }
  const still = await L.rolloutCosts(be, mlp, start, start, seqs, N, H, d, 0.5, false); near(still[0], 0.5, 1e-9, 'standing on the goal costs one step');
  const step = await L.residualStep(be, mlp, start, [1], 1, d); assert.deepEqual(Array.from(step), Array.from(start));
});

test('plan: CEM over a model\'s own space with its own rollouts, or rollouts supplied from outside (the GPU)', async () => {
  const d = 2, mlp = makeMLP(mulberry32(5), [d + 6, 4, d], false);
  for (const Lr of mlp.layers) { Lr.W.fill(0); Lr.b.fill(0); }
  // a hand-made predictor: action a moves the latent by e_a (first two actions), the rest stand still
  mlp.layers[0].W.fill(0); mlp.layers[1].W.fill(0);
  const L0 = mlp.layers[0], L1 = mlp.layers[1];
  L0.W[(d + 0) * 4 + 0] = 1; L0.W[(d + 1) * 4 + 1] = 1; L1.W[0 * d + 0] = 1; L1.W[1 * d + 1] = 1;
  const r = await L.plan(be, { pred: mlp }, Float32Array.from([0, 0]), Float32Array.from([2, 1]), { N: 300, H: 3, iters: 4, elites: 20, seed: 2 });
  const counts = [0, 0]; for (const a of r.seq) if (a < 2) counts[a]++;
  assert.deepEqual(counts, [2, 1], 'two of action 0 and one of action 1 reach (2, 1)'); near(r.cost, 0.06, 1e-6);
  let used = 0; const ext = await L.plan(be, { pred: mlp }, Float32Array.from([0, 0]), Float32Array.from([2, 1]), { N: 10, H: 2, iters: 2, seed: 2, rollout: async (s, N) => { used++; return new Float32Array(N); } });
  assert.equal(used, 2); assert.equal(ext.cost, 0);
  let keyed = null; const whole = await L.plan(be, { pred: mlp }, Float32Array.from([0, 0]), Float32Array.from([2, 1]), { key: 77, whole: async (a, b, key) => { keyed = [a[0], b[0], key]; return { seq: Int32Array.from([1]), cost: 0.5 }; } });
  assert.deepEqual(keyed, [0, 2, 77], 'a whole-CEM planner gets the start, the goal and the dice key'); assert.equal(whole.cost, 0.5);
});

test('views and episodes: a small trained world model plans its way to a goal; the pixel model sees frames', async () => {
  const m = W.parseMap('#####\n#A..#\n#...#\n#...#\n#####'), TINY = { hidden: 24, feat: 12, projHidden: 12, k: 6, predHidden: 16, pixHidden: 6, patchDim: 3, group: 4 };
  const model = P.newWorldModel(m, 'image', 1, TINY), g = W.goalState(m.start, 3, 3);
  const v = await L.views(be, model, m, m.start, g, W.seeded(1), W.makeLook(W.seeded(2)));
  assert.equal(v.start.length, 6); assert.equal(v.goal.length, 6); assert.notDeepEqual(Array.from(v.start), Array.from(v.goal));
  const tx = P.newWorldModel(m, 'text', 1, TINY), vt = await L.views(be, tx, m, m.start, g, W.seeded(1)); assert.equal(vt.start.length, 6);
  const px = P.newPixelModel(m, 1, TINY), vp = await L.views(be, px, m, m.start, g, W.seeded(1), W.makeLook(W.seeded(2))); assert.equal(vp.start.length, W.imgDim(m));
  const ep = { start: m.start, gx: 1, gy: 1, dist: 0 }, at = await L.runEpisode(be, model, m, ep, { seed: 1 });
  assert.deepEqual(at, { success: true, steps: 0, path: [[1, 1]], ms: [] }, 'already there');
  let tick = 0; const ep2 = { start: m.start, gx: 3, gy: 3, dist: 4 }, r = await L.runEpisode(be, model, m, ep2, { seed: 1, budget: 3, N: 8, H: 2, iters: 1, clock: () => (tick += 5) });
  assert.equal(r.steps, 3); assert.equal(r.success, false); assert.equal(r.path.length, 4); assert.deepEqual(r.ms, [5, 5, 5]);
  for (let i = 1; i < r.path.length; i++) assert.ok(Math.abs(r.path[i][0] - r.path[i - 1][0]) + Math.abs(r.path[i][1] - r.path[i - 1][1]) <= 1);
  const r2 = await L.runEpisode(be, model, m, ep2, { seed: 1, budget: 3, N: 8, H: 2, iters: 1 }); assert.deepEqual(r2.ms, []); assert.deepEqual(r2.path, r.path, 'deterministic per seed');
  const close = { start: Int16Array.from([2, 3, 4, -1]), gx: 3, gy: 3, dist: 1 };
  const blind = { ...model, pred: { layers: model.pred.layers.map((Lr) => ({ ...Lr, W: new Float32Array(Lr.W.length), b: new Float32Array(Lr.b.length) })) } };
  const won = await L.runEpisode(be, blind, m, close, { seed: 4, budget: 40, N: 8, H: 1, iters: 1 });
  assert.equal(won.success, true, 'a planner whose model sees no difference walks at random (fresh dice every plan) and stumbles onto a goal one cell away'); assert.ok(won.steps >= 1);
  const last = await L.runEpisode(be, model, m, close, { seed: 4, budget: 1, N: 64, H: 1, iters: 1, rollout: async (seqs, N) => Float32Array.from({ length: N }, (_, n) => (seqs[n] === 3 ? 0 : 1)) });
  assert.deepEqual(last, { success: true, steps: 1, path: [[2, 3], [3, 3]], ms: [] }, 'a success on the last step of the budget counts');
});

test('the drawing probe: ridge regression recovers a linear read-out; refuses a singular system', () => {
  const k = 3, n = 50, rng = mulberry32(8), Z = Float32Array.from({ length: n * k }, () => rng() * 2 - 1), T = new Float32Array(2 * n);
  for (let i = 0; i < n; i++) { const z = Z.subarray(i * k, (i + 1) * k); T[2 * i] = 2 * z[0] - z[2] + 0.5; T[2 * i + 1] = -z[1] + 3; }
  const p = L.fitProbe(Z, T, n, k, 1e-9);
  assert.equal(p.k, 3); assert.equal(p.W.length, 8);
  [2, 0, 0, -1, -1, 0].forEach((w, i) => near(p.W[i], w, 1e-4, 'weight ' + i)); near(p.W[6], 0.5, 1e-4); near(p.W[7], 3, 1e-4);
  const [x, y] = L.readProbe(p, Float32Array.from([0.1, 0.2, 0.3])); near(x, 2 * 0.1 - 0.3 + 0.5, 1e-4); near(y, -0.2 + 3, 1e-4);
  const ridge = L.fitProbe(Z, T, n, k, 50); assert.ok(Math.abs(ridge.W[0]) < 1.5, 'ridge shrinks: ' + ridge.W[0]);
  assert.equal(L.fitProbe(new Float32Array(6), new Float32Array(4), 2, 3, 0), null, 'all-zero inputs with no ridge: singular');
  const swap = L.fitProbe(Float32Array.from([0, 1, 1, 0, 1, 1]), Float32Array.from([1, 2, 3, 4, 5, 6]), 3, 2, 0); assert.ok(swap && Number.isFinite(swap.W[0]), 'pivoting handles a zero on the diagonal');
});

test('hostile input never throws at the edge', async () => {
  for (const f of [L.sample, L.refit, L.fitProbe, L.readProbe]) for (const args of [[], [null], [{}, {}, {}], [1n]]) assert.doesNotThrow(() => f(...args));
  for (const f of [L.cem, L.residualStep, L.rolloutCosts, L.plan, L.views, L.runEpisode]) for (const args of [[], [null], [be, {}, {}, {}]]) await assert.doesNotReject(async () => f(...args));
});

test('a tie keeps the plan found first; golden CEM and episode streams', async () => {
  const flat = async (seqs, N) => new Float32Array(N).fill(1);
  const one = await L.cem(flat, { N: 6, H: 3, iters: 1, seed: 5 }), three = await L.cem(flat, { N: 6, H: 3, iters: 3, seed: 5 });
  assert.deepEqual(Array.from(three.seq), Array.from(one.seq), 'no later plan of equal cost replaces it');
  const { createHash } = await import('node:crypto');
  const h = (xs) => createHash('sha256').update(JSON.stringify(xs)).digest('hex').slice(0, 16);
  const target = [1, 4, 2, 0], rollout = async (seqs, N) => Float32Array.from({ length: N }, (_, n) => target.reduce((a, t, i) => a + Math.abs(seqs[n * 4 + i] - t), 0));
  const g = await L.cem(rollout, { N: 30, H: 4, iters: 3, elites: 5, seed: 8 }), gd = await L.cem(rollout, { N: 30, H: 4, iters: 2, elites: 5 });
  assert.equal(h([Array.from(g.seq), g.history, Array.from(gd.seq), gd.history]), 'c80a8cbd0ff36c73', 'golden cem');
  const m = W.parseMap('#####\n#A..#\n#...#\n#...#\n#####'), model = P.newWorldModel(m, 'image', 3, { hidden: 12, feat: 6, projHidden: 6, k: 4, predHidden: 8, patchDim: 2, group: 2 });
  const ep = { start: m.start, gx: 3, gy: 3, dist: 4 };
  const r1 = await L.runEpisode(be, model, m, ep, { seed: 6, budget: 4, N: 8, H: 2, iters: 1 }), r0 = await L.runEpisode(be, model, m, ep, { budget: 4, N: 8, H: 2, iters: 1 });
  assert.equal(h([r1.path, r0.path]), 'de6fd6344b1b931f', 'golden episodes');
});

test('the probe\'s ridge leaves the intercept alone', () => {
  const k = 2, n = 40, rng = mulberry32(3), Z = Float32Array.from({ length: n * k }, () => rng() - 0.5), T = new Float32Array(2 * n);
  for (let i = 0; i < n; i++) { T[2 * i] = 5 + Z[i * k]; T[2 * i + 1] = -2; }
  const meanZ0 = Array.from({ length: n }, (_, i) => Z[i * k]).reduce((a, b) => a + b, 0) / n;
  const p = L.fitProbe(Z, T, n, k, 1e9);
  near(p.W[0], 0, 1e-6); near(p.W[2 * k], 5 + meanZ0, 1e-6, 'intercept = the mean target'); near(p.W[2 * k + 1], -2, 1e-6);
});

test('round 2 · exact edges: dice on exactly 0 never draw a zero-mass action; the old sampler\'s stream; an episode on the goal column only is not a success', async () => {
  assert.equal(L.hashU(12660342, 0, 0, 0), 0, 'this key\'s first die lands exactly on 0');
  assert.deepEqual(Array.from(L.sampleKeyed(Float32Array.from([0, 1, 0, 0, 0, 0]), 1, 1, 6, 12660342, 0)), [1], 'a zero-mass action is never drawn, even on a 0');
  assert.deepEqual(Array.from(L.sample(Float64Array.from([0.2, 0.3, 0.1, 0.1, 0.2, 0.1, 0.5, 0, 0, 0.25, 0.25, 0]), 3, 2, 6, mulberry32(11))), [2, 3, 3, 3, 4, 3], 'golden: the drawing sampler\'s stream');
  const m = W.parseMap('#####\n#A..#\n#...#\n#...#\n#####'), model = P.newWorldModel(m, 'image', 1, { hidden: 8, feat: 4, projHidden: 4, k: 3, predHidden: 4, patchDim: 2, group: 2 });
  const west = async (seqs, N) => Float32Array.from({ length: N }, (_, n) => (seqs[n] === 2 ? 0 : 1));
  const r = await L.runEpisode(be, model, m, { start: m.start, gx: 1, gy: 3, dist: 2 }, { seed: 1, budget: 2, N: 64, H: 1, iters: 1, rollout: west });
  assert.deepEqual(r.path, [[1, 1], [1, 1], [1, 1]], 'it walks into the west wall'); assert.equal(r.success, false, 'the right column on the wrong row is not the goal');
});
