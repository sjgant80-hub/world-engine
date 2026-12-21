import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as P from '../src/predictor.mjs';
import * as W from '../src/world.mjs';
import { cpuBackend as be, makeMLP, mlpForward } from '../src/nn.mjs';
import { mulberry32 } from '../src/kernel.mjs';

const m = W.parseMap('######\n#Ac..#\n#....#\n#B...#\n#....#\n######');
const TINY = { hidden: 12, feat: 8, projHidden: 8, k: 4, embDim: 3, predHidden: 6, pixHidden: 5, patchDim: 2, group: 2 };
const GOLD_FACTOR = 'e828cd612352d30a', GOLD_FACTOR_TEXT = 'b2f92cf31d2533f3', GOLD_FACTOR_SOLO = 'c34f7a46c6fe73f0';
const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(a), Math.abs(b)), `${msg || ''} ${a} vs ${b}`);

test('standardize: zero mean, unit spread; a flat frame stays finite', () => {
  const x = P.standardize(Float32Array.from([1, 2, 3, 4]));
  near(x.reduce((a, v) => a + v, 0), 0, 1e-6); near(x.reduce((a, v) => a + v * v, 0) / 4, 1, 1e-6); near(x[3], 1.3416407, 1e-6);
  assert.deepEqual(Array.from(P.standardize(Float32Array.from([2, 2]))), [0, 0]);
});

test('patchify: row-major pixels to cell-major rows of 2×2×RGB, nothing lost', () => {
  const px = Float32Array.from({ length: 4 * 4 * 3 }, (_, i) => i), out = P.patchify(px, 2, 2);
  assert.equal(out.length, px.length); assert.deepEqual([...out].sort((a, b) => a - b), [...px]);
  assert.deepEqual(Array.from(out.slice(0, 12)), [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17]);
  assert.deepEqual(Array.from(out.slice(12, 24)), [6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23]);
  assert.deepEqual(Array.from(out.slice(24, 27)), [24, 25, 26]);
});

test('models: the image model reads cells, the text model tokens, the pixel model whole frames', () => {
  const im = P.newWorldModel(m, 'image', 1, TINY), tx = P.newWorldModel(m, 'text', 1, TINY), px = P.newPixelModel(m, 1, TINY), flat = P.newWorldModel(m, 'image', 1, { ...TINY, patch: false, standardize: false });
  assert.equal(im.enc.spec.kind, 'patch'); assert.equal(im.enc.C, 36); assert.equal(im.enc.cellDim, 12); assert.equal(im.std, true); assert.equal(im.group, 2); assert.equal(im.vocab, null);
  assert.deepEqual([im.pred.layers[0].nIn, ...im.pred.layers.map((L) => L.nOut)], [4 + 6, 6, 6, 4]);
  assert.equal(tx.enc.spec.kind, 'text'); assert.equal(tx.std, false); assert.deepEqual(tx.vocab, W.vocabOf(m)); assert.equal(tx.enc.spec.seqLen, W.MAX_LEN);
  assert.equal(px.D, 6 * 6 * 12); assert.deepEqual([px.pred.layers[0].nIn, ...px.pred.layers.map((L) => L.nOut)], [432 + 6, 5, 432]);
  assert.equal(flat.enc.spec.kind, 'image'); assert.equal(flat.std, false);
  const d = P.newWorldModel(m, 'image', 1);
  assert.deepEqual([d.enc.spec.hidden, d.enc.spec.feat, d.enc.spec.k, d.enc.spec.patchDim, d.group], [256, 64, 32, 8, 8]);
  assert.equal(P.encParams(im.enc).length, 10); assert.equal(P.encParams(flat.enc).length, 8);
  assert.equal(P.mlpParams(im.pred).length, 6);
  const a = P.encParams(P.buildEncoder(im.enc.spec, 7)), b = P.encParams(P.buildEncoder(im.enc.spec, 7)), c = P.encParams(P.buildEncoder(im.enc.spec, 8));
  assert.deepEqual(Array.from(a[0].w), Array.from(b[0].w)); assert.notDeepEqual(Array.from(a[0].w), Array.from(c[0].w));
});

test('predict: ẑ = z + P([z, onehot(a)]); its backward matches finite differences', async () => {
  const mlp = makeMLP(mulberry32(3), [4 + 6, 5, 4], false), Z = Float32Array.from({ length: 8 }, (_, i) => Math.sin(i + 1)), acts = Int32Array.from([2, 5]);
  const X = P.withActions(Z, acts, 2, 4);
  assert.deepEqual(Array.from(X.slice(0, 10)), [...Array.from(Z.slice(0, 4)), 0, 0, 1, 0, 0, 0]);
  assert.deepEqual(Array.from(X.slice(14, 20)), [0, 0, 0, 0, 0, 1]);
  assert.deepEqual(Array.from(P.withActions(Z, Int32Array.from([9, -1]), 2, 4).slice(4, 10)), [0, 0, 0, 0, 0, 0], 'an unknown action is no action');
  const f = await mlpForward(be, mlp, X, 2), r = await P.predict(be, mlp, Z, acts, 2, 4);
  for (let i = 0; i < 8; i++) near(r.out[i], Z[i] + f.out[i], 1e-6);
  const w = Float32Array.from({ length: 8 }, (_, i) => (i % 3) - 1), L = async (z) => (await P.predict(be, mlp, z, acts, 2, 4)).out.reduce((a, v, i) => a + v * w[i], 0);
  const dZ = await P.predictBackward(be, mlp, r, w);
  for (let i = 0; i < 8; i++) { const zp = Float32Array.from(Z), zm = Float32Array.from(Z); zp[i] += 1e-3; zm[i] -= 1e-3; near(dZ[i], ((await L(zp)) - (await L(zm))) / 2e-3, 2e-2, 'dZ ' + i); }
});

test('the cell encoder: forward and backward agree with finite differences', async () => {
  const model = P.newWorldModel(m, 'image', 2, TINY), n = 2, X = Float32Array.from({ length: n * 432 }, (_, i) => Math.cos(i * 0.37));
  const w = Float32Array.from({ length: n * 4 }, (_, i) => 0.3 * (i - 3)), loss = async () => (await P.encFwd(be, model.enc, X, n)).z.reduce((a, v, i) => a + v * w[i], 0);
  const f = await P.encFwd(be, model.enc, X, n);
  assert.equal(f.h.length, n * 8); assert.equal(f.z.length, n * 4);
  const ps = P.encParams(model.enc); for (const p of ps) p.g.fill(0);
  await P.encBwd(be, model.enc, X, f, w, n);
  for (const pi of [0, 1, 2, 3, 4, 6, 8, 9]) {
    const p = ps[pi], j = Math.min(1, p.w.length - 1), keep = p.w[j];
    p.w[j] = keep + 1e-3; const up = await loss(); p.w[j] = keep - 1e-3; const dn = await loss(); p.w[j] = keep;
    near(p.g[j], (up - dn) / 2e-3, 3e-2, 'param ' + pi);
  }
  const tx = P.newWorldModel(m, 'text', 2, TINY), ids = Int32Array.from({ length: 2 * W.MAX_LEN }, (_, i) => (i % 7) + 3), ft = await P.encFwd(be, tx.enc, ids, 2);
  assert.equal(ft.z.length, 8); assert.equal(await P.encBwd(be, tx.enc, ids, ft, new Float32Array(8), 2), undefined);
});

test('training batches: six views per stretch, grouped by room, standardised cells for images, tokens for text', () => {
  const im = P.newWorldModel(m, 'image', 1, { ...TINY, group: 4 }), tb = P.transitionBatch(m, im, 8, W.seeded(1));
  assert.equal(tb.X.length, 6 * 8 * 432); assert.equal(tb.a0.length, 8); assert.equal(tb.chains.length, 8);
  for (let b = 0; b < 8; b++) { assert.equal(tb.chains[b].actions[0], tb.a0[b]); assert.equal(tb.chains[b].actions[1], tb.a1[b]); }
  const room = (c) => Array.from(c.states[0].slice(3)).join();
  assert.equal(room(tb.chains[0]), room(tb.chains[3])); assert.equal(room(tb.chains[4]), room(tb.chains[7])); assert.notEqual(room(tb.chains[0]), room(tb.chains[4]));
  const row = tb.X.slice(0, 432); near(row.reduce((a, v) => a + v, 0) / 432, 0, 1e-5);
  const solo = P.transitionBatch(m, { ...im, group: 1 }, 6, W.seeded(1)); assert.notEqual(room(solo.chains[0]), room(solo.chains[1]));
  const raw = P.transitionBatch(m, { ...P.newWorldModel(m, 'image', 1, { ...TINY, patch: false, standardize: false }) }, 2, W.seeded(1));
  assert.ok(raw.X.every((v) => v >= 0 && v <= 1));
  const tx = P.newWorldModel(m, 'text', 1, TINY), tt = P.transitionBatch(m, tx, 3, W.seeded(2));
  assert.ok(tt.X instanceof Int32Array); assert.equal(tt.X.length, 6 * 3 * W.MAX_LEN);
  assert.equal(W.decodeTokens(tt.X.slice(0, W.MAX_LEN), tx.vocab).split(' ')[0].length > 0, true);
  assert.notDeepEqual(Array.from(tt.X.slice(0, W.MAX_LEN)), Array.from(tt.X.slice(3 * W.MAX_LEN, 4 * W.MAX_LEN)), 'two views of one state are phrased differently');
});

test('slowness: value and gradient match finite differences', () => {
  const n = 6, Z = Float32Array.from({ length: 6 * n }, (_, i) => Math.sin(i * 1.3)), blk = (t, v) => Z.subarray((2 * t + v) * n, (2 * t + v + 1) * n);
  const val = () => P.slowness(blk, new Float32Array(6 * n), n, 0.7);
  const dz = new Float32Array(6 * n), v0 = P.slowness(blk, dz, n, 0.7);
  let manual = 0; for (let t = 0; t < 2; t++) for (let i = 0; i < n; i++) { const d = 0.5 * (blk(t, 0)[i] + blk(t, 1)[i]) - 0.5 * (blk(t + 1, 0)[i] + blk(t + 1, 1)[i]); manual += 0.7 * d * d / (2 * n); }
  near(v0, manual, 1e-9);
  for (const i of [0, 7, 13, 20, 29, 35]) { const keep = Z[i]; Z[i] = keep + 1e-4; const up = val(); Z[i] = keep - 1e-4; const dn = val(); Z[i] = keep; near(dz[i], (up - dn) / 2e-4, 1e-3, 'dz ' + i); }
  assert.equal(P.slowness(blk, new Float32Array(6 * n), n, 0), 0);
});

test('training: deterministic per seed, every stage moves only what it should, the loss falls', async () => {
  const run = async (cfg, modality = 'image') => { const model = modality === 'pixel' ? P.newPixelModel(m, 4, TINY) : P.newWorldModel(m, modality, 4, TINY); const log = await P.train(be, model, m, { steps: 6, batch: 4, slices: 4, seed: 4, ...cfg }, {}); return { model, log }; };
  const a = await run({ slow: 0.3 }), b = await run({ slow: 0.3 });
  assert.deepEqual(a.log, b.log); assert.equal(a.log.length, 1); assert.equal(a.log[0].step, 1);
  assert.ok(a.log[0].slow > 0); assert.ok(a.log[0].sig > 0 && a.log[0].inv > 0);
  const longer = await P.train(be, P.newWorldModel(m, 'image', 4, TINY), m, { steps: 50, batch: 4, slices: 4, seed: 4 }, {});
  assert.deepEqual(longer.map((r) => r.step), [1, 25, 50]);
  const stages = []; const enc = P.newWorldModel(m, 'image', 4, TINY), w0 = Float32Array.from(enc.enc.backbone.layers[0].W), p0 = Float32Array.from(enc.pred.layers[0].W);
  await P.train(be, enc, m, { steps: 4, batch: 4, slices: 4, seed: 4, encoderFirst: 0.5 }, { onStep: (s, info) => { stages.push([s, info.slow === 0, Float32Array.from(enc.enc.backbone.layers[0].W), Float32Array.from(enc.pred.layers[0].W)]); } });
  assert.notDeepEqual(Array.from(stages[0][2]), Array.from(w0), 'stage 1 moves the encoder'); assert.deepEqual(Array.from(stages[1][3]), Array.from(p0), 'and not the predictor');
  assert.deepEqual(Array.from(stages[3][2]), Array.from(stages[1][2]), 'stage 2 freezes the encoder'); assert.notDeepEqual(Array.from(stages[3][3]), Array.from(p0), 'and moves the predictor');
  let stopped = 0; await P.train(be, P.newWorldModel(m, 'image', 4, TINY), m, { steps: 9, batch: 4, slices: 4 }, { onStep: (s) => { stopped = s; return s < 3; } }); assert.equal(stopped, 3);
  const px = await run({}, 'pixel'); assert.equal(px.log[0].sig, 0); assert.ok(px.log[0].loss > 0);
  const tx = await run({ slow: 0.1 }, 'text'); assert.ok(tx.log[0].loss > 0);
  const joint = await run({ slow: 0 }); assert.equal(joint.log[0].slow, 0);
  const lossAt = async (steps) => { const mdl = P.newPixelModel(m, 4, TINY); const log = await P.train(be, mdl, m, { steps, batch: 6, seed: 4, lr: 3e-3 }, {}); return log.at(-1).loss; };
  assert.ok((await lossAt(60)) < (await lossAt(1)), 'the pixel model learns');
});

test('held-out scoring: copy, random and shuffled baselines on the same transitions', async () => {
  const model = P.newWorldModel(m, 'image', 5, TINY), items = P.heldOut(m, 9, 12);
  assert.equal(items.length, 12); for (const it of items) assert.deepEqual(Array.from(it.s1), Array.from(W.step(m, it.s0, it.a)));
  assert.deepEqual(P.heldOut(m, 9, 3).map((i) => i.a), items.slice(0, 3).map((i) => i.a));
  const e = await P.predictionError(be, model, m, items, 3), e2 = await P.predictionError(be, model, m, items, 3);
  assert.deepEqual(e, e2); assert.equal(e.n, 12);
  for (const k of ['trained', 'copy', 'random', 'shuffled', 'variance']) assert.ok(Number.isFinite(e[k]) && e[k] >= 0, k);
  for (const L of model.pred.layers) { L.W.fill(0); L.b.fill(0); }
  const z = await P.predictionError(be, model, m, items, 3);
  near(z.trained, z.copy, 1e-9, 'a zero predictor is "nothing changes"'); near(z.shuffled, z.copy, 1e-9);
  assert.ok(z.random > z.copy, 'an untrained predictor is worse than copying');
  const tx = P.newWorldModel(m, 'text', 5, TINY); assert.ok(Number.isFinite((await P.predictionError(be, tx, m, items, 3)).trained));
  const px = P.newPixelModel(m, 5, TINY), pe = await P.pixelError(be, px, m, items, 3);
  assert.ok(pe.trained > 0 && pe.copy >= 0 && pe.n === 12);
  for (const L of px.pred.layers) { L.W.fill(0); L.b.fill(0); }
  const pz = await P.pixelError(be, px, m, items, 3); near(pz.trained, pz.copy, 1e-9);
  const enc = await P.encode(be, model, P.observe(m, model, m.start, W.seeded(1)), 1); assert.equal(enc.z.length, 4); assert.equal(enc.h.length, 8);
  assert.equal(P.observe(m, tx, m.start, W.seeded(1)).length, W.MAX_LEN);
  assert.equal(P.prep(m, { std: false, enc: null }, Float32Array.from([0.5])).length, 1);
});

test('bundles: a world model survives export and import exactly; broken bundles are refused', async () => {
  const model = P.newWorldModel(m, 'image', 6, TINY), px = P.newPixelModel(m, 6, TINY);
  const b = JSON.parse(JSON.stringify(P.toBundle(m, model, { N: 9 }, { pixel: P.pixelToJSON(px), note: 'x' })));
  assert.equal(b.format, 'world-engine-bundle/1'); assert.equal(b.note, 'x'); assert.deepEqual(b.planner, { N: 9 }); assert.equal(b.std, true);
  const got = P.fromBundle(b), X = P.observe(m, model, m.start, W.seeded(2));
  assert.deepEqual(Array.from((await P.encode(be, got.model, X, 1)).z), Array.from((await P.encode(be, model, X, 1)).z));
  assert.deepEqual(Array.from(got.world.walls), Array.from(m.walls)); assert.deepEqual(Array.from(got.world.start), Array.from(m.start)); assert.deepEqual(got.world.names, m.names);
  assert.equal(got.model.k, 4); assert.equal(got.model.std, true); assert.equal(got.model.modality, 'image');
  const p2 = P.pixelFromJSON(b.pixel), x = W.renderImage(m, m.start, W.seeded(3));
  assert.deepEqual(Array.from((await P.predict(be, p2.pred, x, [1], 1, px.D)).out), Array.from((await P.predict(be, px.pred, x, [1], 1, px.D)).out));
  const tx = P.newWorldModel(m, 'text', 6, TINY), tb = P.fromBundle(JSON.parse(JSON.stringify(P.toBundle(m, tx, null))));
  assert.equal(tb.model.modality, 'text'); assert.deepEqual(tb.model.vocab, tx.vocab); assert.equal(tb.planner, null);
  assert.equal(P.fromBundle(null), null); assert.equal(P.fromBundle({ ...b, format: 'x' }), null); assert.equal(P.fromBundle({ ...b, world: { ...b.world, walls: [1] } }), null);
  assert.equal(P.fromBundle({ ...b, encoder: b.encoder.slice(1) }), null); assert.equal(P.fromBundle({ ...b, predictor: { ...b.predictor, weights: [b.predictor.weights[1], ...b.predictor.weights.slice(1)] } }), null);
  assert.equal(P.fromBundle({ ...b, spec: null }), null); assert.equal(P.fromBundle({ ...b, encoder: 'x' }), null); assert.equal(P.fromBundle({ ...b, predictor: null }), null);
  assert.equal(P.pixelFromJSON(null), null); assert.equal(P.pixelFromJSON({ ...b.pixel, weights: b.pixel.weights.slice(1) }), null); assert.equal(P.pixelFromJSON({ ...b.pixel, weights: [b.pixel.weights[1], ...b.pixel.weights.slice(1)] }), null);
  assert.equal(P.worldFromJSON({ ...b.world, start: [1] }), null); assert.equal(P.worldFromJSON({ ...b.world, W: 1.5 }), null); assert.equal(P.worldFromJSON({ ...b.world, H: 'x' }), null); assert.equal(P.worldFromJSON({ ...b.world, mass: 'x' }), null); assert.equal(P.worldFromJSON(null), null);
  assert.deepEqual(Array.from(P.b64ToF32(P.bytesToB64(new Uint8Array(Float32Array.from([1.5, -2, 3e-8]).buffer)))), [1.5, -2, Math.fround(3e-8)]);
  for (const n of [1, 2, 3, 4, 5]) { const u = Uint8Array.from({ length: n }, (_, i) => i * 77 + 1); assert.equal(P.bytesToB64(u), Buffer.from(u).toString('base64')); }
  assert.equal(P.b64ToF32('@@@@').length, 0); assert.equal(P.b64ToF32(5).length, 0);
});

test('hostile input never throws at the edge', async () => {
  for (const f of [P.standardize, P.patchify, P.newWorldModel, P.newPixelModel, P.withActions, P.transitionBatch, P.slowness, P.heldOut, P.observe, P.toBundle, P.fromBundle, P.pixelToJSON, P.pixelFromJSON, P.bytesToB64, P.encParams, P.buildEncoder, P.prep, P.mlpParams, P.makePatchEncoder]) for (const args of [[], [null], [{}, {}, {}], [1n]]) assert.doesNotThrow(() => f(...args));
  for (const f of [P.predict, P.predictBackward, P.latentStep, P.pixelStep, P.train, P.encode, P.predictionError, P.pixelError, P.encFwd, P.encBwd]) for (const args of [[], [null], [be, {}, {}, {}]]) await assert.doesNotReject(async () => f(...args));
});

test('more exact checks: action 0, no write outside its row, what an image model is shown, ungrouped batches', () => {
  const Z = Float32Array.from({ length: 8 }, (_, i) => i + 1);
  assert.deepEqual(Array.from(P.withActions(Z, Int32Array.from([0, 3]), 2, 4)), [1, 2, 3, 4, 1, 0, 0, 0, 0, 0, 5, 6, 7, 8, 0, 0, 0, 1, 0, 0]);
  assert.deepEqual(Array.from(P.withActions(Z, Int32Array.from([9, -1]), 2, 4)), [1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0], 'out-of-range actions write nowhere');
  assert.deepEqual(Array.from(P.withActions(Z, Int32Array.from([6, 5]), 2, 4)), [1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 5, 6, 7, 8, 0, 0, 0, 0, 0, 1], 'action 6 is one past the last');
  const im = P.newWorldModel(m, 'image', 1, TINY), a = P.observe(m, im, m.start, W.seeded(3)), b = P.patchify(P.standardize(W.renderImage(m, m.start, W.seeded(3))), m.W, m.H);
  assert.deepEqual(Array.from(a), Array.from(b));
  const raw = P.newWorldModel(m, 'image', 1, { ...TINY, patch: false }), c = P.observe(m, raw, m.start, W.seeded(3));
  assert.deepEqual(Array.from(c), Array.from(P.standardize(W.renderImage(m, m.start, W.seeded(3)))), 'a flat encoder sees the standardised frame as it is');
  const solo = P.transitionBatch(m, { ...im, group: 1 }, 3, W.seeded(8)), r = W.seeded(8), want = [0, 1, 2].map(() => W.chain(m, r, 2));
  solo.chains.forEach((ch, i) => assert.deepEqual(ch.states.map((s) => Array.from(s)), want[i].states.map((s) => Array.from(s))));
  assert.equal(P.worldFromJSON({ W: '6', H: 6, walls: Array(36).fill(0), mass: [], start: [1, 1, 4, -1] }), null);
  assert.equal(P.worldFromJSON({ W: 6, H: '6', walls: Array(36).fill(0), mass: [], start: [1, 1, 4, -1] }), null);
  assert.equal(P.worldFromJSON({ W: 6, H: 6, walls: '0'.repeat(36), mass: [], start: [1, 1, 4, -1] }), null);
  assert.equal(P.worldFromJSON({ W: 6, H: 6, walls: Array(36).fill(0), mass: 'xx', start: [1, 1, 4, -1, 2, 2, 3, 3] }), null);
  assert.equal(P.worldFromJSON({ W: 6, H: 6, walls: Array(36).fill(0), mass: [1], start: '12345678' }), null);
  assert.ok(P.worldFromJSON({ W: 6, H: 6, walls: Array(36).fill(0), mass: [1], start: [1, 1, 4, -1, 2, 2] }));
});

test('each training stage computes the gradients it should, and only those', async () => {
  const grads = async (stage) => {
    const model = P.newWorldModel(m, 'image', 3, TINY), ps = [...P.encParams(model.enc), ...P.mlpParams(model.pred)];
    for (const p of ps) p.g.fill(0);
    const { epGrid } = await import('../src/jepa.mjs');
    const info = await P.latentStep(be, model, m, W.seeded(4), { batch: 4, lambda: 0.02, slices: 4, slow: 0.3, grid: epGrid(), stage });
    const nz = (list) => list.some((p) => p.g.some((v) => v !== 0));
    return { enc: nz(P.encParams(model.enc)), pred: nz(P.mlpParams(model.pred)), info };
  };
  const e = await grads('encoder'), p = await grads('predictor'), j = await grads('joint'), d = await grads(undefined);
  assert.deepEqual([e.enc, e.pred], [true, false]); assert.ok(e.info.slow > 0);
  assert.deepEqual([p.enc, p.pred], [false, true]); assert.equal(p.info.slow, 0);
  assert.deepEqual([j.enc, j.pred], [true, true]); assert.ok(j.info.slow > 0);
  assert.deepEqual(d.info, j.info, 'no stage named is the joint stage');
});

test('golden: training, scoring and the pixel baseline, to the last bit', async () => {
  const { createHash } = await import('node:crypto');
  const h = (arrs) => createHash('sha256').update(Buffer.concat(arrs.map((a) => Buffer.from(Float64Array.from(a).buffer)))).digest('hex').slice(0, 16);
  const joint = P.newWorldModel(m, 'image', 11, TINY); await P.train(be, joint, m, { steps: 4, batch: 4, slices: 4, seed: 11, slow: 0.3 }, {});
  const staged = P.newWorldModel(m, 'image', 12, TINY); await P.train(be, staged, m, { steps: 4, batch: 4, slices: 4, seed: 12, encoderFirst: 0.5, slow: 0.3 }, {});
  const tiny = { ...TINY, hidden: 6, feat: 4, projHidden: 4, k: 2, predHidden: 3, patchDim: 1 }, long = P.newWorldModel(m, 'image', 17, tiny);
  await P.train(be, long, m, { steps: 124, batch: 2, slices: 2, seed: 17, encoderFirst: 0.5, slow: 0.3 }, {});   // both stages run past the 50-step warm-up, so each stage's schedule length matters
  const pix = P.newPixelModel(m, 13, TINY); await P.train(be, pix, m, { steps: 3, batch: 3, seed: 13 }, {});
  const items = P.heldOut(m, 14, 10), e = await P.predictionError(be, joint, m, items, 15), e0 = await P.predictionError(be, joint, m, items), pe = await P.pixelError(be, pix, m, items, 16), pe0 = await P.pixelError(be, pix, m, items);
  assert.equal(h([...P.encParams(joint.enc), ...P.mlpParams(joint.pred)].map((p) => p.w)), '761e46e2d09de097', 'joint');
  assert.equal(h([...P.encParams(staged.enc), ...P.mlpParams(staged.pred)].map((p) => p.w)), '8f62b9196c0d098a', 'staged');
  assert.equal(h([...P.encParams(long.enc), ...P.mlpParams(long.pred)].map((p) => p.w)), 'db26c10b37194378', 'staged past the warm-up');
  assert.equal(h(P.mlpParams(pix.pred).map((p) => p.w)), '34a8c478a110ba1c', 'pixel');
  assert.equal(h([[e.trained, e.copy, e.random, e.shuffled, e.variance, e0.trained, e0.random, e0.shuffled, pe.trained, pe.copy, pe0.trained, pe0.copy]]), '2404d306475e3665', 'scores');
});

test('round 2 · the clause reader: captions split into clauses at "and", PAD-filled, empty clauses off', () => {
  const vocab = W.vocabOf(m), id = (w) => vocab.indexOf(w), and = id('and');
  const words = ['a', 'crate', 'at', 'row', 'two', 'column', '3', 'and', 'the', 'robot', 'is', 'at', 'row', '2', 'column', 'two', 'moving', 'east'];
  const ids = new Int32Array(2 * 20).fill(W.PAD); words.forEach((w, i) => { ids[i] = id(w); }); ids[words.length] = W.EOS; ids[20] = id('a'); ids[21] = and; ids[22] = and; ids[23] = id('crate');
  const { T, on } = P.clausify(ids, and, 2, 20, 3, 8);
  assert.deepEqual(Array.from(on), [1, 1, 0, 1, 1, 0], 'two clauses each; a repeated "and" opens no empty clause');
  assert.deepEqual(Array.from(T.slice(0, 8)).map((t) => vocab[t]), ['a', 'crate', 'at', 'row', 'two', 'column', '3', '[PAD]']);
  assert.deepEqual(Array.from(T.slice(8, 16)).map((t) => vocab[t]), ['the', 'robot', 'is', 'at', 'row', '2', 'column', 'two'], 'cut at the clause length');
  assert.ok(Array.from(T.slice(16, 24)).every((t) => t === W.PAD));
  assert.deepEqual(Array.from(T.slice(24, 26)).map((t) => vocab[t]), ['a', '[PAD]']); assert.deepEqual(Array.from(T.slice(32, 34)).map((t) => vocab[t]), ['crate', '[PAD]']);
  const many = Int32Array.from({ length: 12 }, (_, i) => (i % 2 ? and : id('a'))), c = P.clausify(many, and, 1, 12, 3, 4);
  assert.deepEqual(Array.from(c.on), [1, 1, 1], 'no more than C clauses'); assert.equal(c.T.length, 12);
  assert.deepEqual(Array.from(P.clausify(Int32Array.from([id('a'), id('crate')]), -1, 1, 2, 2, 4).on), [1, 0], 'no "and" in the vocabulary: one clause');
});

test('round 2 · the clause encoder: clause order cannot matter; forward and backward agree with finite differences; it round-trips a bundle', async () => {
  const CL = { ...TINY, clauses: true, clauseLen: 8, clauseHidden: 6, clauseDim: 5 }, tx = P.newWorldModel(m, 'text', 4, CL);
  assert.equal(tx.enc.spec.kind, 'clauses'); assert.equal(tx.enc.spec.clauses, 1 + W.MAX_BOXES); assert.equal(tx.enc.spec.and, tx.vocab.indexOf('and')); assert.equal(tx.modality, 'text');
  assert.equal(P.newWorldModel(m, 'text', 4, TINY).enc.spec.kind, 'text', 'round 1 text models are unchanged');
  const vocab = tx.vocab, id = (w) => vocab.indexOf(w), enc = (ws) => { const r = new Int32Array(W.MAX_LEN).fill(W.PAD); ws.forEach((w, i) => { r[i] = id(w); }); return r; };
  const A = ['the', 'robot', 'is', 'at', 'row', '2', 'column', 'two', 'and', 'a', 'crate', 'at', 'row', 'three', 'column', '3'], B = [...A.slice(9), 'and', ...A.slice(0, 8)];
  const X = new Int32Array(2 * W.MAX_LEN); X.set(enc(A), 0); X.set(enc(B), W.MAX_LEN);
  const f = await P.encFwd(be, tx.enc, X, 2);
  assert.equal(f.h.length, 2 * 8); assert.equal(f.z.length, 2 * 4);
  for (let j = 0; j < 4; j++) near(f.z[j], f.z[4 + j], 1e-6, 'the same clauses in the other order: the same code');
  const R = W.seeded(5), Y = new Int32Array(3 * W.MAX_LEN); for (let i = 0; i < 3; i++) Y.set(W.captionTokens(m, W.randomState(m, R), R, vocab), i * W.MAX_LEN);
  const w = Float32Array.from({ length: 12 }, (_, i) => 0.3 * (i - 5)), loss = async () => (await P.encFwd(be, tx.enc, Y, 3)).z.reduce((a, v, i) => a + v * w[i], 0);
  const ps = P.encParams(tx.enc); for (const p of ps) p.g.fill(0);
  assert.equal(ps.length, 13, 'clause MLP, backbone, projector, and the embedding table');
  const fy = await P.encFwd(be, tx.enc, Y, 3); await P.encBwd(be, tx.enc, Y, fy, w, 3);
  for (let pi = 0; pi < ps.length; pi++) {
    const p = ps[pi];
    for (const j of [0, Math.floor(p.w.length / 2), p.w.length - 1]) {
      const keep = p.w[j]; p.w[j] = keep + 1e-3; const up = await loss(); p.w[j] = keep - 1e-3; const dn = await loss(); p.w[j] = keep;
      near(p.g[j], (up - dn) / 2e-3, 3e-2, `param ${pi}[${j}]`);
    }
  }
  const tb = P.fromBundle(JSON.parse(JSON.stringify(P.toBundle(m, tx, null))));
  assert.equal(tb.model.enc.spec.kind, 'clauses'); assert.deepEqual(Array.from((await P.encode(be, tb.model, Y, 3)).z), Array.from(fy.z));
});

test('round 2 · batches grouped the other way: one AGENT in rooms that differ; fresh rooms; the shares add up', () => {
  const big = W.parseMap('########\n#A..c..#\n#......#\n#..B...#\n#......#\n#..c...#\n#......#\n########');
  const tx = P.newWorldModel(big, 'image', 1, { ...TINY, group: 4, cross: 0.5 }), r = P.transitionBatch(big, tx, 16, W.seeded(3));
  const s0 = r.chains.map((c) => c.states[0]), layout = (s) => Array.from(s.slice(3)).join(), agent = (s) => `${s[0]},${s[1]},${s[2]},${s[3]}`;
  for (const g of [0, 4]) { assert.equal(new Set(s0.slice(g, g + 4).map(layout)).size, 1, 'room groups share a room'); assert.ok(new Set(s0.slice(g, g + 4).map(agent)).size > 1); }
  for (const g of [8, 12]) { assert.equal(new Set(s0.slice(g, g + 4).map(agent)).size, 1, 'agent groups share the agent'); assert.ok(new Set(s0.slice(g, g + 4).map(layout)).size > 1, 'in rooms that differ'); }
  assert.notEqual(agent(s0[8]), agent(s0[12]), 'each agent group draws its own agent');
  const mixed = P.transitionBatch(big, P.newWorldModel(big, 'image', 1, { ...TINY, group: 4, cross: 0.25, mix: 0.25 }), 16, W.seeded(4)).chains.map((c) => c.states[0]);
  assert.equal(new Set(mixed.slice(0, 4).map(layout)).size, 1); assert.equal(new Set(mixed.slice(4, 8).map(layout)).size, 1);
  assert.equal(new Set(mixed.slice(8, 12).map(agent)).size, 1, 'cross after the room groups'); assert.equal(new Set(mixed.slice(12, 16).map(layout)).size, 4, 'fresh rooms last');
  const all = P.transitionBatch(big, P.newWorldModel(big, 'image', 1, { ...TINY, group: 4, cross: 2 }), 8, W.seeded(5)).chains.map((c) => c.states[0]);
  assert.equal(new Set(all.slice(0, 4).map(agent)).size, 1, 'cross is capped at the batch'); assert.equal(new Set(all.slice(4, 8).map(agent)).size, 1);
  const plain = P.transitionBatch(big, P.newWorldModel(big, 'image', 1, { ...TINY, group: 4 }), 8, W.seeded(6)), again = P.transitionBatch(big, P.newWorldModel(big, 'image', 1, { ...TINY, group: 4, cross: 0, mix: 0 }), 8, W.seeded(6));
  assert.deepEqual(plain.chains, again.chains, 'no cross and no mix: round 1 batches exactly');
});

test('round 2 · the clause reader exactly: rows never leak into each other; padding and the end mark are not words; golden values', async () => {
  const vocab = W.vocabOf(m), id = (w) => vocab.indexOf(w), and = id('and'), A = id('a'), CR = id('crate');
  const two = Int32Array.from([A, and, A, and, A, and, CR, CR, CR, CR, /* row 1 */ CR, W.PAD, W.PAD, W.PAD, W.PAD, W.PAD, W.PAD, W.PAD, W.PAD, W.PAD]);
  const t2 = P.clausify(two, and, 2, 10, 3, 4);
  assert.deepEqual(Array.from(t2.on), [1, 1, 1, 1, 0, 0], 'a fourth clause in row 0 is dropped, not written into row 1');
  assert.deepEqual(Array.from(t2.T.slice(12, 16)), [CR, W.PAD, W.PAD, W.PAD], 'row 1\'s first clause is its own');
  const full = Int32Array.from([A, CR, A, CR, /* row 1 */ CR, W.PAD, W.PAD, W.PAD]), tf = P.clausify(full, and, 2, 4, 2, 6);
  assert.deepEqual(Array.from(tf.T.slice(0, 6)), [A, CR, A, CR, W.PAD, W.PAD], 'a full row stops at its own end');
  const pad = P.clausify(Int32Array.from([W.PAD, A, CR, W.PAD]), and, 1, 4, 2, 4);
  assert.deepEqual(Array.from(pad.on), [0, 0], 'a row that starts with padding has no clauses'); assert.ok(Array.from(pad.T).every((t) => t === W.PAD));
  const eos = P.clausify(Int32Array.from([A, CR, W.EOS, A, CR, W.PAD]), and, 1, 6, 2, 6);
  assert.deepEqual(Array.from(eos.T.slice(0, 6)), [A, CR, W.PAD, W.PAD, W.PAD, W.PAD], 'the end mark ends the caption'); assert.deepEqual(Array.from(eos.on), [1, 0]);
  const tx = P.newWorldModel(m, 'text', 4, { ...TINY, clauses: true, clauseLen: 8, clauseHidden: 6, clauseDim: 5 });
  const R = W.seeded(5), Y = new Int32Array(3 * W.MAX_LEN); for (let i = 0; i < 3; i++) Y.set(W.captionTokens(m, W.randomState(m, R), R, tx.vocab), i * W.MAX_LEN);
  const f = await P.encFwd(be, tx.enc, Y, 3), ps = P.encParams(tx.enc); for (const p of ps) p.g.fill(0);
  await P.encBwd(be, tx.enc, Y, f, Float32Array.from({ length: 12 }, (_, i) => 0.3 * (i - 5)), 3);
  const { createHash } = await import('node:crypto'), h = (x) => createHash('sha256').update(JSON.stringify(x)).digest('hex').slice(0, 16);
  assert.equal(h([Array.from(f.z), Array.from(f.h), ps.map((p) => Array.from(p.g))]), 'a4c867277942225e', 'golden: clause codes pooled per row, gradients back to the embedding');
  const big = W.parseMap('########\n#A..c..#\n#......#\n#..B...#\n#......#\n#..c...#\n#......#\n########');
  const b = P.transitionBatch(big, P.newWorldModel(big, 'image', 1, { ...TINY, group: 4, cross: 0.25, mix: 0.25 }), 16, W.seeded(4));
  assert.equal(h([b.chains.map((c) => c.states.map((s) => Array.from(s))), Array.from(b.a0), Array.from(b.a1)]), '89e209f4450ca416', 'golden: rooms, then agents, then fresh rooms, each where it belongs');
});

test('round 3 · factor dims: a split only when both halves have a dimension', () => {
  assert.equal(P.factorDims(2, 4), 2); assert.equal(P.factorDims(1, 4), 1); assert.equal(P.factorDims(3, 4), 3);
  for (const f of [0, 4, 5, -1, 1.5, '2', null, undefined, NaN]) assert.equal(P.factorDims(f, 4), 0, String(f));
  assert.equal(P.newWorldModel(m, 'image', 1, TINY).factor, 0, 'off by default');
  assert.equal(P.newWorldModel(m, 'image', 1, { ...TINY, factor: 2 }).factor, 2); assert.equal(P.newWorldModel(m, 'text', 1, { ...TINY, factor: 2 }).factor, 2);
  assert.equal(P.newWorldModel(m, 'image', 1, { ...TINY, factor: 4 }).factor, 0);
});

test('round 3 · the twin encoder: two encoders side by side, each its own slice of the latent and the features', async () => {
  const tw = P.newWorldModel(m, 'image', 5, { ...TINY, factor: 1, twin: true }), sp = tw.enc.spec;
  assert.equal(sp.kind, 'twin'); assert.equal(sp.a.kind, 'patch'); assert.equal(sp.a.k, 1); assert.equal(sp.l.k, 3); assert.equal(sp.feat, 16); assert.equal(sp.k, 4); assert.equal(tw.k, 4);
  assert.equal(P.newWorldModel(m, 'image', 5, { ...TINY, twin: true }).enc.spec.kind, 'patch', 'no split: no twin');
  const txt = P.newWorldModel(m, 'text', 5, { ...TINY, factor: 3, twin: true, clauses: true, clauseLen: 8, clauseHidden: 6, clauseDim: 5 });
  assert.equal(txt.enc.spec.a.kind, 'clauses'); assert.equal(txt.enc.spec.l.k, 1);
  for (const bad of [{ ...sp, feat: 15 }, { ...sp, k: 5 }, { ...sp, l: { ...sp.l, kind: 'clauses' } }, { ...sp, a: sp }, { ...sp, a: null }]) assert.equal(P.buildEncoder(bad, 1), null);
  const solo = (s, seed) => P.buildEncoder(s, seed), A = solo(sp.a, 5), L = solo(sp.l, 5 * 7 + 3), n = 3, R = W.seeded(2);
  const X = new Float32Array(n * W.imgDim(m)); for (let i = 0; i < n; i++) X.set(P.observe(m, tw, W.randomState(m, R), R), i * W.imgDim(m));
  const f = await P.encFwd(be, tw.enc, X, n), fa = await P.encFwd(be, A, X, n), fl = await P.encFwd(be, L, X, n);
  for (let i = 0; i < n; i++) {
    assert.deepEqual(Array.from(f.h.slice(i * 16, i * 16 + 8)), Array.from(fa.h.slice(i * 8, i * 8 + 8))); assert.deepEqual(Array.from(f.h.slice(i * 16 + 8, i * 16 + 16)), Array.from(fl.h.slice(i * 8, i * 8 + 8)));
    assert.deepEqual(Array.from(f.z.slice(i * 4, i * 4 + 1)), Array.from(fa.z.slice(i, i + 1))); assert.deepEqual(Array.from(f.z.slice(i * 4 + 1, i * 4 + 4)), Array.from(fl.z.slice(i * 3, i * 3 + 3)));
  }
  assert.deepEqual(Array.from(P.sideBySide(Float32Array.from([1, 2, 3, 4]), 2, Float32Array.from([9, 8]), 1, 2)), [1, 2, 9, 3, 4, 8]);
  // backward: each encoder gets its slice of dz (finite differences through the whole twin)
  const ps = P.encParams(tw.enc); assert.equal(ps.length, P.encParams(tw.enc.a).length + P.encParams(tw.enc.l).length);
  const dz = Float32Array.from({ length: n * 4 }, (_, i) => 0.37 * (i - 6)), obj = async () => { const g = await P.encFwd(be, tw.enc, X, n); let s = 0; for (let i = 0; i < dz.length; i++) s += g.z[i] * dz[i]; return s; };
  for (const p of ps) p.g.fill(0);
  await P.encBwd(be, tw.enc, X, f, dz, n);
  for (const [pi, i] of [[0, 3], [2, 1], [4, 0], [ps.length - 6, 5], [ps.length - 2, 2], [ps.length - 1, 0]]) {
    const p = ps[pi], j = i % p.w.length, o = p.w[j]; p.w[j] = o + 1e-3; const a = await obj(); p.w[j] = o - 1e-3; const b = await obj(); p.w[j] = o;
    near(p.g[j], (a - b) / 2e-3, 2e-2, `param ${pi}[${j}]`);
  }
  assert.ok(P.encParams(tw.enc.a).some((p) => p.g.some((v) => v !== 0)) && P.encParams(tw.enc.l).some((p) => p.g.some((v) => v !== 0)), 'both encoders learn');
  // a twin survives a bundle exactly
  const back = P.fromBundle(JSON.parse(JSON.stringify(P.toBundle(m, tw, {}, null))));
  assert.equal(back.model.enc.spec.kind, 'twin'); const g = await P.encFwd(be, back.model.enc, X, n); assert.deepEqual(Array.from(g.z), Array.from(f.z));
});

test('round 3 · the factor step: each half spread by its own stretches; its gradient is the gradient of its objective', async () => {
  const { epGrid } = await import('../src/jepa.mjs');
  const cfg = { ...TINY, k: 4, factor: 2, twin: true, group: 4, mix: 0.5 }, opt = { batch: 8, lambda: 0.02, slices: 4, slow: 0.3, grid: epGrid() };
  const model = P.newWorldModel(m, 'image', 9, cfg), ps = [...P.encParams(model.enc), ...P.mlpParams(model.pred)];
  const run = async () => { for (const p of ps) p.g.fill(0); return P.factorStep(be, model, m, W.seeded(21), opt); };
  const r = await run(), grads = ps.map((p) => Float64Array.from(p.g));
  assert.ok(r.objective > 0 && r.slow > 0 && Number.isFinite(r.loss));
  for (const [pi, i] of [[0, 2], [1, 0], [3, 4], [P.encParams(model.enc.a).length + 2, 3], [ps.length - 2, 1], [ps.length - 1, 0], [ps.length - 4, 6]]) {
    const p = ps[pi], j = i % p.w.length, o = p.w[j]; p.w[j] = o + 1e-3; const a = (await run()).objective; p.w[j] = o - 1e-3; const b = (await run()).objective; p.w[j] = o;
    near(grads[pi][j], (a - b) / 2e-3, 3e-2, `param ${pi}[${j}]`);
  }
  // train() takes the factor step when the latent is split, and round 2's step when it is not; golden values pin both
  const { createHash } = await import('node:crypto'), h = (x) => createHash('sha256').update(JSON.stringify(x)).digest('hex').slice(0, 16);
  const fm = P.newWorldModel(m, 'image', 3, cfg), log = await P.train(be, fm, m, { steps: 3, batch: 8, slices: 4, seed: 3, slow: 0.3 }, {});
  const plain = P.newWorldModel(m, 'image', 3, { ...cfg, factor: 0 }), log2 = await P.train(be, plain, m, { steps: 3, batch: 8, slices: 4, seed: 3, slow: 0.3 }, {});
  assert.notDeepEqual(log, log2);
  assert.equal(h([log, P.encParams(fm.enc).map((p) => Array.from(p.w))]), GOLD_FACTOR, 'golden: three factor steps');
  const tx = P.newWorldModel(m, 'text', 4, { ...cfg, clauses: true, clauseLen: 8, clauseHidden: 6, clauseDim: 5, mix: 0.25, cross: 0.25 }), lt = await P.train(be, tx, m, { steps: 2, batch: 16, slices: 4, seed: 4, slow: 0.3 }, {});
  assert.equal(h([lt, P.encParams(tx.enc).map((p) => Array.from(p.w))]), GOLD_FACTOR_TEXT, 'golden: room groups, agent groups and fresh rooms');
  const solo = P.newWorldModel(m, 'image', 5, { ...TINY, factor: 2, group: 4 }), ls = await P.train(be, solo, m, { steps: 2, batch: 8, slices: 4, seed: 5, slow: 0.3 }, {});
  assert.equal(h([ls, P.encParams(solo.enc).map((p) => Array.from(p.w))]), GOLD_FACTOR_SOLO, 'golden: one encoder, split; only room groups');
  // a staged run keeps round 2's stages: its encoder stage is round 2's encoder step, not the factor step
  const { epGrid: g2 } = await import('../src/jepa.mjs'), sm = P.newWorldModel(m, 'image', 6, cfg), sOpt = { batch: 8, lambda: 0.02, slices: 4, slow: 0.3, grid: g2() };
  const viaTrain = (await P.train(be, P.newWorldModel(m, 'image', 6, cfg), m, { steps: 2, batch: 8, slices: 4, seed: 6, slow: 0.3, encoderFirst: 0.5 }, {}))[0];
  const direct = await P.latentStep(be, sm, m, mulberry32(6 * 7919 + 13), { ...sOpt, stage: 'encoder' });
  assert.deepEqual([viaTrain.loss, viaTrain.inv, viaTrain.sig, viaTrain.slow], [direct.loss, direct.inv, direct.sig, direct.slow]);
});

test('round 3 · shade travels in a bundle; a bundle without it still loads; a broken one is refused', () => {
  const sm = W.parseMap('######\n#A~c.#\n#~...#\n#B...#\n#....#\n######'), model = P.newWorldModel(sm, 'image', 1, TINY);
  const b = JSON.parse(JSON.stringify(P.toBundle(sm, model, {}, null)));
  assert.deepEqual(b.world.shade.map((v, i) => (v ? i : -1)).filter((i) => i >= 0), [8, 13]); assert.deepEqual(Array.from(P.fromBundle(b).world.shade), Array.from(sm.shade));
  const plain = JSON.parse(JSON.stringify(P.toBundle(m, P.newWorldModel(m, 'image', 1, TINY), {}, null)));
  assert.equal(plain.world.shade, undefined, 'no shade, no field'); assert.equal(P.fromBundle(plain).world.shade.length, 36); assert.ok(P.fromBundle(plain).world.shade.every((v) => v === 0));
  assert.equal(P.fromBundle({ ...b, world: { ...b.world, shade: [1, 0] } }), null); assert.equal(P.fromBundle({ ...b, world: { ...b.world, shade: 'x' } }), null);
  assert.equal(P.worldFromJSON({ ...b.world, shade: null }), null);
});

test('round 3 · the factor step at its edges: no split trains as round 2 did; a spread set of two still spreads', async () => {
  const { epGrid } = await import('../src/jepa.mjs');
  // a model with no split takes round 2's joint step: train()'s first logged loss is latentStep's, to the bit
  const plain = P.newWorldModel(m, 'image', 8, TINY), log = await P.train(be, plain, m, { steps: 1, batch: 4, slices: 4, seed: 8, slow: 0.3 }, {});
  const direct = await P.latentStep(be, P.newWorldModel(m, 'image', 8, TINY), m, mulberry32(8 * 7919 + 13), { batch: 4, lambda: 0.02, slices: 4, slow: 0.3, grid: epGrid(), stage: 'joint' });
  assert.deepEqual([log[0].loss, log[0].inv, log[0].sig, log[0].slow], [direct.loss, direct.inv, direct.sig, direct.slow]);
  // two room-grouped and two fresh stretches: each half is spread over its two (a set of two is the smallest that spreads)
  const cfg = { ...TINY, factor: 2, twin: true, group: 2, mix: 0.5 }, model = P.newWorldModel(m, 'image', 9, cfg);
  const r = await P.factorStep(be, model, m, W.seeded(3), { batch: 4, lambda: 0.02, slices: 4, slow: 0.3, grid: epGrid() });
  assert.ok(r.sig > 0, 'SIGReg ran on both halves'); assert.ok(Math.abs(r.objective - (r.loss - r.slow) * 6 - r.slow) < 1e-9, 'six spread terms: two halves × three time steps');
  const one = P.newWorldModel(m, 'image', 9, { ...cfg, group: 1, mix: 0.75 }), r1 = await P.factorStep(be, one, m, W.seeded(3), { batch: 4, lambda: 0.02, slices: 4, slow: 0.3, grid: epGrid() });
  assert.ok(Math.abs(r1.objective - (r1.loss - r1.slow) * 3 - r1.slow) < 1e-9, 'one room-grouped stretch: the agent half has nothing to spread, three terms');
});
