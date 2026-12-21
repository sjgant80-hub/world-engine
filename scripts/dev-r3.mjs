// dev-r3.mjs — round-3 DEVELOPMENT runs (never the sealed set): train one world model on a development map and report what its
// encoder carries (linear read-out of the agent's cell and the box layout), its W1 numbers, and planning on a few episodes.
//   node scripts/dev-r3.mjs train <tag> <world> <seed> <image|text> '<model json>'   → out/dev/<tag>-<seed>-<kind>.json
//   node scripts/dev-r3.mjs pair <tag> <seed>                                         → rotation report of image vs text
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { fastBackend as be } from './cpu-fast.mjs';
import * as W from '../src/world.mjs';
import * as P from '../src/predictor.mjs';
import * as L from '../src/planner.mjs';
import { rotationReport, probeR2 } from '../src/align.mjs';

// development maps that are not product presets: warehouse with a shaded band (occlusion)
const DEV = { 'warehouse-shade': '########\n#A..c..#\n#.##.#.#\n#~~B~~.#\n#.#~~#.#\n#..c...#\n#....#.#\n########' };
const load = (w) => (DEV[w] ? W.parseMap(DEV[w], W.WORLDS.warehouse.names) : W.loadWorld(w));
const base = JSON.parse(readFileSync('data/round-2/sealed-config.json', 'utf8'));   // development started from round 2's design
const f32 = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('base64');
const fromB64 = (s) => { const b = Buffer.from(s, 'base64'); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
function targets(m, states) {
  const free = []; for (let y = 0; y < m.H; y++) for (let x = 0; x < m.W; x++) if (!m.walls[y * m.W + x]) free.push([x, y]);
  return {
    agent: states.map((s) => free.map(([x, y]) => (s[0] === x && s[1] === y ? 1 : 0))),
    boxes: states.map((s) => free.flatMap(([x, y]) => [false, true].map((heavy) => (m.mass.some((w, i) => s[3] !== i && s[4 + 2 * i] === x && s[5 + 2 * i] === y && (w >= 2) === heavy) ? 1 : 0)))),
    agentXY: states.map((s) => [s[0], s[1]]),
    boxXY: states.map((s) => [1, 2].flatMap((w) => m.mass.map((mw, i) => (mw === w && s[3] !== i ? s[5 + 2 * i] * m.W + s[4 + 2 * i] : -1)).filter((c) => c >= 0).sort((p, q) => p - q).flatMap((c) => [c % m.W, Math.floor(c / m.W)]))).map((r, _, all) => { const L = Math.max(...all.map((x) => x.length)); return [...r, ...Array(L - r.length).fill(-1)]; }),
    seen: states.map((s) => free.filter(([x, y]) => !(m.shade && m.shade[y * m.W + x])).flatMap(([x, y]) => [false, true].map((heavy) => (m.mass.some((w, i) => s[3] !== i && s[4 + 2 * i] === x && s[5 + 2 * i] === y && (w >= 2) === heavy) ? 1 : 0)))),
  };
}
const [cmd, tag, ...rest] = process.argv.slice(2);
mkdirSync('out/dev', { recursive: true });
if (cmd === 'train') {
  const [world, seedS, kind, js] = rest, seed = Number(seedS), over = JSON.parse(js || '{}'), C = { ...base, world };
  const m = load(world), cfgM = { ...C.model, ...(over.model || {}) }, cfgT = { ...C.train, ...(over.train || {}), seed };
  const t0 = Date.now(), model = P.newWorldModel(m, kind, seed, cfgM);
  await P.train(be, model, m, cfgT, { onStep: (s, i) => { if (s % 500 === 0) console.log(tag, kind, s, i.loss.toFixed(4), i.inv.toFixed(4), i.sig.toFixed(4)); } });
  const srng = W.seeded(seed * 31 + 991), states = Array.from({ length: 600 }, () => W.randomState(m, srng)), vr = W.seeded(seed * 31 + 997);
  const dim = kind === 'text' ? W.MAX_LEN : W.imgDim(m), X = kind === 'text' ? new Int32Array(600 * dim) : new Float32Array(600 * dim);
  states.forEach((s, i) => X.set(P.observe(m, model, s, vr), i * dim));
  const { h, z } = await P.encode(be, model, X, 600), T = targets(m, states), feat = model.enc.spec.feat, k = model.k;
  const kA = model.factor || 0, sub = (a, w) => { const o = new Float32Array(600 * w); for (let i = 0; i < 600; i++) for (let j = 0; j < w; j++) o[i * w + j] = z[i * k + a + j]; return o; };
  const carry = { h: { agent: probeR2(h, T.agent, 300, feat), boxes: probeR2(h, T.boxes, 300, feat), seen: probeR2(h, T.seen, 300, feat), agentXY: probeR2(h, T.agentXY, 300, feat), boxXY: probeR2(h, T.boxXY, 300, feat) }, z: { agent: probeR2(z, T.agent, 300, k), boxes: probeR2(z, T.boxes, 300, k) } };
  if (kA) { carry.zA = { agent: probeR2(sub(0, kA), T.agent, 300, kA), boxes: probeR2(sub(0, kA), T.boxes, 300, kA) }; carry.zL = { agent: probeR2(sub(kA, k - kA), T.agent, 300, k - kA), boxes: probeR2(sub(kA, k - kA), T.boxes, 300, k - kA) }; }
  const w1 = await P.predictionError(be, model, m, P.heldOut(m, seed * 31 + 77, 300), seed * 31 + 5);
  const rec = { tag, world, seed, kind, over, carry, w1, feat, h: f32(h), minutes: (Date.now() - t0) / 60000 };
  if (kind === 'image' && over.episodes !== 0) {
    const rng = W.seeded(seed * 31 + 555), eps = []; while (eps.length < (over.episodes || 16)) { const e = W.episode(m, rng, 3, 9); if (e) eps.push(e); }
    let ok = 0; for (let i = 0; i < eps.length; i++) { const r = await L.runEpisode(be, model, m, eps[i], { ...C.plan, budget: 24, seed: seed * 1000 + i }); if (r.success) ok++; }
    rec.w2 = { success: ok, n: eps.length };
  }
  writeFileSync(`out/dev/${tag}-${seed}-${kind}.json`, JSON.stringify(rec));
  console.log(JSON.stringify({ tag, seed, kind, carry, w1: { trained: w1.trained, copy: w1.copy, random: w1.random }, w2: rec.w2, min: rec.minutes.toFixed(1) }));
} else if (cmd === 'pair') {
  const seed = Number(rest[0]), a = JSON.parse(readFileSync(`out/dev/${tag}-${seed}-image.json`)), b = JSON.parse(readFileSync(`out/dev/${tag}-${seed}-text.json`));
  const A = fromB64(a.h), Bt = fromB64(b.h), fa = a.feat, fb = b.feat;
  const r = rotationReport(A.slice(0, 300 * fa), Bt.slice(0, 300 * fb), A.slice(300 * fa), Bt.slice(300 * fb), fa, fb, 16);
  console.log(JSON.stringify({ tag, seed, r1: r.r1, r5: r.r5, residual: r.residual, mutual: r.mutual }));
}
