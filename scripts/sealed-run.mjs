// sealed-run.mjs — the sealed run. Everything it reads is frozen by SEAL.json (the kernels, the claims, this script and
// data/sealed-config.json); a run counts only if it records the seal it ran under and that seal still holds.
// Round 2 runs two sealed configs: WE_CONFIG=data/sealed-config.json (the fresh primary) and data/sealed-config-frozen.json (the
// frozen comparable: round 1's map, seeds and salts). Each config names its own output folder and run file.
//   node scripts/sealed-run.mjs job <seed> <image|text|pixel>   one model of one seed → out/sealed/<name>/<seed>-<kind>.json
//   node scripts/sealed-run.mjs all                             every job, in parallel processes (one per job)
//   node scripts/sealed-run.mjs score                           out/sealed/<name>/*.json → the config's run file
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { fastBackend as be } from './cpu-fast.mjs';
import * as W from '../src/world.mjs';
import * as P from '../src/predictor.mjs';
import * as L from '../src/planner.mjs';
import { rotationReport, probeR2 } from '../src/align.mjs';

const CFG = process.env.WE_CONFIG || 'data/sealed-config.json', C = JSON.parse(readFileSync(CFG, 'utf8')), DIR = `out/sealed/${C.name || 'run'}`, RUN = C.runFile || 'data/run.json';
const sha = (p) => createHash('sha256').update(readFileSync(p)).digest('hex');
const seal = () => (existsSync('SEAL.json') ? sha('SEAL.json') : null);
const m = W.loadWorld(C.world);
const f32 = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('base64');
const fromB64 = (s) => { const b = Buffer.from(s, 'base64'); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
const clock = () => performance.now();

// the fixed evaluation material of a seed: held-out transitions, planning episodes, W4 states with one view of each modality
function material(seed) {
  const rng = W.seeded(seed * 31 + C.episodeSalt), episodes = [];
  while (episodes.length < C.episodes) { const e = W.episode(m, rng, C.minDist, C.maxDist); if (e) episodes.push(e); }
  const srng = W.seeded(seed * 31 + C.stateSalt), states = Array.from({ length: C.nVal + C.nTest }, () => W.randomState(m, srng));
  return { heldOut: P.heldOut(m, seed * 31 + C.heldOutSalt, C.heldOut), episodes, states };
}
async function features(model, states, seed) {
  const rng = W.seeded(seed * 31 + C.viewSalt), dim = model.modality === 'text' ? W.MAX_LEN : W.imgDim(m), n = states.length;
  const X = model.modality === 'text' ? new Int32Array(n * dim) : new Float32Array(n * dim);
  states.forEach((s, i) => X.set(P.observe(m, model, s, rng), i * dim));
  const { h } = await P.encode(be, model, X, n);
  return { feat: model.enc.spec.feat, h: f32(h) };
}
async function episodes(model, eps, seed) {
  const out = [];
  for (let i = 0; i < eps.length; i++) {
    const r = await L.runEpisode(be, model, m, eps[i], { ...C.plan, budget: C.budget, seed: seed * 1000 + i, clock });
    out.push({ i, dist: eps[i].dist, success: r.success, steps: r.steps, msPlan: r.ms.length ? r.ms.reduce((a, b) => a + b, 0) / r.ms.length : null });
  }
  return { success: out.filter((e) => e.success).length, n: out.length, episodes: out };
}
async function job(seed, kind) {
  const t0 = Date.now(), mat = material(seed), rec = { v: 'world-engine-job/1', seal: seal(), seed, kind, world: C.world };
  if (kind === 'pixel') {
    const model = P.newPixelModel(m, seed, C.model);
    rec.trainLog = await P.train(be, model, m, { ...C.train, seed }, {});
    rec.pixelError = await P.pixelError(be, model, m, mat.heldOut, seed * 31 + 5);
    rec.w2 = await episodes(model, mat.episodes, seed);
    rec.bundle = P.pixelToJSON(model);
  } else {
    const model = P.newWorldModel(m, kind, seed, C.model), untrained = P.newWorldModel(m, kind, seed, C.model);
    rec.trainLog = await P.train(be, model, m, { ...C.train, seed }, {});
    rec.w1 = await P.predictionError(be, model, m, mat.heldOut, seed * 31 + 5);
    rec.w4 = { trained: await features(model, mat.states, seed), untrained: await features(untrained, mat.states, seed) };
    if (kind === 'image') { rec.w2 = await episodes(model, mat.episodes, seed); rec.bundle = P.toBundle(m, model, { ...L.PLAN, ...C.plan }, null); }
  }
  rec.minutes = (Date.now() - t0) / 60000;
  mkdirSync(DIR, { recursive: true });
  writeFileSync(`${DIR}/${seed}-${kind}.json`, JSON.stringify(rec));
  console.log(`${seed}-${kind} done in ${rec.minutes.toFixed(1)} min`);
}
// the agent's cell and the box layout as occupancy maps over the free floor (boxes of one mass are interchangeable in both views)
function carries(states, img, txt) {
  const free = []; for (let y = 0; y < m.H; y++) for (let x = 0; x < m.W; x++) if (!m.walls[y * m.W + x]) free.push([x, y]);
  const agent = states.map((s) => free.map(([x, y]) => (s[0] === x && s[1] === y ? 1 : 0)));
  const boxes = states.map((s) => free.flatMap(([x, y]) => [false, true].map((heavy) => (m.mass.some((w, i) => s[3] !== i && s[4 + 2 * i] === x && s[5 + 2 * i] === y && (w >= 2) === heavy) ? 1 : 0))));
  const r = (f, T) => probeR2(fromB64(f.h), T, C.nVal, f.feat);
  return { image: { agent: r(img, agent), boxes: r(img, boxes) }, text: { agent: r(txt, agent), boxes: r(txt, boxes) } };
}
function score() {
  const s0 = seal(), seeds = [];
  for (const seed of C.seeds) {
    const j = Object.fromEntries(['image', 'text', 'pixel'].map((k) => [k, JSON.parse(readFileSync(`${DIR}/${seed}-${k}.json`, 'utf8'))]));
    for (const k of Object.keys(j)) if (j[k].seal !== s0) throw new Error(`${seed}-${k} ran under another seal`);
    const n = C.nVal + C.nTest, fa = j.image.w4.trained.feat, fb = j.text.w4.trained.feat, cut = (b64, d, a, z) => fromB64(b64).slice(a * d, z * d);
    const rot = (A, B) => { const r = rotationReport(cut(A.h, fa, 0, C.nVal), cut(B.h, fb, 0, C.nVal), cut(A.h, fa, C.nVal, n), cut(B.h, fb, C.nVal, n), fa, fb, C.rotationK); return { residual: r.residual, r1: r.r1, r5: r.r5, mutual: r.mutual, k: r.k }; };
    // random-walk reference: the same episodes, actions drawn by the exploring policy
    const mat = material(seed), rng = W.seeded(seed * 7 + 1);
    let walk = 0;
    for (const e of mat.episodes) { let s = e.start, prev = -1; for (let t = 0; t < C.budget && !(s[0] === e.gx && s[1] === e.gy); t++) { const a = W.randomAction(rng, prev); s = W.step(m, s, a); prev = a; } if (s[0] === e.gx && s[1] === e.gy) walk++; }
    seeds.push({ seed, w1: j.image.w1, w1text: j.text.w1, pixelError: j.pixel.pixelError,
      w2: { latent: { success: j.image.w2.success, n: j.image.w2.n }, pixel: { success: j.pixel.w2.success, n: j.pixel.w2.n }, randomWalk: { success: walk, n: mat.episodes.length }, episodes: j.image.w2.episodes.map((e, i) => ({ dist: e.dist, latent: e.success, latentSteps: e.steps, pixel: j.pixel.w2.episodes[i].success })) },
      cpuMsPerPlan: { latent: j.image.w2.episodes.reduce((a, e) => a + (e.msPlan || 0), 0) / j.image.w2.n, pixel: j.pixel.w2.episodes.reduce((a, e) => a + (e.msPlan || 0), 0) / j.pixel.w2.n },
      w4: { trained: rot(j.image.w4.trained, j.text.w4.trained), untrained: rot(j.image.w4.untrained, j.text.w4.untrained), chance: 1 / C.nTest,
        // reported, no bar: what each encoder carries, read out linearly (fit on the 300 validation states, R² on the 300 test states)
        carries: carries(mat.states, j.image.w4.trained, j.text.w4.trained) },
      minutes: { image: j.image.minutes, text: j.text.minutes, pixel: j.pixel.minutes } });
  }
  const run = { v: 'world-engine-run/2', seal: s0, sealFiles: JSON.parse(readFileSync('SEAL.json', 'utf8')).files, configFile: CFG, config: C, backend: 'node cpu (scripts/cpu-fast.mjs)', at: new Date().toISOString(), seeds };
  writeFileSync(RUN, JSON.stringify(run, null, 1) + '\n');
  console.log(`${RUN} written`);
}

const [cmd, a, b] = process.argv.slice(2);
if (cmd === 'job') await job(Number(a), b);
else if (cmd === 'score') score();
else if (cmd === 'all') {
  const jobs = C.seeds.flatMap((s) => ['image', 'text', 'pixel'].map((k) => [s, k]));
  await Promise.all(jobs.map(([s, k]) => new Promise((res) => { const p = spawn(process.execPath, ['scripts/sealed-run.mjs', 'job', String(s), k], { stdio: 'inherit' }); p.on('exit', res); })));
  score();
} else console.log('usage: node scripts/sealed-run.mjs job <seed> <kind> | all | score');
