// train-bundle.mjs — train the ready-made world model a visitor loads with "Load the trained model": the image world model,
// the pixel baseline and the drawing probe for one built-in world, with the sealed run's frozen settings
// (data/sealed-config.json). Writes data/models/<world>.json, the same bundle format the page exports.
//   node scripts/train-bundle.mjs <warehouse|rooms|garden> [seed]
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { fastBackend as be } from './cpu-fast.mjs';
import * as W from '../src/world.mjs';
import * as P from '../src/predictor.mjs';
import * as L from '../src/planner.mjs';

const C = JSON.parse(readFileSync('data/sealed-config.json', 'utf8')), world = process.argv[2] || 'warehouse', seed = Number(process.argv[3] || 7001);
const m = W.loadWorld(world), t0 = Date.now();
const model = P.newWorldModel(m, 'image', seed, C.model), pixel = P.newPixelModel(m, seed, C.model);
await P.train(be, model, m, { ...C.train, seed }, {});
await P.train(be, pixel, m, { ...C.train, ...(C.pixelTrain || {}), seed }, {});
const rng = W.seeded(seed + 91), n = 600, dim = W.imgDim(m), X = new Float32Array(n * dim), T = new Float32Array(2 * n);
for (let i = 0; i < n; i++) { const s = W.randomState(m, rng); X.set(P.observe(m, model, s, rng), i * dim); T[2 * i] = s[0]; T[2 * i + 1] = s[1]; }
const probe = L.fitProbe((await P.encode(be, model, X, n)).z, T, n, model.k, 1e-2);
const err = await P.predictionError(be, model, m, P.heldOut(m, seed + 5, 300), seed + 9);
const b = P.toBundle(m, model, { ...L.PLAN, ...C.plan }, { pixel: P.pixelToJSON(pixel), probe: { k: probe.k, W: Array.from(probe.W) }, trainedSteps: C.train.steps, seed, worldName: world, heldOutError: err, by: 'World Engine · https://sjgant80-hub.github.io/world-engine/' });
mkdirSync('data/models', { recursive: true });
writeFileSync(`data/models/${world}.json`, JSON.stringify(b));
console.log(`${world}: trained in ${((Date.now() - t0) / 60000).toFixed(1)} min · held-out error ${err.trained.toFixed(4)} vs copy ${err.copy.toFixed(4)}`);
