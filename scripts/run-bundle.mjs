// run-bundle.mjs — plan with an exported World Engine bundle on any machine with Node, no network.
//   node scripts/run-bundle.mjs <bundle.json> <goalColumn> <goalRow> [steps]
// Starts from the world's own start state, plans with the bundle's own planner settings, prints every step.
import { readFileSync } from 'node:fs';
import { fastBackend as be } from './cpu-fast.mjs';
import * as W from '../src/world.mjs';
import * as P from '../src/predictor.mjs';
import * as L from '../src/planner.mjs';

const [file, gx, gy, budget] = process.argv.slice(2);
const b = file ? JSON.parse(readFileSync(file, 'utf8')) : null, got = P.fromBundle(b);
if (!got) { console.error('usage: node scripts/run-bundle.mjs <bundle.json> <goalColumn> <goalRow> [steps]   (columns and rows count from 1)'); process.exit(2); }
const m = got.world, ep = { start: m.start, gx: Number(gx) - 1, gy: Number(gy) - 1 };
if (!(ep.gx >= 0 && ep.gy >= 0 && ep.gx < m.W && ep.gy < m.H) || m.walls[ep.gy * m.W + ep.gx]) { console.error('the goal must be a floor cell inside the map'); process.exit(2); }
const r = await L.runEpisode(be, got.model, m, ep, { ...(got.planner || {}), budget: Number(budget) || 30, seed: 1, clock: () => performance.now() });
r.path.forEach(([x, y], t) => console.log(`step ${t}: column ${x + 1}, row ${y + 1}`));
console.log(r.success ? `reached the goal in ${r.steps} steps` : `did not reach the goal in ${r.steps} steps`, `· ${(r.ms.reduce((a, c) => a + c, 0) / Math.max(1, r.ms.length)).toFixed(1)} ms per plan`);
process.exit(r.success ? 0 : 1);
