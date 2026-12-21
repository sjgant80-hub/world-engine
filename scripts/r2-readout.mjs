// r2-readout.mjs — round 2's sealed features, read out the round-3 way (both forms, as W5 reads them): what round 2 carried.
// Reads out/sealed/primary/*.json (round 2's sealed jobs) and writes data/round-2/carries-r3-readout.json.
import { readFileSync, writeFileSync } from 'node:fs';
import * as W from '../src/world.mjs';
import { probeR2 } from '../src/align.mjs';
const C = JSON.parse(readFileSync('data/round-2/sealed-config.json', 'utf8')), m = W.loadWorld(C.world);
const fromB64 = (s) => { const b = Buffer.from(s, 'base64'); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
const free = []; for (let y = 0; y < m.H; y++) for (let x = 0; x < m.W; x++) if (!m.walls[y * m.W + x]) free.push([x, y]);
const out = [];
for (const seed of C.seeds) {
  const srng = W.seeded(seed * 31 + C.stateSalt), states = Array.from({ length: C.nVal + C.nTest }, () => W.randomState(m, srng));
  const T = {
    agent: states.map((s) => free.map(([x, y]) => (s[0] === x && s[1] === y ? 1 : 0))), agentXY: states.map((s) => [s[0], s[1]]),
    boxes: states.map((s) => free.flatMap(([x, y]) => [false, true].map((heavy) => (m.mass.some((w, i) => s[3] !== i && s[4 + 2 * i] === x && s[5 + 2 * i] === y && (w >= 2) === heavy) ? 1 : 0)))),
    boxXY: states.map((s) => [1, 2].flatMap((w) => { const c = m.mass.map((mw, i) => (mw === w ? (s[3] === i ? Infinity : s[5 + 2 * i] * m.W + s[4 + 2 * i]) : null)).filter((v) => v !== null).sort((p, q) => p - q); return c.flatMap((v) => (v === Infinity ? [-1, -1] : [v % m.W, Math.floor(v / m.W)])); })),
  };
  const rec = { seed };
  for (const kind of ['image', 'text']) { const j = JSON.parse(readFileSync(`out/sealed/primary/${seed}-${kind}.json`, 'utf8')), h = fromB64(j.w4.trained.h), f = j.w4.trained.feat; rec[kind] = Object.fromEntries(Object.keys(T).map((k) => [k, probeR2(h, T[k], C.nVal, f)])); }
  out.push(rec);
}
writeFileSync('data/round-2/carries-r3-readout.json', JSON.stringify({ v: 'world-engine-r2-readout/1', note: "round 2's sealed features (garden, seeds 6101/6202/6303), read out as round 3's W5 reads them", seeds: out }, null, 1) + '\n');
for (const r of out) console.log(r.seed, ['image', 'text'].map((k) => `${k} boxes ${r[k].boxes.toFixed(3)} boxXY ${r[k].boxXY.toFixed(3)} agent ${r[k].agent.toFixed(3)} agentXY ${r[k].agentXY.toFixed(3)}`).join(' | '));
