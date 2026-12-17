// w4-diagnose.mjs — EXPLORATORY, after the seal (no bar, moves no bar): when one rotation carries a text embedding into the
// image space, what does its nearest image state share with the right one? The agent's cell, the box layout, both?
// Reads the sealed run's own stored features (out/sealed/*.json) and rebuilds the same 300 + 300 states from the sealed config.
import { readFileSync, writeFileSync } from 'node:fs';
import * as W from '../src/world.mjs';
import { whitener, featRows } from '../src/align.mjs';
import { procrustes, matmul, normalize, dot } from '../src/kernel.mjs';

const C = JSON.parse(readFileSync('data/sealed-config.json', 'utf8')), m = W.loadWorld(C.world), out = {};
const f32 = (s) => { const b = Buffer.from(s, 'base64'); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
for (const seed of C.seeds) {
  const srng = W.seeded(seed * 31 + C.stateSalt), states = Array.from({ length: C.nVal + C.nTest }, () => W.randomState(m, srng));
  const img = JSON.parse(readFileSync(`out/sealed/${seed}-image.json`, 'utf8')).w4.trained, txt = JSON.parse(readFileSync(`out/sealed/${seed}-text.json`, 'utf8')).w4.trained;
  const I = featRows(f32(img.h), C.nVal + C.nTest, img.feat), T = featRows(f32(txt.h), C.nVal + C.nTest, txt.feat);
  const wi = whitener(I.slice(0, C.nVal), C.rotationK), wt = whitener(T.slice(0, C.nVal), C.rotationK), kk = Math.min(wi.sd.length, wt.sd.length), cut = (w, Y) => w.apply(Y).map((r) => r.slice(0, kk));
  const { Q } = procrustes(cut(wt, T.slice(0, C.nVal)), cut(wi, I.slice(0, C.nVal)));
  const q = matmul(cut(wt, T.slice(C.nVal)), Q).map(normalize), t = cut(wi, I.slice(C.nVal)).map(normalize), test = states.slice(C.nVal);
  const layout = (s) => m.mass.map((w, i) => (s[3] === i ? `${w}h` : `${w}:${s[4 + 2 * i]},${s[5 + 2 * i]}`)).sort().join('|');
  let exact = 0, agent = 0, room = 0, heading = 0;
  q.forEach((v, i) => { let best = -1, bs = -Infinity; t.forEach((u, j) => { const s = dot(v, u); if (s > bs) { bs = s; best = j; } }); const a = test[i], b = test[best]; exact += best === i; agent += a[0] === b[0] && a[1] === b[1]; room += layout(a) === layout(b); heading += a[2] === b[2]; });
  const n = test.length, cells = new Set(test.map((s) => `${s[0]},${s[1]}`)).size;
  out[seed] = { exact: exact / n, sameAgentCell: agent / n, sameBoxLayout: room / n, sameHeading: heading / n, agentCellChance: 1 / cells, layoutsAreUnique: new Set(test.map(layout)).size === n };
}
writeFileSync('data/w4-diagnose.json', JSON.stringify(out, null, 1) + '\n');
console.log(JSON.stringify(out, null, 1));
