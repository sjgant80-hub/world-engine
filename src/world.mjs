// world.mjs — the DYNAMIC world. Forked from platonic-stitch's static world (one scene, two renderings, each with its own
// nuisance) and carried across time: an agent in a grid world acts, and the world answers with the next state.
//   state s_t  --action a_t-->  state s_{t+1}        every state rendered two ways: a small RGB image and a text caption
// Physics: walls stop everything (collision); a LIGHT box (mass 1) slides when pushed until it hits something (momentum);
// a HEAVY box (mass 2) moves one cell, and only when the agent already has momentum in that direction (a run-up); the
// agent can GRAB a light box next to it and DROP it again. Pure: seeded rng in, arrays out; no DOM, no canvas.
//
// A world is a map: { W, H, walls: Uint8Array(W·H), shade: Uint8Array(W·H), mass: [1|2 per box], start: state, names: { agent, light, heavy } }.
// SHADE (round 3, occlusion): floor under a canopy or a roof. Everything walks and slides through it as on open floor, but the
// CAMERA cannot see a box standing in it (the agent carries its own light and is always seen); the caption still names every box.
// So the image and the sentence are no longer two readings of one state: each sees what the other cannot.
// A state is an Int16Array: [ax, ay, heading, carry, x0, y0, x1, y1, ...]; heading 0..3 = N S W E (the way it moved last
// step: its momentum), 4 = at rest; carry = index of the box it holds, or −1; a held box sits at (−1, −1).
import { mulberry32 } from './kernel.mjs';

export const ACTIONS = ['north', 'south', 'west', 'east', 'grab', 'drop'];
export const N_ACTIONS = 6;
export const REST = 4;
export const CELL = 2;
export const MAX_SIDE = 10;
export const MAX_BOXES = 4;
const DX = [0, 0, -1, 1], DY = [-1, 1, 0, 0];
const HEADING_WORDS = ['north', 'south', 'west', 'east'];

const inside = (m, x, y) => x >= 0 && y >= 0 && x < m.W && y < m.H;
const nBoxes = (s) => (s.length - 4) >> 1;
const boxAt = (s, x, y) => { for (let b = 0; b < nBoxes(s); b++) if (s[4 + 2 * b] === x && s[5 + 2 * b] === y) return b; return -1; };
const free = (m, s, x, y) => inside(m, x, y) && m.walls[y * m.W + x] === 0 && boxAt(s, x, y) < 0 && !(s[0] === x && s[1] === y);

// ---- the physics ---------------------------------------------------------------------------------------------------
// One step of the world: s, a → s'. Never mutates s.
function step(m, s, a) {
  const n = Int16Array.from(s);
  if (a >= 0 && a < 4) {
    const tx = s[0] + DX[a], ty = s[1] + DY[a];
    if (!inside(m, tx, ty) || m.walls[ty * m.W + tx]) { n[2] = REST; return n; }          // collision: the agent stops dead
    const b = boxAt(s, tx, ty);
    if (b >= 0) {
      if (m.mass[b] >= 2) {                                                               // heavy: needs a run-up, moves one cell
        const bx = tx + DX[a], by = ty + DY[a];
        if (s[2] !== a || !free(m, s, bx, by)) { n[2] = REST; return n; }
        n[4 + 2 * b] = bx; n[5 + 2 * b] = by;
      } else {                                                                            // light: slides until it hits something
        let bx = tx, by = ty;
        while (free(m, s, bx + DX[a], by + DY[a])) { bx += DX[a]; by += DY[a]; }
        if (bx === tx && by === ty) { n[2] = REST; return n; }
        n[4 + 2 * b] = bx; n[5 + 2 * b] = by;
      }
    }
    n[0] = tx; n[1] = ty; n[2] = a;
    return n;
  }
  if (a === 4) {                                                                          // grab: a light box next to the agent
    n[2] = REST;
    if (s[3] >= 0) return n;
    const order = s[2] < 4 ? [s[2], 0, 1, 2, 3] : [0, 1, 2, 3];
    for (const d of order) { const b = boxAt(s, s[0] + DX[d], s[1] + DY[d]); if (b >= 0 && m.mass[b] < 2) { n[3] = b; n[4 + 2 * b] = -1; n[5 + 2 * b] = -1; return n; } }
    return n;
  }
  if (a === 5) {                                                                          // drop: in front if it can, else any free side
    n[2] = REST;
    if (s[3] < 0) return n;
    const order = s[2] < 4 ? [s[2], 0, 1, 2, 3] : [0, 1, 2, 3];
    for (const d of order) { const x = s[0] + DX[d], y = s[1] + DY[d]; if (free(m, s, x, y)) { n[4 + 2 * s[3]] = x; n[5 + 2 * s[3]] = y; n[3] = -1; return n; } }
    return n;
  }
  return n;
}

// ---- worlds ----------------------------------------------------------------------------------------------------------
const DEFAULT_NAMES = { agent: ['robot', 'rover', 'agent'], light: ['crate', 'box', 'parcel'], heavy: ['boulder', 'rock', 'stone'] };
// parseMap(text, names?) → a world, or { error }. '#' wall · '.' floor · '~' shade · 'A' agent · 'c' light box · 'B' heavy box.
export function parseMap(text, names) {
  if (typeof text !== 'string') return { error: 'the map must be text' };
  const rows = text.split(/\r?\n/).map((r) => r.trim()).filter((r) => r.length);
  if (rows.length < 4 || rows.length > MAX_SIDE) return { error: `the map needs 4 to ${MAX_SIDE} rows` };
  const W = rows[0].length, H = rows.length;
  if (W < 4 || W > MAX_SIDE || rows.some((r) => r.length !== W)) return { error: `every row needs the same width, 4 to ${MAX_SIDE} cells` };
  const walls = new Uint8Array(W * H), shade = new Uint8Array(W * H), boxes = [];
  let agent = null;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const ch = rows[y][x];
    if (ch === '#') walls[y * W + x] = 1;
    else if (ch === '~') shade[y * W + x] = 1;
    else if (ch === 'A') { if (agent) return { error: 'only one agent (A)' }; agent = [x, y]; }
    else if (ch === 'c' || ch === 'B') boxes.push([x, y, ch === 'B' ? 2 : 1]);
    else if (ch !== '.') return { error: `unknown cell "${ch}" — use # . ~ A c B` };
  }
  if (!agent) return { error: 'the map needs an agent (A)' };
  if (boxes.length > MAX_BOXES) return { error: `at most ${MAX_BOXES} boxes` };
  const open = W * H - walls.reduce((a, v) => a + v, 0);
  if (open < boxes.length + 6) return { error: 'the map needs more open floor' };
  const start = new Int16Array(4 + 2 * boxes.length);
  start[0] = agent[0]; start[1] = agent[1]; start[2] = REST; start[3] = -1;
  boxes.forEach((b, i) => { start[4 + 2 * i] = b[0]; start[5 + 2 * i] = b[1]; });
  return { W, H, walls, shade, mass: boxes.map((b) => b[2]), start, names: cleanNames(names) };
}
// names: { agent: [...], light: [...], heavy: [...] } — the user's own words for the things in their world (1-6 each).
export function cleanNames(names) {
  const out = {};
  for (const k of ['agent', 'light', 'heavy']) {
    const given = names && Array.isArray(names[k]) ? names[k] : [];
    const ws = [...new Set(given.map((w) => String(w).toLowerCase().replace(/[^a-z]/g, '')).filter((w) => w.length >= 2 && w.length <= 16))].slice(0, 6);
    out[k] = ws.length ? ws : DEFAULT_NAMES[k].slice();
  }
  return out;
}
// "agent: robot, rover\nlight: crate\nheavy: boulder" → names
export function parseNames(text) {
  const out = {};
  for (const line of typeof text === 'string' ? text.split(/\r?\n/) : []) {
    const m = line.match(/^\s*(agent|light|heavy)\s*[:=]\s*(.+)$/i);
    if (m) out[m[1].toLowerCase()] = m[2].split(/[,;/|]+/).map((w) => w.trim());
  }
  return cleanNames(out);
}
export const WORLDS = {
  warehouse: { title: 'Warehouse', map: '########\n#A..c..#\n#.##.#.#\n#..B...#\n#.#..#.#\n#..c...#\n#....#.#\n########', names: { agent: ['robot', 'rover', 'bot'], light: ['crate', 'box', 'parcel'], heavy: ['pallet', 'drum', 'block'] } },
  rooms: { title: 'Two rooms', map: '########\n#A..#..#\n#.c.#..#\n#...B..#\n#.###.##\n#..c...#\n#......#\n########', names: { agent: ['robot', 'rover', 'agent'], light: ['crate', 'box', 'parcel'], heavy: ['boulder', 'rock', 'stone'] } },
  yard: { title: 'Yard under the eaves', map: '########\n#A.~~.c#\n#.#~~#.#\n#..c...#\n#.##.B.#\n#~~.c..#\n#~~..#.#\n########', names: { agent: ['porter', 'loader', 'hauler'], light: ['sack', 'bale', 'bundle'], heavy: ['anvil', 'barrel', 'chest'] } },
  garden: { title: 'Garden', map: '########\n#A.....#\n#.#.##.#\n#.#c.#.#\n#...B..#\n#.##.#c#\n#......#\n########', names: { agent: ['gardener', 'keeper', 'worker'], light: ['pot', 'basket', 'tub'], heavy: ['stone', 'log', 'urn'] } },
};
export function loadWorld(key) { const w = WORLDS[key] || WORLDS.warehouse; return parseMap(w.map, w.names); }

// A random state of world m: the agent and the boxes on free floor, a random heading, sometimes holding a light box.
function randomState(m, rng) {
  const s = new Int16Array(m.start.length).fill(-1), open = [];
  for (let i = 0; i < m.W * m.H; i++) if (!m.walls[i]) open.push(i);
  for (let i = open.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [open[i], open[j]] = [open[j], open[i]]; }
  s[0] = open[0] % m.W; s[1] = Math.floor(open[0] / m.W); s[2] = Math.floor(rng() * 5); s[3] = -1;
  const lights = m.mass.map((w, b) => (w < 2 ? b : -1)).filter((b) => b >= 0);
  const held = lights.length && rng() < 0.2 ? lights[Math.floor(rng() * lights.length)] : -1;
  for (let b = 0; b < m.mass.length; b++) { if (b === held) continue; s[4 + 2 * b] = open[1 + b] % m.W; s[5 + 2 * b] = Math.floor(open[1 + b] / m.W); }
  s[3] = held;
  return s;
}
// reseat(m, s, rng) → s with the agent moved to a random free cell and a random heading, the boxes (and what it holds)
// unchanged: another moment in the same room. Experience arrives like this — the agent moves all the time, the room rarely.
function reseat(m, s, rng) {
  const n = Int16Array.from(s), open = [];
  for (let i = 0; i < m.W * m.H; i++) { const x = i % m.W, y = (i - x) / m.W; if (!m.walls[i] && boxAt(s, x, y) < 0) open.push(i); }
  if (!open.length) return n;
  const c = open[Math.floor(rng() * open.length)];
  n[0] = c % m.W; n[1] = Math.floor(c / m.W); n[2] = Math.floor(rng() * 5);
  return n;
}
// rehouse(m, s, rng) → s with the agent kept exactly where and how it is (cell, heading, what it holds) and every box on the floor
// put somewhere else at random: the same moment for the agent, another room around it. The dual of reseat (round 2, W4).
function rehouse(m, s, rng) {
  const n = Int16Array.from(s), open = [];
  for (let i = 0; i < m.W * m.H; i++) { const x = i % m.W, y = (i - x) / m.W; if (!m.walls[i] && !(x === s[0] && y === s[1])) open.push(i); }
  for (let i = open.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [open[i], open[j]] = [open[j], open[i]]; }
  let k = 0;
  for (let b = 0; b < m.mass.length; b++) { if (b === s[3] || k >= open.length) continue; n[4 + 2 * b] = open[k] % m.W; n[5 + 2 * b] = Math.floor(open[k] / m.W); k++; }
  return n;
}
// The exploring policy that makes the training data: keep going the same way half the time (that is what builds momentum),
// otherwise a fresh move; grab and drop now and then.
function randomAction(rng, prev) {
  const r = rng(), keep = prev >= 0 && prev < 4 ? 0.45 : 0;
  if (r < keep) return prev;
  if (r < keep + 0.1) return 4 + Math.floor(rng() * 2);
  return Math.floor(rng() * 4);
}
// chain(m, rng, len, from?, how?) → { states: [s0..s_len], actions: [a0..a_len-1] }: one stretch of experience from a random state,
// or, given `from`, from another moment in the same room as `from` — or, with how === 'agent', the same agent in another room.
function chain(m, rng, len, from, how) {
  const states = [from ? (how === 'agent' ? rehouse(m, from, rng) : reseat(m, from, rng)) : randomState(m, rng)], actions = [];
  let prev = -1;
  for (let t = 0; t < len; t++) { const a = randomAction(rng, prev); actions.push(a); states.push(step(m, states[t], a)); prev = a; }
  return { states, actions };
}

// ---- the image view --------------------------------------------------------------------------------------------------
export const imgDim = (m) => m.W * CELL * m.H * CELL * 3;
const RGB = { floor: [0.16, 0.2, 0.24], wall: [0.55, 0.58, 0.62], light: [0.98, 0.8, 0.2], heavy: [0.75, 0.28, 0.2], agent: [0.25, 0.85, 0.95] };
const SHADE = [0.1, 0.3, 0.16];   // drifts with the floor's colour, so a look draws no extra dice and every unshaded render is as it was
const shaded = (m, x, y) => !!(m.shade && m.shade[y * m.W + x]);
function gauss(rng) { let u = 0; while (u === 0) u = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng()); }
// One render of s with its own nuisance: floor level, global brightness, a colour drift per material, sensor noise.
// look = { bg, gain, drift: {material: [r,g,b]}, noise } — pass one to render several states under the same light (a video).
function makeLook(rng) {
  const drift = {};
  for (const k of Object.keys(RGB)) drift[k] = [0, 1, 2].map(() => (rng() - 0.5) * 0.14);
  return { bg: (rng() - 0.5) * 0.16, gain: 0.85 + 0.3 * rng(), drift, noise: 0.03 };
}
function renderImage(m, s, rng, look) {
  const L = look || makeLook(rng), PW = m.W * CELL, PH = m.H * CELL, px = new Float32Array(PW * PH * 3);
  const col = (k, i) => (k === 'shade' ? Math.min(1, Math.max(0, (SHADE[i] + L.drift.floor[i] + L.bg) * L.gain)) : Math.min(1, Math.max(0, (RGB[k][i] + L.drift[k][i] + (k === 'floor' ? L.bg : 0)) * L.gain)));
  const paint = (x, y, k, dx = 0, dy = 0, w = CELL, h = CELL, scale = 1) => {
    for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) { const o = ((y * CELL + dy + yy) * PW + x * CELL + dx + xx) * 3; for (let i = 0; i < 3; i++) px[o + i] = col(k, i) * scale; }
  };
  for (let y = 0; y < m.H; y++) for (let x = 0; x < m.W; x++) paint(x, y, m.walls[y * m.W + x] ? 'wall' : shaded(m, x, y) ? 'shade' : 'floor');
  for (let b = 0; b < nBoxes(s); b++) if (s[4 + 2 * b] >= 0 && !shaded(m, s[4 + 2 * b], s[5 + 2 * b])) paint(s[4 + 2 * b], s[5 + 2 * b], m.mass[b] >= 2 ? 'heavy' : 'light');
  // the agent: its 2×2 cell lit brighter on the side it is moving to (momentum), even when at rest; a held box shows in one corner
  paint(s[0], s[1], 'agent', 0, 0, CELL, CELL, 0.6);
  if (s[2] < 4) { const h = s[2]; paint(s[0], s[1], 'agent', h === 3 ? 1 : 0, h === 1 ? 1 : 0, h < 2 ? 2 : 1, h < 2 ? 1 : 2, 1); }
  if (s[3] >= 0) paint(s[0], s[1], 'light', 1, 1, 1, 1);
  if (L.noise > 0) for (let i = 0; i < px.length; i++) px[i] = Math.min(1, Math.max(0, px[i] + gauss(rng) * L.noise));
  return px;
}

// ---- the text view ---------------------------------------------------------------------------------------------------
export const SPECIAL = ['[PAD]', '[EOS]', '[M]'];
export const PAD = 0, EOS = 1, MASK = 2;
export const MAX_LEN = 48;
const NUM = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'];
const pick = (arr, rng) => arr[Math.floor(rng() * arr.length)];
// One caption of s, with its own phrasing nuisance: the user's synonyms, the order of the clauses, "row r column c" said
// either way round and in digits or words, and the agent's motion said three ways.
function captionWords(m, s, rng) {
  const nm = m.names, num = (v) => (rng() < 0.5 ? String(v + 1) : NUM[v + 1]);
  const at = (x, y) => (rng() < 0.5 ? ['at', 'row', num(y), 'column', num(x)] : ['at', 'column', num(x), 'row', num(y)]);
  const motion = s[2] < 4 ? [pick(['moving', 'heading', 'going'], rng), HEADING_WORDS[s[2]]] : pick([['at', 'rest'], ['standing', 'still'], ['not', 'moving']], rng);
  const agent = ['the', pick(nm.agent, rng), 'is', ...at(s[0], s[1]), ...motion];
  if (s[3] >= 0) agent.push(pick(['carrying', 'holding'], rng), 'a', pick(nm.light, rng));
  const clauses = [agent];
  for (let b = 0; b < nBoxes(s); b++) if (s[4 + 2 * b] >= 0) clauses.push(['a', pick(m.mass[b] >= 2 ? nm.heavy : nm.light, rng), ...at(s[4 + 2 * b], s[5 + 2 * b])]);
  for (let i = clauses.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [clauses[i], clauses[j]] = [clauses[j], clauses[i]]; }
  return clauses.flatMap((c, i) => (i ? ['and', ...c] : c));
}
// the vocabulary of world m: fixed words, numbers, and the user's names
export function vocabOf(m) {
  const words = new Set(['the', 'is', 'at', 'row', 'column', 'and', 'a', 'moving', 'heading', 'going', 'rest', 'standing', 'still', 'not', 'carrying', 'holding', ...HEADING_WORDS, ...NUM.slice(1)]);
  for (let i = 1; i <= MAX_SIDE; i++) words.add(String(i));
  for (const k of ['agent', 'light', 'heavy']) for (const w of (m && m.names && m.names[k]) || []) words.add(w);
  return [...SPECIAL, ...[...words].sort()];
}
function captionTokens(m, s, rng, vocab) {
  const V = vocab || vocabOf(m), id = new Map(V.map((w, i) => [w, i])), ws = captionWords(m, s, rng).slice(0, MAX_LEN - 1);
  const out = new Int32Array(MAX_LEN).fill(PAD);
  ws.forEach((w, i) => { out[i] = id.has(w) ? id.get(w) : MASK; });
  out[ws.length] = EOS;
  return out;
}
export function decodeTokens(ids, vocab) {
  if (!ids || typeof ids.length !== 'number' || !Array.isArray(vocab)) return '';
  const out = [];
  for (const id of Array.from(ids)) { if (id === EOS) break; const w = vocab[id]; if (w === undefined || id === PAD) continue; out.push(w); }
  return out.join(' ');
}
// Read a caption back into the state it describes (or null): every caption must name its state exactly.
export function parseCaption(m, text) {
  if (!m || !m.names || typeof text !== 'string') return null;
  const ws = text.toLowerCase().split(/\s+/).filter(Boolean), val = (w) => (/^\d+$/.test(w) ? Number(w) - 1 : NUM.indexOf(w) - 1);
  const s = new Int16Array(m.start.length).fill(-1); s[2] = REST;
  const used = new Set(), clauses = []; let cur = [];
  for (const w of ws) { if (w === 'and') { clauses.push(cur); cur = []; } else cur.push(w); }
  clauses.push(cur);
  for (const c of clauses) {
    const r = c.indexOf('row'), k = c.indexOf('column');
    if (r < 0 || k < 0) return null;
    const x = val(c[k + 1]), y = val(c[r + 1]);
    if (!(x >= 0 && y >= 0)) return null;
    if (m.names.agent.includes(c[1])) {
      s[0] = x; s[1] = y;
      const h = HEADING_WORDS.findIndex((w) => c.includes(w)); s[2] = h >= 0 ? h : REST;
      if (c.includes('carrying') || c.includes('holding')) { const b = m.mass.findIndex((w, i) => w < 2 && !used.has(i)); if (b < 0) return null; used.add(b); s[3] = b; }
    } else {
      const heavy = m.names.heavy.includes(c[1]), b = m.mass.findIndex((w, i) => (heavy ? w >= 2 : w < 2) && !used.has(i));
      if (b < 0) return null;
      used.add(b); s[4 + 2 * b] = x; s[5 + 2 * b] = y;
    }
  }
  return s;
}
// Two states are the same world-state when the agent, its momentum, what it holds and the box layout agree (boxes of one
// mass are interchangeable: two identical crates swapped is the same picture and the same sentence).
export function sameState(m, a, b) {
  if (!m || !a || !b || a.length !== b.length || a[0] !== b[0] || a[1] !== b[1] || a[2] !== b[2]) return false;
  const key = (s) => m.mass.map((w, i) => (s[3] === i ? `${w}:held` : `${w}:${s[4 + 2 * i]},${s[5 + 2 * i]}`)).sort().join('|');
  return key(a) === key(b);
}

// ---- planning helpers --------------------------------------------------------------------------------------------------
// The goal of a planning episode is a STATE: the world as it is now with the agent standing on the goal cell.
function goalState(s, gx, gy) { const g = Int16Array.from(s); g[0] = gx; g[1] = gy; g[2] = REST; return g; }
// Shortest walk (moves only, boxes as obstacles) from the agent to (gx, gy); −1 when there is none.
function walkDistance(m, s, gx, gy) {
  if (!inside(m, gx, gy)) return -1;
  const seen = new Int16Array(m.W * m.H).fill(-1), q = [s[1] * m.W + s[0]];
  seen[q[0]] = 0;
  for (let h = 0; h < q.length; h++) {
    const c = q[h], x = c % m.W, y = (c - x) / m.W;
    if (x === gx && y === gy) return seen[c];
    for (let d = 0; d < 4; d++) { const nx = x + DX[d], ny = y + DY[d]; if (inside(m, nx, ny) && !m.walls[ny * m.W + nx] && boxAt(s, nx, ny) < 0 && seen[ny * m.W + nx] < 0) { seen[ny * m.W + nx] = seen[c] + 1; q.push(ny * m.W + nx); } }
  }
  return -1;
}
// A planning episode: a random start, and a goal cell the agent can walk to in [minD, maxD] moves — around walls and boxes
// (a wall or a box cell is never reached by the walk, so it is never a goal). 400 tries, then none.
function episode(m, rng, minD = 3, maxD = 9) {
  for (let tries = 0; tries < 400; tries++) {
    const s = randomState(m, rng); s[2] = REST;
    const gx = Math.floor(rng() * m.W), gy = Math.floor(rng() * m.H);
    const d = walkDistance(m, s, gx, gy);
    if (d >= minD && d <= maxD) return { start: s, gx, gy, dist: d };
  }
  return null;
}
export const seeded = (seed) => mulberry32(seed);

// ---- the public boundary --------------------------------------------------------------------------------------
// Malformed input (null, a BigInt, a hostile getter…) yields null at the exported edge instead of an exception. Inside the module the
// plain functions run untouched, so the maths is exactly what it was. An error a backend marks `fatal` (a lost GPU) still propagates.
const safe = (fn) => (...a) => {
  const bad = (e) => { if (e && e.fatal === true) throw e; return null; };
  try { const r = fn(...a); return r && typeof r.then === 'function' ? r.then(undefined, bad) : r; } catch (e) { return bad(e); }
};
const stepSafe = safe(step);
const randomStateSafe = safe(randomState);
const randomActionSafe = safe(randomAction);
const reseatSafe = safe(reseat);
const rehouseSafe = safe(rehouse);
const chainSafe = safe(chain);
const makeLookSafe = safe(makeLook);
const renderImageSafe = safe(renderImage);
const captionWordsSafe = safe(captionWords);
const captionTokensSafe = safe(captionTokens);
const goalStateSafe = safe(goalState);
const walkDistanceSafe = safe(walkDistance);
const episodeSafe = safe(episode);
const gaussSafe = safe(gauss);
export { stepSafe as step, randomStateSafe as randomState, randomActionSafe as randomAction, reseatSafe as reseat, rehouseSafe as rehouse, chainSafe as chain, makeLookSafe as makeLook, renderImageSafe as renderImage, captionWordsSafe as captionWords, captionTokensSafe as captionTokens, goalStateSafe as goalState, walkDistanceSafe as walkDistance, episodeSafe as episode, gaussSafe as gauss };
