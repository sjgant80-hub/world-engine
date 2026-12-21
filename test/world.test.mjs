import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import * as W from '../src/world.mjs';

const MAP = '######\n#Ac..#\n#....#\n#B...#\n#....#\n######';
const m = W.parseMap(MAP);
const S = (arr) => Int16Array.from(arr);
const digest = (xs) => createHash('sha256').update(Buffer.from(Float64Array.from(xs).buffer)).digest('hex').slice(0, 16);

test('parseMap: walls, boxes with their mass, the agent at rest holding nothing; every refusal names its reason', () => {
  assert.equal(m.W, 6); assert.equal(m.H, 6); assert.deepEqual(m.mass, [1, 2]);
  assert.deepEqual(Array.from(m.start), [1, 1, W.REST, -1, 2, 1, 1, 3]);
  assert.equal(m.walls[0], 1); assert.equal(m.walls[7], 0); assert.equal(m.walls.reduce((a, v) => a + v, 0), 20);
  assert.match(W.parseMap(null).error, /text/);
  assert.match(W.parseMap('####\n#A.#\n####').error, /rows/);
  assert.match(W.parseMap('#####\n#A.#\n#..#\n####').error, /width/);
  assert.match(W.parseMap('###########\n#A........#\n#.........#\n###########').error, /width/);
  assert.match(W.parseMap('####\n#..#\n#..#\n####').error, /agent/);
  assert.match(W.parseMap('####\n#AA#\n#..#\n####').error, /one agent/);
  assert.match(W.parseMap('####\n#Ax#\n#..#\n####').error, /unknown cell "x"/);
  assert.match(W.parseMap('######\n#Acccc\n#c...#\n#....#\n######').error, /at most 4 boxes/);
  assert.match(W.parseMap('####\n#Ac#\n#cc#\n####').error, /open floor/);
  assert.ok(!W.parseMap('####\n#A.#\n#..#\n#..#').error, 'a map with no outer wall is allowed: the edge is a wall');
  assert.equal(W.parseMap(' ######\r\n#Ac..#\n\n#....#\n#B...#\n#....#\n######').W, 6, 'blank lines, CRLF and edge spaces are ignored');
  const ten = '#'.repeat(10) + '\n' + ('#A' + '.'.repeat(7) + '#') + '\n' + ('#' + '.'.repeat(8) + '#\n').repeat(7) + '#'.repeat(10);
  assert.equal(W.parseMap(ten).W, 10); assert.equal(W.parseMap(ten).H, 10);
  assert.match(W.parseMap(ten + '\n' + '#'.repeat(10)).error, /rows/);
  assert.equal(W.parseMap('#####\n#A..#\n#...#\n#####').W, 5);
});

test('names: cleaned, de-duplicated, at most six each, defaults where none are given', () => {
  assert.deepEqual(W.cleanNames(null), { agent: ['robot', 'rover', 'agent'], light: ['crate', 'box', 'parcel'], heavy: ['boulder', 'rock', 'stone'] });
  assert.deepEqual(W.cleanNames({ agent: ['Fork-Lift', 'forklift', 'a', 'x'.repeat(17), 'van'] }).agent, ['forklift', 'van']);
  assert.equal(W.cleanNames({ light: ['aa', 'bb', 'cc', 'dd', 'ee', 'ff', 'gg'] }).light.length, 6);
  assert.deepEqual(W.cleanNames({ heavy: ['xx'.repeat(8)] }).heavy, ['xx'.repeat(8)]);
  assert.deepEqual(W.parseNames('agent: forklift, loader\nLIGHT = carton; parcel\nheavy: pallet/drum|keg\nnonsense: x').agent, ['forklift', 'loader']);
  assert.deepEqual(W.parseNames('LIGHT = carton; parcel').light, ['carton', 'parcel']);
  assert.deepEqual(W.parseNames('heavy: pallet/drum|keg').heavy, ['pallet', 'drum', 'keg']);
  assert.deepEqual(W.parseNames(null).agent, ['robot', 'rover', 'agent']);
  assert.equal(W.loadWorld('nowhere').W, 8, 'an unknown world falls back to the warehouse');
  for (const k of Object.keys(W.WORLDS)) { const w = W.loadWorld(k); assert.ok(!w.error, k); assert.equal(w.W, 8); assert.equal(w.mass.length, k === 'yard' ? 4 : 3, k); }
});

test('physics: moves, walls stop the agent dead, momentum is the last move', () => {
  let s = W.step(m, S([1, 2, 4, -1, 2, 1, 1, 3]), 3);
  assert.deepEqual(Array.from(s), [2, 2, 3, -1, 2, 1, 1, 3]);
  s = W.step(m, S([1, 2, 3, -1, 2, 1, 1, 3]), 2); assert.deepEqual(Array.from(s), [1, 2, 3, -1, 2, 1, 1, 3].map((v, i) => (i === 0 ? 0 : v)).map((v, i) => (i === 0 ? 1 : i === 2 ? 4 : v)), 'west into the wall: stays, at rest');
  s = W.step(m, S([1, 1, 4, -1, 2, 2, 1, 3]), 0); assert.deepEqual(Array.from(s), [1, 1, 4, -1, 2, 2, 1, 3], 'north into the wall: at rest');
  s = W.step(m, S([4, 4, 4, -1, 2, 2, 1, 3]), 1); assert.deepEqual(Array.from(s), [4, 4, 4, -1, 2, 2, 1, 3], 'south into the bottom wall');
  s = W.step(m, S([4, 2, 4, -1, 2, 2, 1, 3]), 3); assert.deepEqual(Array.from(s), [4, 2, 4, -1, 2, 2, 1, 3], 'east into the right wall');
  s = W.step(m, S([2, 3, 4, -1, 2, 1, 1, 3]), 0); assert.deepEqual(Array.from(s), [2, 2, 0, -1, 2, 1, 1, 3]);
  s = W.step(m, S([2, 3, 4, -1, 2, 1, 1, 3]), 1); assert.deepEqual(Array.from(s), [2, 4, 1, -1, 2, 1, 1, 3]);
  const edge = W.parseMap('A...\n....\n....\n....');
  assert.deepEqual(Array.from(W.step(edge, S([0, 0, 4, -1]), 0)), [0, 0, 4, -1], 'the edge of an open map stops it too');
  assert.deepEqual(Array.from(W.step(edge, S([0, 0, 4, -1]), 2)), [0, 0, 4, -1]);
  assert.deepEqual(Array.from(W.step(edge, S([3, 3, 4, -1]), 1)), [3, 3, 4, -1]);
  assert.deepEqual(Array.from(W.step(edge, S([3, 3, 4, -1]), 3)), [3, 3, 4, -1]);
  assert.deepEqual(Array.from(W.step(edge, S([3, 3, 4, -1]), 9)), [3, 3, 4, -1], 'an unknown action changes nothing');
  assert.deepEqual(Array.from(W.step(edge, S([3, 3, 4, -1]), -1)), [3, 3, 4, -1]);
});

test('physics: a light crate slides until it hits something; a crate that cannot move blocks the agent', () => {
  let s = W.step(m, m.start, 3);
  assert.deepEqual(Array.from(s), [2, 1, 3, -1, 4, 1, 1, 3], 'pushed east, it slides to the wall');
  s = W.step(m, S([2, 2, 1, -1, 2, 3, 2, 4]), 1);
  assert.deepEqual(Array.from(s), [2, 2, 4, -1, 2, 3, 2, 4], 'a crate against a block cannot move: the agent stops');
  s = W.step(m, S([1, 2, 4, -1, 2, 2, 4, 2]), 3);
  assert.deepEqual(Array.from(s), [2, 2, 3, -1, 3, 2, 4, 2], 'a crate slides one cell and stops at the block beyond');
  s = W.step(m, S([1, 4, 4, -1, 2, 4, 1, 1]), 3);
  assert.deepEqual(Array.from(s), [2, 4, 3, -1, 4, 4, 1, 1]);
  s = W.step(m, S([3, 4, 4, -1, 3, 3, 1, 1]), 0);
  assert.deepEqual(Array.from(s), [3, 3, 0, -1, 3, 1, 1, 1], 'north: up to the wall');
  s = W.step(m, S([3, 2, 4, -1, 2, 2, 1, 1]), 2);
  assert.deepEqual(Array.from(s), [2, 2, 2, -1, 1, 2, 1, 1], 'west: the crate slides to the wall');
});

test('physics: a heavy block needs a run-up and moves one cell; without one it stops the agent', () => {
  let s = W.step(m, S([1, 2, 4, -1, 4, 4, 1, 3]), 1);
  assert.deepEqual(Array.from(s), [1, 2, 4, -1, 4, 4, 1, 3], 'no run-up: blocked, at rest');
  s = W.step(m, S([1, 2, 1, -1, 4, 4, 1, 3]), 1);
  assert.deepEqual(Array.from(s), [1, 3, 1, -1, 4, 4, 1, 4], 'moving south already: the block goes one cell');
  s = W.step(m, S([1, 3, 1, -1, 4, 4, 1, 4]), 1);
  assert.deepEqual(Array.from(s), [1, 3, 4, -1, 4, 4, 1, 4], 'block against the wall: blocked');
  s = W.step(m, S([1, 2, 0, -1, 4, 4, 1, 3]), 1);
  assert.deepEqual(Array.from(s), [1, 2, 4, -1, 4, 4, 1, 3], 'momentum the other way is no run-up');
  s = W.step(m, S([0 + 3, 3, 2, -1, 1, 1, 2, 3]), 2);
  assert.deepEqual(Array.from(s), [2, 3, 2, -1, 1, 1, 1, 3], 'west with a run-up');
});

test('grab and drop: a light crate beside it, in front first; heavy blocks cannot be lifted', () => {
  let s = W.step(m, m.start, 4);
  assert.deepEqual(Array.from(s), [1, 1, 4, 0, -1, -1, 1, 3]);
  assert.deepEqual(Array.from(W.step(m, s, 4)), Array.from(s), 'already holding: nothing changes');
  let d = W.step(m, S([2, 2, 3, 0, -1, -1, 1, 3]), 5);
  assert.deepEqual(Array.from(d), [2, 2, 4, -1, 3, 2, 1, 3], 'dropped in front (east)');
  d = W.step(m, S([2, 2, 4, 0, -1, -1, 1, 3]), 5);
  assert.deepEqual(Array.from(d), [2, 2, 4, -1, 2, 1, 1, 3], 'at rest: the first free side, north first');
  d = W.step(m, S([4, 1, 0, 0, -1, -1, 1, 3]), 5);
  assert.deepEqual(Array.from(d), [4, 1, 4, -1, 4, 2, 1, 3], 'front is a wall: south is next');
  d = W.step(m, S([1, 2, 4, -1, 3, 3, 1, 3]), 5);
  assert.deepEqual(Array.from(d), [1, 2, 4, -1, 3, 3, 1, 3], 'holding nothing: drop does nothing');
  const g = W.step(m, S([1, 2, 4, -1, 4, 4, 1, 3]), 4);
  assert.deepEqual(Array.from(g), [1, 2, 4, -1, 4, 4, 1, 3], 'only the heavy block is beside it: nothing is grabbed');
  const order = W.step(m, S([2, 2, 1, -1, 2, 3, 1, 1]), 4);
  assert.deepEqual(Array.from(order), [2, 2, 4, 0, -1, -1, 1, 1], 'facing south, the crate south of it');
  const order2 = W.step(m, S([3, 2, 4, -1, 2, 2, 4, 3]), 4);
  assert.deepEqual(Array.from(order2), [3, 2, 4, 0, -1, -1, 4, 3], 'at rest: north, south, west, east — west has the crate');
  const order3 = W.step(m, S([3, 2, 3, -1, 4, 2, 1, 1]), 4);
  assert.equal(order3[3], 0, 'facing east, the crate east of it');
  const box = W.parseMap('######\n#c.c.#\n#.A..#\n#..c.#\n######');
  const pick = W.step(box, S([2, 2, 4, -1, 1, 1, 3, 1, 3, 3]), 4);
  assert.equal(pick[3], -1, 'no crate on any side: nothing');
  const pick2 = W.step(box, S([2, 2, 4, -1, 2, 1, 3, 1, 2, 3]), 4);
  assert.equal(pick2[3], 0, 'north first when at rest');
  const pick3 = W.step(box, S([2, 2, 1, -1, 2, 1, 3, 1, 2, 3]), 4);
  assert.equal(pick3[3], 2, 'facing south: south first');
  const full = W.parseMap('#####\n#cAc#\n##c##\n#...#\n#####');
  const dropFull = W.step(full, S([2, 1, 4, 0, -1, -1, 3, 1, 2, 2]), 5);
  assert.deepEqual(Array.from(dropFull), [2, 1, 4, 0, -1, -1, 3, 1, 2, 2], 'boxed in: it keeps the crate');
});

test('random states, reseats, the exploring policy and chains of experience', () => {
  const w = W.loadWorld('warehouse'), rng = W.seeded(11);
  for (let i = 0; i < 300; i++) {
    const s = W.randomState(w, rng);
    assert.equal(s.length, 10);
    const cells = new Set([`${s[0]},${s[1]}`]);
    assert.ok(!w.walls[s[1] * w.W + s[0]]); assert.ok(s[2] >= 0 && s[2] <= 4);
    for (let b = 0; b < 3; b++) { if (s[3] === b) { assert.equal(s[4 + 2 * b], -1); continue; } const k = `${s[4 + 2 * b]},${s[5 + 2 * b]}`; assert.ok(!cells.has(k)); cells.add(k); assert.ok(!w.walls[s[5 + 2 * b] * w.W + s[4 + 2 * b]]); }
    if (s[3] >= 0) assert.equal(w.mass[s[3]], 1);
    const r = W.reseat(w, s, rng);
    assert.deepEqual(Array.from(r.slice(3)), Array.from(s.slice(3)), 'a reseat keeps the room');
    assert.ok(!w.walls[r[1] * w.W + r[0]]);
    for (let b = 0; b < 3; b++) assert.ok(!(r[4 + 2 * b] === r[0] && r[5 + 2 * b] === r[1]));
  }
  const held = Array.from({ length: 400 }, () => W.randomState(w, rng)[3] >= 0).filter(Boolean).length;
  assert.ok(held > 40 && held < 130, 'about one state in five holds a crate: ' + held);
  const acts = Array.from({ length: 4000 }, (_, i) => W.randomAction(rng, i % 2 ? 1 : -1));
  const rep = acts.filter((a, i) => i % 2 && a === 1).length / 2000, gd = acts.filter((a) => a >= 4).length / 4000;
  assert.ok(rep > 0.5 && rep < 0.65, 'keeps going the same way about half the time: ' + rep);
  assert.ok(gd > 0.07 && gd < 0.13, 'grab or drop about one time in ten: ' + gd);
  assert.ok(acts.every((a) => a >= 0 && a < 6));
  assert.equal(new Set(acts.filter((a, i) => i % 2 === 0)).size, 6);
  const c = W.chain(w, W.seeded(3), 5);
  assert.equal(c.states.length, 6); assert.equal(c.actions.length, 5);
  for (let t = 0; t < 5; t++) assert.deepEqual(Array.from(c.states[t + 1]), Array.from(W.step(w, c.states[t], c.actions[t])));
  const from = W.randomState(w, W.seeded(4)), c2 = W.chain(w, W.seeded(5), 2, from);
  assert.deepEqual(Array.from(c2.states[0].slice(3)), Array.from(from.slice(3)));
  assert.equal(W.reseat(W.parseMap('####\n#A.#\n####\n####'), S([1, 1, 4, -1]), rng)[0] >= 1, true);
  assert.deepEqual(Array.from(W.reseat({ W: 1, H: 1, walls: Uint8Array.from([1]) }, S([0, 0, 4, -1]), rng)), [0, 0, 4, -1], 'nowhere to go: unchanged');
  assert.equal(digest([...c.actions, ...c.states.flatMap((s) => Array.from(s))]), digest([...W.chain(w, W.seeded(3), 5).actions, ...W.chain(w, W.seeded(3), 5).states.flatMap((s) => Array.from(s))]));
});

test('the image view: size, range, where the agent, its momentum and a held crate are drawn', () => {
  const w = W.loadWorld('warehouse');
  assert.equal(W.imgDim(w), 16 * 16 * 3); assert.equal(W.CELL, 2);
  const flat = { bg: 0, gain: 1, drift: { floor: [0, 0, 0], wall: [0, 0, 0], light: [0, 0, 0], heavy: [0, 0, 0], agent: [0, 0, 0] }, noise: 0 };
  const px = (img, x, y) => Array.from(img.slice((y * 16 + x) * 3, (y * 16 + x) * 3 + 3)).map((v) => +v.toFixed(3));
  const s = S([1, 1, 4, -1, 4, 1, 3, 3, 3, 5]);
  const img = W.renderImage(w, s, W.seeded(1), flat);
  assert.deepEqual(px(img, 0, 0), [0.55, 0.58, 0.62], 'wall');
  assert.deepEqual(px(img, 2, 4), [0.16, 0.2, 0.24], 'floor');
  assert.deepEqual(px(img, 8, 2), [0.98, 0.8, 0.2], 'light crate at (4,1)');
  assert.deepEqual(px(img, 7, 7), [0.75, 0.28, 0.2], 'heavy block at (3,3)');
  for (const [x, y] of [[2, 2], [3, 2], [2, 3], [3, 3]]) assert.deepEqual(px(img, x, y), [0.15, 0.51, 0.57], 'agent at rest: dim all over');
  const north = W.renderImage(w, S([1, 1, 0, -1, 4, 1, 3, 3, 3, 5]), W.seeded(1), flat);
  assert.deepEqual(px(north, 2, 2), [0.25, 0.85, 0.95]); assert.deepEqual(px(north, 3, 2), [0.25, 0.85, 0.95]); assert.deepEqual(px(north, 2, 3), [0.15, 0.51, 0.57]);
  const south = W.renderImage(w, S([1, 1, 1, -1, 4, 1, 3, 3, 3, 5]), W.seeded(1), flat);
  assert.deepEqual(px(south, 2, 3), [0.25, 0.85, 0.95]); assert.deepEqual(px(south, 3, 3), [0.25, 0.85, 0.95]); assert.deepEqual(px(south, 2, 2), [0.15, 0.51, 0.57]);
  const west = W.renderImage(w, S([1, 1, 2, -1, 4, 1, 3, 3, 3, 5]), W.seeded(1), flat);
  assert.deepEqual(px(west, 2, 2), [0.25, 0.85, 0.95]); assert.deepEqual(px(west, 2, 3), [0.25, 0.85, 0.95]); assert.deepEqual(px(west, 3, 2), [0.15, 0.51, 0.57]);
  const east = W.renderImage(w, S([1, 1, 3, -1, 4, 1, 3, 3, 3, 5]), W.seeded(1), flat);
  assert.deepEqual(px(east, 3, 2), [0.25, 0.85, 0.95]); assert.deepEqual(px(east, 3, 3), [0.25, 0.85, 0.95]); assert.deepEqual(px(east, 2, 2), [0.15, 0.51, 0.57]);
  const hold = W.renderImage(w, S([1, 1, 4, 0, -1, -1, 3, 3, 3, 5]), W.seeded(1), flat);
  assert.deepEqual(px(hold, 3, 3), [0.98, 0.8, 0.2], 'a held crate in the corner'); assert.deepEqual(px(hold, 8, 2), [0.16, 0.2, 0.24], 'and gone from the floor');
  const lit = W.renderImage(w, s, W.seeded(1), { ...flat, bg: 0.1, gain: 2 });
  assert.deepEqual(px(lit, 2, 4), [0.52, 0.6, 0.68], 'floor level and gain'); assert.deepEqual(px(lit, 8, 2), [1, 1, 0.4], 'clipped at 1');
  const drift = W.renderImage(w, s, W.seeded(1), { ...flat, drift: { ...flat.drift, heavy: [0.05, -0.05, 0.1] } });
  assert.deepEqual(px(drift, 7, 7), [0.8, 0.23, 0.3]);
  const neg = W.renderImage(w, s, W.seeded(1), { ...flat, bg: -1 });
  assert.deepEqual(px(neg, 2, 4), [0, 0, 0], 'clipped at 0');
  const noisy = W.renderImage(w, s, W.seeded(2)), noisy2 = W.renderImage(w, s, W.seeded(2));
  assert.deepEqual(Array.from(noisy), Array.from(noisy2), 'a seed fixes the render');
  assert.ok(noisy.every((v) => v >= 0 && v <= 1));
  const n0 = W.renderImage(w, s, W.seeded(1), { ...flat, noise: 0.03 }); let dev = 0; for (let i = 0; i < img.length; i++) dev += (n0[i] - img[i]) ** 2;
  assert.ok(Math.sqrt(dev / img.length) > 0.015 && Math.sqrt(dev / img.length) < 0.04, 'sensor noise ≈ 0.03');
  const look = W.makeLook(W.seeded(9));
  assert.ok(look.gain >= 0.85 && look.gain <= 1.15 && Math.abs(look.bg) <= 0.08 && look.noise === 0.03);
  for (const k of ['floor', 'wall', 'light', 'heavy', 'agent']) assert.ok(look.drift[k].every((v) => Math.abs(v) <= 0.07));
  const looks = Array.from({ length: 300 }, (_, i) => W.makeLook(W.seeded(i + 1)));
  assert.ok(Math.min(...looks.map((l) => l.gain)) < 0.88 && Math.max(...looks.map((l) => l.gain)) > 1.12);
  assert.ok(Math.min(...looks.map((l) => l.bg)) < -0.07 && Math.max(...looks.map((l) => l.bg)) > 0.07);
  assert.ok(Math.max(...looks.map((l) => l.drift.agent[2])) > 0.06 && Math.min(...looks.map((l) => l.drift.agent[2])) < -0.06);
  assert.equal(digest(noisy), 'f37acfc9a58cf5b2', 'golden render');
});

test('the text view: every caption names its state exactly; phrasing varies; tokens and vocabulary', () => {
  const w = W.loadWorld('garden'), rng = W.seeded(21), V = W.vocabOf(w);
  assert.deepEqual(V.slice(0, 3), W.SPECIAL); assert.ok(V.includes('gardener') && V.includes('urn') && V.includes('10') && V.includes('ten'));
  assert.equal(new Set(V).size, V.length);
  const seen = new Set();
  for (let i = 0; i < 1500; i++) {
    const s = W.randomState(w, rng), ids = W.captionTokens(w, s, rng, V), text = W.decodeTokens(ids, V);
    assert.equal(ids.length, W.MAX_LEN); seen.add(text.split(' ').slice(0, 4).join(' '));
    assert.ok(W.sameState(w, W.parseCaption(w, text), s), text);
    assert.ok(text.split(' ').length < W.MAX_LEN);
  }
  assert.ok(seen.size > 10, 'openings vary: ' + seen.size);
  const s = S([0, 2, 3, 0, -1, -1, 5, 6, 2, 4]);
  const words = W.captionWords(w, s, W.seeded(1));
  assert.ok(words.includes('east') && (words.includes('carrying') || words.includes('holding')));
  const rest = W.captionWords(w, S([0, 2, 4, -1, 3, 3, 5, 6, 2, 4]), W.seeded(2)).join(' ');
  assert.ok(/at rest|standing still|not moving/.test(rest));
  assert.equal(W.decodeTokens(Int32Array.from([5, 6, W.EOS, 7]), V), `${V[5]} ${V[6]}`);
  assert.equal(W.decodeTokens(Int32Array.from([W.PAD, 5, 999]), V), V[5]);
  assert.equal(W.decodeTokens(null, V), ''); assert.equal(W.decodeTokens([1], null), '');
  const unk = W.captionTokens({ ...w, names: { agent: ['zork'], light: ['crate'], heavy: ['rock'] } }, s, W.seeded(3), V);
  assert.ok(Array.from(unk).includes(W.MASK), 'a word outside the vocabulary becomes [M]');
  assert.equal(W.captionTokens(w, s, W.seeded(3)).length, W.MAX_LEN, 'vocabulary defaults to the world\'s own');
  const caps = Array.from({ length: 200 }, (_, i) => W.decodeTokens(W.captionTokens(w, s, W.seeded(i + 100), V), V));
  assert.ok(caps.some((c) => /row \S+ column/.test(c)) && caps.some((c) => /column \S+ row/.test(c)), 'both orders');
  assert.ok(caps.some((c) => /row 3 /.test(c)) && caps.some((c) => /row three/.test(c)), 'digits and words');
  assert.ok(caps.some((c) => c.startsWith('the gardener')) && caps.some((c) => c.startsWith('a ')), 'clause order shuffled');
  assert.ok(caps.every((c) => c.split(' and ').length === 3));
});

test('parseCaption refuses what it cannot read; sameState treats identical boxes as interchangeable', () => {
  const w = W.loadWorld('warehouse');
  assert.equal(W.parseCaption(w, 'the robot is somewhere'), null);
  assert.equal(W.parseCaption(w, 'the robot is at row zero column 2'), null);
  assert.equal(W.parseCaption(w, 'the robot is at row 2 column 2 and a crate at row 1 column 1 and a crate at row 1 column 2 and a crate at row 3 column 3'), null, 'more crates than the world has');
  assert.equal(W.parseCaption(w, 'the robot is at row 2 column 2 carrying a crate and a crate at row 1 column 1 and a crate at row 4 column 4'), null);
  assert.equal(W.parseCaption(w, 'two row 3'), null, 'a place needs both its row and its column'); assert.equal(W.parseCaption(w, 'column 3 two'), null);
  assert.equal(W.parseCaption(null, 'x'), null); assert.equal(W.parseCaption(w, 5), null);
  const p = W.parseCaption(w, 'the robot is at row 2 column 3 heading west and a pallet at row 4 column 4');
  assert.deepEqual(Array.from(p.slice(0, 4)), [2, 1, 2, -1]); assert.deepEqual(Array.from(p.slice(6, 8)), [3, 3]); assert.deepEqual(Array.from(p.slice(8)), [-1, -1]);
  const a = S([1, 1, 4, -1, 2, 2, 5, 5, 3, 3]), b = S([1, 1, 4, -1, 3, 3, 5, 5, 2, 2]);
  assert.ok(W.sameState(w, a, b), 'two crates swapped');
  assert.ok(!W.sameState(w, a, S([1, 1, 4, -1, 2, 2, 5, 5, 3, 4])));
  assert.ok(!W.sameState(w, a, S([2, 1, 4, -1, 2, 2, 5, 5, 3, 3]))); assert.ok(!W.sameState(w, a, S([1, 2, 4, -1, 2, 2, 5, 5, 3, 3]))); assert.ok(!W.sameState(w, a, S([1, 1, 0, -1, 2, 2, 5, 5, 3, 3])));
  assert.ok(W.sameState(w, S([1, 1, 4, 0, -1, -1, 5, 5, 3, 3]), S([1, 1, 4, 2, 3, 3, 5, 5, -1, -1])), 'which crate it holds does not matter');
  assert.ok(!W.sameState(w, a, a.slice(0, 8))); assert.ok(!W.sameState(null, a, a)); assert.ok(!W.sameState(w, null, a)); assert.ok(!W.sameState(w, a, null));
});

test('goals, shortest walks and planning episodes', () => {
  const w = W.parseMap('######\n#A#..#\n#.#..#\n#...B#\n######');
  assert.equal(W.walkDistance(w, w.start, 1, 1), 0); assert.equal(W.walkDistance(w, w.start, 1, 3), 2);
  assert.equal(W.walkDistance(w, w.start, 3, 1), 6, 'round the wall'); assert.equal(W.walkDistance(w, w.start, 4, 3), -1, 'a box cell');
  assert.equal(W.walkDistance(w, w.start, 2, 1), -1, 'a wall'); assert.equal(W.walkDistance(w, w.start, 9, 9), -1); assert.equal(W.walkDistance(w, w.start, -1, 0), -1);
  const shut = W.parseMap('######\n#A#..#\n###..#\n#...B#\n######');
  assert.equal(W.walkDistance(shut, shut.start, 3, 1), -1, 'no way through');
  const g = W.goalState(S([1, 1, 2, 0, -1, -1]), 4, 2);
  assert.deepEqual(Array.from(g), [4, 2, 4, 0, -1, -1]);
  const h = W.loadWorld('rooms'), rng = W.seeded(31);
  for (let i = 0; i < 60; i++) {
    const e = W.episode(h, rng, 3, 9);
    assert.ok(e.dist >= 3 && e.dist <= 9); assert.equal(W.walkDistance(h, e.start, e.gx, e.gy), e.dist); assert.equal(e.start[2], 4);
    assert.ok(!h.walls[e.gy * h.W + e.gx]);
  }
  let calls = 0; const counted = () => { calls++; return rng(); };
  assert.equal(W.episode(W.parseMap('#####\n#A..#\n#...#\n#####'), counted, 5, 9), null, 'no goal that far: none');
  assert.equal(calls, 400 * (6 + 2), 'exactly 400 tries, each one random state (5 shuffle draws and a heading for this map) and one goal cell (2 draws)');
  const near = Array.from({ length: 40 }, () => W.episode(h, rng, 1, 1).dist); assert.ok(near.every((d) => d === 1));
  const dflt = Array.from({ length: 40 }, () => W.episode(h, rng).dist); assert.ok(dflt.every((d) => d >= 3 && d <= 9) && dflt.some((d) => d === 3) && dflt.some((d) => d >= 8));
});

test('hostile input never throws at the edge', () => {
  for (const f of [W.step, W.randomState, W.randomAction, W.chain, W.makeLook, W.renderImage, W.captionWords, W.captionTokens, W.goalState, W.walkDistance, W.episode, W.gauss, W.reseat]) {
    for (const args of [[], [null], [undefined, undefined, undefined], [{}, {}, {}], [1n, 2n], [{ get W() { throw new Error('x'); } }, null, null]]) assert.doesNotThrow(() => f(...args));
  }
  assert.ok(W.gauss(W.seeded(1)) !== 0);
  const g = Array.from({ length: 4000 }, (_, i) => W.gauss(W.seeded(i + 1))); const mu = g.reduce((a, b) => a + b, 0) / g.length, sd = Math.sqrt(g.reduce((a, b) => a + (b - mu) ** 2, 0) / g.length);
  assert.ok(Math.abs(mu) < 0.06 && Math.abs(sd - 1) < 0.06, `${mu} ${sd}`);
  let k = 0; const zeroFirst = () => (k++ === 0 ? 0 : 0.5); assert.ok(Number.isFinite(W.gauss(zeroFirst)), 'a zero draw is redrawn');
});

test('edges of an open map: column 0 and row 0 are inside; box 0 behaves like every other box', () => {
  const open = W.parseMap('c...\n.A..\n....\nc..B');
  assert.deepEqual(Array.from(open.mass), [1, 1, 2]);
  assert.deepEqual(Array.from(W.step(open, S([1, 0, 4, -1, 3, 3, 0, 3, 3, 0]), 2)), [0, 0, 2, -1, 3, 3, 0, 3, 3, 0].map((v, i) => (i === 4 ? 3 : v)), 'west into column 0');
  assert.deepEqual(Array.from(W.step(open, S([0, 1, 4, -1, 3, 3, 0, 3, 3, 0]), 0)), [0, 0, 0, -1, 3, 3, 0, 3, 3, 0], 'north into row 0');
  assert.deepEqual(Array.from(W.step(open, S([1, 1, 4, -1, 0, 0, 2, 2, 3, 3]), 0)), [1, 0, 0, -1, 0, 0, 2, 2, 3, 3], 'north into row 0 next to a crate in the corner');
  assert.deepEqual(Array.from(W.step(open, S([2, 1, 4, -1, 1, 1, 0, 3, 3, 3]), 2)), [1, 1, 2, -1, 0, 1, 0, 3, 3, 3], 'a crate slides into column 0');
  assert.deepEqual(Array.from(W.step(open, S([3, 1, 4, -1, 0, 1, 2, 1, 3, 3]), 2)), [2, 1, 2, -1, 0, 1, 1, 1, 3, 3], 'crate 1 slides up to crate 0 and stops');
  assert.deepEqual(Array.from(W.step(open, S([2, 1, 4, -1, 0, 1, 1, 1, 3, 3]), 2)), [2, 1, 4, -1, 0, 1, 1, 1, 3, 3], 'crate 1 against crate 0: blocked');
  assert.deepEqual(Array.from(W.step(open, S([3, 0, 4, -1, 0, 0, 2, 0, 3, 3]), 2)), [3, 0, 4, -1, 0, 0, 1, 0, 3, 3].map((v, i) => (i === 0 ? 2 : i === 2 ? 2 : v)), 'crate 1 slides until crate 0');
  const held = W.step(open, S([1, 1, 4, 0, -1, -1, 1, 0, 3, 3]), 4);
  assert.deepEqual(Array.from(held), [1, 1, 4, 0, -1, -1, 1, 0, 3, 3], 'holding crate 0, it grabs nothing more');
  const drop = W.step(open, S([1, 1, 4, 1, 1, 0, -1, -1, 3, 3]), 5);
  assert.deepEqual(Array.from(drop), [1, 1, 4, -1, 1, 0, 1, 2, 3, 3], 'north is crate 0: it drops south');
  const img = W.renderImage(open, S([1, 1, 4, -1, 0, 0, 0, 3, 3, 3]), W.seeded(1), { bg: 0, gain: 1, drift: { floor: [0, 0, 0], wall: [0, 0, 0], light: [0, 0, 0], heavy: [0, 0, 0], agent: [0, 0, 0] }, noise: 0 });
  assert.deepEqual(Array.from(img.slice(0, 3)).map((v) => +v.toFixed(3)), [0.98, 0.8, 0.2], 'a crate at column 0, row 0 is drawn');
  assert.equal(W.walkDistance(open, S([1, 1, 4, -1, 3, 0, 3, 1, 3, 3]), 0, 0), 2);
  const rng = W.seeded(41);
  for (let i = 0; i < 300; i++) { const s = W.randomState(open, rng), t = W.decodeTokens(W.captionTokens(open, s, rng), W.vocabOf(open)); assert.ok(W.sameState(open, W.parseCaption(open, t), s), t); }
  const corner = W.parseCaption(open, 'the robot is at row one column 1 and a crate at row 1 column 2 and a crate at column 4 row 4 and a boulder at row 3 column 3');
  assert.deepEqual(Array.from(corner), [0, 0, 4, -1, 1, 0, 3, 3, 2, 2]);
  const lead = W.parseCaption(open, 'row 2 column 3');
  assert.deepEqual(Array.from(lead), [-1, -1, 4, -1, 2, 1, -1, -1, -1, -1], 'a clause may start with its place');
  assert.deepEqual(Array.from(W.parseCaption(open, 'column 3 row 2')), Array.from(lead));
  assert.equal(W.parseMap('cccc\n.A..\n....\n....').mass.length, 4, 'four boxes is allowed');
  const ep = W.parseMap('######\n#A...#\n#c...#\n#....#\n######'), er = W.seeded(5);
  for (let i = 0; i < 200; i++) { const e = W.episode(ep, er, 1, 6); assert.ok(e); for (let b = 0; b < 1; b++) assert.ok(!(e.start[4] === e.gx && e.start[5] === e.gy), 'never a goal on a box'); }
});

test('the exploring policy keeps north going as often as any move; a grab or drop is never "kept"', () => {
  const rng = W.seeded(77), n = 4000;
  const north = Array.from({ length: n }, () => W.randomAction(rng, 0)).filter((a) => a === 0).length / n;
  const east = Array.from({ length: n }, () => W.randomAction(rng, 3)).filter((a) => a === 3).length / n;
  const grab = Array.from({ length: n }, () => W.randomAction(rng, 4)).filter((a) => a === 4).length / n;
  assert.ok(north > 0.52 && north < 0.6, 'north kept: ' + north); assert.ok(east > 0.52 && east < 0.6, 'east kept: ' + east); assert.ok(grab < 0.08, 'grab not kept: ' + grab);
  const w = W.loadWorld('warehouse'), heldIdx = new Set(); for (let i = 0; i < 400; i++) { const s = W.randomState(w, rng); if (s[3] >= 0) heldIdx.add(s[3]); }
  assert.deepEqual([...heldIdx].sort(), [0, 2], 'either light crate may be held');
});

test('golden streams: states, chains, captions and the noise draw, byte for byte', () => {
  const w = W.loadWorld('warehouse'), rng = W.seeded(2026);
  const states = Array.from({ length: 50 }, () => Array.from(W.randomState(w, rng))).flat();
  const c = W.chain(w, rng, 6), words = Array.from({ length: 20 }, () => W.captionWords(w, W.randomState(w, rng), rng).join(' ')).join('|');
  const flat = { bg: 0, gain: 1, drift: { floor: [0, 0, 0], wall: [0, 0, 0], light: [0, 0, 0], heavy: [0, 0, 0], agent: [0, 0, 0] }, noise: 0 };
  const r1 = W.seeded(9); W.renderImage(w, w.start, r1, flat); assert.equal(r1(), W.seeded(9)(), 'a noiseless render draws nothing');
  const r2 = W.seeded(9); W.renderImage(w, w.start, r2); const after = r2();
  assert.equal(digest([...states, ...c.actions, ...c.states.flatMap((s) => Array.from(s)), after]), '527bb8770242dd9c', 'golden');
  assert.equal(createHash('sha256').update(words).digest('hex').slice(0, 16), 'eda380f6c992d678', 'golden captions');
});

test('round 2 · rehouse: the agent kept exactly, every box on the floor put elsewhere at random, never on the agent', () => {
  const m = W.parseMap('######\n#Ac..#\n#....#\n#B...#\n#..c.#\n######'), R = W.seeded(9);
  let moved = 0;
  for (let i = 0; i < 300; i++) {
    const s = W.randomState(m, R), n = W.rehouse(m, s, R);
    assert.deepEqual(Array.from(n.slice(0, 4)), Array.from(s.slice(0, 4)), 'cell, heading and load kept');
    const cells = new Set();
    for (let b = 0; b < m.mass.length; b++) {
      if (b === s[3]) { assert.equal(n[4 + 2 * b], -1, 'a held box stays held'); continue; }
      const x = n[4 + 2 * b], y = n[5 + 2 * b];
      assert.ok(x >= 0 && !m.walls[y * m.W + x], 'on free floor'); assert.ok(!(x === s[0] && y === s[1]), 'never on the agent');
      assert.ok(!cells.has(`${x},${y}`), 'one box per cell'); cells.add(`${x},${y}`);
      if (x !== s[4 + 2 * b] || y !== s[5 + 2 * b]) moved++;
    }
  }
  assert.ok(moved > 500, 'the room really changes: ' + moved);
  const c = W.chain(m, W.seeded(2), 2, m.start, 'agent'), d = W.chain(m, W.seeded(2), 2, m.start);
  assert.deepEqual(Array.from(c.states[0].slice(0, 4)), Array.from(m.start.slice(0, 4)), 'chain from the same agent'); assert.notDeepEqual(Array.from(d.states[0].slice(0, 2)), Array.from(m.start.slice(0, 2)), 'reseat moves the agent');
  const st = m.start, keep = new Set([st[1] * m.W + st[0], ...m.mass.map((_, b) => st[5 + 2 * b] * m.W + st[4 + 2 * b])]);
  const tight = { ...m, walls: Uint8Array.from(m.walls, (w, i) => (keep.has(i) ? 0 : 1)) }, cellsOf = (s) => m.mass.map((_, b) => `${s[4 + 2 * b]},${s[5 + 2 * b]}`).sort().join('|');
  for (let i = 0; i < 5; i++) assert.equal(cellsOf(W.rehouse(tight, st, W.seeded(i))), cellsOf(st), 'no free floor but the boxes\' own: they only trade places');
});

test('round 2 · rehouse exactly: golden stream; a room with less free floor than boxes moves what fits and leaves the rest where they were', () => {
  const m = W.parseMap('######\n#Ac..#\n#....#\n#B...#\n#..c.#\n######'), R = W.seeded(31), out = [];
  for (let i = 0; i < 20; i++) { const s = W.randomState(m, R); out.push(Array.from(W.rehouse(m, s, R)), R()); }
  const c = W.chain(m, W.seeded(5), 3, m.start, 'agent');
  assert.equal(createHash('sha256').update(JSON.stringify([out, c.states.map((x) => Array.from(x)), c.actions])).digest('hex').slice(0, 16), 'd1e06dc325c0c801', 'golden: one full shuffle per rehouse, nothing more drawn');
  const st = m.start, tiny = { ...m, walls: Uint8Array.from(m.walls, (w, i) => (i === st[1] * m.W + st[0] || i === 2 * m.W + 2 ? 0 : 1)) };
  assert.deepEqual(Array.from(W.rehouse(tiny, st, W.seeded(3))), [1, 1, 4, -1, 2, 2, 1, 3, 3, 4], 'one free cell: the first box goes there, the other two stay put');
});

test('round 3 · shade: "~" is floor the camera cannot see a box in; the sentence still names it; everything else as before', () => {
  const sm = W.parseMap('######\n#A~c.#\n#~...#\n#B...#\n#....#\n######');
  assert.ok(!sm.error); assert.equal(sm.walls[8], 0, 'shade is not a wall'); assert.deepEqual(Array.from(sm.shade).map((v, i) => (v ? i : -1)).filter((i) => i >= 0), [8, 13]);
  assert.equal(m.shade.reduce((a, v) => a + v, 0), 0, 'a map without "~" has no shade'); assert.equal(m.shade.length, 36);
  assert.match(W.parseMap('####\n#Ax#\n#..#\n####').error, /use # \. ~ A c B/);
  assert.ok(!W.parseMap('#####\n#A~~#\n#~~~#\n#~.~#\n#####').error, 'shade counts as open floor (8 of the 9 open cells)'); assert.match(W.parseMap('####\n#Ac#\n#c~#\n####').error, /open floor/);
  // physics through shade: a crate slides across it, the agent walks into it
  const slid = W.step(sm, S([2, 1, W.REST, -1, 3, 1, 1, 3]), 3); assert.deepEqual(Array.from(slid), [3, 1, 3, -1, 4, 1, 1, 3], 'pushed from the shade, it slides to the wall');
  const into = W.step(sm, S([1, 3, W.REST, -1, 3, 1, 1, 4]), 0); assert.deepEqual(Array.from(into.slice(0, 2)), [1, 2]);
  // the camera: a box in shade is not drawn (the frame equals the frame of the room without it); the agent in shade is drawn
  const look = { bg: 0, gain: 1, drift: { floor: [0, 0, 0], wall: [0, 0, 0], light: [0, 0, 0], heavy: [0, 0, 0], agent: [0, 0, 0] }, noise: 0 };
  const r = W.seeded(1), px = (map, s) => Array.from(W.renderImage(map, S(s), r, look));
  const hidden = px(sm, [4, 4, W.REST, -1, 2, 1, 1, 3]), gone = px(sm, [4, 4, W.REST, -1, 1, 2, 1, 3]);
  assert.deepEqual(hidden, gone, 'a crate in one shaded cell or another: the camera sees the same picture');
  const open = px(sm, [4, 4, W.REST, -1, 3, 1, 1, 3]); assert.notDeepEqual(open, gone, 'out of the shade it is seen');
  const at = (img, x, y) => img.slice(((y * 2) * 12 + x * 2) * 3, ((y * 2) * 12 + x * 2) * 3 + 3).map((v) => +v.toFixed(4));
  assert.deepEqual(at(hidden, 2, 1), [0.1, 0.3, 0.16], 'the shade colour where the crate stands');
  assert.deepEqual(at(px(sm, [2, 1, W.REST, -1, 3, 1, 1, 3]), 2, 1), [0.15, 0.51, 0.57], 'the agent is drawn in shade');
  assert.deepEqual(at(open, 1, 2), [0.1, 0.3, 0.16], 'an empty shaded cell'); assert.deepEqual(at(open, 4, 4), [0.15, 0.51, 0.57]);
  const lit = { ...look, bg: 0.1, gain: 0.5, drift: { ...look.drift, floor: [0.02, -0.04, 0.06] } };
  assert.deepEqual(Array.from(W.renderImage(sm, S([4, 4, W.REST, -1, 2, 1, 1, 3]), r, lit).slice(((1 * 2) * 12 + 2 * 2) * 3, ((1 * 2) * 12 + 2 * 2) * 3 + 3)).map((v) => +v.toFixed(4)), [0.11, 0.18, 0.16], 'shade drifts and dims with the floor');
  assert.deepEqual(Array.from(W.renderImage({ ...sm, shade: undefined }, S([4, 4, W.REST, -1, 2, 1, 1, 3]), r, look)), open.length ? Array.from(W.renderImage(W.parseMap('######\n#A.c.#\n#....#\n#B...#\n#....#\n######'), S([4, 4, W.REST, -1, 2, 1, 1, 3]), r, look)) : null, 'a world with no shade array draws as plain floor');
  // the sentence still names the crate in shade, exactly
  const cap = W.captionWords(sm, S([4, 4, W.REST, -1, 2, 1, 1, 3]), W.seeded(3)).join(' ');
  assert.ok(W.sameState(sm, W.parseCaption(sm, cap), S([4, 4, W.REST, -1, 2, 1, 1, 3])), cap);
  const yard = W.loadWorld('yard'); assert.equal(yard.shade.reduce((a, v) => a + v, 0), 8); assert.deepEqual(yard.mass, [1, 1, 2, 1]);
});
