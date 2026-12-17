import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as C from '../src/claims.mjs';
import { costCase } from '../src/brochure.mjs';

const seed = (o = {}) => ({ seed: 1, w1: { trained: 0.02, copy: 0.08, random: 1, shuffled: 0.14 }, w2: { latent: { success: 16, n: 24 }, pixel: { success: 2, n: 24 } }, w4: { trained: { r1: 0.1, residual: 0.5 }, untrained: { residual: 0.9 }, chance: 1 / 300 }, ...o });
const run = (seeds, speed) => ({ seeds, speed });
const byId = (vs) => Object.fromEntries(vs.map((v) => [v.id, v]));

test('no run: every claim is pending, nothing passes or fails by default; no receipts', () => {
  for (const r of [null, undefined, {}, { seeds: [] }, { seeds: 'x' }, { seeds: [null] }, 5]) {
    const v = C.verdicts(r); assert.equal(v.length, 4);
    assert.ok(v.every((x) => x.pass === null && x.result === 'the run has not been made'));
    assert.deepEqual(C.receipts(r), []);
  }
  assert.deepEqual(C.CLAIMS.map((c) => c.id), ['W1', 'W2', 'W3', 'W4']);
  assert.deepEqual(C.BARS, { speedRatio: 10, chanceMultiple: 5 });
});

test('W1: below random AND below copy, every seed', () => {
  assert.equal(byId(C.verdicts(run([seed(), seed({ seed: 2 })]))).W1.pass, true);
  assert.equal(byId(C.verdicts(run([seed(), seed({ w1: { trained: 0.09, copy: 0.08, random: 1 } })]))).W1.pass, false, 'one seed above copy');
  assert.equal(byId(C.verdicts(run([seed({ w1: { trained: 0.08, copy: 0.08, random: 1 } })]))).W1.pass, false, 'equal to copy is not below it');
  assert.equal(byId(C.verdicts(run([seed({ w1: { trained: 0.5, copy: 0.8, random: 0.5 } })]))).W1.pass, false, 'equal to random is not below it');
  assert.equal(byId(C.verdicts(run([seed({ w1: { trained: 0.6, copy: 0.8, random: 0.5 } })]))).W1.pass, false);
  assert.equal(byId(C.verdicts(run([seed({ w1: { trained: 'x', copy: 0.8, random: 1 } })]))).W1.pass, false);
  assert.match(byId(C.verdicts(run([seed()]))).W1.result, /0\.020 vs copy 0\.080, random 1\.000/);
});

test('W2: latent beats pixel on goals reached, every seed', () => {
  assert.equal(byId(C.verdicts(run([seed()]))).W2.pass, true);
  assert.equal(byId(C.verdicts(run([seed(), seed({ w2: { latent: { success: 5, n: 24 }, pixel: { success: 5, n: 24 } } })]))).W2.pass, false, 'a tie is not a win');
  assert.equal(byId(C.verdicts(run([seed({ w2: { latent: { success: 3, n: 24 }, pixel: { success: 4, n: 24 } } })]))).W2.pass, false);
  assert.equal(byId(C.verdicts(run([seed({ w2: { latent: { success: 3, n: 0 }, pixel: { success: 0, n: 24 } } })]))).W2.pass, false, 'no episodes: no rate');
  assert.equal(byId(C.verdicts(run([seed({ w2: { latent: { success: 3, n: 24 }, pixel: { success: 0, n: 0 } } })]))).W2.pass, false);
  assert.match(byId(C.verdicts(run([seed()]))).W2.result, /66\.7% vs 8\.3%/);
});

test('W3: the in-browser timing receipt, ratio at least 10; pending without one', () => {
  assert.equal(byId(C.verdicts(run([seed()]))).W3.pass, null);
  assert.equal(byId(C.verdicts(run([seed()], { latentMs: 10, pixelMs: 100, backend: 'webgpu-rollout', plans: 9 }))).W3.pass, true, 'exactly 10× passes');
  assert.equal(byId(C.verdicts(run([seed()], { latentMs: 10, pixelMs: 99.9 }))).W3.pass, false);
  const s = C.speedClaim({ latentMs: 4, pixelMs: 80, backend: 'webgpu-rollout', plans: 9 });
  assert.equal(s.ratio, 20); assert.equal(s.result, '20.0× faster: 4.0 ms vs 80.0 ms per plan (webgpu-rollout, median of 9 plans each)');
  assert.match(C.speedClaim({ latentMs: 4, pixelMs: 80 }).result, /unknown backend, median of \? plans/);
  for (const bad of [null, {}, { latentMs: 0, pixelMs: 5 }, { latentMs: 5, pixelMs: 0 }, { latentMs: -1, pixelMs: 5 }, { latentMs: 'a', pixelMs: 5 }, { latentMs: 5, pixelMs: NaN }]) assert.deepEqual(C.speedClaim(bad), { pass: null, ratio: null, result: 'no in-browser measurement on file yet' });
});

test('W3 round 2: one reading per named browser, EVERY one must clear the bar; the receipt shows the slower', () => {
  const a = { browser: 'Chrome', latentMs: 20, pixelMs: 300, backend: 'webgpu-cem', plans: 9 }, b = { browser: 'Edge', latentMs: 25, pixelMs: 240, backend: 'webgpu-cem', plans: 9 };
  const both = C.speedClaim({ readings: [a, { ...b, pixelMs: 400 }] });
  assert.equal(both.pass, true); assert.equal(both.ratio, 15); assert.match(both.result, /^Chrome: 15\.0× faster.* · Edge: 16\.0× faster/);
  const one = C.speedClaim({ readings: [a, b] }); assert.equal(one.pass, false, 'one browser at 9.6× fails the claim'); assert.equal(one.ratio, 9.6);
  assert.deepEqual(C.speedClaim({ readings: [a, { browser: 'Edge' }] }), { pass: null, ratio: null, result: 'a named browser has no measurement on file yet' });
  assert.match(C.speedClaim({ readings: [{ latentMs: 1, pixelMs: 20 }] }).result, /^browser 1: 20\.0×/);
  assert.equal(C.speedClaim({ readings: [], latentMs: 1, pixelMs: 20 }).ratio, 20, 'no readings: the single receipt');
  const r = C.receipts(run([seed()], { readings: [a, b] })).find((x) => /Time per plan/.test(x.label));
  assert.equal(r.was, '240 ms'); assert.equal(r.now, '25.0 ms'); assert.match(r.label, /9\.6×, the slower of 2 browsers/);
  const r1 = C.receipts(run([seed()], a)).find((x) => /Time per plan/.test(x.label)); assert.equal(r1.was, '300 ms'); assert.doesNotMatch(r1.label, /slower/);
});

test('W4: R@1 at least 5× chance AND residual below untrained, every seed', () => {
  assert.equal(byId(C.verdicts(run([seed()]))).W4.pass, true);
  assert.equal(byId(C.verdicts(run([seed({ w4: { trained: { r1: 5 / 300, residual: 0.5 }, untrained: { residual: 0.9 }, chance: 1 / 300 } })]))).W4.pass, true, 'exactly 5× passes');
  assert.equal(byId(C.verdicts(run([seed({ w4: { trained: { r1: 4.9 / 300, residual: 0.5 }, untrained: { residual: 0.9 }, chance: 1 / 300 } })]))).W4.pass, false);
  assert.equal(byId(C.verdicts(run([seed({ w4: { trained: { r1: 0.5, residual: 0.9 }, untrained: { residual: 0.9 }, chance: 1 / 300 } })]))).W4.pass, false, 'equal residual is not lower');
  assert.equal(byId(C.verdicts(run([seed(), seed({ w4: { trained: { r1: null, residual: 0.1 }, untrained: { residual: 0.9 }, chance: 0.003 } })]))).W4.pass, false);
  assert.match(byId(C.verdicts(run([seed()]))).W4.result, /R@1 10\.0% \(chance 0\.3%\), residual 0\.500 vs untrained 0\.900/);
});

test('receipts: the means across seeds, the timing when there is one, each with its source', () => {
  const r = C.receipts(run([seed(), seed({ w1: { trained: 0.04, copy: 0.1, random: 1 }, w2: { latent: { success: 12, n: 24 }, pixel: { success: 0, n: 24 } }, w4: { trained: { r1: 0.2, residual: 0.5 }, untrained: { residual: 0.9 }, chance: 1 / 300 } })]));
  assert.equal(r.length, 3);
  assert.deepEqual(r[0], { was: '0.090', now: '0.030', label: 'Prediction error on held-out transitions: "nothing changes" → the trained predictor (mean of 2 seeds)', src: 'data/run.json' });
  assert.deepEqual([r[1].was, r[1].now], ['4.2%', '58.3%']); assert.deepEqual([r[2].was, r[2].now, r[2].src], ['0.3%', '15.0%', 'data/run.json']);
  const t = C.receipts(run([seed()], { latentMs: 5, pixelMs: 120 }));
  assert.equal(t.length, 4); assert.deepEqual(t[2], { was: '120 ms', now: '5.0 ms', label: 'Time per plan in the browser: pixel → latent (24.0×)', src: 'data/speed.json' });
  const broken = C.receipts(run([seed({ w1: null })])); assert.equal(broken[0].now, 'n/a');
  assert.equal(C.seeds({ seeds: [seed()] }).length, 1); assert.deepEqual(C.seeds({ get seeds() { throw new Error('x'); } }), []);
});

test('a malformed record fails the claim it breaks, never the page', () => {
  const v = byId(C.verdicts(run([{ seed: 1 }])));
  assert.equal(v.W1.pass, false); assert.equal(v.W2.pass, false); assert.equal(v.W4.pass, false); assert.equal(v.W3.pass, null);
  const hostile = { seed: 1, get w1() { throw new Error('x'); }, w2: null, w4: 5 };
  assert.doesNotThrow(() => C.verdicts(run([hostile]))); assert.doesNotThrow(() => C.receipts(run([hostile])));
  assert.equal(C.CLAIMS[0].bar, 'held-out prediction error below a random predictor AND below "nothing changes", in every seed');
});

test('the cost case: the buyer\'s own figures, nothing invented', () => {
  assert.deepEqual(costCase({ monthlySpend: 2000, plannerShare: 40, seats: 5 }), { annual: 9600, perSeat: 1920, kept: 14400 });
  assert.deepEqual(costCase({ monthlySpend: 0, plannerShare: 0, seats: 1 }), { annual: 0, perSeat: 0, kept: 0 });
  assert.deepEqual(costCase({ monthlySpend: 1e9, plannerShare: 100, seats: 1e6 }), { annual: 1.2e10, perSeat: 12000, kept: 0 });
  for (const bad of [null, {}, { monthlySpend: -1, plannerShare: 4, seats: 1 }, { monthlySpend: 1, plannerShare: 101, seats: 1 }, { monthlySpend: 1, plannerShare: -1, seats: 1 }, { monthlySpend: 1, plannerShare: 4, seats: 0 }, { monthlySpend: 1e9 + 1, plannerShare: 4, seats: 1 }, { monthlySpend: 1, plannerShare: 4, seats: 1e6 + 1 }, { monthlySpend: '5', plannerShare: 4, seats: 1 }, { monthlySpend: NaN, plannerShare: 4, seats: 1 }]) assert.equal(costCase(bad), null);
});

test('W2 counts a rate only over at least one episode', () => {
  const one = seed({ w2: { latent: { success: 1, n: 1 }, pixel: { success: 0, n: 1 } } });
  assert.equal(byId(C.verdicts(run([one]))).W2.pass, true, 'one episode is a rate');
  assert.equal(byId(C.verdicts(run([seed({ w2: { latent: { success: -16, n: -24 }, pixel: { success: 0, n: 24 } } })]))).W2.pass, false);
  assert.equal(byId(C.verdicts(run([seed({ w2: { latent: { success: 1, n: 0.5 }, pixel: { success: 0, n: 24 } } })]))).W2.pass, false);
});

test('round 2 · the speed receipt shows the slower browser; on a tie, the first named', () => {
  const a = { browser: 'Chrome', latentMs: 20, pixelMs: 300 }, b = { browser: 'Edge', latentMs: 10, pixelMs: 150 };
  const r = C.receipts(run([seed()], { readings: [a, b] })).find((x) => /Time per plan/.test(x.label));
  assert.equal(r.was, '300 ms', 'equal ratios: the first browser named is shown'); assert.equal(r.now, '20.0 ms');
});
