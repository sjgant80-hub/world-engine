// claims.mjs — this build's claims (four from round 1, two more from round 3), each a verdict worked out from the recorded run and nothing else. A claim with no
// run behind it is PENDING (pass: null): never passed, never failed, by default. The bars here are the bars in CLAIMS.md,
// written and sealed (SEAL.json) BEFORE the sealed run was made.
//
//   verdicts(run)   → [{ id, name, bar, pass, result }]
//   receipts(run)   → the page's receipts: [{ was, now, label, src }], or [] while nothing is measured
//   speedClaim(s)   → the W3 verdict for one in-browser speed receipt (the page re-measures it on the visitor's machine)
// Pure and total: anything that is not a run is pending, and nothing throws.
const get = (o, k) => { try { return o == null ? undefined : o[k]; } catch { return undefined; } };
const num = (x) => typeof x === 'number' && Number.isFinite(x);
const arr = (x) => (Array.isArray(x) ? x : []);
const pc = (x) => (num(x) ? `${(100 * x).toFixed(1)}%` : 'n/a');
const f3 = (x) => (num(x) ? x.toFixed(3) : 'n/a');

export const BARS = { speedRatio: 10, chanceMultiple: 5, boxR2: 0.15, agentR2: 0.3, r1Multiple: 2 };
// round 2's sealed text → image R@1 on its fresh primary (data/run.json of round 2, seeds 6101 / 6202 / 6303): W6's yardstick
export const ROUND2_R1 = [0.03, 0.05333333333333334, 0.03333333333333333];
const r2mean = ROUND2_R1.reduce((a, b) => a + b, 0) / ROUND2_R1.length;

// seeds(run) → the per-seed records, or [] when the run is not whole
export function seeds(run) {
  const s = arr(get(run, 'seeds'));
  return s.length >= 1 && s.every((r) => r && typeof r === 'object') ? s : [];
}
// every seed must pass; verdicts() calls a test only on a whole run (at least one seed), and get() never throws
const every = (ss, f) => ss.every((s) => f(s) === true);

// W1 — the latent predictor beats a RANDOM predictor (same form, untrained) and beats COPY ("nothing changes"), every seed
function w1(ss) {
  const ok = every(ss, (s) => { const e = get(s, 'w1'); return num(get(e, 'trained')) && get(e, 'trained') < get(e, 'random') && get(e, 'trained') < get(e, 'copy'); });
  const r = ss.map((s) => `${f3(get(get(s, 'w1'), 'trained'))} vs copy ${f3(get(get(s, 'w1'), 'copy'))}, random ${f3(get(get(s, 'w1'), 'random'))}`);
  return { pass: ok, result: `held-out prediction error per seed: ${r.join(' · ')}` };
}
// W2 — latent MPC reaches more goals than pixel MPC: same episodes, same step budget, same planner budget, every seed
function w2(ss) {
  const rate = (x) => (get(x, 'n') >= 1 ? get(x, 'success') / get(x, 'n') : NaN);
  const ok = every(ss, (s) => { const l = rate(get(get(s, 'w2'), 'latent')), p = rate(get(get(s, 'w2'), 'pixel')); return num(l) && num(p) && l > p; });
  const r = ss.map((s) => `${pc(rate(get(get(s, 'w2'), 'latent')))} vs ${pc(rate(get(get(s, 'w2'), 'pixel')))}`);
  return { pass: ok, result: `goals reached, latent vs pixel, per seed: ${r.join(' · ')}` };
}
// W3 — in the browser, on one backend, the same planner budget: pixel time per plan ÷ latent time per plan ≥ 10
// One receipt, or (round 2) a receipt with `readings`, one per browser named before the timing: then EVERY reading must clear the bar.
function oneSpeed(sp) {
  const l = get(sp, 'latentMs'), p = get(sp, 'pixelMs');
  if (!num(l) || !num(p) || l <= 0 || p <= 0) return { pass: null, ratio: null, result: 'no in-browser measurement on file yet' };
  const ratio = p / l;
  return { pass: ratio >= BARS.speedRatio, ratio, result: `${ratio.toFixed(1)}× faster: ${l.toFixed(1)} ms vs ${p.toFixed(1)} ms per plan (${get(sp, 'backend') || 'unknown backend'}, median of ${get(sp, 'plans') || '?'} plans each)` };
}
export function speedClaim(sp) {
  const rs = arr(get(sp, 'readings'));
  if (!rs.length) return oneSpeed(sp);
  const v = rs.map(oneSpeed);
  if (v.some((x) => x.pass === null)) return { pass: null, ratio: null, result: 'a named browser has no measurement on file yet' };
  return { pass: v.every((x) => x.pass), ratio: Math.min(...v.map((x) => x.ratio)), result: v.map((x, i) => `${get(rs[i], 'browser') || `browser ${i + 1}`}: ${x.result}`).join(' · ') };
}
// W4 — one rotation still joins the image and text world models after training on transitions, every seed: text→image
// exact-state retrieval at least 5× chance, and a lower residual than the same encoders untrained
function w4(ss) {
  const ok = every(ss, (s) => { const w = get(s, 'w4'), t = get(w, 'trained'), u = get(w, 'untrained'); return num(get(t, 'r1')) && get(t, 'r1') >= BARS.chanceMultiple * get(w, 'chance') && get(t, 'residual') < get(u, 'residual'); });
  const r = ss.map((s) => { const w = get(s, 'w4'); return `R@1 ${pc(get(get(w, 'trained'), 'r1'))} (chance ${pc(get(w, 'chance'))}), residual ${f3(get(get(w, 'trained'), 'residual'))} vs untrained ${f3(get(get(w, 'untrained'), 'residual'))}`; });
  return { pass: ok, result: r.join(' · ') };
}

// W5 (round 3, the ledger's red) — BOTH world models carry the box layout AND still the agent, every seed. Each is read out
// linearly (ridge, fitted on the validation states, R² on the test states) in its two natural forms, and the better counts: which
// cells are full (for the image, the cells it can see: shade hides a box from the camera) or the coordinates (each box's column and
// row, sorted per kind; the agent's column and row)
const best = (...xs) => { const v = xs.filter(num); return v.length ? Math.max(...v) : NaN; };
function carried(c, kind) {
  const e = get(c, kind);
  return { boxes: best(kind === 'image' ? (num(get(e, 'seen')) ? get(e, 'seen') : get(e, 'boxes')) : get(e, 'boxes'), get(e, 'boxXY')), agent: best(get(e, 'agent'), get(e, 'agentXY')) };
}
function w5(ss) {
  const one = (s) => { const c = get(get(s, 'w4'), 'carries'); return ['image', 'text'].map((k) => carried(c, k)); };
  const ok = every(ss, (s) => one(s).every((x) => num(x.boxes) && x.boxes >= BARS.boxR2 && num(x.agent) && x.agent >= BARS.agentR2));
  const r = ss.map((s) => { const [i, t] = one(s); return `image boxes ${f3(i.boxes)}, agent ${f3(i.agent)}; text boxes ${f3(t.boxes)}, agent ${f3(t.agent)}`; });
  return { pass: ok, result: `R² per seed: ${r.join(' · ')}` };
}
// W6 (round 3) — with the box layout carried, one rotation finds the exact state more often: text→image R@1 at least twice round
// 2's mean (round 2's sealed fresh primary), every seed
function w6(ss) {
  const bar = BARS.r1Multiple * r2mean, ok = every(ss, (s) => { const r1 = get(get(get(s, 'w4'), 'trained'), 'r1'); return num(r1) && r1 >= bar; });
  return { pass: ok, result: `R@1 per seed ${ss.map((s) => pc(get(get(get(s, 'w4'), 'trained'), 'r1'))).join(' · ')} against a bar of ${pc(bar)} (twice round 2's ${pc(r2mean)})` };
}

export const CLAIMS = [
  { id: 'W1', name: 'The latent predictor learns what actions do', bar: 'held-out prediction error below a random predictor AND below "nothing changes", in every seed', test: (run) => w1(seeds(run)) },
  { id: 'W2', name: 'Latent MPC reaches goals pixel MPC cannot', bar: 'more goals reached than pixel MPC on the same episodes, step budget and planner budget, in every seed', test: (run) => w2(seeds(run)) },
  { id: 'W3', name: 'Latent MPC plans at least 10× faster', bar: 'pixel ms per plan ÷ latent ms per plan ≥ 10, measured in the browser on one backend with the same planner budget', test: (run) => speedClaim(get(run, 'speed')) },
  { id: 'W4', name: 'One rotation still joins image and text', bar: 'after training on transitions: text→image exact-state retrieval ≥ 5× chance AND residual below the untrained encoders, in every seed', test: (run) => w4(seeds(run)) },
  { id: 'W5', from: 3, name: 'Both world models carry the box layout, and still the agent', bar: 'linear read-out R² of the box layout ≥ 0.15 AND of the agent ≥ 0.3, in the image AND the text model, in every seed', test: (run) => w5(seeds(run)) },
  { id: 'W6', from: 3, name: 'One rotation finds the exact state twice as often as round 2', bar: 'text→image R@1 ≥ twice round 2\'s mean (7.8%), in every seed', test: (run) => w6(seeds(run)) },
];
// the round a run was sealed in (round 1's record names none); a claim registered in a later round is not asked of it
export function roundOf(run) { const r = get(get(run, 'config'), 'round'); return Number.isInteger(r) && r >= 1 ? r : 1; }

export function verdicts(run) {
  const whole = seeds(run).length > 0, round = roundOf(run);
  return CLAIMS.filter((c) => !(c.from > round)).map((c) => {
    let r = { pass: null, result: 'the run has not been made' };
    if (whole) { try { r = c.test(run); } catch { r = { pass: false, result: 'the run record is malformed' }; } }
    return { id: c.id, name: c.name, bar: c.bar, pass: r.pass, result: r.result };
  });
}

const mean = (xs) => { const v = xs.filter(num); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN; };
export function receipts(run) {
  const ss = seeds(run);
  if (!ss.length) return [];
  const m = (f) => mean(ss.map((s) => { try { return f(s); } catch { return NaN; } }));
  const out = [
    { was: f3(m((s) => s.w1.copy)), now: f3(m((s) => s.w1.trained)), label: `Prediction error on held-out transitions: "nothing changes" → the trained predictor (mean of ${ss.length} seeds)`, src: 'data/run.json' },
    { was: pc(m((s) => s.w2.pixel.success / s.w2.pixel.n)), now: pc(m((s) => s.w2.latent.success / s.w2.latent.n)), label: 'Goals reached: pixel MPC → latent MPC, same episodes and budget', src: 'data/run.json' },
  ];
  const sp = speedClaim(get(run, 'speed'));
  const slow = arr(get(run.speed, 'readings')).reduce((w, r) => (w === null || get(r, 'pixelMs') / get(r, 'latentMs') < get(w, 'pixelMs') / get(w, 'latentMs') ? r : w), null) || run.speed;
  if (sp.ratio !== null) out.push({ was: `${get(slow, 'pixelMs').toFixed(0)} ms`, now: `${get(slow, 'latentMs').toFixed(1)} ms`, label: `Time per plan in the browser: pixel → latent (${sp.ratio.toFixed(1)}×${slow !== run.speed ? `, the slower of ${arr(get(run.speed, 'readings')).length} browsers` : ''})`, src: 'data/speed.json' });
  out.push({ was: pc(m((s) => s.w4.chance)), now: pc(m((s) => s.w4.trained.r1)), label: 'Text → image, the exact state, through ONE rotation: chance → found', src: 'data/run.json' });
  if (roundOf(run) >= 3) out.push({ was: f3(m((s) => carried(s.w4.carries, 'image').boxes)), now: f3(m((s) => carried(s.w4.carries, 'text').boxes)), label: 'Box layout carried (linear R²): image → text model (round 2: below 0 in both)', src: 'data/run.json' });
  return out;
}

export default { BARS, ROUND2_R1, CLAIMS, seeds, verdicts, receipts, speedClaim, roundOf };
