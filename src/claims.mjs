// claims.mjs — this build's four claims, each a verdict worked out from the recorded run and nothing else. A claim with no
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

export const BARS = { speedRatio: 10, chanceMultiple: 5 };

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

export const CLAIMS = [
  { id: 'W1', name: 'The latent predictor learns what actions do', bar: 'held-out prediction error below a random predictor AND below "nothing changes", in every seed', test: (run) => w1(seeds(run)) },
  { id: 'W2', name: 'Latent MPC reaches goals pixel MPC cannot', bar: 'more goals reached than pixel MPC on the same episodes, step budget and planner budget, in every seed', test: (run) => w2(seeds(run)) },
  { id: 'W3', name: 'Latent MPC plans at least 10× faster', bar: 'pixel ms per plan ÷ latent ms per plan ≥ 10, measured in the browser on one backend with the same planner budget', test: (run) => speedClaim(get(run, 'speed')) },
  { id: 'W4', name: 'One rotation still joins image and text', bar: 'after training on transitions: text→image exact-state retrieval ≥ 5× chance AND residual below the untrained encoders, in every seed', test: (run) => w4(seeds(run)) },
];

export function verdicts(run) {
  const whole = seeds(run).length > 0;
  return CLAIMS.map((c) => {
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
  return out;
}

export default { BARS, CLAIMS, seeds, verdicts, receipts, speedClaim };
