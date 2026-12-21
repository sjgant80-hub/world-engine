// app.js — the product. The kernels above it (world, nn, jepa, predictor, planner, claims) are this build's gated code,
// inlined byte for byte; this file only wires them to the page. Every number it writes is worked out here, in your tab.
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
// every record and model is optional to the page: a fetch that has not answered in 8 s (or 30 s for a model) counts as missing
const getJSON = async (p, ms = 8000) => {
  const ctl = typeof AbortController === 'function' ? new AbortController() : null, t = ctl ? setTimeout(() => ctl.abort(), ms) : null;
  try { const r = await fetch(p, ctl ? { signal: ctl.signal } : undefined); return r.ok ? await r.json() : null; } catch { return null; } finally { if (t) clearTimeout(t); }
};
const SEALING = '<span class="tag gd">sealing now</span>';
const live = typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
const median = (xs) => { const v = xs.filter(Number.isFinite).sort((a, b) => a - b); return v.length ? v[Math.floor(v.length / 2)] : NaN; };
const S = { gates: null, run: null, verdicts: [], crystal: null, worldKey: 'yard', m: null, s: null, goal: null, model: null, pixel: null, probe: null,
  be: null, gpu: null, roll: null, rollPix: null, busy: false, stop: false, trail: [], trail2: [], futures: [], futuresN: 0, speed: null, trainedSteps: 0, origin: '' };
const PLAN = PLANNER.PLAN;

// ---- the result: receipts, claims, crystal ----------------------------------------------------------------------------------
function render() {
  S.verdicts = CLAIMS.verdicts(S.run);
  const rc = CLAIMS.receipts(S.run), g = S.gates;
  // the box-layout receipt, round 2 → round 3: round 2's sealed features read out the same way (data/round-2/carries-r3-readout.json)
  const bx = rc.find((r) => /^Box layout carried/.test(r.label)), rr2 = S.r2readout && Array.isArray(S.r2readout.seeds) ? S.r2readout.seeds : [];
  if (bx && rr2.length) {
    const mx = (...xs) => Math.max(...xs.filter(Number.isFinite)), avg = (f) => rr2.reduce((a, r) => a + f(r), 0) / rr2.length, f2 = (x) => (Number.isFinite(x) ? x.toFixed(2) : '–');
    Object.assign(bx, { was: `${f2(avg((r) => mx(r.image.boxes, r.image.boxXY)))} / ${f2(avg((r) => mx(r.text.boxes, r.text.boxXY)))}`, now: `${f2(Number(bx.was))} / ${f2(Number(bx.now))}`, label: 'Where the boxes are, read out of the image / text model (linear R², mean of 3 seeds): round 2 → round 3', src: 'data/run.json' });
  }
  if (g && g.clean) rc.push({ was: `${g.total}`, now: `${g.killed}`, label: `Planted bugs caught by the mutation gate, of ${g.total}, across ${Object.keys(g.files).length} files: 0 survived, ${g.total - g.killed} reviewed as equivalent, each with its written reason`, src: 'data/gates.json' });
  $('receipts').innerHTML = rc.length ? rc.map((r) => `<div class="stat reveal"><div class="n"><span class="was">${esc(r.was)}</span><span class="arrow">→</span><span class="now">${esc(r.now)}</span></div><div class="lab">${esc(r.label)}</div><a class="src" href="${esc(r.src)}">receipt: ${esc(r.src)} ↗</a></div>`).join('')
    : `<div class="stat reveal"><div class="n"><span class="wait">—</span></div><div class="lab">The sealed run. ${SEALING}</div></div>`;
  const prev = (run, tag) => (id) => { const v = run ? CLAIMS.verdicts(run).find((x) => x.id === id) : null; return v ? `<span class="r1${v.pass === false ? ' bad' : ''}">${tag}: ${v.pass === true ? 'pass' : v.pass === false ? 'FAIL, kept' : 'pending'} · ${esc(v.result)}</span>` : ''; };
  const was2 = prev(S.r2, 'round 2'), was1 = prev(S.r1, 'round 1');
  $('claimStack').innerHTML = S.verdicts.map((v) => `<div class="srow ${v.pass === false ? 'red' : v.pass === null ? 'gold' : ''}"><div class="d">${v.id}</div><div class="nm"><b>${esc(v.name)}</b><span>round 3: ${esc(v.result)}</span>${was2(v.id)}${was1(v.id)}<span>bar: ${esc(v.bar)}</span>${v.pass === true ? '<span class="tag cy">pass</span>' : v.pass === false ? '<span class="tag rd">fail · kept</span>' : SEALING}</div></div>`).join('');
  const pc = (a, b) => (b > 0 ? `${a}/${b}` : '–'), f4 = (x) => (Number.isFinite(x) ? x.toFixed(4) : '–'), p1 = (x) => (Number.isFinite(x) ? `${(100 * x).toFixed(1)}%` : '–'), r2 = (x) => (Number.isFinite(x) ? x.toFixed(2) : '–');
  // what a model carries, as W5 reads it: the better of its two linear read-outs (filled cells, for the image the cells it can see; or coordinates)
  const best = (...xs) => { const v = xs.filter(Number.isFinite); return v.length ? Math.max(...v) : NaN; };
  const boxesOf = (c, k) => (c && c[k] ? best(k === 'image' && Number.isFinite(c[k].seen) ? c[k].seen : c[k].boxes, c[k].boxXY) : NaN), agentOf = (c, k) => (c && c[k] ? best(c[k].agent, c[k].agentXY) : NaN);
  const carries = (s) => { const c = s.w4 && s.w4.carries; return c ? `${r2(boxesOf(c, 'image'))} · ${r2(agentOf(c, 'image'))} | ${r2(boxesOf(c, 'text'))} · ${r2(agentOf(c, 'text'))}` : '–'; };
  const table = (run, title) => { const ss = CLAIMS.seeds(run), has = ss.some((s) => s.w4 && s.w4.carries); return ss.length ? `<p><b>${title}</b> · map: ${esc(run.config && run.config.world)} · ${CLAIMS.verdicts(run).filter((v) => v.id !== 'W3').map((v) => `${v.id} ${v.pass === true ? 'pass' : v.pass === false ? 'FAIL' : '–'}`).join(' · ')}</p><table class="t"><tr><th>seed</th><th>W1 error: trained · copy · random · shuffled</th><th>W2 goals: latent · pixel · random walk</th><th>W4 R@1 · chance · residual (untrained)</th>${has ? '<th>carries, R²: image boxes · agent | text boxes · agent</th>' : ''}</tr>${ss.map((s) => `<tr><td>${esc(s.seed)}</td><td>${f4(s.w1.trained)} · ${f4(s.w1.copy)} · ${f4(s.w1.random)} · ${f4(s.w1.shuffled)}</td><td>${pc(s.w2.latent.success, s.w2.latent.n)} · ${s.w2.pixel ? pc(s.w2.pixel.success, s.w2.pixel.n) : '–'} · ${s.w2.randomWalk ? pc(s.w2.randomWalk.success, s.w2.randomWalk.n) : '–'}</td><td>${p1(s.w4.trained.r1)} · ${p1(s.w4.chance)} · ${f4(s.w4.trained.residual)} (${f4(s.w4.untrained.residual)})</td>${has ? `<td>${carries(s)}</td>` : ''}</tr>`).join('')}</table>` : ''; };
  const t3 = table(S.run, 'Round 3 · the fresh primary, the verdict'), ta = table(S.arm, 'Round 3 · the ablation arm: round 2\'s design on the same fresh world, seeds and salts (reported, no bar)'), tf = table(S.frozen, 'Round 3 · the frozen comparable: round 2\'s garden set with round 3\'s design (reported, not the verdict)');
  const t2 = table(S.r2, 'Round 2 · as it was run (seal a552e4450607)'), t1 = table(S.r1, 'Round 1 · as it was run (seal e316f515dfae)');
  $('sealedTable').innerHTML = (t3 || `<p><b>Round 3 · the fresh primary</b> ${SEALING}</p>`) + ta + tf + t2 + t1;
  const seedsOf = (run) => CLAIMS.seeds(run).map((s) => (s.w4 && s.w4.carries) || null);
  const listOf = (run, f) => seedsOf(run).map((c) => r2(f(c))).join(' / '), r1s = (run) => CLAIMS.seeds(run).map((s) => p1(s.w4.trained.r1)).join(' / ');
  const v5 = S.verdicts.find((v) => v.id === 'W5'), v6 = S.verdicts.find((v) => v.id === 'W6'), fz = S.frozen ? CLAIMS.verdicts(S.frozen).find((v) => v.id === 'W5') : null, rd2 = S.r2readout ? S.r2readout.seeds : [];
  $('w4why').innerHTML = CLAIMS.seeds(S.run).length ? `<b>The box layout, round 2 to round 3, measured.</b> Round 2 passed W4, but neither model carried where the boxes are: read out linearly, the better of two forms (filled cells, or coordinates) stayed at R² ${rd2.map((r) => r2(best(r.image.boxes, r.image.boxXY))).join(' / ')} for the image and ${rd2.map((r) => r2(best(r.text.boxes, r.text.boxXY))).join(' / ')} for the text. Round 3's development (on the warehouse maps only) found the cause in the batches, not in the world: SIGReg spreads the latent only by what differs inside a batch, so batches grouped by room made the encoder carry the agent and batches of fresh rooms the boxes, never both; a richer world with shade changed nothing on its own. Round 3 gives each model <b>twin encoders</b>: an agent encoder spread over room-grouped stretches and a room encoder spread over fresh rooms. Sealed, on the fresh yard (shade, four boxes): the image carries the boxes it can see at ${listOf(S.run, (c) => boxesOf(c, 'image'))}, the text at ${listOf(S.run, (c) => boxesOf(c, 'text'))}, the agent at ${listOf(S.run, (c) => agentOf(c, 'image'))} and ${listOf(S.run, (c) => agentOf(c, 'text'))}: <b class="${v5 && v5.pass ? 'pass' : 'bad'}">${v5 && v5.pass ? 'W5 passes' : 'W5 is red'}</b>${v5 && !v5.pass ? ', two of six readings under the 0.15 bar (the text in seed 7101, the image in seed 7303)' : ''}. On round 2's own sealed set with round 3's design, <b class="${fz && fz.pass ? 'pass' : 'bad'}">W5 ${fz && fz.pass ? 'passes in every seed' : 'is red'}</b> (image ${listOf(S.frozen, (c) => boxesOf(c, 'image'))}, text ${listOf(S.frozen, (c) => boxesOf(c, 'text'))}). Round 2's design on the yard (the ablation arm, which is also the richer world alone): image boxes ${listOf(S.arm, (c) => boxesOf(c, 'image'))}, and in one seed it carried the boxes and lost the agent: 1 goal of 40. <b class="bad">Still open, the next round's named causes:</b> W6, R@1 ${r1s(S.run)} against 7.8%: the image carries the boxes as filled cells (coordinates ${listOf(S.run, (c) => c && c.image.boxXY)}), the text as coordinates (cells ${listOf(S.run, (c) => c && c.text.boxes)}), so one rotation cannot join the two room halves; and on four boxes under shade the room encoder's grip is uneven from seed to seed.`
    : 'The box-layout breakdown appears here once the sealed run is on file.';
  const sp = S.run && S.run.speed, rd = sp && Array.isArray(sp.readings) ? sp.readings : [], sp2 = S.r2 && S.r2.speed && Array.isArray(S.r2.speed.readings) ? S.r2.speed.readings : [];
  const reading = (r) => `${esc(r.browser)} ${(r.pixelMs / r.latentMs).toFixed(1)}× (latent ${r.latentMs.toFixed(1)} ms, pixel ${r.pixelMs.toFixed(1)} ms per plan; its empty GPU round-trip ${Number.isFinite(r.floorMs) ? r.floorMs.toFixed(1) : '–'} ms)`;
  $('w3why').innerHTML = `<b>W3, round 3.</b> ${rd.length ? `Timed on the live page by its own control, the yard model, in Google Chrome (a fresh, throwaway profile, headless): ${rd.map(reading).join(' · ')}.` : `The yard model's timing is on its way. ${SEALING}`} The whole planner runs on the GPU, every CEM round in one submission, one readback per plan, checked round by round against the gated CPU kernel before it is used. Round 3's twin encoders read the observation once per plan; the imagined steps are round 2's. Round 2: ${sp2.map(reading).join(' · ') || '–'}. Round 1: 2.5×, three readbacks a plan. Where a browser's own round-trip F is large, a plan pays it once, so there the ratio is (pixel + F) ÷ (latent + F): time both planners on your own machine above, and the page shows your F.`;
  const n = (p) => S.verdicts.filter((v) => v.pass === p).length;
  $('facet').innerHTML = S.run ? `Round 3: ${n(true)} claims passed · ${n(false)} failed and kept · ${n(null)} sealing · point at a face` : 'Round 3 sealing now · the gold faces are its claims';
  if (S.crystal) S.crystal.setFaces(Array.from({ length: 32 }, (_, i) => { const v = S.verdicts[i % Math.max(1, S.verdicts.length)]; return !v ? 0 : v.pass === true ? 1 : v.pass === false ? 3 : 2; }));
}
function rejudge() {
  const again = CLAIMS.verdicts(S.run);
  const line = (vs) => vs.map((v) => `${v.id} ${v.pass === true ? 'pass' : v.pass === false ? 'FAIL' : 'sealing'}`).join(' · ');
  $('rejudgeOut').innerHTML = S.run ? `<span class="pass">Judged again here.</span> Round 3: ${line(again)}${S.r2 ? ` · round 2: ${line(CLAIMS.verdicts(S.r2))}` : ''}${S.r1 ? ` · round 1: ${line(CLAIMS.verdicts(S.r1))}` : ''}` : `There is no recorded round-3 run yet: every round-3 claim is pending.${S.r2 ? ` Round 2, judged again here: ${line(CLAIMS.verdicts(S.r2))}` : ''}`;
}

// ---- drawing the world ---------------------------------------------------------------------------------------------------
const COL = { floor: '#0b1a24', shade: '#123b24', wall: '#5a6470', light: '#f9cc33', heavy: '#c0472f', agent: '#49e8c8', goal: '#ffcf6a', grid: 'rgba(255,255,255,.04)' };
function draw() {
  const cv = $('world'); if (!cv || !cv.getContext || !S.m) return;
  const g = cv.getContext('2d'), m = S.m, W = cv.width, cell = W / Math.max(m.W, m.H), ox = (W - cell * m.W) / 2, oy = (cv.height - cell * m.H) / 2;
  const cx = (x) => ox + (x + 0.5) * cell, cy = (y) => oy + (y + 0.5) * cell;
  g.fillStyle = '#02070c'; g.fillRect(0, 0, W, cv.height);
  const shade = (x, y) => !!(m.shade && m.shade[y * m.W + x]);
  for (let y = 0; y < m.H; y++) for (let x = 0; x < m.W; x++) { g.fillStyle = m.walls[y * m.W + x] ? COL.wall : shade(x, y) ? COL.shade : COL.floor; g.fillRect(ox + x * cell + 1, oy + y * cell + 1, cell - 2, cell - 2); }
  // imagined futures: where the agent ends up in each imagined rollout, read out of the latent by the drawing probe
  for (const f of S.futures) { g.strokeStyle = f.best ? 'rgba(255,207,106,.95)' : 'rgba(255,207,106,.28)'; g.lineWidth = f.best ? 3 : 1.5; g.beginPath(); f.pts.forEach(([x, y], i) => (i ? g.lineTo(cx(x), cy(y)) : g.moveTo(cx(x), cy(y)))); g.stroke(); }
  const trail = (pts, col) => { if (pts.length < 2) return; g.strokeStyle = col; g.lineWidth = 4; g.lineCap = 'round'; g.beginPath(); pts.forEach(([x, y], i) => (i ? g.lineTo(cx(x), cy(y)) : g.moveTo(cx(x), cy(y)))); g.stroke(); };
  trail(S.trail2, 'rgba(255,107,107,.55)'); trail(S.trail, 'rgba(73,232,200,.6)');
  if (S.goal) { g.strokeStyle = COL.goal; g.lineWidth = 3; g.beginPath(); g.arc(cx(S.goal[0]), cy(S.goal[1]), cell * 0.36, 0, 7); g.stroke(); }
  const s = S.s;
  for (let b = 0; b < m.mass.length; b++) { const x = s[4 + 2 * b], y = s[5 + 2 * b]; if (x < 0) continue; g.fillStyle = m.mass[b] >= 2 ? COL.heavy : COL.light; const p = m.mass[b] >= 2 ? 0.12 : 0.2; g.globalAlpha = shade(x, y) ? 0.35 : 1; g.fillRect(ox + (x + p) * cell, oy + (y + p) * cell, cell * (1 - 2 * p), cell * (1 - 2 * p)); g.globalAlpha = 1; if (shade(x, y)) { g.strokeStyle = m.mass[b] >= 2 ? COL.heavy : COL.light; g.setLineDash([3, 3]); g.lineWidth = 1.5; g.strokeRect(ox + (x + p) * cell, oy + (y + p) * cell, cell * (1 - 2 * p), cell * (1 - 2 * p)); g.setLineDash([]); } }
  g.fillStyle = COL.agent; g.beginPath(); g.arc(cx(s[0]), cy(s[1]), cell * 0.3, 0, 7); g.fill();
  if (s[2] < 4) { const d = [[0, -1], [0, 1], [-1, 0], [1, 0]][s[2]]; g.strokeStyle = '#02070c'; g.lineWidth = 3; g.beginPath(); g.moveTo(cx(s[0]), cy(s[1])); g.lineTo(cx(s[0]) + d[0] * cell * 0.28, cy(s[1]) + d[1] * cell * 0.28); g.stroke(); }
  if (s[3] >= 0) { g.fillStyle = COL.light; g.fillRect(cx(s[0]) - cell * 0.1, cy(s[1]) - cell * 0.1, cell * 0.2, cell * 0.2); }
}
function cellAt(ev) {
  const cv = $('world'), r = cv.getBoundingClientRect(), m = S.m, cell = cv.width / Math.max(m.W, m.H), ox = (cv.width - cell * m.W) / 2, oy = (cv.height - cell * m.H) / 2;
  const x = Math.floor(((ev.clientX - r.left) * cv.width / r.width - ox) / cell), y = Math.floor(((ev.clientY - r.top) * cv.height / r.height - oy) / cell);
  return x >= 0 && y >= 0 && x < m.W && y < m.H ? [x, y] : null;
}

// ---- the world -----------------------------------------------------------------------------------------------------------
const count = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
function setWorld(m, key, note) {
  if (S.busy) S.stop = true;
  S.m = m; S.worldKey = key; S.s = Int16Array.from(m.start); S.goal = null; S.trail = []; S.trail2 = []; S.futures = [];
  S.model = null; S.pixel = null; S.probe = null; S.roll = null; S.rollPix = null; S.origin = '';
  $('hudModel').textContent = 'none';
  $('worldOut').innerHTML = note || `${m.W}×${m.H} cells · ${count(m.mass.filter((w) => w < 2).length, 'light crate')} · ${count(m.mass.filter((w) => w >= 2).length, 'heavy block')} · the agent is a ${esc(m.names.agent[0])}`;
  draw();
}
function pickWorld() {
  const v = $('worldPick').value;
  $('ownBox').classList.toggle('on', v === 'own');
  if (v === 'own') { $('worldOut').textContent = 'Draw your map and name your things, then press "Use my world".'; return; }
  setWorld(WORLD.loadWorld(v), v);
  if (live) loadSealed();
}
function useMap() {
  const m = WORLD.parseMap($('mapText').value, WORLD.parseNames($('namesText').value));
  if (!m || m.error) { $('worldOut').innerHTML = `<span class="bad">${esc(m ? m.error : 'that map could not be read')}</span>`; return; }
  setWorld(m, 'own', `Your world: ${m.W}×${m.H} cells, ${m.mass.length} boxes. Now train its world model (step 2): it has never seen this world.`);
}
async function mapFile(ev) {
  const f = ev.target.files && ev.target.files[0]; if (!f) return;
  $('mapText').value = (await f.text()).slice(0, 2000); $('worldPick').value = 'own'; $('ownBox').classList.add('on'); useMap();
}

// ---- the engine: WebGPU when the tab has it, the same gated kernels on the CPU otherwise ------------------------------------
async function engine() {
  if (S.be) return S.be;
  let gpu = null;
  // a graphics stack that never answers must not hang the page: WebGPU gets 4 s to start, then the CPU kernels take over
  try { gpu = typeof makeGpuBackend === 'function' ? await within(makeGpuBackend(), 4000) : null; } catch { gpu = null; }
  if (gpu) { const raw = gpu.gemm; gpu.gemm = async (...a) => { try { return await within(raw(...a), 8000); } catch (e) { const f = new Error('the graphics chip stopped answering'); f.fatal = true; throw f; } }; }
  S.be = gpu || NN.cpuBackend; S.gpu = gpu;
  $('hudBackend').textContent = gpu ? 'WebGPU' : 'CPU';
  return S.be;
}
const within = (p, ms) => Promise.race([p, new Promise((_, no) => setTimeout(() => no(new Error('the graphics chip did not answer')), ms))]);
// a GPU planner that stops answering drops this tab's planners to the CPU kernel for good, and says so
function guarded(r) {
  if (!r) return null;
  return { ...r, async plan(start, goal, key) {
    try { return await within(r.plan(start, goal, key), 5000); } catch (e) {
      S.roll = null; S.rollPix = null; $('hudBackend').textContent = 'CPU (the graphics chip stopped answering)';
      const pred = start.length === S.model.k ? S.model.pred : S.pixel.pred;
      return PLANNER.cem((seqs, N, H) => PLANNER.rolloutCosts(NN.cpuBackend, pred, start, goal, seqs, N, H, start.length, PLAN.early, false), { ...PLAN, key });
    } } };
}
// the WHOLE planner on the GPU (every CEM round in one submission, one readback per plan), checked round by round against the
// gated CPU kernel (same dice, same scores, same refit, same kept plan) before the page trusts it
async function gpuPlanner(mlp) {
  if (!S.gpu || typeof makeCemGpu !== 'function') return null;
  try {
    const r = await within(makeCemGpu(S.gpu.device, mlp, PLAN, 6), 4000), c = await within(checkCemGpu(r, mlp, PLAN, PLANNER, NN.cpuBackend, KERNEL.mulberry32(5)), 8000);
    S.cemCheck = c.why;
    return c.ok ? guarded(r) : null;
  } catch (e) { S.cemCheck = e && e.message ? e.message : 'the GPU planner did not start'; return null; }
}
async function attach(model, pixel, probe, origin) {
  S.model = model; S.pixel = pixel; S.probe = probe; S.origin = origin;
  await engine();
  S.roll = await gpuPlanner(model.pred);
  S.rollPix = pixel ? await gpuPlanner(pixel.pred) : null;
  $('hudModel').textContent = origin;
  $('hudBackend').textContent = S.gpu ? (S.roll ? 'WebGPU · whole planner on the GPU' : 'WebGPU') : 'CPU';
}
async function fitDrawingProbe(model, m) {
  const be = await engine(), rng = KERNEL.mulberry32(91), n = 400, dim = model.modality === 'text' ? WORLD.MAX_LEN : WORLD.imgDim(m);
  const X = new Float32Array(n * dim), T = new Float32Array(2 * n);
  for (let i = 0; i < n; i++) { const s = WORLD.randomState(m, rng); X.set(PREDICTOR.observe(m, model, s, rng), i * dim); T[2 * i] = s[0]; T[2 * i + 1] = s[1]; }
  const z = (await PREDICTOR.encode(be, model, X, n)).z;
  return PLANNER.fitProbe(z, T, n, model.k, 1e-2);
}
const busyNote = (id) => { $(id).innerHTML = '<span class="gold">Busy: the current step is still running. Press Stop, or wait for it to finish.</span>'; };
async function loadSealed() {
  if (S.busy) { busyNote('trainOut'); return; }
  if (S.worldKey === 'own') { $('trainOut').innerHTML = 'Your own world has no trained model yet: press <b>Train on this world</b>.'; return; }
  S.busy = true; $('trainOut').textContent = 'Loading the trained world model…';
  try {
    const world = S.m, j = await getJSON(`data/models/${S.worldKey}.json`, 30000), got = j && PREDICTOR.fromBundle(j);
    if (S.m !== world) return;                       // the visitor picked another world while this one loaded
    if (!got) { $('trainOut').innerHTML = 'No trained model on file for this world: press <b>Train on this world</b>.'; return; }
    const pixel = j.pixel ? PREDICTOR.pixelFromJSON(j.pixel) : null, probe = j.probe ? { k: j.probe.k, W: Float32Array.from(j.probe.W) } : await fitDrawingProbe(got.model, S.m);
    if (S.m !== world) return;
    await attach(got.model, pixel, probe, `trained · ${j.trainedSteps || '?'} steps`);
    S.trainedSteps = j.trainedSteps || 0;
    $('trainOut').innerHTML = `<span class="pass">Loaded.</span> Encoder + action predictor (${j.trainedSteps || '?'} steps${j.seed ? `, seed ${j.seed}` : ''})${pixel ? ' and the pixel baseline' : ''}. Click a goal and press <b>Plan and go</b>.`;
  } finally { S.busy = false; }
}

// ---- training in the tab -------------------------------------------------------------------------------------------------
function chart(points) {
  const cv = $('lossChart'); if (!cv || !cv.getContext || points.length < 2) return;
  const g = cv.getContext('2d'), w = cv.width, h = cv.height, ys = points.map((p) => p[1]), lo = Math.min(...ys), hi = Math.max(...ys), span = hi - lo || 1;
  g.clearRect(0, 0, w, h);
  for (const [k, col] of [[1, '#49e8c8'], [2, '#ffcf6a']]) {
    const pts = points.filter((p) => Number.isFinite(p[k])); if (pts.length < 2) continue;
    const ks = pts.map((p) => p[k]), l2 = Math.min(...ks), h2 = Math.max(...ks), sp = h2 - l2 || 1;
    g.strokeStyle = col; g.lineWidth = 2; g.beginPath();
    pts.forEach((p, i) => { const x = (p[0] / points[points.length - 1][0]) * (w - 8) + 4, y = h - 6 - ((p[k] - (k === 1 ? lo : l2)) / (k === 1 ? span : sp)) * (h - 12); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke();
  }
}
async function train() {
  if (S.busy) { busyNote('trainOut'); return; }
  S.busy = true; S.stop = false;
  try {
    const be = await engine(), m = S.m, steps = Math.max(100, Math.min(6000, Number($('trainSteps').value) || 1500)), seed = (Date.now() % 100000) + 1;
    const d = DESIGNS[$('trainDesign').value] || DESIGNS.both, model = PREDICTOR.newWorldModel(m, 'image', seed, d.model), pixel = PREDICTOR.newPixelModel(m, seed, {}), pts = [], t0 = now();
    $('trainOut').textContent = 'Training the latent world model…';
    await PREDICTOR.train(be, model, m, { steps, batch: d.batch, seed, slow: SLOW }, { onStep: async (s, info) => {
      if (s % 10 === 0) { pts.push([s, info.loss, info.slow]); chart(pts); $('trainOut').innerHTML = `latent world model · step ${s}/${steps} · loss ${info.loss.toFixed(4)} · ${((now() - t0) / s).toFixed(0)} ms/step`; await sleep(0); }
      return !S.stop;
    } });
    if (!S.stop) {
      $('trainOut').textContent = 'Training the pixel baseline (it predicts whole frames)…';
      const t1 = now();
      await PREDICTOR.train(be, pixel, m, { steps, batch: 32, seed }, { onStep: async (s, info) => { if (s % 10 === 0) { $('trainOut').innerHTML = `pixel baseline · step ${s}/${steps} · frame error ${info.loss.toFixed(5)} · ${((now() - t1) / s).toFixed(0)} ms/step`; await sleep(0); } return !S.stop; } });
    }
    if (S.m !== m) { $('trainOut').textContent = 'Training stopped: another world was picked.'; return; }
    const probe = await fitDrawingProbe(model, m), items = PREDICTOR.heldOut(m, seed + 7, 120), err = await PREDICTOR.predictionError(be, model, m, items, seed + 9);
    await attach(model, S.stop ? null : pixel, probe, `trained here · ${steps} steps`);
    S.trainedSteps = steps;
    const ok = err && err.trained < err.copy;
    $('trainOut').innerHTML = `${S.stop ? '<span class="gold">Stopped early.</span> ' : ''}Held-out prediction error <b class="${ok ? 'pass' : 'bad'}">${err ? err.trained.toFixed(4) : '?'}</b> vs "nothing changes" ${err ? err.copy.toFixed(4) : '?'} and with the actions shuffled ${err ? err.shuffled.toFixed(4) : '?'}. ${ok ? 'It has learned what actions do.' : 'Not yet better than "nothing changes": train for more steps.'}`;
  } catch (e) {
    S.be = NN.cpuBackend; S.gpu = null; $('hudBackend').textContent = 'CPU';
    $('trainOut').innerHTML = `<span class="bad">${esc(e && e.message ? e.message : 'training stopped')}.</span> This tab now uses the processor: press <b>Train on this world</b> again.`;
  } finally { S.busy = false; }
}

// ---- planning --------------------------------------------------------------------------------------------------------------
async function planOnce(model, roll, s, goalS, rng, look, draw) {
  const be = await engine(), v = await PLANNER.views(be, model, S.m, s, goalS, rng, look), t0 = now();
  const whole = roll ? (a, b, key) => roll.plan(a, b, key) : undefined;
  const r = await PLANNER.plan(be, model, v.start, v.goal, { rng, whole });
  const ms = now() - t0;
  S.futuresN += PLAN.N * PLAN.iters;
  if (draw && S.probe && model.modality !== 'pixel') {
    // draw: the best plan and a few futures from the final sampling distribution, as the probe reads them out of the latent
    const K = 10, seqs = new Int32Array(K * PLAN.H); seqs.set(r.seq, 0); seqs.set(PLANNER.sample(r.probs, K - 1, PLAN.H, 6, rng), PLAN.H);
    const out = await PLANNER.rolloutCosts(NN.cpuBackend, model.pred, v.start, v.goal, seqs, K, PLAN.H, model.k, PLAN.early, true);
    S.futures = Array.from({ length: K }, (_, i) => ({ best: i === 0, pts: [[s[0], s[1]], ...out.path.map((Z) => PLANNER.readProbe(S.probe, Z.subarray(i * model.k, (i + 1) * model.k)))] }));
  }
  return { a: r.seq[0], ms };
}
async function episode(model, roll, trailKey, budget) {
  const rng = KERNEL.mulberry32((Date.now() % 9973) + 1), look = WORLD.makeLook(rng), g = WORLD.goalState(S.s, S.goal[0], S.goal[1]);
  let s = Int16Array.from(S.s); const times = [];
  S[trailKey] = [[s[0], s[1]]];
  for (let t = 0; t < budget && !S.stop; t++) {
    if (s[0] === S.goal[0] && s[1] === S.goal[1]) return { ok: true, steps: t, times, s };
    const p = await planOnce(model, model.modality === 'pixel' ? S.rollPix : S.roll, s, g, rng, look, model.modality !== 'pixel');
    times.push(p.ms); s = WORLD.step(S.m, s, p.a); S[trailKey].push([s[0], s[1]]);
    if (trailKey === 'trail') S.s = s;
    $('hudPlan').textContent = `${p.ms.toFixed(1)} ms`; $('hudFutures').textContent = S.futuresN.toLocaleString();
    draw(); await sleep(trailKey === 'trail' ? 160 : 0);
  }
  return { ok: s[0] === S.goal[0] && s[1] === S.goal[1], steps: budget, times, s };
}
function needModel() {
  if (S.model) return false;
  $('planOut').innerHTML = 'There is no world model yet: load the trained one or train one (step 2).'; return true;
}
function needGoal() { if (S.goal) return false; $('planOut').innerHTML = '<span class="gold">Click a floor cell on the map to set the goal first.</span>'; return true; }
async function go() {
  if (S.busy) { busyNote('planOut'); return; }
  if (needModel() || needGoal()) return;
  S.busy = true; S.stop = false; S.trail2 = [];
  try {
    const d0 = WORLD.walkDistance(S.m, S.s, S.goal[0], S.goal[1]);
    $('planOut').textContent = 'Imagining futures…';
    const r = await episode(S.model, S.roll, 'trail', 30);
    S.futures = []; draw();
    $('planOut').innerHTML = r.ok ? `<span class="pass">Reached the goal in ${r.steps} steps</span> (${d0 >= 0 && r.steps < d0 ? `walking round every box takes ${d0}: it pushed one out of the way` : d0 >= 0 ? `walking round every box takes ${d0}` : 'boxes block every walk: it pushed through'}) · ${median(r.times).toFixed(1)} ms per plan · ${(PLAN.N * PLAN.iters).toLocaleString()} futures imagined per step` : `<span class="bad">Did not reach the goal in 30 steps.</span> ${median(r.times).toFixed(1)} ms per plan. Train longer, or pick a nearer goal.`;
  } finally { S.busy = false; }
}
async function race() {
  if (S.busy) { busyNote('planOut'); return; }
  if (needModel() || needGoal()) return;
  if (!S.pixel) { $('planOut').innerHTML = 'The pixel baseline is not loaded for this world: train on this world to make one.'; return; }
  S.busy = true; S.stop = false;
  try {
    const start = Int16Array.from(S.s);
    $('planOut').textContent = 'Pixel planning first: it has to draw every imagined frame…';
    const p = await episode(S.pixel, S.rollPix, 'trail2', 24);
    S.s = start; draw();
    $('planOut').textContent = 'Now latent planning, from the same start…';
    const l = await episode(S.model, S.roll, 'trail', 24);
    S.futures = []; draw();
    const line = (name, r) => `${name}: ${r.ok ? `<span class="pass">reached in ${r.steps}</span>` : '<span class="bad">not reached in 24</span>'} · ${median(r.times).toFixed(1)} ms/plan`;
    $('planOut').innerHTML = `${line('Latent', l)}<br>${line('Pixel', p)} · latent is ${(median(p.times) / median(l.times)).toFixed(1)}× faster per plan`;
  } finally { S.busy = false; }
}
function drive(a) {
  if (S.busy || !S.m) return;
  S.s = WORLD.step(S.m, S.s, a); S.trail = []; S.trail2 = []; S.futures = [];
  draw();
  $('planOut').textContent = `${WORLD.ACTIONS[a]} → agent at column ${S.s[0] + 1}, row ${S.s[1] + 1}${S.s[2] < 4 ? `, moving ${WORLD.ACTIONS[S.s[2]]}` : ', at rest'}${S.s[3] >= 0 ? ', carrying a crate' : ''}`;
}
function reset() { if (S.busy) { S.stop = true; return; } S.s = Int16Array.from(S.m.start); S.trail = []; S.trail2 = []; S.futures = []; draw(); $('planOut').textContent = 'The world is back where it started.'; }

// the floor every GPU answer pays in this browser: submit nothing, read 16 bytes back
async function roundTrips(n) {
  const dev = S.gpu.device, b = dev.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ }), out = [];
  for (let i = 0; i < n; i++) { const t0 = now(); dev.queue.submit([]); await b.mapAsync(GPUMapMode.READ); b.unmap(); out.push(now() - t0); }
  b.destroy();
  return out;
}
// ---- W3 on this machine: time both planners, same budget, same backend -------------------------------------------------------
async function timeBoth() {
  if (S.busy) { busyNote('speedOut'); return; }
  if (needModel()) return;
  if (!S.pixel) { $('speedOut').innerHTML = 'Needs the pixel baseline: load the trained model, or train on this world.'; return; }
  S.busy = true;
  try {
    const rng = KERNEL.mulberry32(4242), look = WORLD.makeLook(rng), lat = [], pix = [], reps = 9;
    $('speedOut').textContent = 'Timing: 9 plans each, the same planner budget, the same backend…';
    for (let i = 0; i < reps + 1; i++) {
      const ep = WORLD.episode(S.m, rng); if (!ep) continue;
      const g = WORLD.goalState(ep.start, ep.gx, ep.gy);
      const a = await planOnce(S.model, S.roll, ep.start, g, rng, look, false), b = await planOnce(S.pixel, S.rollPix, ep.start, g, rng, look, false);
      if (i > 0) { lat.push(a.ms); pix.push(b.ms); }     // the first plan of each warms the pipelines and is not counted
      $('speedOut').textContent = `Timing… ${i}/${reps}`; await sleep(0);
    }
    const backend = S.roll && S.rollPix ? 'webgpu-cem' : S.gpu ? 'webgpu-gemm' : 'cpu', floor = S.gpu ? await roundTrips(9) : [];
    S.speed = { v: 'world-engine-speed/2', backend, latentMs: median(lat), pixelMs: median(pix), plans: lat.length, plan: { N: PLAN.N, H: PLAN.H, iters: PLAN.iters }, readbacksPerPlan: backend === 'webgpu-cem' ? 1 : null, latentAll: lat, pixelAll: pix, floorMs: floor.length ? median(floor) : null, floorAll: floor, world: S.worldKey, ua: typeof navigator !== 'undefined' ? navigator.userAgent : '', at: new Date().toISOString() };
    const v = CLAIMS.speedClaim(S.speed);
    $('speedOut').innerHTML = `On this machine (${backend === 'webgpu-cem' ? 'the whole planner on the GPU, one readback per plan' : backend}): <b class="${v.pass ? 'pass' : 'bad'}">${v.ratio.toFixed(1)}× faster</b> · latent ${S.speed.latentMs.toFixed(1)} ms vs pixel ${S.speed.pixelMs.toFixed(1)} ms per plan${S.speed.floorMs !== null ? ` · this browser's empty GPU round-trip ${S.speed.floorMs.toFixed(1)} ms` : ''} · W3 bar is 10×. Save the timing receipt to keep it.`;
  } finally { S.busy = false; }
}

// ---- export / import ---------------------------------------------------------------------------------------------------------
function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type: type || 'application/json' })), a = document.createElement('a');
  a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 2000);
}
function bundle() {
  return PREDICTOR.toBundle(S.m, S.model, { ...PLAN }, { pixel: S.pixel ? PREDICTOR.pixelToJSON(S.pixel) : null, probe: S.probe ? { k: S.probe.k, W: Array.from(S.probe.W) } : null, trainedSteps: S.trainedSteps, worldName: S.worldKey, exportedAt: new Date().toISOString(), by: 'World Engine · https://sjgant80-hub.github.io/world-engine/' });
}
function exportBundle() {
  if (needModel()) { $('speedOut').innerHTML = 'Load or train a world model first (step 2).'; return; }
  const text = JSON.stringify(bundle());
  download(`world-model-${S.worldKey}.json`, text);
  $('speedOut').innerHTML = `<span class="pass">Exported.</span> ${(text.length / 1e6).toFixed(1)} MB: the world, encoder, action predictor, ${S.pixel ? 'pixel baseline, ' : ''}drawing probe and planner settings. Load it here with "Load a bundle", or run it with scripts/run-bundle.mjs.`;
}
function exportRunner() {
  if (needModel()) { $('speedOut').innerHTML = 'Load or train a world model first (step 2).'; return; }
  const tpl = JSON.parse($('runner-src').textContent), html = tpl.replace('__BUNDLE__', () => JSON.stringify(bundle()).replace(/</g, '\\u003c'));
  download(`world-planner-${S.worldKey}.html`, html, 'text/html');
  $('speedOut').innerHTML = '<span class="pass">Exported an offline planner:</span> one HTML file with your trained model inside. Open it on any machine, no network needed.';
}
async function loadBundle(ev) {
  const f = ev.target.files && ev.target.files[0]; if (!f || S.busy) return;
  let j = null; try { j = JSON.parse(await f.text()); } catch { j = null; }
  const got = j && PREDICTOR.fromBundle(j);
  if (!got) { $('speedOut').innerHTML = '<span class="bad">That file is not a World Engine bundle.</span>'; return; }
  $('worldPick').value = 'own'; $('ownBox').classList.remove('on');
  setWorld(got.world, 'own', `Loaded from ${esc(f.name)}: ${got.world.W}×${got.world.H} cells, ${got.world.mass.length} boxes.`);
  const pixel = j.pixel ? PREDICTOR.pixelFromJSON(j.pixel) : null, probe = j.probe ? { k: j.probe.k, W: Float32Array.from(j.probe.W) } : await fitDrawingProbe(got.model, got.world);
  await attach(got.model, pixel, probe, `from ${f.name}`);
  S.trainedSteps = j.trainedSteps || 0;
  $('trainOut').innerHTML = `<span class="pass">Bundle loaded.</span> Set a goal and press <b>Plan and go</b>.`;
}
function exportSpeed() {
  if (!S.speed) { $('speedOut').innerHTML = 'Time both planners first.'; return; }
  download('world-engine-speed.json', JSON.stringify(S.speed, null, 1));
}

function costCase() {
  const r = BROCHURE.costCase({ monthlySpend: Number($('ccSpend').value), plannerShare: Number($('ccShare').value), seats: Number($('ccSeats').value) });
  const money = (x) => Math.round(x).toLocaleString();
  $('ccOut').innerHTML = r ? `Rollouts moved onto your own machines: <b class="pass">${money(r.annual)} a year</b> off the bill (${money(r.perSeat)} per engineer); ${money(r.kept)} of your yearly spend is other work and stays.` : 'Put in your own figures: a monthly spend, a share between 0 and 100, at least one engineer.';
}
const SLOW = 0.3;
// the two designs a visitor can train here: round 3's (twin encoders: the agent AND where every box is; batch 64, about four
// times the work of a step) and round 2's (one encoder that learns the agent; faster)
const DESIGNS = { both: { model: { group: 16, mix: 0.5, factor: 16, twin: true }, batch: 64 }, agent: { model: { group: 16 }, batch: 32 } };
const ready = (async () => {
  render();
  setWorld(WORLD.loadWorld('yard'), 'yard');
  $('rejudge').addEventListener('click', rejudge);
  $('worldPick').addEventListener('change', pickWorld);
  $('useMap').addEventListener('click', useMap);
  $('mapFile').addEventListener('change', mapFile);
  $('loadSealed').addEventListener('click', loadSealed);
  $('trainBtn').addEventListener('click', train);
  $('stopBtn').addEventListener('click', () => { S.stop = true; });
  $('goBtn').addEventListener('click', go);
  $('raceBtn').addEventListener('click', race);
  $('resetBtn').addEventListener('click', reset);
  $('mvN').addEventListener('click', () => drive(0)); $('mvS').addEventListener('click', () => drive(1)); $('mvW').addEventListener('click', () => drive(2)); $('mvE').addEventListener('click', () => drive(3));
  $('mvGrab').addEventListener('click', () => drive(4)); $('mvDrop').addEventListener('click', () => drive(5));
  $('exportBundle').addEventListener('click', exportBundle);
  $('exportRunner').addEventListener('click', exportRunner);
  $('bundleFile').addEventListener('change', loadBundle);
  $('speedBtn').addEventListener('click', timeBoth);
  $('exportSpeed').addEventListener('click', exportSpeed);
  $('ccRun').addEventListener('click', costCase);
  $('world').addEventListener('click', (ev) => { if (S.busy || !S.m) return; const c = cellAt(ev); if (!c || S.m.walls[c[1] * S.m.W + c[0]]) return; S.goal = c; S.trail = []; S.trail2 = []; S.futures = []; draw(); { const d = WORLD.walkDistance(S.m, S.s, c[0], c[1]); $('planOut').innerHTML = `Goal set: column ${c[0] + 1}, row ${c[1] + 1} · ${d >= 0 ? `${d} moves walking round every box` : 'the boxes block every walk: it will have to push'}. Press <b>Plan and go</b>.`; } });
  document.addEventListener('keydown', (e) => { const k = { ArrowUp: 0, ArrowDown: 1, ArrowLeft: 2, ArrowRight: 3, g: 4, d: 5 }[e.key]; if (k === undefined || !e.target || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName || '')) return; if (e.key.startsWith('Arrow')) e.preventDefault(); drive(k); });
  const QS = typeof location !== 'undefined' && location.search ? new URLSearchParams(location.search) : null, still = !!(QS && QS.has('still'));
  // the records load in parallel, each with its own timeout; the page is usable before they arrive
  const [gates, published, run, speed, frozen, arm, r2run, r2speed, r2readout, r1run, r1speed] = await Promise.all(['data/gates.json', 'data/published.json', 'data/run.json', 'data/speed.json', 'data/run-frozen.json', 'data/run-r2design.json', 'data/round-2/run.json', 'data/round-2/speed.json', 'data/round-2/carries-r3-readout.json', 'data/round-1/run.json', 'data/round-1/speed.json'].map((p) => getJSON(p)));
  const pub = published && published.run && published.round === 3;
  S.gates = gates; S.run = pub && run ? (speed ? { ...run, speed } : run) : null; S.frozen = pub ? frozen : null; S.arm = pub ? arm : null;
  S.r2 = r2run ? (r2speed ? { ...r2run, speed: r2speed } : r2run) : null; S.r2readout = r2readout;
  S.r1 = r1run ? (r1speed ? { ...r1run, speed: r1speed } : r1run) : null;
  render();
  S.crystal = still ? null : CRYSTAL.mount($('crystal'), { energy: 0.9 });
  if (S.crystal) { render(); S.crystal.onHover((i) => { const v = S.verdicts[i % Math.max(1, S.verdicts.length)]; if (v) $('facet').innerHTML = `<b>${v.id} ${esc(v.name)}</b> · ${v.pass === true ? 'pass' : v.pass === false ? 'FAIL, kept' : 'sealing now'}`; }); HOUSE.bindScroll(S.crystal, 0.9); }
  HOUSE.reveal(document); HOUSE.light(document);
  if (live) { if (!still) setTimeout(() => { loadSealed(); }, 50); if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {}); }
})();
window.__build = { ready, S, render, rejudge, engine, gpuPlanner, attach, makeCemGpu: typeof makeCemGpu === "function" ? makeCemGpu : null, kit: { KERNEL, NN, WORLD, PREDICTOR, PLANNER, CLAIMS } };
