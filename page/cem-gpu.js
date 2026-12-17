// cem-gpu.js — THE WHOLE PLANNER ON THE GPU (round 2, W3). A plan is the Cross-Entropy Method: draw N action sequences,
// imagine each one forward through the world model, score them, keep the elites, refit the sampling distribution, repeat.
// Round 1 ran the imagining on the GPU but brought the scores back to the processor after every CEM round, and each trip
// back cost the browser 32–51 ms whatever the work: the latent planner's time was almost all waiting. Here every round
// (draw, imagine, score, pick elites, refit) runs on the GPU in ONE submission and the plan comes back in ONE readback.
// The same code serves both planners (latent: 32 numbers per state; pixel: 768 per frame), so the race stays like for like.
// The dice are planner.mjs's counter hash (the same draw for the same key, round, sequence and step on either side), and the
// refit is planner.mjs's f32 refit, so the page checks this kernel against the gated CPU kernel round by round before use.
async function makeCemGpu(device, mlp, plan, nA) {
  const N = plan.N, H = plan.H, IT = plan.iters, E = Math.max(1, Math.min(N, plan.elites)), NA = nA || 6;
  const dims = [mlp.layers[0].nIn, ...mlp.layers.map((L) => L.nOut)], D = dims[dims.length - 1], MAXW = Math.max(...dims);
  if (dims[0] !== D + NA) throw new Error('predictor input is not [state | one-hot action]');
  let wOff = 0, bOff = 0;
  const layers = mlp.layers.map((L, l) => { const r = { nIn: L.nIn, nOut: L.nOut, w: wOff, b: bOff, last: l === mlp.layers.length - 1 }; wOff += L.nIn * L.nOut; bOff += L.nOut; return r; });
  const Wall = new Float32Array(wOff), Ball = new Float32Array(bOff);
  mlp.layers.forEach((L, l) => { Wall.set(L.W, layers[l].w); Ball.set(L.b, layers[l].b); });
  const f = Math.fround, INV = f(plan.alpha / E), KEEP = f(1 - plan.alpha), wgsl = (x) => { const s = String(f(x)); return /[.e]/.test(s) ? s : s + '.0'; };
  const PCG = `
fn pcg(v0: u32) -> u32 { let v = v0 * 747796405u + 2891336453u; let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u; return (w >> 22u) ^ w; }
fn hashU(key: u32, it: u32, n: u32, h: u32) -> f32 { return f32(pcg(pcg(pcg(pcg(h) + n) + it) ^ key) >> 8u) / 16777216.0; }`;
  const ST = `struct St { key: u32, iter: u32, bestCost: f32, pad: u32, bestSeq: array<u32, ${H}>, hist: array<f32, ${2 * IT}> };`;
  const layerCode = layers.map((L) => `
    for (var o: u32 = li; o < ${L.nOut}u; o = o + 64u) {
      var acc: f32 = Bs[${L.b}u + o];
      for (var i: u32 = 0u; i < ${L.nIn}u; i = i + 1u) { acc = acc + xa[i] * Wt[${L.w}u + i * ${L.nOut}u + o]; }
      ya[o] = ${L.last ? 'acc' : 'max(acc, 0.0)'};
    }
    workgroupBarrier();
    for (var o: u32 = li; o < ${L.nOut}u; o = o + 64u) { xa[o] = ya[o]; }
    workgroupBarrier();`).join('\n');
  // ROLL: one workgroup per sequence — draw its H actions from the current distribution, imagine H steps, score
  const rollCode = `${PCG}
${ST}
@group(0) @binding(0) var<storage, read> Wt: array<f32>;
@group(0) @binding(1) var<storage, read> Bs: array<f32>;
@group(0) @binding(2) var<storage, read> start: array<f32>;
@group(0) @binding(3) var<storage, read> goal: array<f32>;
@group(0) @binding(4) var<storage, read> probs: array<f32>;
@group(0) @binding(5) var<storage, read_write> seqs: array<u32>;
@group(0) @binding(6) var<storage, read_write> costs: array<f32>;
@group(0) @binding(7) var<storage, read> st: St;
var<workgroup> xa: array<f32, ${MAXW}>;
var<workgroup> ya: array<f32, ${MAXW}>;
var<workgroup> zs: array<f32, ${D}>;
var<workgroup> red: array<f32, 64>;
var<workgroup> acts: array<u32, ${H}>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let n = wg.x + wg.y * 256u;
  let live = n < ${N}u;
  if (li < ${H}u) {
    var u = hashU(st.key, st.iter, n, li);
    var a: u32 = 0u;
    loop { if (a >= ${NA - 1}u) { break; } let p = probs[li * ${NA}u + a]; if (u < p) { break; } u = u - p; a = a + 1u; }
    acts[li] = a;
    if (live) { seqs[n * ${H}u + li] = a; }
  }
  for (var i: u32 = li; i < ${D}u; i = i + 64u) { zs[i] = start[i]; }
  var best: f32 = 3.0e38;
  workgroupBarrier();
  for (var h: u32 = 0u; h < ${H}u; h = h + 1u) {
    let a = acts[h];
    for (var i: u32 = li; i < ${D}u; i = i + 64u) { xa[i] = zs[i]; }
    for (var i: u32 = li; i < ${NA}u; i = i + 64u) { xa[${D}u + i] = select(0.0, 1.0, i == a); }
    workgroupBarrier();
    ${layerCode}
    var part: f32 = 0.0;
    for (var i: u32 = li; i < ${D}u; i = i + 64u) { let v = zs[i] + xa[i]; zs[i] = v; let e = v - goal[i]; part = part + e * e; }
    red[li] = part;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) { if (li < s) { red[li] = red[li] + red[li + s]; } workgroupBarrier(); }
    let c = red[0] / ${D}.0 + ${wgsl(plan.early)} * f32(h + 1u);
    best = min(best, c);
    workgroupBarrier();
  }
  if (li == 0u && live) { costs[n] = best; }
}`;
  // REFIT: one workgroup — rank every sequence (cost, then index), keep the E elites, refit the distribution in f32 as
  // planner.mjs does, remember the best plan ever seen (a later equal cost does not replace it), and step the round counter
  const refitCode = `${ST}
@group(0) @binding(0) var<storage, read> costs: array<f32>;
@group(0) @binding(1) var<storage, read> seqs: array<u32>;
@group(0) @binding(2) var<storage, read_write> probs: array<f32>;
@group(0) @binding(3) var<storage, read_write> st: St;
var<workgroup> elite: array<u32, ${N}>;
var<workgroup> sum: array<f32, 256>;
var<workgroup> top: u32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var part: f32 = 0.0;
  for (var i: u32 = li; i < ${N}u; i = i + 256u) {
    let c = costs[i];
    var r: u32 = 0u;
    for (var j: u32 = 0u; j < ${N}u; j = j + 1u) { let d = costs[j]; if (d < c || (d == c && j < i)) { r = r + 1u; } }
    elite[i] = select(0u, 1u, r < ${E}u);
    if (r == 0u) { top = i; }
    part = part + c;
  }
  sum[li] = part;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) { if (li < s) { sum[li] = sum[li] + sum[li + s]; } workgroupBarrier(); }
  if (li < ${H * NA}u) {
    let h = li / ${NA}u; let a = li % ${NA}u;
    var cnt: u32 = 0u;
    for (var i: u32 = 0u; i < ${N}u; i = i + 1u) { if (elite[i] == 1u && seqs[i * ${H}u + h] == a) { cnt = cnt + 1u; } }
    probs[li] = f32(cnt) * ${wgsl(INV)} + ${wgsl(KEEP)} * probs[li];
  }
  if (li == 0u) {
    let it = st.iter; let b = top; let c = costs[b];
    st.hist[2u * it] = c; st.hist[2u * it + 1u] = sum[0] / ${N}.0;
    if (c < st.bestCost) { st.bestCost = c; for (var h: u32 = 0u; h < ${H}u; h = h + 1u) { st.bestSeq[h] = seqs[b * ${H}u + h]; } }
    st.iter = it + 1u;
  }
}`;
  const [roll, refit] = await Promise.all([rollCode, refitCode].map((code) => device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } })));
  const U = GPUBufferUsage, mk = (bytes, usage) => device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage });
  const stBytes = 16 + 4 * H + 4 * 2 * IT, pBytes = 4 * H * NA;
  const bW = mk(Wall.byteLength, U.STORAGE | U.COPY_DST), bB = mk(Ball.byteLength, U.STORAGE | U.COPY_DST);
  device.queue.writeBuffer(bW, 0, Wall); device.queue.writeBuffer(bB, 0, Ball);
  const bStart = mk(D * 4, U.STORAGE | U.COPY_DST), bGoal = mk(D * 4, U.STORAGE | U.COPY_DST), bProbs = mk(pBytes, U.STORAGE | U.COPY_DST | U.COPY_SRC);
  const bSeq = mk(N * H * 4, U.STORAGE | U.COPY_SRC), bCost = mk(N * 4, U.STORAGE | U.COPY_SRC), bSt = mk(stBytes, U.STORAGE | U.COPY_DST | U.COPY_SRC);
  const outBytes = Math.ceil(stBytes / 16) * 16, bRead = mk(outBytes + pBytes, U.MAP_READ | U.COPY_DST);
  const bindRoll = device.createBindGroup({ layout: roll.getBindGroupLayout(0), entries: [bW, bB, bStart, bGoal, bProbs, bSeq, bCost, bSt].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const bindRefit = device.createBindGroup({ layout: refit.getBindGroupLayout(0), entries: [bCost, bSeq, bProbs, bSt].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const uniform = new Float32Array(H * NA).fill(f(1 / NA));
  const begin = (start, goal, key) => {
    device.queue.writeBuffer(bStart, 0, Float32Array.from(start)); device.queue.writeBuffer(bGoal, 0, Float32Array.from(goal));
    device.queue.writeBuffer(bProbs, 0, uniform);
    const s0 = new ArrayBuffer(stBytes); new Uint32Array(s0, 0, 2).set([key >>> 0, 0]); new Float32Array(s0, 8, 1)[0] = 3.0e38;
    device.queue.writeBuffer(bSt, 0, s0);
  };
  const read = async (enc, extra) => {
    enc.copyBufferToBuffer(bSt, 0, bRead, 0, stBytes); enc.copyBufferToBuffer(bProbs, 0, bRead, outBytes, pBytes);
    device.queue.submit([enc.finish()]);
    await bRead.mapAsync(GPUMapMode.READ, 0, outBytes + pBytes);
    const raw = bRead.getMappedRange(0, outBytes + pBytes).slice(0); bRead.unmap();
    const hist = new Float32Array(raw, 16 + 4 * H, 2 * IT);
    return { seq: Int32Array.from(new Uint32Array(raw, 16, H)), cost: new Float32Array(raw, 8, 1)[0], probs: new Float32Array(raw, outBytes, H * NA),
      history: Array.from({ length: IT }, (_, it) => ({ iter: it, best: hist[2 * it], mean: hist[2 * it + 1] })), ...(extra || {}) };
  };
  return {
    D, dims, N, H, iters: IT,
    // plan(start, goal, key) → { seq, cost, probs, history }: planner.mjs's cem contract, one submission, one readback
    async plan(start, goal, key) {
      begin(start, goal, key);
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      for (let it = 0; it < IT; it++) {
        pass.setPipeline(roll); pass.setBindGroup(0, bindRoll); pass.dispatchWorkgroups(Math.min(N, 256), Math.ceil(N / 256));
        pass.setPipeline(refit); pass.setBindGroup(0, bindRefit); pass.dispatchWorkgroups(1);
      }
      pass.end();
      return read(enc);
    },
    // trace(start, goal, key) → the plan plus every round's sequences, scores and distributions, for the page's self-check
    async trace(start, goal, key) {
      begin(start, goal, key);
      const enc = device.createCommandEncoder(), dump = [];
      for (let it = 0; it < IT; it++) {
        const bp = mk(pBytes, U.MAP_READ | U.COPY_DST); enc.copyBufferToBuffer(bProbs, 0, bp, 0, pBytes);
        const pass = enc.beginComputePass();
        pass.setPipeline(roll); pass.setBindGroup(0, bindRoll); pass.dispatchWorkgroups(Math.min(N, 256), Math.ceil(N / 256)); pass.end();
        const bs = mk(N * H * 4, U.MAP_READ | U.COPY_DST), bc = mk(N * 4, U.MAP_READ | U.COPY_DST);
        enc.copyBufferToBuffer(bSeq, 0, bs, 0, N * H * 4); enc.copyBufferToBuffer(bCost, 0, bc, 0, N * 4);
        const p2 = enc.beginComputePass(); p2.setPipeline(refit); p2.setBindGroup(0, bindRefit); p2.dispatchWorkgroups(1); p2.end();
        dump.push({ bp, bs, bc });
      }
      const r = await read(enc), rounds = [];
      for (const { bp, bs, bc } of dump) {
        await Promise.all([bp.mapAsync(GPUMapMode.READ), bs.mapAsync(GPUMapMode.READ), bc.mapAsync(GPUMapMode.READ)]);
        rounds.push({ probs: new Float32Array(bp.getMappedRange().slice(0, pBytes)), seqs: Int32Array.from(new Uint32Array(bs.getMappedRange().slice(0, N * H * 4))), costs: new Float32Array(bc.getMappedRange().slice(0, N * 4)) });
        for (const b of [bp, bs, bc]) { b.unmap(); b.destroy(); }
      }
      return { ...r, rounds };
    },
  };
}
// checkCemGpu(cem, mlp, plan, planner, cpuBe) → { ok, why }: the GPU planner must reproduce the gated CPU kernel round by round
// on a random start and goal: the same dice (sequences), the same scores (to float tolerance, on a sample of sequences), the
// same refit from those scores, and the best plan the CPU's rule keeps.
async function checkCemGpu(cem, mlp, plan, PLANNER, be, rng) {
  const d = cem.D, N = cem.N, H = cem.H, key = Math.floor(rng() * 4294967296) >>> 0;
  const start = Float32Array.from({ length: d }, () => rng() - 0.5), goal = Float32Array.from({ length: d }, () => rng() - 0.5);
  const t = await cem.trace(start, goal, key);
  let best = { cost: Infinity, seq: null };
  for (let it = 0; it < t.rounds.length; it++) {
    const R = t.rounds[it], want = PLANNER.sampleKeyed(R.probs, N, H, 6, key, it);
    let miss = 0; for (let i = 0; i < N * H; i++) if (want[i] !== R.seqs[i]) miss++;
    if (miss > 0.01 * N * H) return { ok: false, why: `round ${it}: ${miss} of ${N * H} dice differ` };
    const S = Math.min(N, 24), sub = R.seqs.slice(0, S * H), cpu = await PLANNER.rolloutCosts(be, mlp, start, goal, sub, S, H, d, plan.early, false);
    for (let i = 0; i < S; i++) if (!(Math.abs(cpu[i] - R.costs[i]) <= 1e-3 * Math.max(1, Math.abs(cpu[i])))) return { ok: false, why: `round ${it}: score ${i} ${R.costs[i]} vs ${cpu[i]}` };
    const ref = PLANNER.refit(R.probs, R.seqs, R.costs, N, H, 6, plan.elites, plan.alpha), next = it + 1 < t.rounds.length ? t.rounds[it + 1].probs : t.probs;
    for (let i = 0; i < ref.probs.length; i++) if (!(Math.abs(ref.probs[i] - next[i]) <= 1e-5)) return { ok: false, why: `round ${it}: refit ${i} ${next[i]} vs ${ref.probs[i]}` };
    if (R.costs[ref.best] < best.cost) best = { cost: R.costs[ref.best], seq: R.seqs.slice(ref.best * H, (ref.best + 1) * H) };
    if (!(Math.abs(t.history[it].best - R.costs[ref.best]) <= 1e-6 * Math.max(1, Math.abs(R.costs[ref.best])))) return { ok: false, why: `round ${it}: best score` };
  }
  if (best.cost !== t.cost || Array.from(best.seq).join() !== Array.from(t.seq).join()) return { ok: false, why: 'the kept plan differs' };
  return { ok: true, why: `${t.rounds.length} rounds × ${N} sequences: dice, scores, refit and kept plan agree with the CPU kernel` };
}
