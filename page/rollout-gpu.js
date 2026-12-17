// rollout-gpu.js — the planner's imagination on the GPU. ONE compute dispatch rolls every sampled action sequence forward
// through the trained predictor, all H steps, and returns one cost per sequence: one workgroup per sequence, 64 threads
// sharing each layer's outputs. The same kernel serves both planners (latent: 32 numbers per state; pixel: 768 per frame),
// so the speed comparison is like for like. Before the page trusts it, it must agree with planner.mjs's rolloutCosts
// (the gated CPU kernel) on a sample batch.
async function makeRolloutGpu(device, mlp, early) {
  const dims = [mlp.layers[0].nIn, ...mlp.layers.map((L) => L.nOut)], D = dims[dims.length - 1], NA = dims[0] - D, MAXW = Math.max(...dims);
  let wOff = 0, bOff = 0;
  const layers = mlp.layers.map((L, l) => { const r = { nIn: L.nIn, nOut: L.nOut, w: wOff, b: bOff, last: l === mlp.layers.length - 1 }; wOff += L.nIn * L.nOut; bOff += L.nOut; return r; });
  const Wall = new Float32Array(wOff), Ball = new Float32Array(bOff);
  mlp.layers.forEach((L, l) => { Wall.set(L.W, layers[l].w); Ball.set(L.b, layers[l].b); });
  const layerCode = layers.map((L) => `
    for (var o: u32 = li; o < ${L.nOut}u; o = o + 64u) {
      var acc: f32 = Bs[${L.b}u + o];
      for (var i: u32 = 0u; i < ${L.nIn}u; i = i + 1u) { acc = acc + xa[i] * Wt[${L.w}u + i * ${L.nOut}u + o]; }
      ya[o] = ${L.last ? 'acc' : 'max(acc, 0.0)'};
    }
    workgroupBarrier();
    for (var o: u32 = li; o < ${L.nOut}u; o = o + 64u) { xa[o] = ya[o]; }
    workgroupBarrier();`).join('\n');
  const code = `
struct P { n: u32, h: u32, early: f32, pad: f32 };
@group(0) @binding(0) var<storage, read> Wt: array<f32>;
@group(0) @binding(1) var<storage, read> Bs: array<f32>;
@group(0) @binding(2) var<storage, read> seqs: array<u32>;
@group(0) @binding(3) var<storage, read> start: array<f32>;
@group(0) @binding(4) var<storage, read> goal: array<f32>;
@group(0) @binding(5) var<storage, read_write> costs: array<f32>;
@group(0) @binding(6) var<uniform> p: P;
var<workgroup> xa: array<f32, ${MAXW}>;
var<workgroup> ya: array<f32, ${MAXW}>;
var<workgroup> st: array<f32, ${D}>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let n = wg.x + wg.y * 256u;
  let live = n < p.n;
  for (var i: u32 = li; i < ${D}u; i = i + 64u) { st[i] = start[i]; }
  var best: f32 = 3.0e38;
  workgroupBarrier();
  for (var h: u32 = 0u; h < p.h; h = h + 1u) {
    var a: u32 = 0u;
    if (live) { a = seqs[n * p.h + h]; }
    for (var i: u32 = li; i < ${D}u; i = i + 64u) { xa[i] = st[i]; }
    for (var i: u32 = li; i < ${NA}u; i = i + 64u) { xa[${D}u + i] = select(0.0, 1.0, i == a); }
    workgroupBarrier();
    ${layerCode}
    var part: f32 = 0.0;
    for (var i: u32 = li; i < ${D}u; i = i + 64u) { let v = st[i] + xa[i]; st[i] = v; let e = v - goal[i]; part = part + e * e; }
    red[li] = part;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) { if (li < s) { red[li] = red[li] + red[li + s]; } workgroupBarrier(); }
    let c = red[0] / ${D}.0 + p.early * f32(h + 1u);
    best = min(best, c);
    workgroupBarrier();
  }
  if (li == 0u && live) { costs[n] = best; }
}`;
  const module = device.createShaderModule({ code });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const U = GPUBufferUsage, mk = (bytes, usage) => device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage });
  const bW = mk(Wall.byteLength, U.STORAGE | U.COPY_DST), bB = mk(Ball.byteLength, U.STORAGE | U.COPY_DST);
  device.queue.writeBuffer(bW, 0, Wall); device.queue.writeBuffer(bB, 0, Ball);
  const bStart = mk(D * 4, U.STORAGE | U.COPY_DST), bGoal = mk(D * 4, U.STORAGE | U.COPY_DST), bP = mk(16, U.UNIFORM | U.COPY_DST);
  let cap = 0, bSeq = null, bCost = null, bRead = null, bind = null;
  const ensure = (N, H) => {
    if (N * H <= cap && bCost && bCost.size >= N * 4) return;
    cap = N * H; bSeq = mk(N * H * 4, U.STORAGE | U.COPY_DST); bCost = mk(N * 4, U.STORAGE | U.COPY_SRC); bRead = mk(N * 4, U.MAP_READ | U.COPY_DST);
    bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [bW, bB, bSeq, bStart, bGoal, bCost, bP].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  };
  let lastStart = null, lastGoal = null;
  // rollout(start, goal, seqs, N, H) → Float32Array costs, exactly the contract of planner.mjs's rollout
  return {
    D, dims,
    async rollout(start, goal, seqs, N, H) {
      ensure(N, H);
      if (lastStart !== start) { device.queue.writeBuffer(bStart, 0, Float32Array.from(start)); lastStart = start; }
      if (lastGoal !== goal) { device.queue.writeBuffer(bGoal, 0, Float32Array.from(goal)); lastGoal = goal; }
      device.queue.writeBuffer(bSeq, 0, Uint32Array.from(seqs));
      const pv = new ArrayBuffer(16); new Uint32Array(pv, 0, 2).set([N, H]); new Float32Array(pv, 8, 1)[0] = early;
      device.queue.writeBuffer(bP, 0, pv);
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(Math.min(N, 256), Math.ceil(N / 256)); pass.end();
      enc.copyBufferToBuffer(bCost, 0, bRead, 0, N * 4); device.queue.submit([enc.finish()]);
      await bRead.mapAsync(GPUMapMode.READ, 0, N * 4);
      const out = new Float32Array(bRead.getMappedRange(0, N * 4).slice(0)); bRead.unmap();
      return out;
    },
  };
}
