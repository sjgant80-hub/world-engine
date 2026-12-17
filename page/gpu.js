// gpu.mjs — a WebGPU backend for the training engine. Only the matrix multiply runs on the GPU (the one primitive every layer, forward
// and backward, goes through); loss functions, optimiser and data stay in the gated JS kernels. Works in a page or a Worker.
// Same contract as nn.mjs's cpuBackend: gemm(A, B, M, K, N, tA, tB) → Promise<Float32Array>.
const WGSL = `
struct Dims { M: u32, K: u32, N: u32, tA: u32, tB: u32 };
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> Bm: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let col = gid.x; let row = gid.y;
  if (row >= d.M || col >= d.N) { return; }
  var s: f32 = 0.0;
  for (var k: u32 = 0u; k < d.K; k = k + 1u) {
    var a: f32; var b: f32;
    if (d.tA == 1u) { a = A[k * d.M + row]; } else { a = A[row * d.K + k]; }
    if (d.tB == 1u) { b = Bm[col * d.K + k]; } else { b = Bm[k * d.N + col]; }
    s = s + a * b;
  }
  C[row * d.N + col] = s;
}`;
async function makeGpuBackend() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter(); if (!adapter) return null;
  const device = await adapter.requestDevice();
  const module = device.createShaderModule({ code: WGSL });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const U = GPUBufferUsage, pool = new Map();
  // buffers are pooled by (usage, rounded size): a training step repeats the same few shapes thousands of times
  const take = (bytes, usage) => { const size = Math.max(256, Math.ceil(bytes / 256) * 256), k = usage + ':' + size, l = pool.get(k); return { size, k, buf: l && l.length ? l.pop() : device.createBuffer({ size, usage }) }; };
  const give = (h) => { if (!pool.has(h.k)) pool.set(h.k, []); pool.get(h.k).push(h.buf); };
  const dimsArr = new Uint32Array(8);
  const be = {
    name: 'webgpu',
    async gemm(A, B, M, K, N, tA = false, tB = false) {
      const bytes = M * N * 4;
      const hA = take(A.byteLength, U.STORAGE | U.COPY_DST), hB = take(B.byteLength, U.STORAGE | U.COPY_DST), hC = take(bytes, U.STORAGE | U.COPY_SRC), hR = take(bytes, U.MAP_READ | U.COPY_DST), hD = take(32, U.UNIFORM | U.COPY_DST);
      device.queue.writeBuffer(hA.buf, 0, A); device.queue.writeBuffer(hB.buf, 0, B);
      dimsArr.set([M, K, N, tA ? 1 : 0, tB ? 1 : 0, 0, 0, 0]); device.queue.writeBuffer(hD.buf, 0, dimsArr);
      const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: hA.buf } }, { binding: 1, resource: { buffer: hB.buf } }, { binding: 2, resource: { buffer: hC.buf } }, { binding: 3, resource: { buffer: hD.buf } }] });
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(Math.ceil(N / 8), Math.ceil(M / 8)); pass.end();
      enc.copyBufferToBuffer(hC.buf, 0, hR.buf, 0, bytes); device.queue.submit([enc.finish()]);
      await hR.buf.mapAsync(GPUMapMode.READ, 0, bytes);
      const out = new Float32Array(hR.buf.getMappedRange(0, bytes).slice(0)); hR.buf.unmap();
      for (const h of [hA, hB, hC, hR, hD]) give(h);
      return out;
    },
    device,
  };
  // a failing GPU is fatal to a run: the kernels return null on malformed input but let an error marked fatal through
  const rawGemm = be.gemm; be.gemm = async (...args) => { try { return await rawGemm.apply(be, args); } catch (e) { if (e && typeof e === 'object') e.fatal = true; throw e; } };
  // self-test: the GPU must agree with a tiny CPU product before we trust it with training
  const t = await be.gemm(Float32Array.from([1, 2, 3, 4]), Float32Array.from([5, 6, 7, 8]), 2, 2, 2, false, false);
  if (Math.abs(t[0] - 19) > 1e-4 || Math.abs(t[3] - 50) > 1e-4) return null;
  return be;
}
