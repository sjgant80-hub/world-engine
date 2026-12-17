// cpu-fast.mjs — a faster CPU backend for Node runs: the same contract as nn.mjs's cpuBackend (gemm(A, B, M, K, N, tA, tB)),
// four rows at a time with float64 accumulators. Same products, a different summation order, so results agree with
// gemmCPU to float32 rounding (test/backend.test.mjs holds it to that). Not a kernel: a backend, like the page's WebGPU one.
function gemm4(A, B, M, K, N, tA, tB) {
  // bring both operands to row-major A (M×K), B (K×N) once; the transposes are cheap next to the product
  let a = A, b = B;
  if (tA) { a = new Float32Array(M * K); for (let k = 0; k < K; k++) for (let i = 0; i < M; i++) a[i * K + k] = A[k * M + i]; }
  if (tB) { b = new Float32Array(K * N); for (let j = 0; j < N; j++) for (let k = 0; k < K; k++) b[k * N + j] = B[j * K + k]; }
  const C = new Float32Array(M * N), r0 = new Float64Array(N), r1 = new Float64Array(N), r2 = new Float64Array(N), r3 = new Float64Array(N);
  let i = 0;
  for (; i + 3 < M; i += 4) {
    r0.fill(0); r1.fill(0); r2.fill(0); r3.fill(0);
    for (let k = 0; k < K; k++) {
      const x0 = a[i * K + k], x1 = a[(i + 1) * K + k], x2 = a[(i + 2) * K + k], x3 = a[(i + 3) * K + k];
      if (x0 === 0 && x1 === 0 && x2 === 0 && x3 === 0) continue;
      const o = k * N;
      for (let j = 0; j < N; j++) { const v = b[o + j]; r0[j] += x0 * v; r1[j] += x1 * v; r2[j] += x2 * v; r3[j] += x3 * v; }
    }
    C.set(r0, i * N); C.set(r1, (i + 1) * N); C.set(r2, (i + 2) * N); C.set(r3, (i + 3) * N);
  }
  for (; i < M; i++) {
    r0.fill(0);
    for (let k = 0; k < K; k++) { const x = a[i * K + k]; if (x === 0) continue; const o = k * N; for (let j = 0; j < N; j++) r0[j] += x * b[o + j]; }
    C.set(r0, i * N);
  }
  return C;
}
export const fastBackend = { name: 'cpu-fast', async gemm(A, B, M, K, N, tA = false, tB = false) { return gemm4(A, B, M, K, N, tA, tB); } };
export { gemm4 };
