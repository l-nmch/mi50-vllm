// Batched fp16 GEMM for gfx906 on tiled operands, fp32 accumulation:
//     out[n, N] = x[n, K] @ w[N, K]^T
// Weights are stored in tiles of BN rows (the row block of the kernel variant):
// element (r, k) lives at uint4 index ((r / BN) * K/8 + k / 8) * BN + r % BN, half k % 8
// so that a workgroup streams its rows with consecutive addresses. Reading rows
// K*2 = 4 KiB apart instead costs 2-6x on this card.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

union Vec8 { uint4 u; half2 h[4]; };

__forceinline__ __device__ float dot8(const Vec8& a, const Vec8& b, float acc) {
#pragma unroll
  for (int i = 0; i < 4; i++) acc = __ockl_fdot2(a.h[i], b.h[i], acc, false);
  return acc;
}

// x [n, K] -> [ceil(n / BM), K / 8, BM, 8], missing rows repeat the last one.
__global__ void __launch_bounds__(256)
    tile_x_kernel(const uint4* __restrict__ x, uint4* __restrict__ xt, int n, int ksteps, int BM, int total) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= total) return;
  const int m = i % BM, k = (i / BM) % ksteps, b = i / (BM * ksteps);
  xt[i] = x[(int64_t)min(b * BM + m, n - 1) * ksteps + k];
}

// 256 threads = TM (token direction, fast index) x 256/TM (row direction).
// grid: x = token blocks (fastest, neighbours share weight rows in L2), y = row blocks, z = K splits.
template <int RM, int RN, int TM, bool PARTIAL>
__global__ void __launch_bounds__(256)
    gemm_kernel(const uint4* __restrict__ xt, const uint4* __restrict__ wt, half* __restrict__ out,
                float* __restrict__ part, int n, int N, int ksteps, int kchunk) {
  constexpr int TN = 256 / TM, BM = TM * RM, BN = TN * RN;
  const int tm = threadIdx.x % TM, tn = threadIdx.x / TM;
  const int m0 = blockIdx.x * BM + tm * RM, r0 = blockIdx.y * BN + tn * RN;
  const uint4* xb = xt + (int64_t)blockIdx.x * ksteps * BM + tm * RM;
  const uint4* wp[RN];
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const int r = min(r0 + j, N - 1);
    wp[j] = wt + (int64_t)(r / BN) * ksteps * BN + r % BN;
  }
  const int k0 = blockIdx.z * kchunk, k1 = min(k0 + kchunk, ksteps);
  float acc[RM][RN];
#pragma unroll
  for (int i = 0; i < RM; i++)
#pragma unroll
    for (int j = 0; j < RN; j++) acc[i][j] = 0.f;
  if (m0 < n && r0 < N && k0 < k1) {
    Vec8 xv[RM], wv[RN], xn[RM], wn[RN];
#pragma unroll
    for (int i = 0; i < RM; i++) xv[i].u = xb[(int64_t)k0 * BM + i];
#pragma unroll
    for (int j = 0; j < RN; j++) wv[j].u = wp[j][(int64_t)k0 * BN];
    for (int k = k0; k < k1; k++) {
      const int nk = min(k + 1, k1 - 1);  // load the next step while this one computes
#pragma unroll
      for (int i = 0; i < RM; i++) xn[i].u = xb[(int64_t)nk * BM + i];
#pragma unroll
      for (int j = 0; j < RN; j++) wn[j].u = wp[j][(int64_t)nk * BN];
#pragma unroll
      for (int i = 0; i < RM; i++)
#pragma unroll
        for (int j = 0; j < RN; j++) acc[i][j] = dot8(xv[i], wv[j], acc[i][j]);
#pragma unroll
      for (int i = 0; i < RM; i++) xv[i] = xn[i];
#pragma unroll
      for (int j = 0; j < RN; j++) wv[j] = wn[j];
    }
  }
#pragma unroll
  for (int i = 0; i < RM; i++) {
    if (m0 + i >= n) continue;
#pragma unroll
    for (int j = 0; j < RN; j++) {
      if (r0 + j >= N) continue;
      const int64_t at = (int64_t)(m0 + i) * N + r0 + j;
      if (PARTIAL) part[(int64_t)blockIdx.z * n * N + at] = acc[i][j];
      else out[at] = __float2half_rn(acc[i][j]);
    }
  }
}

__global__ void __launch_bounds__(256)
    reduce_kernel(const float* __restrict__ part, half* __restrict__ out, int total, int splits) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= total) return;
  float s = 0.f;
  for (int z = 0; z < splits; z++) s += part[(int64_t)z * total + i];
  out[i] = __float2half_rn(s);
}

template <int RM, int RN, int TM>
static void run(const void* x, void* xt, const void* wt, void* out, float* part, int n, int N, int K, int ksplit,
                hipStream_t stream) {
  constexpr int TN = 256 / TM, BM = TM * RM, BN = TN * RN;
  const int ksteps = K / 8, kchunk = (ksteps + ksplit - 1) / ksplit;
  const int total = (n + BM - 1) / BM * ksteps * BM;
  tile_x_kernel<<<(total + 255) / 256, 256, 0, stream>>>((const uint4*)x, (uint4*)xt, n, ksteps, BM, total);
  const dim3 grid((n + BM - 1) / BM, (N + BN - 1) / BN, ksplit);
  if (ksplit == 1) {
    gemm_kernel<RM, RN, TM, false><<<grid, 256, 0, stream>>>((const uint4*)xt, (const uint4*)wt, (half*)out, part, n, N, ksteps, kchunk);
  } else {
    gemm_kernel<RM, RN, TM, true><<<grid, 256, 0, stream>>>((const uint4*)xt, (const uint4*)wt, (half*)out, part, n, N, ksteps, kchunk);
    reduce_kernel<<<(n * N + 255) / 256, 256, 0, stream>>>(part, (half*)out, n * N, ksplit);
  }
}

#define VARIANT(id, RM, RN, TM) \
  case id: run<RM, RN, TM>(x, xt, wt, out, part, n, N, K, ksplit, (hipStream_t)stream); break;

// xt needs (n + 31) * K halves, part ksplit * n * N floats when ksplit > 1.
extern "C" int gemm906_tiled(const void* x, void* xt, const void* wt, void* out, float* part, int n, int N, int K,
                             int ksplit, int variant, void* stream) {
  if (K % 8 || n < 1) return 1;
  switch (variant) {
    VARIANT(0, 2, 4, 2)
    VARIANT(1, 2, 4, 4)
    VARIANT(2, 2, 6, 4)
    VARIANT(3, 2, 2, 4)
    VARIANT(4, 2, 4, 8)
    VARIANT(5, 2, 6, 8)
    VARIANT(6, 1, 4, 4)
    VARIANT(7, 2, 6, 16)
    VARIANT(8, 2, 4, 16)
    VARIANT(9, 4, 4, 8)
    VARIANT(10, 2, 8, 8)
    VARIANT(11, 4, 4, 4)
    VARIANT(12, 1, 1, 1)
    VARIANT(13, 1, 2, 2)
    VARIANT(14, 2, 2, 2)
    VARIANT(15, 4, 2, 2)
    VARIANT(16, 4, 8, 8)
    VARIANT(17, 1, 8, 8)
    VARIANT(18, 2, 1, 1)
    VARIANT(19, 4, 1, 1)
    VARIANT(20, 8, 1, 1)
    VARIANT(21, 16, 1, 1)
    VARIANT(22, 8, 2, 1)
    VARIANT(23, 12, 1, 1)
    default: return 2;
  }
  return hipPeekAtLastError() == hipSuccess ? 0 : 3;
}

// ---- single-token GEMV on the tiled layout: U independent weight loads in flight per lane ----
// x [K] is read as is (a tile of one token), the weight is tiled in 256-row blocks.
template <int U, bool PARTIAL>
__global__ void __launch_bounds__(256)
    gemv1_kernel(const uint4* __restrict__ x, const uint4* __restrict__ wt, half* __restrict__ out,
                 float* __restrict__ part, int N, int ksteps, int kchunk) {
  const int rr = blockIdx.x * 256 + threadIdx.x;
  const int r = min(rr, N - 1);
  const uint4* wp = wt + (int64_t)(r / 256) * ksteps * 256 + r % 256;
  const int k0 = blockIdx.y * kchunk, k1 = min(k0 + kchunk, ksteps);
  float acc = 0.f;
  for (int k = k0; k < k1; k += U) {
    Vec8 w[U];
#pragma unroll
    for (int u = 0; u < U; u++) w[u].u = (k + u < k1) ? wp[(int64_t)(k + u) * 256] : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int u = 0; u < U; u++) {
      Vec8 xv;
      xv.u = (k + u < k1) ? x[k + u] : make_uint4(0, 0, 0, 0);
      acc = dot8(w[u], xv, acc);
    }
  }
  if (rr >= N) return;
  if (PARTIAL) part[(int64_t)blockIdx.y * N + rr] = acc;
  else out[rr] = __float2half_rn(acc);
}

template <int U>
static void run_gemv1(const void* x, const void* wt, void* out, float* part, int N, int K, int ksplit, hipStream_t s) {
  const int ksteps = K / 8, kchunk = (ksteps + ksplit - 1) / ksplit;
  const dim3 grid((N + 255) / 256, ksplit);
  if (ksplit == 1) {
    gemv1_kernel<U, false><<<grid, 256, 0, s>>>((const uint4*)x, (const uint4*)wt, (half*)out, part, N, ksteps, kchunk);
  } else {
    gemv1_kernel<U, true><<<grid, 256, 0, s>>>((const uint4*)x, (const uint4*)wt, (half*)out, part, N, ksteps, kchunk);
    reduce_kernel<<<(N + 255) / 256, 256, 0, s>>>(part, (half*)out, N, ksplit);
  }
}

extern "C" int gemv1_tiled(const void* x, const void* wt, void* out, float* part, int N, int K, int ksplit, int U,
                           void* stream) {
  if (K % 8) return 1;
  hipStream_t s = (hipStream_t)stream;
  switch (U) {
    case 2: run_gemv1<2>(x, wt, out, part, N, K, ksplit, s); break;
    case 4: run_gemv1<4>(x, wt, out, part, N, K, ksplit, s); break;
    case 8: run_gemv1<8>(x, wt, out, part, N, K, ksplit, s); break;
    case 16: run_gemv1<16>(x, wt, out, part, N, K, ksplit, s); break;
    default: return 2;
  }
  return hipPeekAtLastError() == hipSuccess ? 0 : 3;
}
