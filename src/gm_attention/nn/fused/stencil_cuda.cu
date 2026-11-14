// The fused stencil aggregation's CUDA kernels (stencil.h has the per-slot
// arithmetic they share with the CPU driver, stencil_cpu.cpp the entry points).
//
// Three main kernels for the attention and the general convolution; the forward launches one per layer, the backward the target
// kernel once per row group (one group unless the coefficient workspace is
// capped) and the source kernel once. Two small kernels build
// the slot table from the coefficients and take its gradient back (the table
// provider's cost outside the main kernels):
//
//   aggregate_kernel  F2  grid (B H, n_lat x max_chunks, tile groups): a block owns CHUNK slots of one row and
//                         TG tiles of TILE longitudes of one (b, h), its (TG, TILE, d_out) output in registers
//                         (a MICRO_L x UM micro-tile per thread and tile) and the tiles' query rows in shared
//                         memory. Per slot the matrix is staged once; per tile the 16 lanes of a longitude group
//                         form the slot's scores over the channels (one key row read per longitude, a shuffle
//                         reduction), an online softmax keeps a running max and sum per longitude and rescales
//                         the accumulators when the max moves, and the shifted source rows, scaled by
//                         p = exp(sigma - max), stream through shared memory. The block writes its unnormalized
//                         partial with its max and sum; the host merges the chunks in a fixed order and forms the
//                         logsumexp. The scores go to P when the caller keeps them for the backward. The
//                         convolution is the same kernel with p = 1 and no softmax.
//   target_kernel     B1  grid (H, rows x max_chunks): a block owns a chunk of slots of one row and every batch
//                         entry and tile of the row, so each slot's matrix gradient is complete inside the block
//                         (no atomics): the weights (from the saved logits, or recomputed), dp = <g, x M>, dsig,
//                         dq (into a per-chunk partial, one channel range per warp) and dM in a register tile of
//                         TI x UM entries per thread, TI fitted to d_in, written to the table's gradient or pushed
//                         through the transposed assembly to dcoef[h, k, :] for the host's two GEMMs.
//   source_kernel     B2  grid (B, n_lat x max_rchunks, tile groups x H): a chunk of reverse slots of one source
//                         row, TG tiles and one head; u = g M^T once per edge, dp = <x, u>, dsig, dk into a
//                         per-chunk partial (one channel range per warp), dx = sum p u in registers into a
//                         per-chunk, per-head partial.
//
// A launch's chunk is CHUNK slots, halved until the grid holds two blocks per SM (the small grids of the
// segmentation model), and balances the polar rows against the rest; the partials are summed in a fixed order,
// so the results are reproducible to the bit. Shared memory stays near 34 to 48 KB per block: the
// generation pool aliases the tile buffers, rows are padded to d + 1 against bank conflicts, a slot's source row
// and offset are read once per slot, and staging loads are float4 / double2 where a width allows. The provider
// is a template parameter so the table kernels do not carry the generation's registers. GM_STENCIL_MIN_BLOCKS
// (default 2) is the blocks-per-SM target handed to __launch_bounds__.
//
// GM_STENCIL_SYNTAX_CHECK compiles this file as plain C++ with tests/support/cuda_stubs.h standing in for the
// CUDA vocabulary (tests/nn/test_fused_stencil.py), since nvcc is absent on the CPU hosts.
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>
#include <torch/extension.h>
#include "stencil.h"

#ifndef GM_STENCIL_SYNTAX_CHECK
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#define GM_LAUNCH(kernel, grid, smem, stream, ...) kernel<<<grid, THREADS, smem, stream>>>(__VA_ARGS__)
#else
#define GM_LAUNCH(kernel, grid, smem, stream, ...) kernel(__VA_ARGS__)
#endif

#ifndef GM_STENCIL_MIN_BLOCKS
#define GM_STENCIL_MIN_BLOCKS 2
#endif

namespace gm_fused_stencil {

constexpr int THREADS = 128;
constexpr int WARP = 32;
constexpr int TILE = 32;      // longitudes per tile
constexpr int MICRO_L = 4;    // longitudes per thread: thread t owns longitudes MICRO_L * (t / CGROUPS) + a
constexpr int CGROUPS = 16;   // channel groups: thread t owns channels t % CGROUPS + CGROUPS * u, u < UM
constexpr int MAX_UM = 8;     // micro-tile depth: d_in, d_out <= CGROUPS * MAX_UM = 128
constexpr int UA_MAX = MAX_D_ATTN / CGROUPS;  // channel groups of a score: d_attn <= 64
constexpr int CHUNK = 32;     // the most slots a block owns in F2, B1 and B2; a launch takes fewer on a small grid
constexpr int DM_ROWS = 8;    // B1's dM tile: thread t owns rows t / CGROUPS + DM_ROWS * ii and the micro-tile's columns
constexpr int MAX_DM = 32;    // B1 keeps ceil(d_in / DM_ROWS) * UM <= MAX_DM gradient entries per thread
static_assert(MICRO_L * (THREADS / CGROUPS) == TILE, "the micro-tiles must cover the tile");
static_assert(THREADS / CGROUPS == DM_ROWS, "the dM tile's row groups are the micro-tile's longitude groups");
static_assert(THREADS / WARP == SCATTER_PARTS && WARP == TILE, "one warp per scatter range, one lane per longitude");
static_assert(UA_MAX * CGROUPS == MAX_D_ATTN, "the score's channel groups must cover d_attn");

// Per micro-tile depth: tiles per block (the register budget) and the most dM rows per thread the budget allows;
// B1 is instantiated with the smallest of 1, 2, 4, 8, 16 (or this cap) that covers ceil(d_in / DM_ROWS).
template <int UM>
struct Tiles {
  static constexpr int TG = UM <= 4 ? 4 : 2;
  static constexpr int TI = MAX_DM / UM;
};

template <typename T>
struct Fields {
  int64_t B, H, N, d_attn, d_in, d_out;
  const T* q;      // (B, H, N, d_attn)
  const T* k;      // (B, H, N, d_attn)
  const T* x;      // (B, N, d_in)
  T* out;          // F2: the per-chunk partials (max_chunks, B, H, N, d_out), unnormalized for the attention
  T* m_partial;    // F2: (max_chunks, B, H, N) the chunk's running max per node (attention)
  T* l_partial;    // F2: (max_chunks, B, H, N) the chunk's sum of exp(sigma - max) (attention)
  T* lse;          // (B, H, N): read by the backward
  T* P;            // (B, H, n_slots, L): sigma, written by F2 when kept; read by B1 and B2 when saved, else nullptr
  // backward
  const T* g;      // (B, H, N, d_out)
  const T* delta;  // (B, H, N): <g, out>
  T* dq;           // (max_chunks, B, H, N, d_attn) per-chunk partials
  T* dk;           // (max_rchunks, B, H, N, d_attn) per-chunk partials
  T* dx;           // (max_rchunks, H, B, N, d_in) per-chunk, per-head partials
  T* dmatrices;    // (H, n_slots + 1, d_in, d_out)
  T* dcoef;        // (H, group_slots, C): the row group's coefficient gradients
  int64_t r0;           // B1: the row group's first row
  int64_t k_base;       // B1: its first slot
  int64_t group_slots;  // B1: its slot count
  int64_t max_chunks;   // chunks per row in the grid: slot chunks (F2, B1) or reverse-slot chunks (B2)
  int chunk;            // slots per block in this launch: CHUNK, or fewer so the grid fills the SMs
  bool attention;
};

// ---------------------------------------------------------------- helpers

template <typename T>
__device__ __forceinline__ T* carve(unsigned char*& base, int64_t count) {
  T* p = reinterpret_cast<T*>(base);
  base += count * sizeof(T);
  base = reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(base) + 15) & ~uintptr_t(15));
  return p;
}

// v mod L for v in [0, 2L).
__device__ __forceinline__ int wrap(int v, int L) { return v < L ? v : v - L; }

__device__ __forceinline__ int tile_count(int64_t L, int l0) { return (int)(L - l0 < TILE ? L - l0 : TILE); }

// Row t of idx = t * width + c without an integer division (exact while idx < 2^22).
__device__ __forceinline__ int row_of(int idx, float inv_width) { return (int)(((float)idx + 0.5f) * inv_width); }

// The 16-byte vector of a scalar type, for staging loads.
template <typename T>
struct VecOf;
template <>
struct VecOf<float> {
  using type = float4;
  static constexpr int N = 4;
};
template <>
struct VecOf<double> {
  using type = double2;
  static constexpr int N = 2;
};

__device__ __forceinline__ void store_vec(float* dst, const float4& v) {
  dst[0] = v.x;
  dst[1] = v.y;
  dst[2] = v.z;
  dst[3] = v.w;
}
__device__ __forceinline__ void store_vec(double* dst, const double2& v) {
  dst[0] = v.x;
  dst[1] = v.y;
}

// rows[t * stride + c] = src[t * width + c] for t < count, c < width: a contiguous run of rows, loaded as vectors
// when the width allows (the rows of a contiguous field are then 16-byte aligned). Cooperative over threads
// [tid, nthreads).
template <typename T>
__device__ __forceinline__ void stage_rows(T* rows, int stride, const T* src, int width, int count, int tid, int nthreads) {
  using V = typename VecOf<T>::type;
  constexpr int N = VecOf<T>::N;
  if (width % N == 0) {
    const int wv = width / N, total = count * wv;
    const float inv = 1.0f / (float)wv;
    for (int idx = tid; idx < total; idx += nthreads) {
      const int t = row_of(idx, inv), cv = idx - t * wv;
      const V v = *reinterpret_cast<const V*>(src + (int64_t)idx * N);
      store_vec(rows + t * stride + cv * N, v);
    }
    return;
  }
  const int total = count * width;
  const float inv = 1.0f / (float)width;
  for (int idx = tid; idx < total; idx += nthreads) {
    const int t = row_of(idx, inv), c = idx - t * width;
    rows[t * stride + c] = src[idx];
  }
}

// rows[t * stride + c] = field[(row * L + wrap(start + t)) * width + c], times scale[t] when scale is given, for
// t < count: grid row `row` from longitude `start` on, wrapping (a slot's shifted source rows, or the target rows
// a source tile pairs with). The caller reads the slot's source row and offset once. Cooperative.
template <typename T>
__device__ __forceinline__ void stage_shifted(T* rows, int stride, const T* field, int width, int count, int64_t row,
                                              int start, int L, const T* scale, int tid, int nthreads) {
  using V = typename VecOf<T>::type;
  constexpr int N = VecOf<T>::N;
  if (width % N == 0) {
    const int wv = width / N, total = count * wv;
    const float inv = 1.0f / (float)wv;
    for (int idx = tid; idx < total; idx += nthreads) {
      const int t = row_of(idx, inv), cv = idx - t * wv;
      V v = *reinterpret_cast<const V*>(field + (row * (int64_t)L + wrap(start + t, L)) * width + cv * N);
      if (scale) {
        const T s = scale[t];
        v.x *= s;
        v.y *= s;
        if constexpr (N == 4) {
          v.z *= s;
          v.w *= s;
        }
      }
      store_vec(rows + t * stride + cv * N, v);
    }
    return;
  }
  const int total = count * width;
  const float inv = 1.0f / (float)width;
  for (int idx = tid; idx < total; idx += nthreads) {
    const int t = row_of(idx, inv), c = idx - t * width;
    const T v = field[(row * (int64_t)L + wrap(start + t, L)) * width + c];
    rows[t * stride + c] = scale ? v * scale[t] : v;
  }
}

// rows[t * stride + c] *= scale[t] for t < count, c < width. Cooperative.
template <typename T>
__device__ __forceinline__ void scale_rows(T* rows, int stride, int width, int count, const T* scale, int tid, int nthreads) {
  const int total = count * width;
  const float inv = 1.0f / (float)width;
  for (int idx = tid; idx < total; idx += nthreads) {
    const int t = row_of(idx, inv), c = idx - t * width;
    rows[t * stride + c] *= scale[t];
  }
}

// The slot matrix of head h at slot k into M (row stride MS), cooperative; ends unsynced. Generated through the
// pool (dead afterwards, so its region is free once the block synchronizes) or copied from the table.
template <typename T, bool GENERATE>
__device__ void stage_matrix(const Provider<T>& p, int h, int64_t k, T* M, int MS, T* pool) {
  if constexpr (GENERATE) {
    generate_pool(p, h, k, pool, threadIdx.x, THREADS);
    __syncthreads();
    assemble_matrix(p, pool, M, MS, threadIdx.x, THREADS);
  } else {
    (void)pool;
    const T* src = p.matrix(h, k);
    const int n = p.d_in * p.d_out;
    const float inv = 1.0f / (float)p.d_out;
    for (int e = threadIdx.x; e < n; e += THREADS) {
      const int i = row_of(e, inv), j = e - i * p.d_out;
      M[i * MS + j] = src[e];
    }
  }
}

// The element count of each kernel's union region (the host sizes the shared memory from the same functions).
// `two_tiles` is a backward that stages both query and key tiles, to recompute the scores.
__host__ __device__ inline int64_t region_aggregate(int d_in, int C, bool generate) {
  const int64_t tile = (int64_t)TILE * (d_in + 1), pool = generate ? C + 1 : 0;
  return tile > pool ? tile : pool;
}
__host__ __device__ inline int64_t region_backward(int d_in, int d_out, int d_attn, int C, bool generate, bool attention,
                                                   bool two_tiles) {
  int64_t tiles = (int64_t)TILE * (d_in + 1) + (int64_t)TILE * (d_out + 1);
  if (attention) tiles += (two_tiles ? 2 : 1) * (int64_t)TILE * (d_attn + 1);
  const int64_t pool = generate ? C + 1 : 0;  // dcoef (C) fits under the pool
  return tiles > pool ? tiles : pool;
}

// ---------------------------------------------------------------- F2: aggregation with the scores and softmax

template <typename T, int UM, bool GENERATE>
__global__ void __launch_bounds__(THREADS, GM_STENCIL_MIN_BLOCKS) aggregate_kernel(Fields<T> f, Stencil st, Scores<T> sc, Provider<T> pr) {
  constexpr int TG = Tiles<UM>::TG;
  extern __shared__ unsigned char smem_raw[];
  const int MS = pr.d_out + 1, XS = pr.d_in + 1, QS = (int)f.d_attn + 1;
  unsigned char* base = smem_raw;
  T* M = carve<T>(base, (int64_t)pr.d_in * MS);
  T* R = carve<T>(base, region_aggregate(pr.d_in, pr.C, GENERATE));
  T* Q = f.attention ? carve<T>(base, (int64_t)TG * TILE * QS) : nullptr;  // the group's query rows, resident
  T* pw = carve<T>(base, TILE);
  T* corr = f.attention ? carve<T>(base, TILE) : nullptr;       // the tile's rescale factors at this slot
  T* mrun = f.attention ? carve<T>(base, TG * TILE) : nullptr;  // the running max per longitude of the group
  T* lrun = f.attention ? carve<T>(base, TG * TILE) : nullptr;  // the running sum of exp(sigma - max)
  T* cs = f.attention ? carve<T>(base, 2 * MAX_F) : nullptr;    // the slot's cosines then sines per phase row
  T* pool = R;  // during generation
  T* X = R;     // per tile: the slot's source rows, scaled by p
  const int64_t bh = blockIdx.x, b = bh / f.H, h = bh % f.H, L = st.n_lon;
  const int64_t r = blockIdx.y / f.max_chunks, chunk = blockIdx.y % f.max_chunks;
  const int64_t kend = st.row_ptr[r + 1], k0 = st.row_ptr[r] + chunk * f.chunk;
  if (k0 >= kend) return;
  const int64_t k1 = k0 + f.chunk < kend ? k0 + f.chunk : kend;
  const int n_tiles = (int)((L + TILE - 1) / TILE), tile0 = (int)blockIdx.z * TG;
  const int tiles = n_tiles - tile0 < TG ? n_tiles - tile0 : TG;
  const int lg = threadIdx.x / CGROUPS, cg = threadIdx.x % CGROUPS;
  const int UA = (int)((f.d_attn + CGROUPS - 1) / CGROUPS);
  T acc[TG][MICRO_L][UM];
#pragma unroll
  for (int g = 0; g < TG; ++g)
#pragma unroll
    for (int a = 0; a < MICRO_L; ++a)
#pragma unroll
      for (int u = 0; u < UM; ++u) acc[g][a][u] = T(0);
  if (f.attention) {
    for (int g = 0; g < tiles; ++g) {
      const int l0 = (tile0 + g) * TILE, count = tile_count(L, l0);
      stage_rows<T>(Q + g * TILE * QS, QS, f.q + (bh * f.N + r * L + l0) * f.d_attn, (int)f.d_attn, count, threadIdx.x, THREADS);
    }
    for (int i = threadIdx.x; i < TG * TILE; i += THREADS) {
      mrun[i] = -INFINITY;
      lrun[i] = T(0);
    }
  }
  for (int64_t slot = k0; slot < k1; ++slot) {
    __syncthreads();  // the previous tile's readers are done with R and cs
    stage_matrix<T, GENERATE>(pr, (int)h, slot, M, MS, pool);
    const int64_t src_row = st.source_row[slot];
    const int off = (int)st.offset[slot];
    if (f.attention && threadIdx.x < 2 * MAX_F) {
      const int ph = threadIdx.x % MAX_F;
      const T* table = threadIdx.x < MAX_F ? sc.cosines : sc.sines;
      cs[threadIdx.x] = (ph < sc.n_phases && table != nullptr) ? table[ph * sc.phase_stride + slot] : T(0);
    }
#pragma unroll
    for (int g = 0; g < TG; ++g) {
      if (g < tiles) {
        const int l0 = (tile0 + g) * TILE, count = tile_count(L, l0), start = wrap(l0 + off, (int)L);
        __syncthreads();  // M assembled and cs written; the previous tile's readers are done with X, pw, corr
        if (f.attention) {
          // the slot's scores at the tile's longitudes: the 16 lanes of a longitude group over the channels
          const T* Qg = Q + g * TILE * QS;
          T sig[MICRO_L];
#pragma unroll
          for (int a = 0; a < MICRO_L; ++a) {
            const int t = lg * MICRO_L + a;
            T partial = T(0);
            if (t < count) {
              const int64_t m = src_row * L + wrap(start + t, (int)L);
              const T* kn = f.k + (bh * f.N + m) * f.d_attn;
              const T* qt = Qg + t * QS;
#pragma unroll
              for (int u = 0; u < UA_MAX; ++u) {
                const int c = cg + CGROUPS * u;
                if (u < UA && c < f.d_attn) {
                  const int ph = sc.phase_of[c], side = sc.partner[c];
                  const T qc = qt[c];
                  const T w = ph >= 0 ? cs[ph] * qc + cs[MAX_F + ph] * (T)side * qt[c + side] : qc;
                  partial += kn[c] * w;
                }
              }
            }
            partial += __shfl_xor_sync(0xffffffffu, partial, 1);
            partial += __shfl_xor_sync(0xffffffffu, partial, 2);
            partial += __shfl_xor_sync(0xffffffffu, partial, 4);
            partial += __shfl_xor_sync(0xffffffffu, partial, 8);
            sig[a] = sc.scale * partial + sc.bias[slot];
          }
          // the online softmax: lane 0 of the group moves the running max and sum, writes p and the rescale factor
          if (cg == 0) {
#pragma unroll
            for (int a = 0; a < MICRO_L; ++a) {
              const int t = lg * MICRO_L + a;
              if (t < count) {
                const int idx = g * TILE + t;
                const T m_old = mrun[idx], m_new = sig[a] > m_old ? sig[a] : m_old;
                const T factor = exp(m_old - m_new), p = exp(sig[a] - m_new);
                mrun[idx] = m_new;
                lrun[idx] = lrun[idx] * factor + p;
                corr[t] = factor;
                pw[t] = p;
                if (f.P != nullptr) f.P[(bh * st.n_slots + slot) * L + l0 + t] = sig[a];
              }
            }
          }
          __syncwarp();
#pragma unroll
          for (int a = 0; a < MICRO_L; ++a) {
            const int t = lg * MICRO_L + a;
            if (t < count) {
              const T factor = corr[t];
#pragma unroll
              for (int u = 0; u < UM; ++u) acc[g][a][u] *= factor;
            }
          }
        } else if (threadIdx.x < TILE) {
          pw[threadIdx.x] = threadIdx.x < count ? T(1) : T(0);
        }
        __syncthreads();  // pw complete
        stage_shifted<T>(X, XS, f.x + b * f.N * pr.d_in, pr.d_in, count, src_row, start, (int)L, pw, threadIdx.x, THREADS);
        __syncthreads();
        for (int i = 0; i < pr.d_in; ++i) {
          T xa[MICRO_L];
#pragma unroll
          for (int a = 0; a < MICRO_L; ++a) {
            const int t = lg * MICRO_L + a;
            xa[a] = t < count ? X[t * XS + i] : T(0);
          }
          const T* Mi = M + i * MS;
#pragma unroll
          for (int u = 0; u < UM; ++u) {
            const int j = cg + CGROUPS * u;
            const T mv = j < pr.d_out ? Mi[j] : T(0);
#pragma unroll
            for (int a = 0; a < MICRO_L; ++a) acc[g][a][u] += xa[a] * mv;
          }
        }
      }
    }
  }
  __syncthreads();  // mrun and lrun complete
  T* partial = f.out + (chunk * f.B * f.H + bh) * f.N * f.d_out;
#pragma unroll
  for (int g = 0; g < TG; ++g) {
    if (g < tiles) {
      const int l0 = (tile0 + g) * TILE, count = tile_count(L, l0);
#pragma unroll
      for (int a = 0; a < MICRO_L; ++a) {
        const int t = lg * MICRO_L + a;
        if (t >= count) continue;
        const int64_t n = r * L + l0 + t;
        T* o = partial + n * f.d_out;
#pragma unroll
        for (int u = 0; u < UM; ++u) {
          const int j = cg + CGROUPS * u;
          if (j < pr.d_out) o[j] = acc[g][a][u];
        }
        if (f.attention && cg == 0) {
          f.m_partial[(chunk * f.B * f.H + bh) * f.N + n] = mrun[g * TILE + t];
          f.l_partial[(chunk * f.B * f.H + bh) * f.N + n] = lrun[g * TILE + t];
        }
      }
    }
  }
}

// ---------------------------------------------------------------- B1: the target side

// dp for the micro-tile's longitudes: <g[t], x[t] M> from the (unscaled) X, M and G in shared memory, reduced over
// the CGROUPS channel groups with shuffles. Every thread of the longitude group ends with the MICRO_L values.
template <typename T, int UM>
__device__ __forceinline__ void tile_dp(const T* X, int XS, const T* M, int MS, const T* G, int GS, int d_in, int d_out,
                                        int count, int lg, int cg, T dp[MICRO_L]) {
  T acc[MICRO_L][UM];
#pragma unroll
  for (int a = 0; a < MICRO_L; ++a)
#pragma unroll
    for (int u = 0; u < UM; ++u) acc[a][u] = T(0);
  for (int i = 0; i < d_in; ++i) {
    T xa[MICRO_L];
#pragma unroll
    for (int a = 0; a < MICRO_L; ++a) {
      const int t = lg * MICRO_L + a;
      xa[a] = t < count ? X[t * XS + i] : T(0);
    }
    const T* Mi = M + i * MS;
#pragma unroll
    for (int u = 0; u < UM; ++u) {
      const int j = cg + CGROUPS * u;
      const T mv = j < d_out ? Mi[j] : T(0);
#pragma unroll
      for (int a = 0; a < MICRO_L; ++a) acc[a][u] += xa[a] * mv;
    }
  }
#pragma unroll
  for (int a = 0; a < MICRO_L; ++a) {
    const int t = lg * MICRO_L + a;
    T partial = T(0);
#pragma unroll
    for (int u = 0; u < UM; ++u) {
      const int j = cg + CGROUPS * u;
      if (j < d_out && t < count) partial += acc[a][u] * G[t * GS + j];
    }
    partial += __shfl_xor_sync(0xffffffffu, partial, 1);
    partial += __shfl_xor_sync(0xffffffffu, partial, 2);
    partial += __shfl_xor_sync(0xffffffffu, partial, 4);
    partial += __shfl_xor_sync(0xffffffffu, partial, 8);
    dp[a] = partial;
  }
}

template <typename T, int UM, int TI, bool GENERATE>
__global__ void __launch_bounds__(THREADS, GM_STENCIL_MIN_BLOCKS) target_kernel(Fields<T> f, Stencil st, Scores<T> sc, Provider<T> pr) {
  static_assert(TI >= 1 && TI * UM <= MAX_DM, "the dM tile must fit the register budget");
  extern __shared__ unsigned char smem_raw[];
  const bool saved = f.attention && f.P != nullptr;
  const bool two_tiles = f.attention && !saved;  // the queries too, to recompute the scores
  const int MS = pr.d_out + 1, XS = pr.d_in + 1, GS = pr.d_out + 1, QS = (int)f.d_attn + 1;
  unsigned char* base = smem_raw;
  T* M = carve<T>(base, (int64_t)pr.d_in * MS);
  T* R = carve<T>(base, region_backward(pr.d_in, pr.d_out, (int)f.d_attn, pr.C, GENERATE, f.attention, two_tiles));
  T* pw = carve<T>(base, TILE);
  T* dsig = carve<T>(base, TILE);
  T* pool = R;            // during generation
  T* X = R;               // per tile: the slot's source rows, scaled by p after dp is taken
  T* G = X + TILE * XS;   // the target rows' gradient
  T* K = G + TILE * GS;   // the source rows' keys (attention)
  T* Q = K + TILE * QS;   // the target rows' queries (attention with two tiles)
  T* dcoef = R;           // after the tiles: the slot's coefficient gradient (generate)
  const int h = blockIdx.x;
  const int64_t L = st.n_lon, r = f.r0 + blockIdx.y / f.max_chunks, chunk = blockIdx.y % f.max_chunks;
  const int64_t kend = st.row_ptr[r + 1], k0 = st.row_ptr[r] + chunk * f.chunk;
  if (k0 >= kend) return;
  const int64_t k1 = k0 + f.chunk < kend ? k0 + f.chunk : kend;
  const int n_tiles = (int)((L + TILE - 1) / TILE);
  const int ib = threadIdx.x / CGROUPS, cg = threadIdx.x % CGROUPS;  // ib is the micro-tile's longitude group as well
  const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
  const int cw = scatter_width((int)f.d_attn);
  for (int64_t slot = k0; slot < k1; ++slot) {
    __syncthreads();  // R is free: the previous slot's tiles and dcoef are done
    stage_matrix<T, GENERATE>(pr, h, slot, M, MS, pool);
    const int64_t src_row = st.source_row[slot];
    const int off = (int)st.offset[slot];
    T dM[TI][UM];
#pragma unroll
    for (int ii = 0; ii < TI; ++ii)
#pragma unroll
      for (int jj = 0; jj < UM; ++jj) dM[ii][jj] = T(0);
    for (int64_t b = 0; b < f.B; ++b) {
      const int64_t bh = b * f.H + h;
      for (int tile = 0; tile < n_tiles; ++tile) {
        const int l0 = tile * TILE, count = tile_count(L, l0), start = wrap(l0 + off, (int)L);
        const int64_t n0 = r * L + l0;  // the tile's first target node
        __syncthreads();  // M assembled; the previous tile's readers are done
        if (saved) {
          // warp 0 forms the weights from the saved logits while the other warps stage the tiles
          if (warp == 0) {
            pw[lane] = lane < count ? exp(f.P[(bh * st.n_slots + slot) * L + l0 + lane] - f.lse[bh * f.N + n0 + lane]) : T(0);
          } else {
            const int wt = threadIdx.x - WARP, wn = THREADS - WARP;
            stage_shifted<T>(X, XS, f.x + b * f.N * pr.d_in, pr.d_in, count, src_row, start, (int)L, nullptr, wt, wn);
            stage_rows<T>(G, GS, f.g + (bh * f.N + n0) * pr.d_out, pr.d_out, count, wt, wn);
            stage_shifted<T>(K, QS, f.k + bh * f.N * f.d_attn, (int)f.d_attn, count, src_row, start, (int)L, nullptr, wt, wn);
            if (two_tiles) stage_rows<T>(Q, QS, f.q + (bh * f.N + n0) * f.d_attn, (int)f.d_attn, count, wt, wn);
          }
        } else {
          stage_shifted<T>(X, XS, f.x + b * f.N * pr.d_in, pr.d_in, count, src_row, start, (int)L, nullptr, threadIdx.x, THREADS);
          stage_rows<T>(G, GS, f.g + (bh * f.N + n0) * pr.d_out, pr.d_out, count, threadIdx.x, THREADS);
          if (f.attention) {
            stage_shifted<T>(K, QS, f.k + bh * f.N * f.d_attn, (int)f.d_attn, count, src_row, start, (int)L, nullptr, threadIdx.x, THREADS);
            stage_rows<T>(Q, QS, f.q + (bh * f.N + n0) * f.d_attn, (int)f.d_attn, count, threadIdx.x, THREADS);
          }
          __syncthreads();
          if (threadIdx.x < TILE) {
            const int t = threadIdx.x;
            T p = T(0);
            if (t < count) p = f.attention ? exp(slot_score(sc, Q + t * QS, K + t * QS, slot) - f.lse[bh * f.N + n0 + t]) : T(1);
            pw[t] = p;
          }
        }
        __syncthreads();
        if (f.attention) {
          T dp[MICRO_L];
          tile_dp<T, UM>(X, XS, M, MS, G, GS, pr.d_in, pr.d_out, count, ib, cg, dp);
          if (cg == 0) {
#pragma unroll
            for (int a = 0; a < MICRO_L; ++a) {
              const int t = ib * MICRO_L + a;
              if (t < count) dsig[t] = pw[t] * (dp[a] - f.delta[bh * f.N + n0 + t]);
            }
          }
          __syncthreads();  // dsig complete; the readers are done with X
          // dq: each warp scatters one channel range of its lane's node; then the source rows are scaled by p
          if (lane < count) {
            const int c0 = warp * cw, c1 = c0 + cw < (int)f.d_attn ? c0 + cw : (int)f.d_attn;
            if (c0 < c1) {
              slot_score_dq_range(sc, K + lane * QS, slot, sc.scale * dsig[lane],
                                  f.dq + ((chunk * f.B * f.H + bh) * f.N + n0 + lane) * f.d_attn, c0, c1);
            }
          }
          scale_rows<T>(X, XS, pr.d_in, count, pw, threadIdx.x, THREADS);
          __syncthreads();
        }
        // dM[i, j] += sum_t p[t] X[t, i] G[t, j] over the thread's (TI, UM) tile of entries
        for (int t = 0; t < count; ++t) {
          T xi[TI], gj[UM];
#pragma unroll
          for (int ii = 0; ii < TI; ++ii) {
            const int i = ib + DM_ROWS * ii;
            xi[ii] = i < pr.d_in ? X[t * XS + i] : T(0);
          }
#pragma unroll
          for (int jj = 0; jj < UM; ++jj) {
            const int j = cg + CGROUPS * jj;
            gj[jj] = j < pr.d_out ? G[t * GS + j] : T(0);
          }
#pragma unroll
          for (int ii = 0; ii < TI; ++ii)
#pragma unroll
            for (int jj = 0; jj < UM; ++jj) dM[ii][jj] += xi[ii] * gj[jj];
        }
      }
    }
    __syncthreads();  // the tiles are done: R and M are free
    if constexpr (!GENERATE) {
      T* target = f.dmatrices + ((int64_t)h * (pr.n_slots + 1) + slot) * pr.d_in * pr.d_out;
#pragma unroll
      for (int ii = 0; ii < TI; ++ii)
#pragma unroll
        for (int jj = 0; jj < UM; ++jj) {
          const int i = ib + DM_ROWS * ii, j = cg + CGROUPS * jj;
          if (i < pr.d_in && j < pr.d_out) target[i * pr.d_out + j] = dM[ii][jj];
        }
    } else {
      T* dMs = M;  // the entries unpadded, for the adjoint's gathers
#pragma unroll
      for (int ii = 0; ii < TI; ++ii)
#pragma unroll
        for (int jj = 0; jj < UM; ++jj) {
          const int i = ib + DM_ROWS * ii, j = cg + CGROUPS * jj;
          if (i < pr.d_in && j < pr.d_out) dMs[i * pr.d_out + j] = dM[ii][jj];
        }
      __syncthreads();
      adjoint_coefficients(pr, slot, dMs, dcoef, threadIdx.x, THREADS);
      __syncthreads();
      T* target = f.dcoef + ((int64_t)h * f.group_slots + (slot - f.k_base)) * pr.C;
      for (int c = threadIdx.x; c < pr.C; c += THREADS) target[c] = dcoef[c];
    }
  }
}

// ---------------------------------------------------------------- B2: the source side

template <typename T, int UM, bool GENERATE>
__global__ void __launch_bounds__(THREADS, GM_STENCIL_MIN_BLOCKS) source_kernel(Fields<T> f, Stencil st, Scores<T> sc, Provider<T> pr) {
  constexpr int TG = Tiles<UM>::TG;
  extern __shared__ unsigned char smem_raw[];
  const bool saved = f.attention && f.P != nullptr;
  const int MS = pr.d_out + 1, XS = pr.d_in + 1, GS = pr.d_out + 1, QS = (int)f.d_attn + 1;
  unsigned char* base = smem_raw;
  T* M = carve<T>(base, (int64_t)pr.d_in * MS);
  T* R = carve<T>(base, region_backward(pr.d_in, pr.d_out, (int)f.d_attn, pr.C, GENERATE, f.attention, f.attention && !saved));
  T* pw = carve<T>(base, TILE);
  T* dsig = carve<T>(base, TILE);
  T* pool = R;            // during generation
  T* X = R;               // per tile: the source rows
  T* G = X + TILE * XS;   // the paired target rows' gradient, scaled by p after dp is taken
  T* Q = G + TILE * GS;   // their queries (attention)
  T* K = Q + TILE * QS;   // the source rows' keys (attention without saved logits)
  const int64_t b = blockIdx.x, L = st.n_lon;
  const int64_t rho = blockIdx.y / f.max_chunks, chunk = blockIdx.y % f.max_chunks;
  const int64_t kend = st.reverse_ptr[rho + 1], kk0 = st.reverse_ptr[rho] + chunk * f.chunk;
  if (kk0 >= kend) return;
  const int64_t kk1 = kk0 + f.chunk < kend ? kk0 + f.chunk : kend;
  const int n_tiles = (int)((L + TILE - 1) / TILE), tile_groups = (n_tiles + TG - 1) / TG;
  const int h = (int)(blockIdx.z / tile_groups), tile0 = (int)(blockIdx.z % tile_groups) * TG;
  const int tiles = n_tiles - tile0 < TG ? n_tiles - tile0 : TG;
  const int lg = threadIdx.x / CGROUPS, cg = threadIdx.x % CGROUPS;
  const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
  const int cw = scatter_width((int)f.d_attn);
  const int64_t bh = b * f.H + h;
  T dxacc[TG][MICRO_L][UM];
#pragma unroll
  for (int g = 0; g < TG; ++g)
#pragma unroll
    for (int a = 0; a < MICRO_L; ++a)
#pragma unroll
      for (int u = 0; u < UM; ++u) dxacc[g][a][u] = T(0);
  for (int64_t kk = kk0; kk < kk1; ++kk) {
    const int64_t slot = st.reverse_slots[kk], r = st.target_row[slot];
    const int off = (int)st.offset[slot];
    __syncthreads();  // R is free
    stage_matrix<T, GENERATE>(pr, h, slot, M, MS, pool);
#pragma unroll
    for (int g = 0; g < TG; ++g) {
      if (g < tiles) {
        // source longitude l0 + t pairs with target longitude (l0 + t - off) mod L = wrap(start + t)
        const int l0 = (tile0 + g) * TILE, count = tile_count(L, l0), start = wrap(l0 - off + (int)L, (int)L);
        const int64_t m0 = rho * L + l0;  // the tile's first source node
        __syncthreads();  // M assembled; the previous tile's readers are done
        if (saved) {
          if (warp == 0) {
            const int l = wrap(start + lane, (int)L);
            pw[lane] = lane < count ? exp(f.P[(bh * st.n_slots + slot) * L + l] - f.lse[bh * f.N + r * L + l]) : T(0);
          } else {
            const int wt = threadIdx.x - WARP, wn = THREADS - WARP;
            stage_rows<T>(X, XS, f.x + (b * f.N + m0) * pr.d_in, pr.d_in, count, wt, wn);
            stage_shifted<T>(G, GS, f.g + bh * f.N * pr.d_out, pr.d_out, count, r, start, (int)L, nullptr, wt, wn);
            stage_shifted<T>(Q, QS, f.q + bh * f.N * f.d_attn, (int)f.d_attn, count, r, start, (int)L, nullptr, wt, wn);
          }
        } else {
          stage_rows<T>(X, XS, f.x + (b * f.N + m0) * pr.d_in, pr.d_in, count, threadIdx.x, THREADS);
          stage_shifted<T>(G, GS, f.g + bh * f.N * pr.d_out, pr.d_out, count, r, start, (int)L, nullptr, threadIdx.x, THREADS);
          if (f.attention) {
            stage_shifted<T>(Q, QS, f.q + bh * f.N * f.d_attn, (int)f.d_attn, count, r, start, (int)L, nullptr, threadIdx.x, THREADS);
            stage_rows<T>(K, QS, f.k + (bh * f.N + m0) * f.d_attn, (int)f.d_attn, count, threadIdx.x, THREADS);
          }
          __syncthreads();
          if (threadIdx.x < TILE) {
            const int t = threadIdx.x;
            T p = T(0);
            if (t < count) {
              p = f.attention ? exp(slot_score(sc, Q + t * QS, K + t * QS, slot) - f.lse[bh * f.N + r * L + wrap(start + t, (int)L)])
                              : T(1);
            }
            pw[t] = p;
          }
        }
        __syncthreads();
        // u[t] = sum_j G[t, j] M[:, j]: the paired target row's gradient through the matrix, lanes over the input
        // channels (M read down column j at stride MS, conflict-free for even d_out); one product per edge
        T uacc[MICRO_L][UM];
#pragma unroll
        for (int a = 0; a < MICRO_L; ++a)
#pragma unroll
          for (int u = 0; u < UM; ++u) uacc[a][u] = T(0);
        for (int j = 0; j < pr.d_out; ++j) {
          T ga[MICRO_L];
#pragma unroll
          for (int a = 0; a < MICRO_L; ++a) {
            const int t = lg * MICRO_L + a;
            ga[a] = t < count ? G[t * GS + j] : T(0);
          }
          const T* Mj = M + j;
#pragma unroll
          for (int u = 0; u < UM; ++u) {
            const int i = cg + CGROUPS * u;
            const T mv = i < pr.d_in ? Mj[i * MS] : T(0);
#pragma unroll
            for (int a = 0; a < MICRO_L; ++a) uacc[a][u] += ga[a] * mv;
          }
        }
        if (f.attention) {
          // dp[t] = <x[t], u[t]>, reduced over the 16 channel-group lanes; then dsig and dk
#pragma unroll
          for (int a = 0; a < MICRO_L; ++a) {
            const int t = lg * MICRO_L + a;
            T partial = T(0);
#pragma unroll
            for (int u = 0; u < UM; ++u) {
              const int i = cg + CGROUPS * u;
              if (i < pr.d_in && t < count) partial += X[t * XS + i] * uacc[a][u];
            }
            partial += __shfl_xor_sync(0xffffffffu, partial, 1);
            partial += __shfl_xor_sync(0xffffffffu, partial, 2);
            partial += __shfl_xor_sync(0xffffffffu, partial, 4);
            partial += __shfl_xor_sync(0xffffffffu, partial, 8);
            if (cg == 0 && t < count) dsig[t] = pw[t] * (partial - f.delta[bh * f.N + r * L + wrap(start + t, (int)L)]);
          }
          __syncthreads();  // dsig complete
          // dk: each warp scatters one channel range of its lane's node
          if (lane < count) {
            const int c0 = warp * cw, c1 = c0 + cw < (int)f.d_attn ? c0 + cw : (int)f.d_attn;
            if (c0 < c1) {
              slot_score_dk_range(sc, Q + lane * QS, slot, sc.scale * dsig[lane],
                                  f.dk + ((chunk * f.B * f.H + bh) * f.N + m0 + lane) * f.d_attn, c0, c1);
            }
          }
        }
        // dx[t] += p[t] u[t]
#pragma unroll
        for (int a = 0; a < MICRO_L; ++a) {
          const int t = lg * MICRO_L + a;
          const T p = t < count ? pw[t] : T(0);
#pragma unroll
          for (int u = 0; u < UM; ++u) dxacc[g][a][u] += p * uacc[a][u];
        }
      }
    }
  }
  T* partial = f.dx + ((chunk * f.H + h) * f.B + b) * f.N * pr.d_in;
#pragma unroll
  for (int g = 0; g < TG; ++g) {
    if (g < tiles) {
      const int l0 = (tile0 + g) * TILE, count = tile_count(L, l0);
#pragma unroll
      for (int a = 0; a < MICRO_L; ++a) {
        const int t = lg * MICRO_L + a;
        if (t >= count) continue;
        T* o = partial + (rho * L + l0 + t) * pr.d_in;
#pragma unroll
        for (int u = 0; u < UM; ++u) {
          const int i = cg + CGROUPS * u;
          if (i < pr.d_in) o[i] = dxacc[g][a][u];
        }
      }
    }
  }
}

// ---------------------------------------------------------------- host side

template <typename T>
int64_t align16(int64_t bytes) { return (bytes + 15) & ~int64_t(15); }

template <typename T>
int64_t smem_aggregate(const Provider<T>& pr, int64_t d_attn, bool attention, int tiles_per_block) {
  int64_t bytes = align16<T>((int64_t)pr.d_in * (pr.d_out + 1) * sizeof(T)) +
                  align16<T>(region_aggregate(pr.d_in, pr.C, pr.generate) * sizeof(T));
  if (attention) bytes += align16<T>((int64_t)tiles_per_block * TILE * (d_attn + 1) * sizeof(T));
  bytes += align16<T>(TILE * sizeof(T));
  if (attention) {
    bytes += align16<T>(TILE * sizeof(T)) + 2 * align16<T>((int64_t)tiles_per_block * TILE * sizeof(T)) +
             align16<T>(2 * MAX_F * sizeof(T));
  }
  return bytes;
}
template <typename T>
int64_t smem_backward(const Provider<T>& pr, int64_t d_attn, bool attention, bool two_tiles) {
  return align16<T>((int64_t)pr.d_in * (pr.d_out + 1) * sizeof(T)) +
         align16<T>(region_backward(pr.d_in, pr.d_out, (int)d_attn, pr.C, pr.generate, attention, two_tiles) * sizeof(T)) +
         2 * align16<T>(TILE * sizeof(T));
}

template <typename Kernel>
void set_smem(Kernel kernel, int64_t bytes) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

// The micro-tile depth of a field width, and the kernel template instantiated for it.
inline int micro_depth(int64_t d) { return (int)((d + CGROUPS - 1) / CGROUPS); }

template <typename F>
void dispatch_um(int um, F&& fn) {
  switch (um) {
    case 1: fn(std::integral_constant<int, 1>{}); break;
    case 2: fn(std::integral_constant<int, 2>{}); break;
    case 3: fn(std::integral_constant<int, 3>{}); break;
    case 4: fn(std::integral_constant<int, 4>{}); break;
    case 5: fn(std::integral_constant<int, 5>{}); break;
    case 6: fn(std::integral_constant<int, 6>{}); break;
    case 7: fn(std::integral_constant<int, 7>{}); break;
    case 8: fn(std::integral_constant<int, 8>{}); break;
    default: TORCH_CHECK(false, "the micro-tile depth ", um, " exceeds ", MAX_UM, ": d_in and d_out must not exceed ", CGROUPS * MAX_UM);
  }
}

// B1's dM rows per thread: the smallest of 1, 2, 4, 8, 16 that covers ``needed`` = ceil(d_in / DM_ROWS), or the
// register budget's cap Tiles<UM>::TI when it lies below the next power of two (depths 3, 5 and 6).
template <int UM, typename F>
void dispatch_ti(int needed, F&& fn) {
  constexpr int cap = Tiles<UM>::TI;
  if (needed <= 1) { fn(std::integral_constant<int, 1>{}); return; }
  if constexpr (cap >= 2) { if (needed <= 2) { fn(std::integral_constant<int, 2>{}); return; } }
  if constexpr (cap >= 4) { if (needed <= 4) { fn(std::integral_constant<int, 4>{}); return; } }
  if constexpr (cap >= 8) { if (needed <= 8) { fn(std::integral_constant<int, 8>{}); return; } }
  if constexpr (cap >= 16) { if (needed <= 16) { fn(std::integral_constant<int, 16>{}); return; } }
  if constexpr (cap != 1 && cap != 2 && cap != 4 && cap != 8 && cap != 16 && cap <= 16) {
    if (needed <= cap) { fn(std::integral_constant<int, cap>{}); return; }
  }
  TORCH_CHECK(false, "the dM tile needs ", needed, " rows per thread; the micro-tile depth ", UM, " allows ", cap);
}

template <typename F>
void dispatch_flag(bool value, F&& fn) {
  if (value) {
    fn(std::true_type{});
  } else {
    fn(std::false_type{});
  }
}

int sm_count() { return at::cuda::getCurrentDeviceProperties()->multiProcessorCount; }

// The slots per block of a launch over the rows [r0, r1) of a CPU pointer array: CHUNK, halved until the grid
// (the rows' chunks times ``other_blocks``, the grid's other axes) holds two blocks per SM, or a block holds one
// slot. The paper's grids keep CHUNK; the segmentation model's small grids get 16 down to 4.
int choose_chunk(const torch::Tensor& ptr_cpu, int64_t r0, int64_t r1, int64_t other_blocks) {
  const auto a = ptr_cpu.accessor<int64_t, 1>();
  const int64_t wanted = 2 * (int64_t)sm_count();
  int chunk = CHUNK;
  for (; chunk > 1; chunk /= 2) {
    int64_t blocks = 0;
    for (int64_t r = r0; r < r1; ++r) blocks += (a[r + 1] - a[r] + chunk - 1) / chunk;
    if (blocks * other_blocks >= wanted) break;
  }
  return chunk;
}

// The most chunks of ``chunk`` slots any row in [r0, r1) of a CPU pointer array splits into (at least one).
int64_t max_chunks_of(const torch::Tensor& ptr_cpu, int64_t r0, int64_t r1, int chunk) {
  const auto a = ptr_cpu.accessor<int64_t, 1>();
  int64_t most = 1;
  for (int64_t r = r0; r < r1; ++r) {
    const int64_t chunks = (a[r + 1] - a[r] + chunk - 1) / chunk;
    most = chunks > most ? chunks : most;
  }
  return most;
}

// Consecutive row groups whose slots' coefficient gradients fit the workspace budget (at least one row each).
std::vector<std::pair<int64_t, int64_t>> row_groups(const torch::Tensor& row_ptr_cpu, int64_t per_slot_bytes, int64_t budget) {
  const auto a = row_ptr_cpu.accessor<int64_t, 1>();
  const int64_t n_lat = row_ptr_cpu.size(0) - 1;
  std::vector<std::pair<int64_t, int64_t>> groups;
  int64_t r0 = 0;
  while (r0 < n_lat) {
    int64_t r1 = r0 + 1;
    while (r1 < n_lat && (a[r1 + 1] - a[r0]) * per_slot_bytes <= budget) ++r1;
    groups.emplace_back(r0, r1);
    r0 = r1;
  }
  return groups;
}

void check_cpu_pointers(const torch::Tensor& ptr_cpu, int64_t n_lat, const char* name) {
  TORCH_CHECK(ptr_cpu.device().is_cpu() && ptr_cpu.scalar_type() == torch::kInt64 && ptr_cpu.dim() == 1 && ptr_cpu.is_contiguous() &&
                  ptr_cpu.size(0) == n_lat + 1,
              name, " must be a contiguous int64 CPU copy of the (n_lat + 1,) pointer array");
}

Stencil make_stencil_cuda(const torch::Tensor& row_ptr, const torch::Tensor& source_row, const torch::Tensor& offset,
                          const torch::Tensor& target_row, const torch::Tensor& reverse_ptr, const torch::Tensor& reverse_slots,
                          int64_t n_longitude) {
  Stencil s;
  s.n_lat = row_ptr.size(0) - 1;
  s.n_lon = n_longitude;
  s.n_slots = source_row.size(0);
  s.row_ptr = row_ptr.data_ptr<int64_t>();
  s.source_row = source_row.data_ptr<int64_t>();
  s.offset = offset.data_ptr<int64_t>();
  s.target_row = target_row.data_ptr<int64_t>();
  s.reverse_ptr = reverse_ptr.data_ptr<int64_t>();
  s.reverse_slots = reverse_slots.data_ptr<int64_t>();
  return s;
}

template <typename T>
Scores<T> make_scores_cuda(const torch::Tensor& desc, const torch::Tensor& bias, const torch::Tensor& cosines,
                           const torch::Tensor& sines, int64_t d_attn, double scale) {
  Scores<T> sc;
  sc.n_desc = (int)desc.size(0);
  if (sc.n_desc) {
    const auto d = desc.accessor<int64_t, 2>();
    for (int f = 0; f < sc.n_desc; ++f)
      for (int c = 0; c < DESC; ++c) sc.desc[f * DESC + c] = d[f][c];
  }
  sc.d_attn = (int)d_attn;
  sc.bias = bias.numel() ? bias.data_ptr<T>() : nullptr;
  sc.cosines = cosines.numel() ? cosines.data_ptr<T>() : nullptr;
  sc.sines = sines.numel() ? sines.data_ptr<T>() : nullptr;
  sc.phase_stride = bias.numel() ? bias.size(0) : 0;
  sc.scale = (T)scale;
  fill_channel_tables(sc);
  return sc;
}

template <typename T>
Provider<T> make_provider_cuda(const torch::Tensor& matrices, const torch::Tensor& hidden, const torch::Tensor& readout,
                               const torch::Tensor& factors, const torch::Tensor& column_block, const torch::Tensor& first,
                               const torch::Tensor& second, const torch::Tensor& signs, const torch::Tensor& reads_entry,
                               const torch::Tensor& reads_sign, const torch::Tensor& slot_scale, int64_t n_slots, int64_t d_in,
                               int64_t d_out) {
  Provider<T> p;
  p.generate = matrices.numel() == 0;
  p.d_in = (int)d_in;
  p.d_out = (int)d_out;
  p.n_slots = n_slots;
  p.matrices = p.generate ? nullptr : matrices.data_ptr<T>();
  p.hidden = p.generate ? hidden.data_ptr<T>() : nullptr;
  p.readout = p.generate ? readout.data_ptr<T>() : nullptr;
  p.factors = p.generate && factors.numel() ? factors.data_ptr<T>() : nullptr;
  p.column_block = p.generate && column_block.numel() ? column_block.data_ptr<int64_t>() : nullptr;
  p.first = p.generate ? first.data_ptr<int64_t>() : nullptr;
  p.second = p.generate ? second.data_ptr<int64_t>() : nullptr;
  p.signs = p.generate ? signs.data_ptr<T>() : nullptr;
  p.reads_entry = p.generate ? reads_entry.data_ptr<int64_t>() : nullptr;
  p.reads_sign = p.generate ? reads_sign.data_ptr<T>() : nullptr;
  p.slot_scale = p.generate && slot_scale.numel() ? slot_scale.data_ptr<T>() : nullptr;
  p.trunk = p.generate ? (int)hidden.size(2) : 0;
  p.C = p.generate ? (int)readout.size(2) : 0;
  p.Wc = p.generate ? 2 * (int)column_block.size(0) : 0;
  p.n_blocks = p.generate && factors.numel() ? (int)factors.size(1) : 0;
  return p;
}

void check_bounds(int64_t d_attn, int64_t d_in, int64_t d_out) {
  TORCH_CHECK(d_attn <= MAX_D_ATTN, "d_attn must not exceed ", MAX_D_ATTN);
  TORCH_CHECK(d_out <= CGROUPS * MAX_UM && d_in <= CGROUPS * MAX_UM, "d_in and d_out must not exceed ", CGROUPS * MAX_UM);
  TORCH_CHECK(((d_in + DM_ROWS - 1) / DM_ROWS) * micro_depth(d_out) <= MAX_DM,
              "the target kernel's gradient tile ceil(d_in / ", DM_ROWS, ") * ceil(d_out / ", CGROUPS, ") must not exceed ", MAX_DM);
}

// out (B, H, N, d_out) and lse (B, H, N) (lse untouched when q is empty: the convolution). row_ptr_cpu is the
// stencil's row_ptr on the host, for the grid's chunk count. logits is either empty or a (B, H, n_slots, L) buffer
// that receives the scores for the backward.
void attend_forward_cuda(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& x, const torch::Tensor& desc,
                         const torch::Tensor& bias, const torch::Tensor& cosines, const torch::Tensor& sines, double scale,
                         const torch::Tensor& row_ptr, const torch::Tensor& source_row, const torch::Tensor& offset,
                         const torch::Tensor& target_row, const torch::Tensor& reverse_ptr, const torch::Tensor& reverse_slots,
                         int64_t n_longitude, const torch::Tensor& matrices, const torch::Tensor& hidden,
                         const torch::Tensor& readout, const torch::Tensor& factors, const torch::Tensor& column_block,
                         const torch::Tensor& first, const torch::Tensor& second, const torch::Tensor& signs,
                         const torch::Tensor& reads_entry, const torch::Tensor& reads_sign, const torch::Tensor& slot_scale,
                         const torch::Tensor& row_ptr_cpu, torch::Tensor& out, torch::Tensor& lse, torch::Tensor& logits) {
  const c10::cuda::CUDAGuard guard(x.device());
  const bool attention = q.numel() > 0;
  const int64_t B = out.size(0), H = out.size(1), N = out.size(2), d_out = out.size(3), d_in = x.size(2);
  const int64_t d_attn = attention ? q.size(3) : 0, L = n_longitude, S = source_row.size(0), n_lat = row_ptr.size(0) - 1;
  check_bounds(d_attn, d_in, d_out);
  check_cpu_pointers(row_ptr_cpu, n_lat, "row_ptr_cpu");
  if (logits.numel()) {
    TORCH_CHECK(attention && logits.is_contiguous() && logits.dim() == 4 && logits.size(0) == B && logits.size(1) == H &&
                    logits.size(2) == S && logits.size(3) == L && logits.scalar_type() == x.scalar_type(),
                "logits must be a contiguous (B, H, n_slots, L) buffer in the fields' dtype");
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "gm_fused_stencil_forward_cuda", [&] {
    Fields<scalar_t> f{};
    f.B = B; f.H = H; f.N = N; f.d_attn = d_attn; f.d_in = d_in; f.d_out = d_out;
    f.q = attention ? q.data_ptr<scalar_t>() : nullptr;
    f.k = attention ? k.data_ptr<scalar_t>() : nullptr;
    f.x = x.data_ptr<scalar_t>();
    f.P = attention && logits.numel() ? logits.data_ptr<scalar_t>() : nullptr;
    f.attention = attention;
    const int tg = micro_depth(d_out) <= 4 ? 4 : 2;
    const int64_t n_tiles = (L + TILE - 1) / TILE, groups = (n_tiles + tg - 1) / tg;
    f.chunk = choose_chunk(row_ptr_cpu, 0, n_lat, B * H * groups);
    f.max_chunks = max_chunks_of(row_ptr_cpu, 0, n_lat, f.chunk);
    const Stencil st = make_stencil_cuda(row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, L);
    const Scores<scalar_t> sc = make_scores_cuda<scalar_t>(desc, bias, cosines, sines, d_attn, scale);
    const Provider<scalar_t> pr = make_provider_cuda<scalar_t>(matrices, hidden, readout, factors, column_block, first, second,
                                                               signs, reads_entry, reads_sign, slot_scale, S, d_in, d_out);
    auto partial = torch::zeros({f.max_chunks, B, H, N, d_out}, x.options());
    f.out = partial.data_ptr<scalar_t>();
    torch::Tensor m_partial, l_partial;
    if (attention) {
      m_partial = torch::full({f.max_chunks, B, H, N}, -std::numeric_limits<double>::infinity(), x.options());
      l_partial = torch::zeros({f.max_chunks, B, H, N}, x.options());
      f.m_partial = m_partial.data_ptr<scalar_t>();
      f.l_partial = l_partial.data_ptr<scalar_t>();
    }
    dispatch_um(micro_depth(d_out), [&](auto um_tag) {
      dispatch_flag(pr.generate, [&](auto gen_tag) {
        constexpr int UM = decltype(um_tag)::value;
        constexpr bool GENERATE = decltype(gen_tag)::value;
        auto kernel = aggregate_kernel<scalar_t, UM, GENERATE>;
        const int64_t smem = smem_aggregate<scalar_t>(pr, d_attn, attention, Tiles<UM>::TG);
        set_smem(kernel, smem);
        TORCH_CHECK(Tiles<UM>::TG == tg, "the tile group of the launch must match the kernel's");
        const dim3 grid((unsigned)(B * H), (unsigned)(n_lat * f.max_chunks), (unsigned)groups);
        GM_LAUNCH(kernel, grid, smem, stream, f, st, sc, pr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
    });
    if (!attention) {
      out.copy_(partial.sum(0));
      return;
    }
    // Merge the chunks' (max, sum, unnormalized output) in a fixed order; a node without slots gets 0 and -inf.
    const auto m_max = std::get<0>(m_partial.max(0));
    const auto m_safe = torch::where(torch::isinf(m_max), torch::zeros_like(m_max), m_max);
    const auto weights = torch::exp(m_partial - m_safe.unsqueeze(0));
    const auto l_total = (weights * l_partial).sum(0);
    const auto numerator = (weights.unsqueeze(-1) * partial).sum(0);
    const auto denominator = torch::where(l_total > 0, l_total, torch::ones_like(l_total));
    out.copy_(numerator / denominator.unsqueeze(-1));
    lse.copy_(m_max + torch::log(l_total));
  });
}

// dq, dk, dx, and dmatrices or (dhidden, dreadout), all zero-initialized by the caller; dq/dk empty for the
// convolution. row_ptr_cpu and reverse_ptr_cpu are the stencil's pointer arrays on the host; workspace_bytes caps
// the coefficient-gradient workspace (H x slots x C floats) by splitting the target side into row groups; logits
// is the forward's saved (B, H, n_slots, L) scores, or empty to recompute them from q and k.
void attend_backward_cuda(const torch::Tensor& g, const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& x,
                          const torch::Tensor& out, const torch::Tensor& lse, const torch::Tensor& desc, const torch::Tensor& bias,
                          const torch::Tensor& cosines, const torch::Tensor& sines, double scale, const torch::Tensor& row_ptr,
                          const torch::Tensor& source_row, const torch::Tensor& offset, const torch::Tensor& target_row,
                          const torch::Tensor& reverse_ptr, const torch::Tensor& reverse_slots, int64_t n_longitude,
                          const torch::Tensor& matrices, const torch::Tensor& hidden, const torch::Tensor& readout,
                          const torch::Tensor& factors, const torch::Tensor& column_block, const torch::Tensor& first,
                          const torch::Tensor& second, const torch::Tensor& signs, const torch::Tensor& reads_entry,
                          const torch::Tensor& reads_sign, const torch::Tensor& slot_scale, const torch::Tensor& row_ptr_cpu,
                          const torch::Tensor& reverse_ptr_cpu, int64_t workspace_bytes, const torch::Tensor& logits,
                          torch::Tensor& dq, torch::Tensor& dk, torch::Tensor& dx, torch::Tensor& dmatrices, torch::Tensor& dhidden,
                          torch::Tensor& dreadout) {
  const c10::cuda::CUDAGuard guard(x.device());
  const bool attention = q.numel() > 0;
  const int64_t B = g.size(0), H = g.size(1), N = g.size(2), d_out = g.size(3), d_in = x.size(2);
  const int64_t d_attn = attention ? q.size(3) : 0, L = n_longitude, S = source_row.size(0), n_lat = row_ptr.size(0) - 1;
  check_bounds(d_attn, d_in, d_out);
  check_cpu_pointers(row_ptr_cpu, n_lat, "row_ptr_cpu");
  check_cpu_pointers(reverse_ptr_cpu, n_lat, "reverse_ptr_cpu");
  const bool saved = attention && logits.numel() > 0, recompute = attention && !saved;
  if (saved) {
    TORCH_CHECK(logits.is_contiguous() && logits.dim() == 4 && logits.size(0) == B && logits.size(1) == H && logits.size(2) == S &&
                    logits.size(3) == L && logits.scalar_type() == x.scalar_type(),
                "logits must be the forward's contiguous (B, H, n_slots, L) scores in the fields' dtype");
  }
  const bool generate = matrices.numel() == 0;
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "gm_fused_stencil_backward_cuda", [&] {
    Fields<scalar_t> f{};
    f.B = B; f.H = H; f.N = N; f.d_attn = d_attn; f.d_in = d_in; f.d_out = d_out;
    f.q = attention ? q.data_ptr<scalar_t>() : nullptr;
    f.k = attention ? k.data_ptr<scalar_t>() : nullptr;
    f.x = x.data_ptr<scalar_t>();
    f.lse = attention ? lse.data_ptr<scalar_t>() : nullptr;
    f.P = saved ? logits.data_ptr<scalar_t>() : nullptr;
    f.g = g.data_ptr<scalar_t>();
    f.attention = attention;
    torch::Tensor delta;
    if (attention) {
      delta = (g * out).sum(-1);  // (B, H, N), contiguous
      f.delta = delta.data_ptr<scalar_t>();
    }
    const Stencil st = make_stencil_cuda(row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, L);
    const Scores<scalar_t> sc = make_scores_cuda<scalar_t>(desc, bias, cosines, sines, d_attn, scale);
    const Provider<scalar_t> pr = make_provider_cuda<scalar_t>(matrices, hidden, readout, factors, column_block, first, second,
                                                               signs, reads_entry, reads_sign, slot_scale, S, d_in, d_out);
    // B1 over row groups: dq into per-chunk partials, dM into the table's gradient or dcoef into the group's workspace.
    torch::Tensor dq_partial;
    f.chunk = choose_chunk(row_ptr_cpu, 0, n_lat, H);
    if (attention) {
      dq_partial = torch::zeros({max_chunks_of(row_ptr_cpu, 0, n_lat, f.chunk), B, H, N, d_attn}, x.options());
      f.dq = dq_partial.data_ptr<scalar_t>();
    }
    std::vector<std::pair<int64_t, int64_t>> groups;
    if (generate) {
      groups = row_groups(row_ptr_cpu, H * (int64_t)pr.C * (int64_t)sizeof(scalar_t), workspace_bytes);
    } else {
      groups.emplace_back(0, n_lat);
      f.dmatrices = dmatrices.data_ptr<scalar_t>();
    }
    const int64_t smem_target = smem_backward<scalar_t>(pr, d_attn, attention, recompute);
    const auto rp = row_ptr_cpu.accessor<int64_t, 1>();
    for (const auto& group : groups) {
      const int64_t r0 = group.first, r1 = group.second, k_lo = rp[r0], k_hi = rp[r1], S_g = k_hi - k_lo;
      if (S_g == 0) continue;
      torch::Tensor dcoef;
      if (generate) {
        dcoef = torch::empty({H, S_g, (int64_t)pr.C}, x.options());
        f.dcoef = dcoef.data_ptr<scalar_t>();
      }
      f.r0 = r0;
      f.k_base = k_lo;
      f.group_slots = S_g;
      f.max_chunks = max_chunks_of(row_ptr_cpu, r0, r1, f.chunk);
      dispatch_um(micro_depth(d_out), [&](auto um_tag) {
        constexpr int UM = decltype(um_tag)::value;
        dispatch_ti<UM>((int)((d_in + DM_ROWS - 1) / DM_ROWS), [&](auto ti_tag) {
          dispatch_flag(generate, [&](auto gen_tag) {
            constexpr int TI = decltype(ti_tag)::value;
            constexpr bool GENERATE = decltype(gen_tag)::value;
            auto kernel = target_kernel<scalar_t, UM, TI, GENERATE>;
            set_smem(kernel, smem_target);
            const dim3 grid((unsigned)H, (unsigned)((r1 - r0) * f.max_chunks), 1);
            GM_LAUNCH(kernel, grid, smem_target, stream, f, st, sc, pr);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
          });
        });
      });
      if (generate) {
        // d hidden[k] = dcoef[k] W^T over the trunk rows; d readout += [hidden, 1]^T dcoef.
        const auto Wt = readout.narrow(1, 0, pr.trunk).transpose(1, 2);  // (H, C, trunk)
        dhidden.narrow(1, k_lo, S_g).copy_(torch::bmm(dcoef, Wt));
        const auto hid1 = torch::cat({hidden.narrow(1, k_lo, S_g), torch::ones({H, S_g, 1}, x.options())}, 2);
        dreadout.baddbmm_(hid1.transpose(1, 2), dcoef);
      }
    }
    if (attention) dq.copy_(dq_partial.sum(0));
    // B2: dk and dx into per-chunk (and, for dx, per-head) partials over the reverse slot lists, one head per
    // block. The attention needs the micro-tile to span d_out as well (the queries' dk scatter reads d_attn rows
    // and dp runs over the input channels of u); the convolution's input gradient needs the input width alone.
    const int um_out = micro_depth(d_out), um_in = micro_depth(d_in);
    const int um_source = attention && um_out > um_in ? um_out : um_in;
    const int tg = um_source <= 4 ? 4 : 2;
    const int64_t n_tiles = (L + TILE - 1) / TILE, tile_groups = (n_tiles + tg - 1) / tg;
    f.chunk = choose_chunk(reverse_ptr_cpu, 0, n_lat, B * H * tile_groups);
    f.max_chunks = max_chunks_of(reverse_ptr_cpu, 0, n_lat, f.chunk);
    auto dx_partial = torch::zeros({f.max_chunks, H, B, N, d_in}, x.options());
    f.dx = dx_partial.data_ptr<scalar_t>();
    torch::Tensor dk_partial;
    if (attention) {
      dk_partial = torch::zeros({f.max_chunks, B, H, N, d_attn}, x.options());
      f.dk = dk_partial.data_ptr<scalar_t>();
    }
    const int64_t smem_source = smem_backward<scalar_t>(pr, d_attn, attention, recompute);
    dispatch_um(um_source, [&](auto um_tag) {
      dispatch_flag(generate, [&](auto gen_tag) {
        constexpr int UM = decltype(um_tag)::value;
        constexpr bool GENERATE = decltype(gen_tag)::value;
        auto kernel = source_kernel<scalar_t, UM, GENERATE>;
        set_smem(kernel, smem_source);
        TORCH_CHECK(Tiles<UM>::TG == tg, "the tile group of the launch must match the kernel's");
        const dim3 grid((unsigned)B, (unsigned)(n_lat * f.max_chunks), (unsigned)(tile_groups * H));
        GM_LAUNCH(kernel, grid, smem_source, stream, f, st, sc, pr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
    });
    dx.copy_(dx_partial.reshape({-1, B, N, d_in}).sum(0));
    if (attention) dk.copy_(dk_partial.sum(0));
  });
}

// ---------------------------------------------------------------- the slot table: build and adjoint

// The table row of (slot k, head h) from the coefficient row coef[h, k, :] = [hidden, 1] readout: the block forms
// the slot's pool in shared memory (the block factors on the complex columns, the slot scale, the zero column) and
// runs the two-gather assembly into the row; one block per (slot, head). The phantom row stays as the caller left it.
template <typename T>
__global__ void __launch_bounds__(THREADS) assemble_table_kernel(Provider<T> pr, const T* coef, T* table) {
  extern __shared__ unsigned char smem_raw[];
  T* pool = reinterpret_cast<T*>(smem_raw);
  const int64_t k = blockIdx.x, h = blockIdx.y;
  const T* row = coef + (h * pr.n_slots + k) * pr.C;
  const T scale = pr.slot_scale ? pr.slot_scale[k] : T(1);
  const int half = pr.Wc / 2;
  for (int j = threadIdx.x; j < half; j += THREADS) {
    const T* f = pr.factor(k, j);
    const T a = row[2 * j], b = row[2 * j + 1];
    pool[2 * j] = (f[0] * a - f[1] * b) * scale;
    pool[2 * j + 1] = (f[0] * b + f[1] * a) * scale;
  }
  for (int c = pr.Wc + threadIdx.x; c < pr.C; c += THREADS) pool[c] = row[c] * scale;
  if (threadIdx.x == 0) pool[pr.C] = T(0);
  __syncthreads();
  assemble_matrix(pr, pool, table + (h * (pr.n_slots + 1) + k) * pr.d_in * pr.d_out, pr.d_out, threadIdx.x, THREADS);
}

// The coefficient gradient dcoef[h, k, :] from the table's gradient row: the slot's dM in shared memory, the
// transposed assembly and the conjugate factors (adjoint_coefficients), the row written out; one block per (slot, head).
template <typename T>
__global__ void __launch_bounds__(THREADS) adjoint_table_kernel(Provider<T> pr, const T* dtable, T* dcoef) {
  extern __shared__ unsigned char smem_raw[];
  unsigned char* base = smem_raw;
  const int n = pr.d_in * pr.d_out;
  T* dM = carve<T>(base, n);
  T* out = carve<T>(base, pr.C);
  const int64_t k = blockIdx.x, h = blockIdx.y;
  const T* src = dtable + (h * (pr.n_slots + 1) + k) * n;
  for (int e = threadIdx.x; e < n; e += THREADS) dM[e] = src[e];
  __syncthreads();
  adjoint_coefficients(pr, k, dM, out, threadIdx.x, THREADS);
  __syncthreads();
  T* dst = dcoef + (h * pr.n_slots + k) * pr.C;
  for (int c = threadIdx.x; c < pr.C; c += THREADS) dst[c] = out[c];
}

// The assembly's inputs as a Provider for the table kernels: no matrices, trunk output or readout (the coefficients
// come in as a tensor), the factors, the gather plans and the slot scale.
template <typename T>
Provider<T> make_assembly_provider_cuda(const torch::Tensor& factors, const torch::Tensor& column_block, const torch::Tensor& first,
                                        const torch::Tensor& second, const torch::Tensor& signs, const torch::Tensor& reads_entry,
                                        const torch::Tensor& reads_sign, const torch::Tensor& slot_scale, int64_t n_slots,
                                        int64_t d_in, int64_t d_out, int64_t C) {
  Provider<T> p{};
  p.generate = true;
  p.d_in = (int)d_in;
  p.d_out = (int)d_out;
  p.n_slots = n_slots;
  p.factors = factors.numel() ? factors.data_ptr<T>() : nullptr;
  p.column_block = column_block.numel() ? column_block.data_ptr<int64_t>() : nullptr;
  p.first = first.data_ptr<int64_t>();
  p.second = second.data_ptr<int64_t>();
  p.signs = signs.data_ptr<T>();
  p.reads_entry = reads_entry.data_ptr<int64_t>();
  p.reads_sign = reads_sign.data_ptr<T>();
  p.slot_scale = slot_scale.numel() ? slot_scale.data_ptr<T>() : nullptr;
  p.trunk = 0;
  p.C = (int)C;
  p.Wc = 2 * (int)column_block.size(0);
  p.n_blocks = factors.numel() ? (int)factors.size(1) : 0;
  return p;
}

void check_assembly_inputs(const torch::Tensor& like, const torch::Tensor& factors, const torch::Tensor& column_block,
                           const torch::Tensor& first, const torch::Tensor& second, const torch::Tensor& signs,
                           const torch::Tensor& reads_entry, const torch::Tensor& reads_sign, const torch::Tensor& slot_scale,
                           int64_t n_slots, int64_t d_in, int64_t d_out, int64_t C) {
  for (const auto* t : {&factors, &column_block, &first, &second, &signs, &reads_entry, &reads_sign, &slot_scale}) {
    TORCH_CHECK(t->is_contiguous() && (t->numel() == 0 || t->device() == like.device()),
                "every assembly tensor must be contiguous on the coefficients' device");
  }
  TORCH_CHECK(first.numel() == d_in * d_out && second.numel() == d_in * d_out, "first and second must hold d_in * d_out entries");
  TORCH_CHECK(signs.numel() == C + 1 && reads_entry.dim() == 2 && reads_entry.size(0) == C && reads_sign.sizes() == reads_entry.sizes(),
              "signs must be (C + 1,) and reads_entry, reads_sign (C, READS)");
  TORCH_CHECK(2 * column_block.size(0) <= C, "column_block names more complex columns than there are coefficients");
  TORCH_CHECK(column_block.numel() == 0 || (factors.dim() == 3 && factors.size(0) == n_slots && factors.size(2) == 2),
              "factors must be (n_slots, n_blocks, 2)");
  TORCH_CHECK(slot_scale.numel() == 0 || slot_scale.numel() == n_slots, "slot_scale must be empty or (n_slots,)");
}

// (H, n_slots + 1, d_in, d_out) from the coefficients (H, n_slots, C) = [hidden, 1] readout and the assembly: the
// table of fused_stencil.table_from_generation, built on the device. The phantom row is zero.
torch::Tensor materialize_table_cuda(const torch::Tensor& coef, const torch::Tensor& factors, const torch::Tensor& column_block,
                                     const torch::Tensor& first, const torch::Tensor& second, const torch::Tensor& signs,
                                     const torch::Tensor& reads_entry, const torch::Tensor& reads_sign, const torch::Tensor& slot_scale,
                                     int64_t d_in, int64_t d_out) {
  TORCH_CHECK(coef.is_cuda() && coef.is_contiguous() && coef.dim() == 3, "coef must be contiguous (n_heads, n_slots, C) on a CUDA device");
  const c10::cuda::CUDAGuard guard(coef.device());
  const int64_t H = coef.size(0), S = coef.size(1), C = coef.size(2);
  check_assembly_inputs(coef, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale, S, d_in, d_out, C);
  auto table = torch::zeros({H, S + 1, d_in, d_out}, coef.options());
  if (S == 0) return table;
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(coef.scalar_type(), "gm_fused_stencil_materialize_table", [&] {
    const Provider<scalar_t> pr = make_assembly_provider_cuda<scalar_t>(factors, column_block, first, second, signs, reads_entry,
                                                                        reads_sign, slot_scale, S, d_in, d_out, C);
    auto kernel = assemble_table_kernel<scalar_t>;
    const int64_t smem = align16<scalar_t>((C + 1) * sizeof(scalar_t));
    set_smem(kernel, smem);
    const dim3 grid((unsigned)S, (unsigned)H, 1);
    GM_LAUNCH(kernel, grid, smem, stream, pr, coef.data_ptr<scalar_t>(), table.data_ptr<scalar_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return table;
}

// (H, n_slots, C): the coefficient gradient from the table's gradient (H, n_slots + 1, d_in, d_out) through the
// transposed assembly, on the device; fused_stencil.table_adjoint contracts it with the readout and the trunk output.
torch::Tensor adjoint_table_cuda(const torch::Tensor& dtable, const torch::Tensor& factors, const torch::Tensor& column_block,
                                 const torch::Tensor& first, const torch::Tensor& second, const torch::Tensor& signs,
                                 const torch::Tensor& reads_entry, const torch::Tensor& reads_sign, const torch::Tensor& slot_scale,
                                 int64_t C) {
  TORCH_CHECK(dtable.is_cuda() && dtable.is_contiguous() && dtable.dim() == 4 && dtable.size(1) >= 1,
              "dtable must be contiguous (n_heads, n_slots + 1, d_in, d_out) on a CUDA device");
  const c10::cuda::CUDAGuard guard(dtable.device());
  const int64_t H = dtable.size(0), S = dtable.size(1) - 1, d_in = dtable.size(2), d_out = dtable.size(3);
  check_assembly_inputs(dtable, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale, S, d_in, d_out, C);
  auto dcoef = torch::empty({H, S, C}, dtable.options());
  if (S == 0) return dcoef;
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(dtable.scalar_type(), "gm_fused_stencil_adjoint_table", [&] {
    const Provider<scalar_t> pr = make_assembly_provider_cuda<scalar_t>(factors, column_block, first, second, signs, reads_entry,
                                                                        reads_sign, slot_scale, S, d_in, d_out, C);
    auto kernel = adjoint_table_kernel<scalar_t>;
    const int64_t smem = align16<scalar_t>(d_in * d_out * sizeof(scalar_t)) + align16<scalar_t>(C * sizeof(scalar_t));
    set_smem(kernel, smem);
    const dim3 grid((unsigned)S, (unsigned)H, 1);
    GM_LAUNCH(kernel, grid, smem, stream, pr, dtable.data_ptr<scalar_t>(), dcoef.data_ptr<scalar_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return dcoef;
}

// ---------------------------------------------------------------- the depthwise convolution

// The depthwise mix acts on each irrep copy alone: a real scalar per slot and scalar copy, a real 2 x 2 per slot and
// pair copy. Per channel c that is W[k, c, 0] on the channel itself and W[k, c, 1] on its partner (the other half
// of the pair; 0 and itself for a scalar copy), so an edge costs 2 d multiply-adds and no matrix: the regime of
// torch-harmonics' neighborhood attention, and the kernels follow its shape, one warp per node with lanes over the
// channels and no shared memory. All three are deterministic: the forward and the source gradient own their node,
// the table gradient its slot.
constexpr int DW_NODES = THREADS / WARP;  // nodes per block, one warp each
constexpr int DW_PER_LANE = MAX_DEPTHWISE / WARP;
static_assert(MAX_DEPTHWISE <= THREADS, "the table-gradient kernel gives one thread to each channel");

template <typename T>
struct Depthwise {
  int64_t B, N, d;
  const T* x;   // (B, N, d)
  const T* W;   // (n_slots + 1, d, 2)
  const T* g;   // (B, N, d)
  T* out;       // (B, N, d)
  T* dx;        // (B, N, d)
  T* dW;        // (n_slots + 1, d, 2)
  int8_t partner[MAX_DEPTHWISE];  // the partner's offset from the channel: 0 for a scalar copy, +1 or -1 in a pair
};

// out[b, n, c] = sum_k W[k, c, 0] x[b, m_k, c] + W[k, c, 1] x[b, m_k, c + partner[c]] over the slots of n's row.
template <typename T>
__global__ void __launch_bounds__(THREADS) depthwise_forward_kernel(Depthwise<T> dw, Stencil st) {
  const int64_t n = (int64_t)blockIdx.x * DW_NODES + threadIdx.x / WARP, b = blockIdx.y;
  if (n >= dw.N) return;
  const int lane = threadIdx.x % WARP;
  const int64_t L = st.n_lon, r = n / L, l = n - r * L;
  T acc[DW_PER_LANE];
#pragma unroll
  for (int u = 0; u < DW_PER_LANE; ++u) acc[u] = T(0);
  const T* xb = dw.x + b * dw.N * dw.d;
  for (int64_t k = st.row_ptr[r]; k < st.row_ptr[r + 1]; ++k) {
    const int64_t m = st.source_row[k] * L + wrap((int)(l + st.offset[k]), (int)L);
    const T* xm = xb + m * dw.d;
    const T* Wk = dw.W + k * dw.d * 2;
#pragma unroll
    for (int u = 0; u < DW_PER_LANE; ++u) {
      const int c = lane + WARP * u;
      if (c < dw.d) acc[u] += Wk[2 * c] * xm[c] + Wk[2 * c + 1] * xm[c + dw.partner[c]];
    }
  }
  T* o = dw.out + (b * dw.N + n) * dw.d;
#pragma unroll
  for (int u = 0; u < DW_PER_LANE; ++u) {
    const int c = lane + WARP * u;
    if (c < dw.d) o[c] = acc[u];
  }
}

// dx[b, m, c] = sum over the reverse slots k of m's row of W[k, c, 0] g[b, n_k, c] + W[k, p, 1] g[b, n_k, p] with
// p = c + partner[c] and n_k the target node that reads m through slot k: one warp per source node.
template <typename T>
__global__ void __launch_bounds__(THREADS) depthwise_backward_source_kernel(Depthwise<T> dw, Stencil st) {
  const int64_t m = (int64_t)blockIdx.x * DW_NODES + threadIdx.x / WARP, b = blockIdx.y;
  if (m >= dw.N) return;
  const int lane = threadIdx.x % WARP;
  const int64_t L = st.n_lon, rho = m / L, lp = m - rho * L;
  T acc[DW_PER_LANE];
#pragma unroll
  for (int u = 0; u < DW_PER_LANE; ++u) acc[u] = T(0);
  const T* gb = dw.g + b * dw.N * dw.d;
  for (int64_t kk = st.reverse_ptr[rho]; kk < st.reverse_ptr[rho + 1]; ++kk) {
    const int64_t k = st.reverse_slots[kk], n = st.target_row[k] * L + st.target_longitude(k, lp);
    const T* gn = gb + n * dw.d;
    const T* Wk = dw.W + k * dw.d * 2;
#pragma unroll
    for (int u = 0; u < DW_PER_LANE; ++u) {
      const int c = lane + WARP * u;
      if (c < dw.d) {
        const int p = c + dw.partner[c];
        acc[u] += Wk[2 * c] * gn[c] + Wk[2 * p + 1] * gn[p];
      }
    }
  }
  T* o = dw.dx + (b * dw.N + m) * dw.d;
#pragma unroll
  for (int u = 0; u < DW_PER_LANE; ++u) {
    const int c = lane + WARP * u;
    if (c < dw.d) o[c] = acc[u];
  }
}

// dW[k, c, 0] = sum_{b, l} g[b, n, c] x[b, m, c] and dW[k, c, 1] = sum_{b, l} g[b, n, c] x[b, m, c + partner[c]] over
// the slot's row (n = (target_row[k], l), m = (source_row[k], (l + offset[k]) mod L)): one block per slot, a thread
// per channel.
template <typename T>
__global__ void __launch_bounds__(THREADS) depthwise_backward_table_kernel(Depthwise<T> dw, Stencil st) {
  const int64_t k = blockIdx.x;
  const int c = threadIdx.x;
  if (c >= dw.d) return;
  const int64_t L = st.n_lon, r = st.target_row[k], src = st.source_row[k];
  const int off = (int)st.offset[k], p = c + dw.partner[c];
  T a0 = T(0), a1 = T(0);
  for (int64_t b = 0; b < dw.B; ++b) {
    const T* gb = dw.g + b * dw.N * dw.d;
    const T* xb = dw.x + b * dw.N * dw.d;
    for (int l = 0; l < (int)L; ++l) {
      const T gv = gb[(r * L + l) * dw.d + c];
      const T* xm = xb + (src * L + wrap(l + off, (int)L)) * dw.d;
      a0 += gv * xm[c];
      a1 += gv * xm[p];
    }
  }
  dw.dW[(k * dw.d + c) * 2] = a0;
  dw.dW[(k * dw.d + c) * 2 + 1] = a1;
}

template <typename T>
Depthwise<T> make_depthwise_cuda(const torch::Tensor& x, const torch::Tensor& W, const torch::Tensor& partner_cpu) {
  Depthwise<T> dw{};
  dw.B = x.size(0);
  dw.N = x.size(1);
  dw.d = x.size(2);
  dw.x = x.data_ptr<T>();
  dw.W = W.data_ptr<T>();
  const auto partner = partner_cpu.accessor<int64_t, 1>();
  for (int c = 0; c < MAX_DEPTHWISE; ++c) dw.partner[c] = c < dw.d ? (int8_t)(partner[c] - c) : (int8_t)0;
  return dw;
}

// out (B, N, d), zero-initialized by the caller, from x (B, N, d), the per-channel table W (n_slots + 1, d, 2) and the
// partner channel of every channel (a CPU int64 tensor).
void depthwise_forward_cuda(const torch::Tensor& x, const torch::Tensor& W, const torch::Tensor& partner_cpu,
                            const torch::Tensor& row_ptr, const torch::Tensor& source_row, const torch::Tensor& offset,
                            const torch::Tensor& target_row, const torch::Tensor& reverse_ptr, const torch::Tensor& reverse_slots,
                            int64_t n_longitude, torch::Tensor& out) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.size(2) <= MAX_DEPTHWISE, "the depthwise mix takes at most ", MAX_DEPTHWISE, " channels");
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "gm_fused_stencil_depthwise_forward_cuda", [&] {
    Depthwise<scalar_t> dw = make_depthwise_cuda<scalar_t>(x, W, partner_cpu);
    dw.out = out.data_ptr<scalar_t>();
    const Stencil st = make_stencil_cuda(row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
    auto kernel = depthwise_forward_kernel<scalar_t>;
    const dim3 grid((unsigned)((dw.N + DW_NODES - 1) / DW_NODES), (unsigned)dw.B, 1);
    GM_LAUNCH(kernel, grid, 0, stream, dw, st);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}

// dx (B, N, d) and dW (n_slots + 1, d, 2), zero-initialized by the caller, from g (B, N, d).
void depthwise_backward_cuda(const torch::Tensor& g, const torch::Tensor& x, const torch::Tensor& W, const torch::Tensor& partner_cpu,
                             const torch::Tensor& row_ptr, const torch::Tensor& source_row, const torch::Tensor& offset,
                             const torch::Tensor& target_row, const torch::Tensor& reverse_ptr, const torch::Tensor& reverse_slots,
                             int64_t n_longitude, torch::Tensor& dx, torch::Tensor& dW) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.size(2) <= MAX_DEPTHWISE, "the depthwise mix takes at most ", MAX_DEPTHWISE, " channels");
  const int64_t S = source_row.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "gm_fused_stencil_depthwise_backward_cuda", [&] {
    Depthwise<scalar_t> dw = make_depthwise_cuda<scalar_t>(x, W, partner_cpu);
    dw.g = g.data_ptr<scalar_t>();
    dw.dx = dx.data_ptr<scalar_t>();
    dw.dW = dW.data_ptr<scalar_t>();
    const Stencil st = make_stencil_cuda(row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
    {
      auto kernel = depthwise_backward_source_kernel<scalar_t>;
      const dim3 grid((unsigned)((dw.N + DW_NODES - 1) / DW_NODES), (unsigned)dw.B, 1);
      GM_LAUNCH(kernel, grid, 0, stream, dw, st);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (S > 0) {
      auto kernel = depthwise_backward_table_kernel<scalar_t>;
      const dim3 grid((unsigned)S, 1, 1);
      GM_LAUNCH(kernel, grid, 0, stream, dw, st);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
}

// ---------------------------------------------------------------- the depthwise table

// One thread per (slot, channel), the phantom row included in the forward; stencil.h holds the arithmetic.
template <typename T>
__global__ void __launch_bounds__(THREADS) depthwise_table_kernel(DepthwiseTable<T> p) {
  const int64_t idx = (int64_t)blockIdx.x * THREADS + threadIdx.x;
  if (idx >= (p.S + 1) * p.d) return;
  depthwise_table_entry(p, idx / p.d, (int)(idx % p.d));
}

template <typename T>
__global__ void __launch_bounds__(THREADS) depthwise_table_adjoint_kernel(DepthwiseTable<T> p) {
  const int64_t idx = (int64_t)blockIdx.x * THREADS + threadIdx.x;
  if (idx >= p.S * p.d) return;
  depthwise_table_adjoint(p, idx / p.d, (int)(idx % p.d));
}

template <typename T>
DepthwiseTable<T> make_depthwise_table_cuda(const torch::Tensor& weight, const torch::Tensor& transport, const torch::Tensor& phase,
                                            const torch::Tensor& kind, const torch::Tensor& freq, const torch::Tensor& column,
                                            const torch::Tensor& b_column, int64_t d, int64_t n_real, int64_t n_complex) {
  DepthwiseTable<T> p{};
  p.S = weight.size(0);
  p.d = d;
  p.n_real = n_real;
  p.n_complex = n_complex;
  p.weight = weight.data_ptr<T>();
  p.transport = transport.data_ptr<T>();
  p.phase = phase.data_ptr<T>();
  fill_depthwise_table(p, kind.data_ptr<int64_t>(), freq.data_ptr<int64_t>(), column.data_ptr<int64_t>(), b_column.data_ptr<int64_t>());
  return p;
}

// table (S + 1, d, 2), every entry written, from the heads' outputs real (S, n_real) and complex (S, n_complex).
void depthwise_table_forward_cuda(const torch::Tensor& real, const torch::Tensor& complex, const torch::Tensor& weight,
                                  const torch::Tensor& transport, const torch::Tensor& phase, const torch::Tensor& kind,
                                  const torch::Tensor& freq, const torch::Tensor& column, const torch::Tensor& b_column,
                                  torch::Tensor& table) {
  const c10::cuda::CUDAGuard guard(weight.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(weight.scalar_type(), "gm_fused_stencil_depthwise_table_forward_cuda", [&] {
    DepthwiseTable<scalar_t> p = make_depthwise_table_cuda<scalar_t>(weight, transport, phase, kind, freq, column, b_column,
                                                                     table.size(1), real.size(1), complex.size(1));
    p.real = real.data_ptr<scalar_t>();
    p.complex = complex.data_ptr<scalar_t>();
    p.table = table.data_ptr<scalar_t>();
    const int64_t total = (p.S + 1) * p.d;
    auto kernel = depthwise_table_kernel<scalar_t>;
    const dim3 grid((unsigned)((total + THREADS - 1) / THREADS), 1, 1);
    GM_LAUNCH(kernel, grid, 0, stream, p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}

// dreal (S, n_real) and dcomplex (S, n_complex), every entry written, from dtable (S + 1, d, 2).
void depthwise_table_backward_cuda(const torch::Tensor& dtable, const torch::Tensor& weight, const torch::Tensor& transport,
                                   const torch::Tensor& phase, const torch::Tensor& kind, const torch::Tensor& freq,
                                   const torch::Tensor& column, const torch::Tensor& b_column, torch::Tensor& dreal,
                                   torch::Tensor& dcomplex) {
  const c10::cuda::CUDAGuard guard(weight.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(weight.scalar_type(), "gm_fused_stencil_depthwise_table_backward_cuda", [&] {
    DepthwiseTable<scalar_t> p = make_depthwise_table_cuda<scalar_t>(weight, transport, phase, kind, freq, column, b_column,
                                                                     dtable.size(1), dreal.size(1), dcomplex.size(1));
    p.dtable = dtable.data_ptr<scalar_t>();
    p.dreal = dreal.data_ptr<scalar_t>();
    p.dcomplex = dcomplex.data_ptr<scalar_t>();
    const int64_t total = p.S * p.d;
    if (total == 0) return;
    auto kernel = depthwise_table_adjoint_kernel<scalar_t>;
    const dim3 grid((unsigned)((total + THREADS - 1) / THREADS), 1, 1);
    GM_LAUNCH(kernel, grid, 0, stream, p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}

}  // namespace gm_fused_stencil
