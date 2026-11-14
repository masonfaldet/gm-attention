// The fused stencil aggregation (fused_stencil.py): the per-slot arithmetic the
// CPU driver (stencil_cpu.cpp) and the CUDA kernels (stencil_cuda.cu) share.
//
// A tensor-product grid has n_lat rows of n_lon longitudes; output row r owns
// the slots k in [row_ptr[r], row_ptr[r + 1]), and the source of slot k at the
// target (r, l) is the node (source_row[k], (l + offset[k]) mod n_lon). Every
// longitude of a row shares the slot's tables, so the kernels loop over a
// row's slots and never materialize a per-edge tensor. Per target node
// n = (r, l), head h and slot k:
//
//   sigma_k = scale * sum_f ( cos(f gamma_k) <q_f, k_f[m_k]> + sin(f gamma_k) <J q_f, k_f[m_k]> ) + bias_k
//   p_k     = exp(sigma_k - lse),  lse = log sum_k exp(sigma_k)
//   out     = sum_k p_k * x[m_k] M_{h,k}                    (x a (d_in) row, M_{h,k} a (d_in, d_out) matrix)
//
// with J(x, y) = (y, -x) on the packed pairs of a nonzero frequency and the
// frequency-0 term carrying cos = 1, sin = 0. The convolution is the same sum
// with p_k = 1 and no score. Backward, with g = d out:
//
//   v_k = x[m_k] M_k,  dp_k = <g, v_k>,  Delta = <g, out>,  dsig_k = p_k (dp_k - Delta)
//   dq      += scale * sum_k dsig_k ( cos k_f + sin J^T k_f )          (target side)
//   dM_k    += p_k x[m_k]^T g                                           (target side, reduced over l and b)
//   dk[m_k] += scale * dsig_k ( cos q_f + sin J q_f )                   (source side)
//   dx[m_k] += p_k g M_k^T                                              (source side)
//
// The source side runs over source rows through the reverse slot lists
// (reverse_ptr, reverse_slots: the slots whose source row is rho), so no
// gradient is ever accumulated with an atomic add.
//
// The slot matrix comes from a *provider*: either read from a table
// (H, n_slots + 1, d_in, d_out) or generated from the value kernel's radial
// trunk output h_k (trunk floats), its readout W ((trunk + 1) x C, bias as
// the last row), the per-slot block factors (phase times radial power) and
// the fixed two-gather assembly of gm_attention.nn.stencil_kernel:
//
//   coef   = [h_k, 1] W                                   (C reals; the first Wc are (re, im) pairs)
//   pool_j = factor_{block(j)} * (coef_{2j} + i coef_{2j+1})   (complex columns), pool_c = coef_c (real columns),
//            pool_C = 0, all times slot_scale[k] when given
//   M[e]   = pool[first[e]] * signs[first[e]] + pool[second[e]]
//
// whose adjoint reads each pool column's (at most two) entries back
// (reads_entry, reads_sign), conjugates the phase, and contracts with W for
// d h_k and with h_k for d W (the CPU driver per slot; the CUDA path writes
// the coefficient gradients of a row group and lets two GEMMs finish). The
// window bias, the phases and the block factors are the geometry's and get
// no gradient. trunk is at most MAX_TRUNK.
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define GM_HD __host__ __device__ __forceinline__
#else
#define GM_HD inline
#endif

namespace gm_fused_stencil {

constexpr int MAX_F = 8;        // score descriptor rows (attention frequencies)
constexpr int DESC = 4;         // descriptor width
constexpr int MAX_D_ATTN = 64;  // per-thread query registers on CUDA
constexpr int READS = 2;        // a pool column feeds at most two matrix entries (the zero column excepted)
constexpr int MAX_TRUNK = 32;   // radial trunk floats a thread holds in registers while generating a slot
constexpr int MAX_DEPTHWISE = 128;  // channels of a depthwise layer the fused mix takes (32 lanes x 4)
constexpr int SCATTER_PARTS = 4;  // the dq / dk scatter of one node is split into this many channel ranges

// The channel range width of a scatter part: part p covers [p * w, min(d_attn, (p + 1) * w)).
GM_HD int scatter_width(int d_attn) { return (d_attn + SCATTER_PARTS - 1) / SCATTER_PARTS; }

// Descriptor columns, one row per frequency of the attention type.
enum Column : int {
  FREQ = 0,   // the frequency f
  OFF = 1,    // first channel of the frequency's block within d_attn
  LEN = 2,    // channels of the block (2 a_f for f >= 1, a_0 for f = 0)
  PHASE = 3   // row of cosines / sines, -1 for f = 0
};

// The stencil as raw pointers (indices are int64).
struct Stencil {
  int64_t n_lat, n_lon, n_slots;
  const int64_t* row_ptr;        // (n_lat + 1)
  const int64_t* source_row;     // (n_slots)
  const int64_t* offset;         // (n_slots), in [0, n_lon)
  const int64_t* target_row;     // (n_slots): the row whose slot this is
  const int64_t* reverse_ptr;    // (n_lat + 1): source row rho's slots are reverse_slots[reverse_ptr[rho] .. reverse_ptr[rho + 1])
  const int64_t* reverse_slots;  // (n_slots)

  GM_HD int64_t source_node(int64_t k, int64_t l) const {
    return source_row[k] * n_lon + (l + offset[k]) % n_lon;
  }
  // The target longitude whose slot k reads source longitude lp.
  GM_HD int64_t target_longitude(int64_t k, int64_t lp) const {
    const int64_t w = lp - offset[k];
    return w < 0 ? w + n_lon : w;
  }
};

template <typename T>
struct Scores {
  int n_desc;                  // F
  int64_t desc[MAX_F * DESC];  // the descriptor rows
  int d_attn;
  const T* bias;               // (n_slots + 1)
  const T* cosines;            // (n_phases, n_slots + 1)
  const T* sines;              // (n_phases, n_slots + 1)
  int64_t phase_stride;        // n_slots + 1
  T scale;
  // Per channel, for a score formed with lanes over channels (the CUDA aggregation kernel): the phase row of the
  // channel's frequency (-1 for frequency 0 and past d_attn) and where J q reads: +1 the next channel, -1 the
  // previous one negated, 0 for frequency 0; and the number of phase rows (the cosine and sine tables' rows).
  // Filled by fill_channel_tables.
  int8_t phase_of[MAX_D_ATTN];
  int8_t partner[MAX_D_ATTN];
  int n_phases;
};

// The per-channel tables and the phase-row count of a Scores from its descriptor rows (host side).
template <typename T>
inline void fill_channel_tables(Scores<T>& sc) {
  for (int c = 0; c < MAX_D_ATTN; ++c) {
    sc.phase_of[c] = -1;
    sc.partner[c] = 0;
  }
  sc.n_phases = 0;
  for (int f = 0; f < sc.n_desc; ++f) {
    const int off = (int)sc.desc[f * DESC + OFF], len = (int)sc.desc[f * DESC + LEN];
    const int ph = (int)sc.desc[f * DESC + PHASE];
    if (ph < 0) continue;
    sc.n_phases = ph + 1 > sc.n_phases ? ph + 1 : sc.n_phases;
    for (int c = off; c + 1 < off + len; c += 2) {
      sc.phase_of[c] = (int8_t)ph;
      sc.partner[c] = 1;
      sc.phase_of[c + 1] = (int8_t)ph;
      sc.partner[c + 1] = -1;
    }
  }
}

// sigma = scale * sum_f ( cos <q_f, k_f> + sin <J q_f, k_f> ) + bias[slot].
template <typename T>
GM_HD T slot_score(const Scores<T>& sc, const T* q, const T* k, int64_t slot) {
  T total = T(0);
  for (int f = 0; f < sc.n_desc; ++f) {
    const int off = (int)sc.desc[f * DESC + OFF], len = (int)sc.desc[f * DESC + LEN];
    const int ph = (int)sc.desc[f * DESC + PHASE];
    T dot = T(0);
    for (int c = 0; c < len; ++c) dot += q[off + c] * k[off + c];
    if (ph < 0) {
      total += dot;
      continue;
    }
    T cross = T(0);  // <J q, k> with J(x, y) = (y, -x)
    for (int c = 0; c < len; c += 2) cross += q[off + c + 1] * k[off + c] - q[off + c] * k[off + c + 1];
    total += dot * sc.cosines[ph * sc.phase_stride + slot] + cross * sc.sines[ph * sc.phase_stride + slot];
  }
  return sc.scale * total + sc.bias[slot];
}

// dq += g ( cos k_f + sin J^T k_f ) per frequency, J^T(x, y) = (-y, x), on the channels [c0, c1); g carries the
// scale. A channel pair of a phased frequency belongs to the range holding its first channel, so the
// SCATTER_PARTS ranges of scatter_width partition the scatter exactly (the CUDA kernels give one range to each warp).
template <typename T>
GM_HD void slot_score_dq_range(const Scores<T>& sc, const T* k, int64_t slot, T g, T* dq, int c0, int c1) {
  for (int f = 0; f < sc.n_desc; ++f) {
    const int off = (int)sc.desc[f * DESC + OFF], len = (int)sc.desc[f * DESC + LEN];
    const int ph = (int)sc.desc[f * DESC + PHASE];
    if (ph < 0) {
      const int lo = off > c0 ? off : c0, hi = off + len < c1 ? off + len : c1;
      for (int c = lo; c < hi; ++c) dq[c] += g * k[c];
      continue;
    }
    const T co = sc.cosines[ph * sc.phase_stride + slot], si = sc.sines[ph * sc.phase_stride + slot];
    for (int c = off; c < off + len; c += 2) {
      if (c < c0 || c >= c1) continue;
      const T kx = k[c], ky = k[c + 1];
      dq[c] += g * (co * kx - si * ky);
      dq[c + 1] += g * (co * ky + si * kx);
    }
  }
}

template <typename T>
GM_HD void slot_score_dq(const Scores<T>& sc, const T* k, int64_t slot, T g, T* dq) {
  slot_score_dq_range(sc, k, slot, g, dq, 0, sc.d_attn);
}

// dk += g ( cos q_f + sin J q_f ) per frequency, J(x, y) = (y, -x), on the channels [c0, c1); g carries the scale.
template <typename T>
GM_HD void slot_score_dk_range(const Scores<T>& sc, const T* q, int64_t slot, T g, T* dk, int c0, int c1) {
  for (int f = 0; f < sc.n_desc; ++f) {
    const int off = (int)sc.desc[f * DESC + OFF], len = (int)sc.desc[f * DESC + LEN];
    const int ph = (int)sc.desc[f * DESC + PHASE];
    if (ph < 0) {
      const int lo = off > c0 ? off : c0, hi = off + len < c1 ? off + len : c1;
      for (int c = lo; c < hi; ++c) dk[c] += g * q[c];
      continue;
    }
    const T co = sc.cosines[ph * sc.phase_stride + slot], si = sc.sines[ph * sc.phase_stride + slot];
    for (int c = off; c < off + len; c += 2) {
      if (c < c0 || c >= c1) continue;
      const T qx = q[c], qy = q[c + 1];
      dk[c] += g * (co * qx + si * qy);
      dk[c + 1] += g * (co * qy - si * qx);
    }
  }
}

template <typename T>
GM_HD void slot_score_dk(const Scores<T>& sc, const T* q, int64_t slot, T g, T* dk) {
  slot_score_dk_range(sc, q, slot, g, dk, 0, sc.d_attn);
}

// The slot-matrix provider: a table, or the generation inputs.
template <typename T>
struct Provider {
  bool generate;
  int d_in, d_out;
  int64_t n_slots;
  // load
  const T* matrices;            // (H, n_slots + 1, d_in, d_out)
  // generate
  const T* hidden;              // (H, n_slots, trunk)
  const T* readout;             // (H, trunk + 1, C): W^T with the bias as the last row
  const T* factors;             // (n_slots, n_blocks, 2)
  const int64_t* column_block;  // (Wc / 2): the block of each complex column
  const int64_t* first;         // (d_in * d_out)
  const int64_t* second;        // (d_in * d_out)
  const T* signs;               // (C + 1)
  const int64_t* reads_entry;   // (C, READS): the entries reading each pool column, -1 where none
  const T* reads_sign;          // (C, READS): the sign each read applies
  const T* slot_scale;          // (n_slots) or nullptr
  int trunk, C, Wc, n_blocks;

  GM_HD const T* matrix(int h, int64_t k) const {
    return matrices + ((int64_t)h * (n_slots + 1) + k) * d_in * d_out;
  }
  GM_HD const T* hidden_of(int h, int64_t k) const { return hidden + ((int64_t)h * n_slots + k) * trunk; }
  GM_HD const T* readout_of(int h) const { return readout + (int64_t)h * (trunk + 1) * C; }
  GM_HD const T* factor(int64_t k, int j) const { return factors + ((int64_t)k * n_blocks + column_block[j]) * 2; }
};

// Generation, phase 1: the pool (C + 1 values) of head h at slot k. Cooperative over
// threads [tid, nthreads): every thread finishes the columns it writes, so the two phases
// need one synchronization between them and none inside. The slot's trunk output sits in
// registers and the contraction is unrolled over MAX_TRUNK, so a column's readout loads
// issue together (one memory round trip per column, not one per trunk float).
template <typename T>
GM_HD void generate_pool(const Provider<T>& p, int h, int64_t k, T* pool, int tid, int nthreads) {
  const T* hid = p.hidden_of(h, k);
  const T* W = p.readout_of(h);
  const T* Wb = W + (int64_t)p.trunk * p.C;  // the bias row
  const T scale = p.slot_scale ? p.slot_scale[k] : T(1);
  T hv[MAX_TRUNK];
#pragma unroll
  for (int t = 0; t < MAX_TRUNK; ++t) hv[t] = t < p.trunk ? hid[t] : T(0);
  const int half = p.Wc / 2;
#pragma unroll 2
  for (int j = tid; j < half; j += nthreads) {
    const T* col = W + 2 * j;
    T a = Wb[2 * j], b = Wb[2 * j + 1];
#pragma unroll
    for (int t = 0; t < MAX_TRUNK; ++t) {
      if (t < p.trunk) {
        a += hv[t] * col[(int64_t)t * p.C];
        b += hv[t] * col[(int64_t)t * p.C + 1];
      }
    }
    const T* f = p.factor(k, j);
    pool[2 * j] = (f[0] * a - f[1] * b) * scale;
    pool[2 * j + 1] = (f[0] * b + f[1] * a) * scale;
  }
#pragma unroll 2
  for (int c = p.Wc + tid; c < p.C; c += nthreads) {
    T v = Wb[c];
#pragma unroll
    for (int t = 0; t < MAX_TRUNK; ++t) {
      if (t < p.trunk) v += hv[t] * W[(int64_t)t * p.C + c];
    }
    pool[c] = v * scale;
  }
  if (tid == 0) pool[p.C] = T(0);
}

// Generation, phase 2: the (d_in, d_out) matrix from the pool, row i at M + i * stride (stride >= d_out; the
// CUDA kernels pad it to d_out + 1 against bank conflicts).
template <typename T>
GM_HD void assemble_matrix(const Provider<T>& p, const T* pool, T* M, int stride, int tid, int nthreads) {
  const int n = p.d_in * p.d_out;
  const float inv = 1.0f / (float)p.d_out;
#pragma unroll 4
  for (int e = tid; e < n; e += nthreads) {
    const int64_t f = p.first[e], s = p.second[e];
    const int i = (int)(((float)e + 0.5f) * inv), j = e - i * p.d_out;
    M[i * stride + j] = pool[f] * p.signs[f] + pool[s];
  }
}

// Adjoint, phase 1: the coefficient gradient dcoef (C values) from the matrix gradient dM
// (d_in * d_out): the transposed assembly and scale, then the conjugate phase on the complex columns.
template <typename T>
GM_HD void adjoint_coefficients(const Provider<T>& p, int64_t k, const T* dM, T* dcoef, int tid, int nthreads) {
  const T scale = p.slot_scale ? p.slot_scale[k] : T(1);
  const int half = p.Wc / 2;
#pragma unroll 2
  for (int j = tid; j < half; j += nthreads) {
    T d[2] = {T(0), T(0)};
    for (int part = 0; part < 2; ++part) {
      const int c = 2 * j + part;
      for (int u = 0; u < READS; ++u) {
        const int64_t e = p.reads_entry[c * READS + u];
        if (e >= 0) d[part] += p.reads_sign[c * READS + u] * dM[e];
      }
      d[part] *= scale;
    }
    const T* f = p.factor(k, j);
    dcoef[2 * j] = f[0] * d[0] + f[1] * d[1];
    dcoef[2 * j + 1] = f[0] * d[1] - f[1] * d[0];
  }
#pragma unroll 2
  for (int c = p.Wc + tid; c < p.C; c += nthreads) {
    T acc = T(0);
    for (int u = 0; u < READS; ++u) {
      const int64_t e = p.reads_entry[c * READS + u];
      if (e >= 0) acc += p.reads_sign[c * READS + u] * dM[e];
    }
    dcoef[c] = acc * scale;
  }
}

// Adjoint, phase 2a: d h_k[t] = sum_c dcoef[c] W[t, c] (one thread per t).
template <typename T>
GM_HD void adjoint_hidden(const Provider<T>& p, int h, const T* dcoef, T* dhidden, int tid, int nthreads) {
  const T* W = p.readout_of(h);
  for (int t = tid; t < p.trunk; t += nthreads) {
    T acc = T(0);
    for (int c = 0; c < p.C; ++c) acc += dcoef[c] * W[t * p.C + c];
    dhidden[t] = acc;
  }
}

// Adjoint, phase 2b: dW[t, c] += h_k[t] dcoef[c], dW[trunk, c] += dcoef[c] (one thread per c), into an
// accumulator of (trunk + 1) x C that the caller owns (the head's global one on the CPU, a per-row partial
// on CUDA).
template <typename T>
GM_HD void adjoint_readout(const Provider<T>& p, int h, int64_t k, const T* dcoef, T* dreadout, int tid, int nthreads) {
  const T* hid = p.hidden_of(h, k);
  for (int c = tid; c < p.C; c += nthreads) {
    const T d = dcoef[c];
    for (int t = 0; t < p.trunk; ++t) dreadout[t * p.C + c] += hid[t] * d;
    dreadout[p.trunk * p.C + c] += d;
  }
}

// ---------------------------------------------------------------- the depthwise table

// The depthwise mix's per-channel table (n_slots + 1, d, 2) from the radial heads' outputs, weighted by the slot's
// c(v) w: a scalar copy's coefficient C (the real head, (n_slots, n_real)) on the channel itself and 0 on its
// partner; a pair copy's P = A e^{i n gamma} and Q = (r/c)^{2n} e^{2 i n phi} B e^{-i n gamma} (A and B from the
// complex head, (n_slots, n_complex), laid out per frequency as (2, a_n, 2): every copy's A as (re, im), then every
// copy's B) as the real 2 x 2 [[Re(P+Q), -Im(P-Q)], [Im(P+Q), Re(P-Q)]]: the real channel holds its row (D00, D01),
// the imaginary channel (D11, D10), each on itself first. The phantom row is zero. transport and phase hold
// e^{i n gamma} and (r/c)^{2n} e^{2 i n phi} per nonzero frequency of the type, (n_freq, n_slots, 2). Per channel the
// descriptor gives its kind (0 a scalar copy, 1 the real and 2 the imaginary half of a pair), its frequency index and
// the columns of its coefficient's real part (A's, or the scalar's in the real head) and of B's. One thread per
// (slot, channel) in both directions; a pair's adjoint is written by its real channel, so nothing is accumulated.
template <typename T>
struct DepthwiseTable {
  int64_t S, d, n_real, n_complex;
  const T* real;       // (S, n_real)
  const T* complex;    // (S, n_complex)
  const T* weight;     // (S,)
  const T* transport;  // (n_freq, S, 2)
  const T* phase;      // (n_freq, S, 2)
  T* table;            // (S + 1, d, 2)
  const T* dtable;     // (S + 1, d, 2)
  T* dreal;            // (S, n_real)
  T* dcomplex;         // (S, n_complex)
  int8_t kind[MAX_DEPTHWISE];
  int8_t freq[MAX_DEPTHWISE];
  int16_t column[MAX_DEPTHWISE];
  int16_t b_column[MAX_DEPTHWISE];
};

// The descriptor from the four (d,) int64 arrays; channels past d are zeroed.
template <typename T>
inline void fill_depthwise_table(DepthwiseTable<T>& p, const int64_t* kind, const int64_t* freq, const int64_t* column,
                                 const int64_t* b_column) {
  for (int c = 0; c < MAX_DEPTHWISE; ++c) {
    const bool live = c < p.d;
    p.kind[c] = live ? (int8_t)kind[c] : (int8_t)0;
    p.freq[c] = live ? (int8_t)freq[c] : (int8_t)0;
    p.column[c] = live ? (int16_t)column[c] : (int16_t)0;
    p.b_column[c] = live ? (int16_t)b_column[c] : (int16_t)0;
  }
}

// table[k, c, :] for slot k (the phantom row k = S included) and channel c.
template <typename T>
GM_HD void depthwise_table_entry(const DepthwiseTable<T>& p, int64_t k, int c) {
  T* row = p.table + (k * p.d + c) * 2;
  if (k == p.S) {
    row[0] = T(0);
    row[1] = T(0);
    return;
  }
  const T w = p.weight[k];
  const int kind = p.kind[c];
  if (kind == 0) {
    row[0] = w * p.real[k * p.n_real + p.column[c]];
    row[1] = T(0);
    return;
  }
  const T* A = p.complex + k * p.n_complex + p.column[c];
  const T* B = p.complex + k * p.n_complex + p.b_column[c];
  const T* t = p.transport + (p.freq[c] * p.S + k) * 2;
  const T* ph = p.phase + (p.freq[c] * p.S + k) * 2;
  const T Pr = A[0] * t[0] - A[1] * t[1], Pi = A[0] * t[1] + A[1] * t[0];  // P = A t
  const T Mr = ph[0] * t[0] + ph[1] * t[1], Mi = ph[1] * t[0] - ph[0] * t[1];  // m = phase conj(t)
  const T Qr = Mr * B[0] - Mi * B[1], Qi = Mr * B[1] + Mi * B[0];  // Q = m B
  if (kind == 1) {
    row[0] = w * (Pr + Qr);
    row[1] = -w * (Pi - Qi);
  } else {
    row[0] = w * (Pr - Qr);
    row[1] = w * (Pi + Qi);
  }
}

// The heads' gradients at slot k from dtable: a scalar channel writes its coefficient's, the real half of a pair
// writes A's and B's from its own row and its partner's (the next row), the imaginary half writes nothing. With
// U = P + Q and V = P - Q the table is (w Re U, -w Im V; w Re V, w Im U), so gU = w (g00 + i g10),
// gV = w (g11 - i g01), gP = gU + gV, gQ = gU - gV, gA = gP conj(t) and gB = gQ conj(m).
template <typename T>
GM_HD void depthwise_table_adjoint(const DepthwiseTable<T>& p, int64_t k, int c) {
  const T w = p.weight[k];
  const int kind = p.kind[c];
  const T* g = p.dtable + (k * p.d + c) * 2;
  if (kind == 0) {
    p.dreal[k * p.n_real + p.column[c]] = w * g[0];
    return;
  }
  if (kind != 1) return;
  const T g00 = g[0], g01 = g[1], g11 = g[2], g10 = g[3];
  const T Ur = w * g00, Ui = w * g10, Vr = w * g11, Vi = -w * g01;
  const T gPr = Ur + Vr, gPi = Ui + Vi, gQr = Ur - Vr, gQi = Ui - Vi;
  const T* t = p.transport + (p.freq[c] * p.S + k) * 2;
  const T* ph = p.phase + (p.freq[c] * p.S + k) * 2;
  const T Mr = ph[0] * t[0] + ph[1] * t[1], Mi = ph[1] * t[0] - ph[0] * t[1];
  T* dA = p.dcomplex + k * p.n_complex + p.column[c];
  dA[0] = gPr * t[0] + gPi * t[1];
  dA[1] = gPi * t[0] - gPr * t[1];
  T* dB = p.dcomplex + k * p.n_complex + p.b_column[c];
  dB[0] = gQr * Mr + gQi * Mi;
  dB[1] = gQi * Mr - gQr * Mi;
}

}  // namespace gm_fused_stencil
