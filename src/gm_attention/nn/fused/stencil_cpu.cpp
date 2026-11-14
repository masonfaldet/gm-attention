// The fused stencil aggregation's CPU driver and the extension's entry points
// (stencil.h has the per-slot arithmetic; stencil_cuda.cu the CUDA kernels).
//
// The driver walks the grid the way the CUDA kernels partition it: the
// forward and the target side of the backward one output row at a time
// (every slot's matrix produced once per row and applied to all longitudes
// and batch entries), the source side of the backward one source row at a
// time through the reverse slot lists. Single-threaded: this is the oracle
// check of the kernels, not a fast path. The entry points also take the
// stencil's pointer arrays on the host and the workspace cap, which only the
// CUDA kernels' grids and row groups use.
#include <torch/extension.h>
#include <cmath>
#include <limits>
#include <vector>
#include "stencil.h"

namespace gm_fused_stencil {

#ifdef GM_STENCIL_WITH_CUDA
void attend_forward_cuda(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& x, const torch::Tensor& desc,
                         const torch::Tensor& bias, const torch::Tensor& cosines, const torch::Tensor& sines, double scale,
                         const torch::Tensor& row_ptr, const torch::Tensor& source_row, const torch::Tensor& offset,
                         const torch::Tensor& target_row, const torch::Tensor& reverse_ptr, const torch::Tensor& reverse_slots,
                         int64_t n_longitude, const torch::Tensor& matrices, const torch::Tensor& hidden,
                         const torch::Tensor& readout, const torch::Tensor& factors, const torch::Tensor& column_block,
                         const torch::Tensor& first, const torch::Tensor& second, const torch::Tensor& signs,
                         const torch::Tensor& reads_entry, const torch::Tensor& reads_sign, const torch::Tensor& slot_scale,
                         const torch::Tensor& row_ptr_cpu, torch::Tensor& out, torch::Tensor& lse, torch::Tensor& logits);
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
                          torch::Tensor& dreadout);
torch::Tensor materialize_table_cuda(const torch::Tensor& coef, const torch::Tensor& factors, const torch::Tensor& column_block,
                                     const torch::Tensor& first, const torch::Tensor& second, const torch::Tensor& signs,
                                     const torch::Tensor& reads_entry, const torch::Tensor& reads_sign, const torch::Tensor& slot_scale,
                                     int64_t d_in, int64_t d_out);
torch::Tensor adjoint_table_cuda(const torch::Tensor& dtable, const torch::Tensor& factors, const torch::Tensor& column_block,
                                 const torch::Tensor& first, const torch::Tensor& second, const torch::Tensor& signs,
                                 const torch::Tensor& reads_entry, const torch::Tensor& reads_sign, const torch::Tensor& slot_scale,
                                 int64_t C);
void depthwise_forward_cuda(const torch::Tensor& x, const torch::Tensor& W, const torch::Tensor& partner_cpu,
                            const torch::Tensor& row_ptr, const torch::Tensor& source_row, const torch::Tensor& offset,
                            const torch::Tensor& target_row, const torch::Tensor& reverse_ptr, const torch::Tensor& reverse_slots,
                            int64_t n_longitude, torch::Tensor& out);
void depthwise_backward_cuda(const torch::Tensor& g, const torch::Tensor& x, const torch::Tensor& W, const torch::Tensor& partner_cpu,
                             const torch::Tensor& row_ptr, const torch::Tensor& source_row, const torch::Tensor& offset,
                             const torch::Tensor& target_row, const torch::Tensor& reverse_ptr, const torch::Tensor& reverse_slots,
                             int64_t n_longitude, torch::Tensor& dx, torch::Tensor& dW);
void depthwise_table_forward_cuda(const torch::Tensor& real, const torch::Tensor& complex, const torch::Tensor& weight,
                                  const torch::Tensor& transport, const torch::Tensor& phase, const torch::Tensor& kind,
                                  const torch::Tensor& freq, const torch::Tensor& column, const torch::Tensor& b_column,
                                  torch::Tensor& table);
void depthwise_table_backward_cuda(const torch::Tensor& dtable, const torch::Tensor& weight, const torch::Tensor& transport,
                                   const torch::Tensor& phase, const torch::Tensor& kind, const torch::Tensor& freq,
                                   const torch::Tensor& column, const torch::Tensor& b_column, torch::Tensor& dreal,
                                   torch::Tensor& dcomplex);
#endif

// ---------------------------------------------------------------- views

Stencil make_stencil(const torch::Tensor& row_ptr, const torch::Tensor& source_row, const torch::Tensor& offset,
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
Scores<T> make_scores(const torch::Tensor& desc, const torch::Tensor& bias, const torch::Tensor& cosines,
                      const torch::Tensor& sines, int64_t d_attn, double scale) {
  Scores<T> sc;
  sc.n_desc = (int)desc.size(0);
  const auto d = desc.accessor<int64_t, 2>();
  for (int f = 0; f < sc.n_desc; ++f)
    for (int c = 0; c < DESC; ++c) sc.desc[f * DESC + c] = d[f][c];
  sc.d_attn = (int)d_attn;
  sc.bias = bias.data_ptr<T>();
  sc.cosines = cosines.numel() ? cosines.data_ptr<T>() : nullptr;
  sc.sines = sines.numel() ? sines.data_ptr<T>() : nullptr;
  sc.phase_stride = bias.size(0);
  sc.scale = (T)scale;
  fill_channel_tables(sc);
  return sc;
}

template <typename T>
Provider<T> make_provider(const torch::Tensor& matrices, const torch::Tensor& hidden, const torch::Tensor& readout,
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

// ---------------------------------------------------------------- checks

void check_stencil(const torch::Device& device, const torch::Tensor& row_ptr, const torch::Tensor& source_row,
                   const torch::Tensor& offset, const torch::Tensor& target_row, const torch::Tensor& reverse_ptr,
                   const torch::Tensor& reverse_slots, int64_t n_longitude) {
  for (const auto* t : {&row_ptr, &source_row, &offset, &target_row, &reverse_ptr, &reverse_slots}) {
    TORCH_CHECK(t->is_contiguous() && t->device() == device, "every stencil tensor must be contiguous on the fields' device");
    TORCH_CHECK(t->scalar_type() == torch::kInt64 && t->dim() == 1, "every stencil tensor must be int64 and one-dimensional");
  }
  TORCH_CHECK(n_longitude >= 1, "n_longitude must be positive");
  TORCH_CHECK(row_ptr.size(0) >= 2 && reverse_ptr.sizes() == row_ptr.sizes(), "row_ptr and reverse_ptr must be (n_lat + 1,)");
  const int64_t S = source_row.size(0);
  TORCH_CHECK(offset.size(0) == S && target_row.size(0) == S && reverse_slots.size(0) == S,
              "source_row, offset, target_row and reverse_slots must be (n_slots,)");
}

void check_provider(const torch::Tensor& like, int64_t n_slots, int64_t d_in, int64_t d_out, const torch::Tensor& matrices,
                    const torch::Tensor& hidden, const torch::Tensor& readout, const torch::Tensor& factors,
                    const torch::Tensor& column_block, const torch::Tensor& first, const torch::Tensor& second,
                    const torch::Tensor& signs, const torch::Tensor& reads_entry, const torch::Tensor& reads_sign,
                    const torch::Tensor& slot_scale, int64_t H) {
  for (const auto* t : {&matrices, &hidden, &readout, &factors, &column_block, &first, &second, &signs, &reads_entry, &reads_sign, &slot_scale}) {
    TORCH_CHECK(t->is_contiguous(), "every provider tensor must be contiguous");
    TORCH_CHECK(t->numel() == 0 || t->device() == like.device(), "every provider tensor must live on the fields' device");
  }
  for (const auto* t : {&matrices, &hidden, &readout, &factors, &signs, &reads_sign, &slot_scale}) {
    TORCH_CHECK(t->numel() == 0 || t->scalar_type() == like.scalar_type(), "the provider's values must share the fields' dtype");
  }
  for (const auto* t : {&column_block, &first, &second, &reads_entry}) {
    TORCH_CHECK(t->numel() == 0 || t->scalar_type() == torch::kInt64, "the provider's indices must be int64");
  }
  TORCH_CHECK(d_in >= 1 && d_out >= 1, "d_in and d_out must be positive");
  if (matrices.numel()) {
    TORCH_CHECK(matrices.dim() == 4 && matrices.size(0) == H && matrices.size(1) == n_slots + 1 && matrices.size(2) == d_in &&
                    matrices.size(3) == d_out,
                "matrices must be (n_heads, n_slots + 1, d_in, d_out)");
    return;
  }
  TORCH_CHECK(hidden.dim() == 3 && hidden.size(0) == H && hidden.size(1) == n_slots, "hidden must be (n_heads, n_slots, trunk)");
  const int64_t trunk = hidden.size(2), C = readout.dim() == 3 ? readout.size(2) : -1;
  TORCH_CHECK(readout.dim() == 3 && readout.size(0) == H && readout.size(1) == trunk + 1, "readout must be (n_heads, trunk + 1, C)");
  TORCH_CHECK(trunk <= MAX_TRUNK, "the radial trunk must not exceed ", MAX_TRUNK, " floats per slot");
  TORCH_CHECK(first.numel() == d_in * d_out && second.numel() == d_in * d_out, "first and second must hold d_in * d_out entries");
  TORCH_CHECK(signs.numel() == C + 1, "signs must be (C + 1,)");
  TORCH_CHECK(reads_entry.dim() == 2 && reads_entry.size(0) == C && reads_entry.size(1) == READS && reads_sign.sizes() == reads_entry.sizes(),
              "reads_entry and reads_sign must be (C, 2)");
  const int64_t Wc = 2 * column_block.size(0);
  TORCH_CHECK(Wc <= C, "column_block names more complex columns than the readout has");
  if (Wc > 0) {
    TORCH_CHECK(factors.dim() == 3 && factors.size(0) == n_slots && factors.size(2) == 2, "factors must be (n_slots, n_blocks, 2)");
  }
  TORCH_CHECK(slot_scale.numel() == 0 || slot_scale.numel() == n_slots, "slot_scale must be empty or (n_slots,)");
}

void check_scores(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& desc, const torch::Tensor& bias,
                  const torch::Tensor& cosines, const torch::Tensor& sines, int64_t n_slots) {
  TORCH_CHECK(q.dim() == 4 && k.sizes() == q.sizes() && q.is_contiguous() && k.is_contiguous(), "q and k must be contiguous (B, H, N, d_attn)");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && k.device() == q.device(), "q and k must share dtype and device");
  TORCH_CHECK(desc.scalar_type() == torch::kInt64 && desc.dim() == 2 && desc.size(1) == DESC && desc.size(0) <= MAX_F && desc.is_contiguous(),
              "desc must be contiguous int64 (F <= ", MAX_F, ", ", DESC, ")");
  TORCH_CHECK(desc.device().is_cpu(), "desc must live on the CPU (it is copied into the kernel arguments)");
  const auto d = desc.accessor<int64_t, 2>();
  for (int64_t f = 0; f < desc.size(0); ++f) {
    TORCH_CHECK(d[f][OFF] >= 0 && d[f][LEN] >= 0 && d[f][OFF] + d[f][LEN] <= q.size(3), "a descriptor row leaves d_attn");
    TORCH_CHECK(d[f][PHASE] < 0 || (d[f][LEN] % 2 == 0 && d[f][PHASE] < cosines.size(0)), "a phased frequency needs paired channels and a phase row");
  }
  TORCH_CHECK(bias.dim() == 1 && bias.size(0) == n_slots + 1 && bias.is_contiguous() && bias.scalar_type() == q.scalar_type() && bias.device() == q.device(),
              "bias must be contiguous (n_slots + 1,) in q's dtype on q's device");
  TORCH_CHECK(cosines.dim() == 2 && cosines.size(1) == n_slots + 1 && sines.sizes() == cosines.sizes() && cosines.is_contiguous() && sines.is_contiguous(),
              "cosines and sines must be contiguous (n_phases, n_slots + 1)");
  TORCH_CHECK(cosines.numel() == 0 || (cosines.scalar_type() == q.scalar_type() && cosines.device() == q.device() && sines.scalar_type() == q.scalar_type()),
              "cosines and sines must share q's dtype and device");
}

// ---------------------------------------------------------------- the CPU driver

template <typename T>
struct Dims {
  int64_t B, H, N, d_attn, d_in, d_out;
};

// One matrix buffer per head: a table row, or the generated matrix.
template <typename T>
struct ProviderBuffer {
  const Provider<T>& p;
  std::vector<T> pool, M;
  explicit ProviderBuffer(const Provider<T>& provider, int64_t H) : p(provider) {
    if (p.generate) {
      pool.assign(p.C + 1, T(0));
      M.assign((size_t)H * p.d_in * p.d_out, T(0));
    }
  }
  const T* matrix(int h, int64_t k) {
    if (!p.generate) return p.matrix(h, k);
    T* out = M.data() + (size_t)h * p.d_in * p.d_out;
    generate_pool(p, h, k, pool.data(), 0, 1);
    assemble_matrix(p, pool.data(), out, p.d_out, 0, 1);
    return out;
  }
};

// The dq / dk scatters in the SCATTER_PARTS channel ranges the CUDA kernels give one warp each, so the range
// partition is exercised by the oracle too.
template <typename T>
void scatter_dq(const Scores<T>& sc, const T* k, int64_t slot, T g, T* dq) {
  const int cw = scatter_width(sc.d_attn);
  for (int part = 0; part < SCATTER_PARTS; ++part) {
    const int c0 = part * cw, c1 = c0 + cw < sc.d_attn ? c0 + cw : sc.d_attn;
    if (c0 < c1) slot_score_dq_range(sc, k, slot, g, dq, c0, c1);
  }
}
template <typename T>
void scatter_dk(const Scores<T>& sc, const T* q, int64_t slot, T g, T* dk) {
  const int cw = scatter_width(sc.d_attn);
  for (int part = 0; part < SCATTER_PARTS; ++part) {
    const int c0 = part * cw, c1 = c0 + cw < sc.d_attn ? c0 + cw : sc.d_attn;
    if (c0 < c1) slot_score_dk_range(sc, q, slot, g, dk, c0, c1);
  }
}

// The attention weights p of every (b, h, l) of row r over its slots into weights[(bh * L + l) * K + kk]; the
// forward also writes lse, the backward reads the saved one. Without scores (a convolution) the weights are 1.
template <typename T>
void row_weights(const Stencil& st, const Scores<T>* sc, const Dims<T>& d, const T* q, const T* k, T* lse, bool write_lse,
                 int64_t r, std::vector<T>& weights) {
  const int64_t k0 = st.row_ptr[r], K = st.row_ptr[r + 1] - k0, L = st.n_lon;
  weights.assign((size_t)d.B * d.H * L * K, T(1));
  if (sc == nullptr) return;
  for (int64_t b = 0; b < d.B; ++b)
    for (int64_t h = 0; h < d.H; ++h)
      for (int64_t l = 0; l < L; ++l) {
        const int64_t bh = b * d.H + h, n = r * L + l;
        const T* qn = q + (bh * d.N + n) * d.d_attn;
        T* row = weights.data() + (bh * L + l) * K;
        T m = -std::numeric_limits<T>::infinity();
        for (int64_t kk = 0; kk < K; ++kk) {
          const int64_t slot = k0 + kk;
          const T* kn = k + (bh * d.N + st.source_node(slot, l)) * d.d_attn;
          row[kk] = slot_score(*sc, qn, kn, slot);
          m = row[kk] > m ? row[kk] : m;
        }
        T value;
        if (write_lse) {
          T sum = T(0);
          for (int64_t kk = 0; kk < K; ++kk) sum += std::exp(row[kk] - m);
          value = m + std::log(sum);
          lse[bh * d.N + n] = value;
        } else {
          value = lse[bh * d.N + n];
        }
        for (int64_t kk = 0; kk < K; ++kk) row[kk] = std::exp(row[kk] - value);
      }
}

// out[b, h, n, :] = sum_k p_k x[b, m_k, :] M_{h, k} for every node of row r.
template <typename T>
void row_forward(const Stencil& st, const Scores<T>* sc, ProviderBuffer<T>& pb, const Dims<T>& d, const T* q, const T* k,
                 const T* x, T* out, T* lse, int64_t r, std::vector<T>& weights) {
  const int64_t k0 = st.row_ptr[r], K = st.row_ptr[r + 1] - k0, L = st.n_lon;
  row_weights(st, sc, d, q, k, lse, true, r, weights);
  for (int64_t kk = 0; kk < K; ++kk) {
    const int64_t slot = k0 + kk;
    for (int64_t h = 0; h < d.H; ++h) {
      const T* M = pb.matrix((int)h, slot);
      for (int64_t b = 0; b < d.B; ++b)
        for (int64_t l = 0; l < L; ++l) {
          const int64_t bh = b * d.H + h, n = r * L + l;
          const T p = weights[(bh * L + l) * K + kk];
          const T* xm = x + (b * d.N + st.source_node(slot, l)) * d.d_in;
          T* o = out + (bh * d.N + n) * d.d_out;
          for (int64_t i = 0; i < d.d_in; ++i) {
            const T xi = p * xm[i];
            const T* Mi = M + i * d.d_out;
            for (int64_t j = 0; j < d.d_out; ++j) o[j] += xi * Mi[j];
          }
        }
    }
  }
}

// The target side of the backward for row r: Delta, dq and the slot matrices' gradient (as dM or, generated, as
// d hidden and d readout).
template <typename T>
void row_backward_target(const Stencil& st, const Scores<T>* sc, ProviderBuffer<T>& pb, const Dims<T>& d, const T* q,
                         const T* k, const T* x, const T* out, const T* lse, const T* g, T* dq, T* delta, T* dmatrices,
                         T* dhidden, T* dreadout, int64_t r, std::vector<T>& weights, std::vector<T>& dM, std::vector<T>& dcoef) {
  const int64_t k0 = st.row_ptr[r], K = st.row_ptr[r + 1] - k0, L = st.n_lon;
  const Provider<T>& p = pb.p;
  row_weights(st, sc, d, q, k, const_cast<T*>(lse), false, r, weights);
  if (sc != nullptr)
    for (int64_t bh = 0; bh < d.B * d.H; ++bh)
      for (int64_t l = 0; l < L; ++l) {
        const int64_t n = r * L + l;
        const T* gn = g + (bh * d.N + n) * d.d_out;
        const T* on = out + (bh * d.N + n) * d.d_out;
        T acc = T(0);
        for (int64_t j = 0; j < d.d_out; ++j) acc += gn[j] * on[j];
        delta[bh * d.N + n] = acc;
      }
  std::vector<T> v(d.d_out);
  for (int64_t kk = 0; kk < K; ++kk) {
    const int64_t slot = k0 + kk;
    for (int64_t h = 0; h < d.H; ++h) {
      const T* M = pb.matrix((int)h, slot);
      dM.assign((size_t)d.d_in * d.d_out, T(0));
      for (int64_t b = 0; b < d.B; ++b)
        for (int64_t l = 0; l < L; ++l) {
          const int64_t bh = b * d.H + h, n = r * L + l, m = st.source_node(slot, l);
          const T pw = weights[(bh * L + l) * K + kk];
          const T* xm = x + (b * d.N + m) * d.d_in;
          const T* gn = g + (bh * d.N + n) * d.d_out;
          if (sc != nullptr) {
            for (int64_t j = 0; j < d.d_out; ++j) v[j] = T(0);
            for (int64_t i = 0; i < d.d_in; ++i) {
              const T* Mi = M + i * d.d_out;
              for (int64_t j = 0; j < d.d_out; ++j) v[j] += xm[i] * Mi[j];
            }
            T dp = T(0);
            for (int64_t j = 0; j < d.d_out; ++j) dp += gn[j] * v[j];
            const T dsig = pw * (dp - delta[bh * d.N + n]);
            const T* kn = k + (bh * d.N + m) * d.d_attn;
            scatter_dq(*sc, kn, slot, sc->scale * dsig, dq + (bh * d.N + n) * d.d_attn);
          }
          for (int64_t i = 0; i < d.d_in; ++i) {
            const T xi = pw * xm[i];
            T* dMi = dM.data() + i * d.d_out;
            for (int64_t j = 0; j < d.d_out; ++j) dMi[j] += xi * gn[j];
          }
        }
      if (!p.generate) {
        T* target = dmatrices + ((int64_t)h * (p.n_slots + 1) + slot) * d.d_in * d.d_out;
        for (int64_t e = 0; e < d.d_in * d.d_out; ++e) target[e] = dM[e];
      } else {
        adjoint_coefficients(p, slot, dM.data(), dcoef.data(), 0, 1);
        adjoint_hidden(p, (int)h, dcoef.data(), dhidden + ((int64_t)h * p.n_slots + slot) * p.trunk, 0, 1);
        adjoint_readout(p, (int)h, slot, dcoef.data(), dreadout + (int64_t)h * (p.trunk + 1) * p.C, 0, 1);
      }
    }
  }
}

// The source side of the backward for source row rho: dk and dx of its nodes over the reverse slots.
template <typename T>
void row_backward_source(const Stencil& st, const Scores<T>* sc, ProviderBuffer<T>& pb, const Dims<T>& d, const T* q,
                         const T* k, const T* x, const T* lse, const T* delta, const T* g, T* dk, T* dx, int64_t rho) {
  const int64_t L = st.n_lon;
  std::vector<T> v(d.d_out);
  for (int64_t kk = st.reverse_ptr[rho]; kk < st.reverse_ptr[rho + 1]; ++kk) {
    const int64_t slot = st.reverse_slots[kk], r = st.target_row[slot];
    for (int64_t h = 0; h < d.H; ++h) {
      const T* M = pb.matrix((int)h, slot);
      for (int64_t b = 0; b < d.B; ++b)
        for (int64_t lp = 0; lp < L; ++lp) {
          const int64_t bh = b * d.H + h, m = rho * L + lp, n = r * L + st.target_longitude(slot, lp);
          const T* xm = x + (b * d.N + m) * d.d_in;
          const T* gn = g + (bh * d.N + n) * d.d_out;
          T pw = T(1);
          if (sc != nullptr) {
            const T* qn = q + (bh * d.N + n) * d.d_attn;
            const T* km = k + (bh * d.N + m) * d.d_attn;
            pw = std::exp(slot_score(*sc, qn, km, slot) - lse[bh * d.N + n]);
            for (int64_t j = 0; j < d.d_out; ++j) v[j] = T(0);
            for (int64_t i = 0; i < d.d_in; ++i) {
              const T* Mi = M + i * d.d_out;
              for (int64_t j = 0; j < d.d_out; ++j) v[j] += xm[i] * Mi[j];
            }
            T dp = T(0);
            for (int64_t j = 0; j < d.d_out; ++j) dp += gn[j] * v[j];
            const T dsig = pw * (dp - delta[bh * d.N + n]);
            scatter_dk(*sc, qn, slot, sc->scale * dsig, dk + (bh * d.N + m) * d.d_attn);
          }
          T* dxm = dx + (b * d.N + m) * d.d_in;
          for (int64_t i = 0; i < d.d_in; ++i) {
            const T* Mi = M + i * d.d_out;
            T acc = T(0);
            for (int64_t j = 0; j < d.d_out; ++j) acc += gn[j] * Mi[j];
            dxm[i] += pw * acc;
          }
        }
    }
  }
}

// ---------------------------------------------------------------- entry points

int64_t provider_d_out(const torch::Tensor& matrices, const torch::Tensor& first, int64_t d_in) {
  if (matrices.numel()) return matrices.size(3);
  TORCH_CHECK(d_in >= 1 && first.numel() % d_in == 0, "first must hold d_in * d_out entries");
  return first.numel() / d_in;
}

// (out (B, H, N, d_out), lse (B, H, N), logits) from q, k (B, H, N, d_attn) and x (B, N, d_in); row_ptr_cpu is the
// stencil's row_ptr on the host (the CUDA grids are sized from it). With save_logits on CUDA, logits is the
// (B, H, n_slots, L) scores the backward reads its weights from; otherwise it is empty and the backward recomputes.
std::vector<torch::Tensor> attend_forward(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& x, const torch::Tensor& desc, const torch::Tensor& bias,
    const torch::Tensor& cosines, const torch::Tensor& sines, double scale, const torch::Tensor& row_ptr,
    const torch::Tensor& source_row, const torch::Tensor& offset, const torch::Tensor& target_row, const torch::Tensor& reverse_ptr,
    const torch::Tensor& reverse_slots, int64_t n_longitude, const torch::Tensor& matrices, const torch::Tensor& hidden,
    const torch::Tensor& readout, const torch::Tensor& factors, const torch::Tensor& column_block, const torch::Tensor& first,
    const torch::Tensor& second, const torch::Tensor& signs, const torch::Tensor& reads_entry, const torch::Tensor& reads_sign,
    const torch::Tensor& slot_scale, const torch::Tensor& row_ptr_cpu, bool save_logits) {
  const int64_t S = source_row.size(0);
  check_scores(q, k, desc, bias, cosines, sines, S);
  TORCH_CHECK(x.dim() == 3 && x.is_contiguous() && x.size(0) == q.size(0) && x.size(1) == q.size(2) && x.scalar_type() == q.scalar_type() && x.device() == q.device(),
              "x must be contiguous (B, N, d_in) in q's dtype on q's device");
  check_stencil(q.device(), row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
  const int64_t B = q.size(0), H = q.size(1), N = q.size(2), d_attn = q.size(3), d_in = x.size(2);
  const int64_t d_out = provider_d_out(matrices, first, d_in);
  TORCH_CHECK(N == (row_ptr.size(0) - 1) * n_longitude, "the fields must hold n_lat * n_longitude nodes");
  check_provider(x, S, d_in, d_out, matrices, hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale, H);
  auto out = torch::zeros({B, H, N, d_out}, q.options());
  auto lse = torch::zeros({B, H, N}, q.options());
  auto logits = torch::empty({0}, q.options());
  if (q.numel() == 0) return {out, lse, logits};
  if (q.is_cuda()) {
#ifdef GM_STENCIL_WITH_CUDA
    if (save_logits) logits = torch::empty({B, H, S, n_longitude}, q.options());
    attend_forward_cuda(q, k, x, desc, bias, cosines, sines, scale, row_ptr, source_row, offset, target_row, reverse_ptr,
                        reverse_slots, n_longitude, matrices, hidden, readout, factors, column_block, first, second, signs,
                        reads_entry, reads_sign, slot_scale, row_ptr_cpu, out, lse, logits);
    return {out, lse, logits};
#else
    TORCH_CHECK(false, "gm_fused_stencil was built without CUDA");
#endif
  }
  AT_DISPATCH_FLOATING_TYPES(q.scalar_type(), "gm_fused_stencil_attend_forward", [&] {
    const Stencil st = make_stencil(row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
    const Scores<scalar_t> sc = make_scores<scalar_t>(desc, bias, cosines, sines, d_attn, scale);
    const Provider<scalar_t> pr = make_provider<scalar_t>(matrices, hidden, readout, factors, column_block, first, second, signs,
                                                          reads_entry, reads_sign, slot_scale, S, d_in, d_out);
    ProviderBuffer<scalar_t> pb(pr, H);
    const Dims<scalar_t> d{B, H, N, d_attn, d_in, d_out};
    std::vector<scalar_t> weights;
    for (int64_t r = 0; r < st.n_lat; ++r)
      row_forward<scalar_t>(st, &sc, pb, d, q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(),
                            out.data_ptr<scalar_t>(), lse.data_ptr<scalar_t>(), r, weights);
  });
  return {out, lse, logits};
}

// (dq, dk, dx, dmatrices, dhidden, dreadout) from g (B, H, N, d_out); the unused provider's gradients are empty.
// row_ptr_cpu and reverse_ptr_cpu are the stencil's pointer arrays on the host, workspace_bytes the cap on the CUDA
// path's coefficient-gradient workspace, logits the forward's saved scores or empty (the CPU driver recomputes).
std::vector<torch::Tensor> attend_backward(
    const torch::Tensor& g, const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& x, const torch::Tensor& out,
    const torch::Tensor& lse, const torch::Tensor& desc, const torch::Tensor& bias, const torch::Tensor& cosines,
    const torch::Tensor& sines, double scale, const torch::Tensor& row_ptr, const torch::Tensor& source_row,
    const torch::Tensor& offset, const torch::Tensor& target_row, const torch::Tensor& reverse_ptr, const torch::Tensor& reverse_slots,
    int64_t n_longitude, const torch::Tensor& matrices, const torch::Tensor& hidden, const torch::Tensor& readout,
    const torch::Tensor& factors, const torch::Tensor& column_block, const torch::Tensor& first, const torch::Tensor& second,
    const torch::Tensor& signs, const torch::Tensor& reads_entry, const torch::Tensor& reads_sign, const torch::Tensor& slot_scale,
    const torch::Tensor& row_ptr_cpu, const torch::Tensor& reverse_ptr_cpu, int64_t workspace_bytes,
    const torch::Tensor& logits) {
  const int64_t S = source_row.size(0);
  check_scores(q, k, desc, bias, cosines, sines, S);
  TORCH_CHECK(x.dim() == 3 && x.is_contiguous() && x.size(0) == q.size(0) && x.size(1) == q.size(2) && x.scalar_type() == q.scalar_type() && x.device() == q.device(),
              "x must be contiguous (B, N, d_in) in q's dtype on q's device");
  check_stencil(q.device(), row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
  const int64_t B = q.size(0), H = q.size(1), N = q.size(2), d_attn = q.size(3), d_in = x.size(2);
  const int64_t d_out = provider_d_out(matrices, first, d_in);
  check_provider(x, S, d_in, d_out, matrices, hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale, H);
  TORCH_CHECK(g.is_contiguous() && g.dim() == 4 && g.size(0) == B && g.size(1) == H && g.size(2) == N && g.size(3) == d_out && g.scalar_type() == q.scalar_type(),
              "g must be contiguous (B, H, N, d_out) in q's dtype");
  TORCH_CHECK(out.sizes() == g.sizes() && out.is_contiguous() && lse.is_contiguous() && lse.dim() == 3 && lse.size(0) == B && lse.size(1) == H && lse.size(2) == N,
              "out must match g and lse must be contiguous (B, H, N)");
  const bool generate = matrices.numel() == 0;
  auto dq = torch::zeros_like(q);
  auto dk = torch::zeros_like(k);
  auto dx = torch::zeros_like(x);
  auto dmatrices = generate ? torch::empty({0}, q.options()) : torch::zeros_like(matrices);
  auto dhidden = generate ? torch::zeros_like(hidden) : torch::empty({0}, q.options());
  auto dreadout = generate ? torch::zeros_like(readout) : torch::empty({0}, q.options());
  if (q.numel() == 0) return {dq, dk, dx, dmatrices, dhidden, dreadout};
  if (q.is_cuda()) {
#ifdef GM_STENCIL_WITH_CUDA
    attend_backward_cuda(g, q, k, x, out, lse, desc, bias, cosines, sines, scale, row_ptr, source_row, offset, target_row,
                         reverse_ptr, reverse_slots, n_longitude, matrices, hidden, readout, factors, column_block, first, second,
                         signs, reads_entry, reads_sign, slot_scale, row_ptr_cpu, reverse_ptr_cpu, workspace_bytes, logits,
                         dq, dk, dx, dmatrices, dhidden, dreadout);
    return {dq, dk, dx, dmatrices, dhidden, dreadout};
#else
    TORCH_CHECK(false, "gm_fused_stencil was built without CUDA");
#endif
  }
  AT_DISPATCH_FLOATING_TYPES(q.scalar_type(), "gm_fused_stencil_attend_backward", [&] {
    const Stencil st = make_stencil(row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
    const Scores<scalar_t> sc = make_scores<scalar_t>(desc, bias, cosines, sines, d_attn, scale);
    const Provider<scalar_t> pr = make_provider<scalar_t>(matrices, hidden, readout, factors, column_block, first, second, signs,
                                                          reads_entry, reads_sign, slot_scale, S, d_in, d_out);
    ProviderBuffer<scalar_t> pb(pr, H);
    const Dims<scalar_t> d{B, H, N, d_attn, d_in, d_out};
    std::vector<scalar_t> weights, dM, dcoef(pr.generate ? pr.C : 0);
    std::vector<scalar_t> delta((size_t)B * H * N, scalar_t(0));
    for (int64_t r = 0; r < st.n_lat; ++r)
      row_backward_target<scalar_t>(st, &sc, pb, d, q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(),
                                    out.data_ptr<scalar_t>(), lse.data_ptr<scalar_t>(), g.data_ptr<scalar_t>(),
                                    dq.data_ptr<scalar_t>(), delta.data(), pr.generate ? nullptr : dmatrices.data_ptr<scalar_t>(),
                                    pr.generate ? dhidden.data_ptr<scalar_t>() : nullptr,
                                    pr.generate ? dreadout.data_ptr<scalar_t>() : nullptr, r, weights, dM, dcoef);
    for (int64_t rho = 0; rho < st.n_lat; ++rho)
      row_backward_source<scalar_t>(st, &sc, pb, d, q.data_ptr<scalar_t>(), k.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(),
                                    lse.data_ptr<scalar_t>(), delta.data(), g.data_ptr<scalar_t>(), dk.data_ptr<scalar_t>(),
                                    dx.data_ptr<scalar_t>(), rho);
  });
  return {dq, dk, dx, dmatrices, dhidden, dreadout};
}

// out (B, N, d_out) = sum_k x[m_k] M_k from x (B, N, d_in): the convolution's aggregation (one head, unit weights).
torch::Tensor aggregate_forward(
    const torch::Tensor& x, const torch::Tensor& row_ptr, const torch::Tensor& source_row, const torch::Tensor& offset,
    const torch::Tensor& target_row, const torch::Tensor& reverse_ptr, const torch::Tensor& reverse_slots, int64_t n_longitude,
    const torch::Tensor& matrices, const torch::Tensor& hidden, const torch::Tensor& readout, const torch::Tensor& factors,
    const torch::Tensor& column_block, const torch::Tensor& first, const torch::Tensor& second, const torch::Tensor& signs,
    const torch::Tensor& reads_entry, const torch::Tensor& reads_sign, const torch::Tensor& slot_scale,
    const torch::Tensor& row_ptr_cpu) {
  TORCH_CHECK(x.dim() == 3 && x.is_contiguous(), "x must be contiguous (B, N, d_in)");
  const int64_t S = source_row.size(0);
  check_stencil(x.device(), row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
  const int64_t B = x.size(0), N = x.size(1), d_in = x.size(2);
  const int64_t d_out = provider_d_out(matrices, first, d_in);
  TORCH_CHECK(N == (row_ptr.size(0) - 1) * n_longitude, "x must hold n_lat * n_longitude nodes");
  check_provider(x, S, d_in, d_out, matrices, hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale, 1);
  auto out = torch::zeros({B, N, d_out}, x.options());
  if (x.numel() == 0) return out;
  if (x.is_cuda()) {
#ifdef GM_STENCIL_WITH_CUDA
    auto lse = torch::empty({0}, x.options()), logits = torch::empty({0}, x.options());
    const auto empty = torch::empty({0}, x.options());
    const auto desc = torch::empty({0, DESC}, torch::TensorOptions().dtype(torch::kInt64));
    auto out4 = out.view({B, 1, N, d_out});
    attend_forward_cuda(empty, empty, x, desc, empty, empty, empty, 1.0, row_ptr, source_row, offset, target_row, reverse_ptr,
                        reverse_slots, n_longitude, matrices, hidden, readout, factors, column_block, first, second, signs,
                        reads_entry, reads_sign, slot_scale, row_ptr_cpu, out4, lse, logits);
    return out;
#else
    TORCH_CHECK(false, "gm_fused_stencil was built without CUDA");
#endif
  }
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "gm_fused_stencil_aggregate_forward", [&] {
    const Stencil st = make_stencil(row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
    const Provider<scalar_t> pr = make_provider<scalar_t>(matrices, hidden, readout, factors, column_block, first, second, signs,
                                                          reads_entry, reads_sign, slot_scale, S, d_in, d_out);
    ProviderBuffer<scalar_t> pb(pr, 1);
    const Dims<scalar_t> d{B, 1, N, 0, d_in, d_out};
    std::vector<scalar_t> weights;
    for (int64_t r = 0; r < st.n_lat; ++r)
      row_forward<scalar_t>(st, nullptr, pb, d, nullptr, nullptr, x.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), nullptr, r, weights);
  });
  return out;
}

// (dx, dmatrices, dhidden, dreadout) from g (B, N, d_out).
std::vector<torch::Tensor> aggregate_backward(
    const torch::Tensor& g, const torch::Tensor& x, const torch::Tensor& row_ptr, const torch::Tensor& source_row,
    const torch::Tensor& offset, const torch::Tensor& target_row, const torch::Tensor& reverse_ptr, const torch::Tensor& reverse_slots,
    int64_t n_longitude, const torch::Tensor& matrices, const torch::Tensor& hidden, const torch::Tensor& readout,
    const torch::Tensor& factors, const torch::Tensor& column_block, const torch::Tensor& first, const torch::Tensor& second,
    const torch::Tensor& signs, const torch::Tensor& reads_entry, const torch::Tensor& reads_sign, const torch::Tensor& slot_scale,
    const torch::Tensor& row_ptr_cpu, const torch::Tensor& reverse_ptr_cpu, int64_t workspace_bytes) {
  TORCH_CHECK(x.dim() == 3 && x.is_contiguous(), "x must be contiguous (B, N, d_in)");
  const int64_t S = source_row.size(0);
  check_stencil(x.device(), row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
  const int64_t B = x.size(0), N = x.size(1), d_in = x.size(2);
  const int64_t d_out = provider_d_out(matrices, first, d_in);
  check_provider(x, S, d_in, d_out, matrices, hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale, 1);
  TORCH_CHECK(g.is_contiguous() && g.dim() == 3 && g.size(0) == B && g.size(1) == N && g.size(2) == d_out && g.scalar_type() == x.scalar_type(),
              "g must be contiguous (B, N, d_out) in x's dtype");
  const bool generate = matrices.numel() == 0;
  auto dx = torch::zeros_like(x);
  auto dmatrices = generate ? torch::empty({0}, x.options()) : torch::zeros_like(matrices);
  auto dhidden = generate ? torch::zeros_like(hidden) : torch::empty({0}, x.options());
  auto dreadout = generate ? torch::zeros_like(readout) : torch::empty({0}, x.options());
  if (x.numel() == 0) return {dx, dmatrices, dhidden, dreadout};
  if (x.is_cuda()) {
#ifdef GM_STENCIL_WITH_CUDA
    const auto empty = torch::empty({0}, x.options());
    const auto desc = torch::empty({0, DESC}, torch::TensorOptions().dtype(torch::kInt64));
    auto dq = torch::empty({0}, x.options()), dk = torch::empty({0}, x.options());
    const auto g4 = g.view({B, 1, N, d_out});
    attend_backward_cuda(g4, empty, empty, x, g4, empty, desc, empty, empty, empty, 1.0, row_ptr, source_row, offset, target_row,
                         reverse_ptr, reverse_slots, n_longitude, matrices, hidden, readout, factors, column_block, first, second,
                         signs, reads_entry, reads_sign, slot_scale, row_ptr_cpu, reverse_ptr_cpu, workspace_bytes, empty,
                         dq, dk, dx, dmatrices, dhidden, dreadout);
    return {dx, dmatrices, dhidden, dreadout};
#else
    TORCH_CHECK(false, "gm_fused_stencil was built without CUDA");
#endif
  }
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "gm_fused_stencil_aggregate_backward", [&] {
    const Stencil st = make_stencil(row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
    const Provider<scalar_t> pr = make_provider<scalar_t>(matrices, hidden, readout, factors, column_block, first, second, signs,
                                                          reads_entry, reads_sign, slot_scale, S, d_in, d_out);
    ProviderBuffer<scalar_t> pb(pr, 1);
    const Dims<scalar_t> d{B, 1, N, 0, d_in, d_out};
    std::vector<scalar_t> weights, dM, dcoef(pr.generate ? pr.C : 0);
    for (int64_t r = 0; r < st.n_lat; ++r)
      row_backward_target<scalar_t>(st, nullptr, pb, d, nullptr, nullptr, x.data_ptr<scalar_t>(), g.data_ptr<scalar_t>(), nullptr,
                                    g.data_ptr<scalar_t>(), nullptr, nullptr, pr.generate ? nullptr : dmatrices.data_ptr<scalar_t>(),
                                    pr.generate ? dhidden.data_ptr<scalar_t>() : nullptr,
                                    pr.generate ? dreadout.data_ptr<scalar_t>() : nullptr, r, weights, dM, dcoef);
    for (int64_t rho = 0; rho < st.n_lat; ++rho)
      row_backward_source<scalar_t>(st, nullptr, pb, d, nullptr, nullptr, x.data_ptr<scalar_t>(), nullptr, nullptr,
                                    g.data_ptr<scalar_t>(), nullptr, dx.data_ptr<scalar_t>(), rho);
  });
  return {dx, dmatrices, dhidden, dreadout};
}

// The generated matrices of every head and slot, (H, n_slots, d_in, d_out): the provider alone, for its tests.
torch::Tensor generate_matrices(const torch::Tensor& hidden, const torch::Tensor& readout, const torch::Tensor& factors,
                                const torch::Tensor& column_block, const torch::Tensor& first, const torch::Tensor& second,
                                const torch::Tensor& signs, const torch::Tensor& reads_entry, const torch::Tensor& reads_sign,
                                const torch::Tensor& slot_scale, int64_t d_in, int64_t d_out) {
  TORCH_CHECK(hidden.dim() == 3, "hidden must be (n_heads, n_slots, trunk)");
  const int64_t H = hidden.size(0), S = hidden.size(1);
  const auto none = torch::empty({0}, hidden.options());
  check_provider(hidden, S, d_in, d_out, none, hidden, readout, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale, H);
  auto out = torch::zeros({H, S, d_in, d_out}, hidden.options());
  TORCH_CHECK(!hidden.is_cuda(), "generate_matrices runs on the CPU driver only");
  AT_DISPATCH_FLOATING_TYPES(hidden.scalar_type(), "gm_fused_stencil_generate", [&] {
    const Provider<scalar_t> pr = make_provider<scalar_t>(none, hidden, readout, factors, column_block, first, second, signs,
                                                          reads_entry, reads_sign, slot_scale, S, d_in, d_out);
    std::vector<scalar_t> pool(pr.C + 1);
    for (int64_t h = 0; h < H; ++h)
      for (int64_t k = 0; k < S; ++k) {
        generate_pool(pr, (int)h, k, pool.data(), 0, 1);
        assemble_matrix(pr, pool.data(), out.data_ptr<scalar_t>() + (h * S + k) * d_in * d_out, (int)d_out, 0, 1);
      }
  });
  return out;
}

// ---------------------------------------------------------------- the depthwise convolution

// The depthwise mix's per-channel table: W[k, c, 0] weighs the channel itself, W[k, c, 1] its partner (the other half
// of its pair; a scalar copy is its own partner with weight 0). The CPU driver walks the targets' slots as the eager
// aggregate does; the CUDA kernels own a node per warp (stencil_cuda.cu).
void check_depthwise(const torch::Tensor& x, const torch::Tensor& W, const torch::Tensor& partner, int64_t n_slots, int64_t n_lat,
                     int64_t n_longitude) {
  TORCH_CHECK(x.dim() == 3 && x.is_contiguous(), "x must be contiguous (B, N, d)");
  const int64_t d = x.size(2);
  TORCH_CHECK(x.size(1) == n_lat * n_longitude, "x must hold n_lat * n_longitude nodes");
  TORCH_CHECK(W.dim() == 3 && W.is_contiguous() && W.size(0) == n_slots + 1 && W.size(1) == d && W.size(2) == 2 &&
                  W.scalar_type() == x.scalar_type() && W.device() == x.device(),
              "W must be contiguous (n_slots + 1, d, 2) in x's dtype on x's device");
  TORCH_CHECK(partner.device().is_cpu() && partner.scalar_type() == torch::kInt64 && partner.dim() == 1 && partner.size(0) == d &&
                  partner.is_contiguous(),
              "partner must be a contiguous int64 CPU tensor of d channel indices");
  const auto pa = partner.accessor<int64_t, 1>();
  for (int64_t c = 0; c < d; ++c) {
    TORCH_CHECK(pa[c] >= 0 && pa[c] < d && (pa[c] == c || pa[c] == c + 1 || pa[c] == c - 1), "partner must name the channel itself or its neighbour");
  }
}

template <typename T>
void depthwise_forward_cpu(const Stencil& st, int64_t B, int64_t N, int64_t d, const T* x, const T* W, const int64_t* partner, T* out) {
  const int64_t L = st.n_lon;
  for (int64_t b = 0; b < B; ++b)
    for (int64_t r = 0; r < st.n_lat; ++r)
      for (int64_t l = 0; l < L; ++l) {
        T* o = out + (b * N + r * L + l) * d;
        for (int64_t k = st.row_ptr[r]; k < st.row_ptr[r + 1]; ++k) {
          const T* xm = x + (b * N + st.source_node(k, l)) * d;
          const T* Wk = W + k * d * 2;
          for (int64_t c = 0; c < d; ++c) o[c] += Wk[2 * c] * xm[c] + Wk[2 * c + 1] * xm[partner[c]];
        }
      }
}

// Mirrors the CUDA kernels' ownership so the CPU driver sums in the same order: dx by source node over the reverse
// slot lists, dW by slot over the batch and the longitudes. Both are then exactly equivariant to longitude shifts
// (a shift permutes the addresses a node reads and nothing else), which the tests demand of dx to the bit.
template <typename T>
void depthwise_backward_cpu(const Stencil& st, int64_t B, int64_t N, int64_t d, const T* g, const T* x, const T* W,
                            const int64_t* partner, T* dx, T* dW) {
  const int64_t L = st.n_lon;
  for (int64_t b = 0; b < B; ++b)
    for (int64_t rho = 0; rho < st.n_lat; ++rho)
      for (int64_t lp = 0; lp < L; ++lp) {
        T* dxm = dx + (b * N + rho * L + lp) * d;
        for (int64_t kk = st.reverse_ptr[rho]; kk < st.reverse_ptr[rho + 1]; ++kk) {
          const int64_t k = st.reverse_slots[kk];
          const T* gn = g + (b * N + st.target_row[k] * L + st.target_longitude(k, lp)) * d;
          const T* Wk = W + k * d * 2;
          for (int64_t c = 0; c < d; ++c) {
            const int64_t pc = partner[c];
            dxm[c] += Wk[2 * c] * gn[c] + Wk[2 * pc + 1] * gn[pc];
          }
        }
      }
  for (int64_t k = 0; k < st.n_slots; ++k) {
    const int64_t r = st.target_row[k];
    T* dWk = dW + k * d * 2;
    for (int64_t b = 0; b < B; ++b)
      for (int64_t l = 0; l < L; ++l) {
        const T* gn = g + (b * N + r * L + l) * d;
        const T* xm = x + (b * N + st.source_node(k, l)) * d;
        for (int64_t c = 0; c < d; ++c) {
          dWk[2 * c] += gn[c] * xm[c];
          dWk[2 * c + 1] += gn[c] * xm[partner[c]];
        }
      }
  }
}

// out (B, N, d) = the depthwise mix of x (B, N, d) with the per-channel table W (n_slots + 1, d, 2) and the channels'
// partners (a CPU int64 tensor, (d,)).
torch::Tensor depthwise_forward(const torch::Tensor& x, const torch::Tensor& W, const torch::Tensor& partner,
                                const torch::Tensor& row_ptr, const torch::Tensor& source_row, const torch::Tensor& offset,
                                const torch::Tensor& target_row, const torch::Tensor& reverse_ptr, const torch::Tensor& reverse_slots,
                                int64_t n_longitude) {
  check_stencil(x.device(), row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
  check_depthwise(x, W, partner, source_row.size(0), row_ptr.size(0) - 1, n_longitude);
  auto out = torch::zeros_like(x);
  if (x.numel() == 0) return out;
  if (x.is_cuda()) {
#ifdef GM_STENCIL_WITH_CUDA
    depthwise_forward_cuda(x, W, partner, row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude, out);
    return out;
#else
    TORCH_CHECK(false, "gm_fused_stencil was built without CUDA");
#endif
  }
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "gm_fused_stencil_depthwise_forward", [&] {
    const Stencil st = make_stencil(row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
    depthwise_forward_cpu<scalar_t>(st, x.size(0), x.size(1), x.size(2), x.data_ptr<scalar_t>(), W.data_ptr<scalar_t>(),
                                    partner.data_ptr<int64_t>(), out.data_ptr<scalar_t>());
  });
  return out;
}

// (dx (B, N, d), dW (n_slots + 1, d, 2)) from g (B, N, d).
std::vector<torch::Tensor> depthwise_backward(const torch::Tensor& g, const torch::Tensor& x, const torch::Tensor& W,
                                              const torch::Tensor& partner, const torch::Tensor& row_ptr, const torch::Tensor& source_row,
                                              const torch::Tensor& offset, const torch::Tensor& target_row, const torch::Tensor& reverse_ptr,
                                              const torch::Tensor& reverse_slots, int64_t n_longitude) {
  check_stencil(x.device(), row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
  check_depthwise(x, W, partner, source_row.size(0), row_ptr.size(0) - 1, n_longitude);
  TORCH_CHECK(g.sizes() == x.sizes() && g.is_contiguous() && g.scalar_type() == x.scalar_type() && g.device() == x.device(),
              "g must be contiguous and shaped as x");
  auto dx = torch::zeros_like(x);
  auto dW = torch::zeros_like(W);
  if (x.numel() == 0) return {dx, dW};
  if (x.is_cuda()) {
#ifdef GM_STENCIL_WITH_CUDA
    depthwise_backward_cuda(g, x, W, partner, row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude, dx, dW);
    return {dx, dW};
#else
    TORCH_CHECK(false, "gm_fused_stencil was built without CUDA");
#endif
  }
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "gm_fused_stencil_depthwise_backward", [&] {
    const Stencil st = make_stencil(row_ptr, source_row, offset, target_row, reverse_ptr, reverse_slots, n_longitude);
    depthwise_backward_cpu<scalar_t>(st, x.size(0), x.size(1), x.size(2), g.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(),
                                     W.data_ptr<scalar_t>(), partner.data_ptr<int64_t>(), dx.data_ptr<scalar_t>(), dW.data_ptr<scalar_t>());
  });
  return {dx, dW};
}

// ---------------------------------------------------------------- the depthwise table

// The per-channel table from the radial heads' outputs (stencil.h: DepthwiseTable). The descriptor comes as four
// (d,) int64 CPU tensors.
void check_depthwise_table(const torch::Tensor& weight, const torch::Tensor& transport, const torch::Tensor& phase,
                           const torch::Tensor& kind, const torch::Tensor& freq, const torch::Tensor& column,
                           const torch::Tensor& b_column, int64_t d, int64_t n_real, int64_t n_complex) {
  TORCH_CHECK(weight.dim() == 1 && weight.is_contiguous(), "weight must be contiguous (n_slots,)");
  TORCH_CHECK(weight.scalar_type() == torch::kFloat32 || weight.scalar_type() == torch::kFloat64, "weight must be float32 or float64");
  const int64_t S = weight.size(0);
  TORCH_CHECK(d >= 1 && d <= MAX_DEPTHWISE, "the depthwise table takes 1 to ", MAX_DEPTHWISE, " channels, got ", d);
  for (const auto* t : {&transport, &phase}) {
    TORCH_CHECK(t->dim() == 3 && t->is_contiguous() && t->size(1) == S && t->size(2) == 2 && t->scalar_type() == weight.scalar_type() &&
                    t->device() == weight.device(),
                "transport and phase must be contiguous (n_freq, n_slots, 2) in weight's dtype on weight's device");
  }
  TORCH_CHECK(transport.size(0) == phase.size(0), "transport and phase must hold the same frequencies");
  const int64_t n_freq = transport.size(0);
  for (const auto* t : {&kind, &freq, &column, &b_column}) {
    TORCH_CHECK(t->device().is_cpu() && t->scalar_type() == torch::kInt64 && t->dim() == 1 && t->size(0) == d && t->is_contiguous(),
                "the descriptor must be four contiguous int64 CPU tensors of d entries");
  }
  const auto ka = kind.accessor<int64_t, 1>(), fa = freq.accessor<int64_t, 1>(), ca = column.accessor<int64_t, 1>(),
             ba = b_column.accessor<int64_t, 1>();
  int64_t scalars = 0, pairs = 0;
  for (int64_t c = 0; c < d; ++c) {
    TORCH_CHECK(ka[c] >= 0 && ka[c] <= 2, "kind must be 0, 1 or 2");
    if (ka[c] == 0) {
      TORCH_CHECK(ca[c] >= 0 && ca[c] < n_real, "a scalar channel's column must index the real head");
      ++scalars;
      continue;
    }
    TORCH_CHECK(fa[c] >= 0 && fa[c] < n_freq, "a pair channel's frequency must index transport and phase");
    TORCH_CHECK(ca[c] >= 0 && ca[c] + 1 < n_complex && ba[c] >= 0 && ba[c] + 1 < n_complex, "a pair channel's columns must index the complex head");
    if (ka[c] == 1) {
      TORCH_CHECK(c + 1 < d && ka[c + 1] == 2 && fa[c + 1] == fa[c] && ca[c + 1] == ca[c] && ba[c + 1] == ba[c],
                  "the real half of a pair must be followed by its imaginary half with the same columns");
      ++pairs;
    } else {
      TORCH_CHECK(c >= 1 && ka[c - 1] == 1, "the imaginary half of a pair must follow its real half");
    }
  }
  TORCH_CHECK(scalars == n_real, "the real head must hold one column per scalar channel");
  TORCH_CHECK(4 * pairs == n_complex, "the complex head must hold four columns per pair");
}

template <typename T>
DepthwiseTable<T> make_depthwise_table(const torch::Tensor& weight, const torch::Tensor& transport, const torch::Tensor& phase,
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

// table (n_slots + 1, d, 2) from the heads' outputs real (n_slots, n_real) and complex (n_slots, n_complex), the slot
// weights, the per-frequency geometry and the channel descriptor.
torch::Tensor depthwise_table_forward(const torch::Tensor& real, const torch::Tensor& complex, const torch::Tensor& weight,
                                      const torch::Tensor& transport, const torch::Tensor& phase, const torch::Tensor& kind,
                                      const torch::Tensor& freq, const torch::Tensor& column, const torch::Tensor& b_column, int64_t d) {
  const int64_t S = weight.size(0);
  for (const auto* t : {&real, &complex}) {
    TORCH_CHECK(t->dim() == 2 && t->is_contiguous() && t->size(0) == S && t->scalar_type() == weight.scalar_type() && t->device() == weight.device(),
                "real and complex must be contiguous (n_slots, width) in weight's dtype on weight's device");
  }
  check_depthwise_table(weight, transport, phase, kind, freq, column, b_column, d, real.size(1), complex.size(1));
  auto table = torch::empty({S + 1, d, 2}, weight.options());
  if (weight.is_cuda()) {
#ifdef GM_STENCIL_WITH_CUDA
    depthwise_table_forward_cuda(real, complex, weight, transport, phase, kind, freq, column, b_column, table);
    return table;
#else
    TORCH_CHECK(false, "gm_fused_stencil was built without CUDA");
#endif
  }
  AT_DISPATCH_FLOATING_TYPES(weight.scalar_type(), "gm_fused_stencil_depthwise_table_forward", [&] {
    DepthwiseTable<scalar_t> p = make_depthwise_table<scalar_t>(weight, transport, phase, kind, freq, column, b_column, d, real.size(1), complex.size(1));
    p.real = real.data_ptr<scalar_t>();
    p.complex = complex.data_ptr<scalar_t>();
    p.table = table.data_ptr<scalar_t>();
    for (int64_t k = 0; k <= S; ++k)
      for (int c = 0; c < (int)d; ++c) depthwise_table_entry(p, k, c);
  });
  return table;
}

// (dreal (n_slots, n_real), dcomplex (n_slots, n_complex)) from dtable (n_slots + 1, d, 2).
std::vector<torch::Tensor> depthwise_table_backward(const torch::Tensor& dtable, const torch::Tensor& weight, const torch::Tensor& transport,
                                                    const torch::Tensor& phase, const torch::Tensor& kind, const torch::Tensor& freq,
                                                    const torch::Tensor& column, const torch::Tensor& b_column, int64_t n_real,
                                                    int64_t n_complex) {
  const int64_t S = weight.size(0);
  TORCH_CHECK(dtable.dim() == 3 && dtable.is_contiguous() && dtable.size(0) == S + 1 && dtable.size(2) == 2 &&
                  dtable.scalar_type() == weight.scalar_type() && dtable.device() == weight.device(),
              "dtable must be contiguous (n_slots + 1, d, 2) in weight's dtype on weight's device");
  const int64_t d = dtable.size(1);
  check_depthwise_table(weight, transport, phase, kind, freq, column, b_column, d, n_real, n_complex);
  auto dreal = torch::empty({S, n_real}, weight.options());
  auto dcomplex = torch::empty({S, n_complex}, weight.options());
  if (S == 0) return {dreal, dcomplex};
  if (weight.is_cuda()) {
#ifdef GM_STENCIL_WITH_CUDA
    depthwise_table_backward_cuda(dtable, weight, transport, phase, kind, freq, column, b_column, dreal, dcomplex);
    return {dreal, dcomplex};
#else
    TORCH_CHECK(false, "gm_fused_stencil was built without CUDA");
#endif
  }
  AT_DISPATCH_FLOATING_TYPES(weight.scalar_type(), "gm_fused_stencil_depthwise_table_backward", [&] {
    DepthwiseTable<scalar_t> p = make_depthwise_table<scalar_t>(weight, transport, phase, kind, freq, column, b_column, d, n_real, n_complex);
    p.dtable = dtable.data_ptr<scalar_t>();
    p.dreal = dreal.data_ptr<scalar_t>();
    p.dcomplex = dcomplex.data_ptr<scalar_t>();
    for (int64_t k = 0; k < S; ++k)
      for (int c = 0; c < (int)d; ++c) depthwise_table_adjoint(p, k, c);
  });
  return {dreal, dcomplex};
}

// The slot table (H, n_slots + 1, d_in, d_out) from the coefficients (H, n_slots, C) on a CUDA device (the CPU path
// assembles it with tensor ops in fused_stencil.table_from_generation).
torch::Tensor materialize_table(const torch::Tensor& coef, const torch::Tensor& factors, const torch::Tensor& column_block,
                                const torch::Tensor& first, const torch::Tensor& second, const torch::Tensor& signs,
                                const torch::Tensor& reads_entry, const torch::Tensor& reads_sign, const torch::Tensor& slot_scale,
                                int64_t d_in, int64_t d_out) {
#ifdef GM_STENCIL_WITH_CUDA
  return materialize_table_cuda(coef, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale, d_in, d_out);
#else
  TORCH_CHECK(false, "gm_fused_stencil was built without CUDA; the table is assembled with tensor ops on the CPU");
#endif
}

// The coefficient gradient (H, n_slots, C) from the table's gradient on a CUDA device.
torch::Tensor adjoint_table(const torch::Tensor& dtable, const torch::Tensor& factors, const torch::Tensor& column_block,
                            const torch::Tensor& first, const torch::Tensor& second, const torch::Tensor& signs,
                            const torch::Tensor& reads_entry, const torch::Tensor& reads_sign, const torch::Tensor& slot_scale,
                            int64_t C) {
#ifdef GM_STENCIL_WITH_CUDA
  return adjoint_table_cuda(dtable, factors, column_block, first, second, signs, reads_entry, reads_sign, slot_scale, C);
#else
  TORCH_CHECK(false, "gm_fused_stencil was built without CUDA; the table's adjoint runs with tensor ops on the CPU");
#endif
}

}  // namespace gm_fused_stencil

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attend_forward", &gm_fused_stencil::attend_forward, "fused stencil attention: (out, lse, logits) from q, k, x");
  m.def("attend_backward", &gm_fused_stencil::attend_backward, "fused stencil attention: (dq, dk, dx, dmatrices, dhidden, dreadout)");
  m.def("aggregate_forward", &gm_fused_stencil::aggregate_forward, "fused stencil convolution: the aggregated field");
  m.def("aggregate_backward", &gm_fused_stencil::aggregate_backward, "fused stencil convolution: (dx, dmatrices, dhidden, dreadout)");
  m.def("generate_matrices", &gm_fused_stencil::generate_matrices, "the generated slot matrices (CPU)");
  m.def("materialize_table", &gm_fused_stencil::materialize_table, "the slot table from the coefficients (CUDA)");
  m.def("adjoint_table", &gm_fused_stencil::adjoint_table, "the coefficient gradient from the table's gradient (CUDA)");
  m.def("depthwise_forward", &gm_fused_stencil::depthwise_forward, "fused depthwise stencil convolution: the mixed field");
  m.def("depthwise_backward", &gm_fused_stencil::depthwise_backward, "fused depthwise stencil convolution: (dx, dW)");
  m.def("depthwise_table_forward", &gm_fused_stencil::depthwise_table_forward, "the depthwise per-channel table from the radial heads");
  m.def("depthwise_table_backward", &gm_fused_stencil::depthwise_table_backward, "the radial heads' gradients from the table's");
}
