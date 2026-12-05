// Copyright (c) 2026 teenygrad (https://teenygrad.org). Licensed under the Apache License 2.0.
//
// Piper's same-length 1-D convolution for Intel GPUs, on XMX: teeny-audio's `Conv1dOp`
// (src/speech/piper/kernels/ops.rs) with its grid, time-major activations and
// [K, C_in, C_out] weights.
//
//   y[t, co] = bias[co] + sum(k, ci) w[k, ci, co] * pre(x[t + k * DIL - pad, ci])
//              (+ r[t, co]) (then tanh)
//
// FLAGS: 1 bias, 2 residual, 4 tanh, 8 leaky ReLU before (slope SLOPE).
//
// One 128-item work-group (8 sub-groups of 16) per 32-frame x 32-channel output tile, the
// same tiles as the Triton kernel. Per tap and 32-channel input chunk, the work-group stages
// the shifted input rows (leaky ReLU and zero edges applied) and the weights in local
// memory, each value split into three bf16 parts (hi, mid, lo: about 24 bits); each sub-group owns
// an 8 x 16 piece of the tile and accumulates the six products down to lo*hi on XMX in
// fp32 (this GPU's driver has no TF32 joint_matrix; two parts lose too much).
// Needs C_in and C_out to be multiples of 32.
#include <sycl/sycl.hpp>

namespace syclexp = sycl::ext::oneapi::experimental;
namespace mx = sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int BT = 32, BCO = 32, BCI = 32, SG = 16, ITEMS = 128;

// float <-> bf16 by hand (round to nearest even): the library's conversions are device-library
// calls this build does not link.
static inline bf16 to_bf16(float v) {
  uint32_t u = sycl::bit_cast<uint32_t>(v);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return sycl::bit_cast<bf16>(static_cast<uint16_t>(u >> 16));
}
static inline float from_bf16(bf16 h) { return sycl::bit_cast<float>(static_cast<uint32_t>(sycl::bit_cast<uint16_t>(h)) << 16); }

// v as hi + mid + lo, each a bf16, into parts[0..3][e].
static inline void split(float v, bf16 (*parts)[BT * BCI], int e) {
  const bf16 hi = to_bf16(v);
  v -= from_bf16(hi);
  const bf16 mid = to_bf16(v);
  parts[0][e] = hi;
  parts[1][e] = mid;
  parts[2][e] = to_bf16(v - from_bf16(mid));
}

template <typename T> static auto local(T *p) {
  return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}

SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
[[sycl::reqd_sub_group_size(SG)]]
void piper_conv1d(const float *x, const float *w, const float *b, const float *r, float *y, int LEN, int C_IN,
                  int C_OUT, float SLOPE, int K, int DIL, int FLAGS) {
  auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  auto g = it.get_group();
  auto sg = it.get_sub_group();
  const int lid = it.get_local_id(0);
  const int sid = sg.get_group_linear_id(); // 0..7
  const int nco = C_OUT / BCO;
  const int t0 = (it.get_group(0) / nco) * BT;
  const int co0 = (it.get_group(0) % nco) * BCO;
  const int mt = sid % 4, nt = sid / 4; // this sub-group's 8 x 16 piece
  const int pad = DIL * (K - 1) / 2;
  const bool leaky = FLAGS & 8;

  using bf16_tile = bf16[3][BT * BCI]; // hi, mid, lo
  auto xs_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<bf16_tile>(g);
  auto ws_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<bf16_tile>(g);
  auto out_ptr = sycl::ext::oneapi::group_local_memory_for_overwrite<float[BT * BCO]>(g);
  bf16(*xs)[BT * BCI] = *xs_ptr;
  bf16(*ws)[BT * BCI] = *ws_ptr;
  float *out = *out_ptr;

  mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16> acc;
  mx::joint_matrix_fill(sg, acc, 0.0f);
  mx::joint_matrix<sycl::sub_group, bf16, mx::use::a, 8, 16, mx::layout::row_major> a[3];
  mx::joint_matrix<sycl::sub_group, bf16, mx::use::b, 16, 16, mx::layout::row_major> bm[3];

  for (int k = 0; k < K; ++k) {
    const int shift = k * DIL - pad;
    for (int ci0 = 0; ci0 < C_IN; ci0 += BCI) {
      // x[t0 + i + shift, ci0 + j] and w[k, ci0 + i, co0 + j], 32 x 32 each.
      for (int e = lid; e < BT * BCI; e += ITEMS) {
        const int i = e / BCI, j = e % BCI;
        const int src = t0 + i + shift;
        float v = (src >= 0 && src < LEN) ? x[(size_t)src * C_IN + ci0 + j] : 0.0f;
        if (leaky) v = v > 0.0f ? v : v * SLOPE;
        split(v, xs, e);
      }
      for (int e = lid; e < BCI * BCO; e += ITEMS) {
        const int i = e / BCO, j = e % BCO;
        const float v = w[((size_t)k * C_IN + ci0 + i) * C_OUT + co0 + j];
        split(v, ws, e);
      }
      sycl::group_barrier(g);
      for (int kk = 0; kk < BCI; kk += 16) {
        for (int p = 0; p < 3; ++p) {
          mx::joint_matrix_load(sg, a[p], local(xs[p] + mt * 8 * BCI + kk), BCI);
          mx::joint_matrix_load(sg, bm[p], local(ws[p] + kk * BCO + nt * 16), BCO);
        }
        // Smallest first: lo*hi, hi*lo, mid*mid, mid*hi, hi*mid, hi*hi.
        mx::joint_matrix_mad(sg, acc, a[2], bm[0], acc);
        mx::joint_matrix_mad(sg, acc, a[0], bm[2], acc);
        mx::joint_matrix_mad(sg, acc, a[1], bm[1], acc);
        mx::joint_matrix_mad(sg, acc, a[1], bm[0], acc);
        mx::joint_matrix_mad(sg, acc, a[0], bm[1], acc);
        mx::joint_matrix_mad(sg, acc, a[0], bm[0], acc);
      }
      sycl::group_barrier(g);
    }
  }

  // The tile through local memory, then the epilogue: bias, residual, tanh, bounds.
  mx::joint_matrix_store(sg, acc, local(out + mt * 8 * BCO + nt * 16), BCO, mx::layout::row_major);
  sycl::group_barrier(g);
  for (int e = lid; e < BT * BCO; e += ITEMS) {
    const int i = e / BCO, j = e % BCO;
    const int t = t0 + i, co = co0 + j;
    if (t >= LEN) continue;
    float v = out[e];
    if (FLAGS & 1) v += b[co];
    if (FLAGS & 2) v += r[(size_t)t * C_OUT + co];
    if (FLAGS & 4) v = sycl::tanh(v);
    y[(size_t)t * C_OUT + co] = v;
  }
}
