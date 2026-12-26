// rx_tile.h -- the device kernels of the rdna3_int4 add-on.
//
// Two launches serve one gemm_nt_q (dtype i8a8h, group 128, M > 64):
//
//   rx_pack_kernel   rewrites the [M, K] int8 activation into 16-token tiles whose wave-matrix
//                    fragments are contiguous (256 bytes a 16-wave-lane load instead of sixteen
//                    separate rows). In 4-bit mode it also requantises each (token, 128 K) group
//                    to [-7, 7], choosing the step with the least squared error out of kSteps.
//   rx_tile_kernel   the GEMM. A block is MI 16-row weight tiles by four waves of NJ token tiles.
//                    The four waves share their weights: a window of four 128-K units is decoded
//                    once, one unit a wave, into LDS, and every wave multiplies all four units by
//                    its own tokens. Each activation load feeds MI matrix instructions.
//
// The 4-bit path (v_wmma_i32_16x16x16_iu4) runs only on a weight whose stored form is a 4-bit
// table holding exactly -8 .. 7: its codes are the operand once the top bit is flipped. The kernel
// reads the table and takes the 8-bit path for any other one, so a drafter's non-uniform 4-bit
// table is multiplied exactly as before.
//
// The weight decoder is Radiance's own (kernelcommon/rad_gpu_iqr_dec.h), included from the source
// tree this add-on is built against and not copied here.
#pragma once

#include "r3dh_args.h"
#include "r3dh_common.h"
#include "r3dh_emit.h"
#include "r3dh_fp8_wmma.h"
#include "r3dh_iqr.h"
#include "r3dh_iqr_dec.h"
#include "rx_op.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace rx {

using namespace r3dh_fp8;
using namespace r3dh_iqr;
using namespace r3dh_iqr_dev;

typedef int   i32x2 __attribute__((ext_vector_type(2)));
typedef int   i32x4 __attribute__((ext_vector_type(4)));
typedef int   i32x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

constexpr uint32_t kLanes = 32, kUnit = 128;
constexpr uint32_t kWaves = 4;              // waves a block, and 128-K units a window
constexpr uint32_t kPackWaves = 8;
constexpr uint32_t kUnit8 = 2048;           // bytes of one (token tile, 128 K) unit at 8 bits
constexpr uint32_t kUnit4 = 1024;           // and at 4
constexpr uint32_t kPitch4 = 72;            // LDS bytes a 128-nibble weight row takes: rows start
                                            // on different banks, so 16 lanes read without conflict

// A 32-bit integer sum started at kBias reads, as an f32, as kBiasF plus the sum (sums stay below
// 2^22: 128 * 127 * 127). One fma then converts and folds it; kBiasF times the folded factors is
// taken off every kFlush units and at the end.
constexpr int kBias = 0x4B400000;
constexpr float kBiasF = 12582912.0f;
constexpr uint32_t kFlush = 8;

// Candidate steps of the 4-bit activation, in int8 units: a group's largest magnitude is 127, so
// 127 / 7 covers it whole and the smaller ones clip.
constexpr uint32_t kNSteps = 4;
constexpr float kSteps[kNSteps] = {
    127.0f / 7.0f * 0.68f, 127.0f / 7.0f * 0.78f, 127.0f / 7.0f * 0.88f, 127.0f / 7.0f };

// Whether a 4-bit form's table is -8 .. 7 in code order.
__device__ __forceinline__ bool plain_grid(const uint32_t* tab) {
    const uint32_t d = (ldg_dw(tab) ^ 0xFBFAF9F8u) | (ldg_dw(tab + 1) ^ 0xFFFEFDFCu) |
                       (ldg_dw(tab + 2) ^ 0x03020100u) | (ldg_dw(tab + 3) ^ 0x07060504u);
    return __builtin_amdgcn_readfirstlane((int)d) == 0;
}

// ------------------------------------------------------------------------------------ activation

// Stored activation: unit (tt, kb) of token tile tt and 128-K block kb, at (tt * nkb + kb) units;
// inside it 256 bytes a k step, 16 bytes a token. A k step is 16 K at 8 bits and 32 K at 4 (the
// low 8 bytes its first 16). Scales: 16 f32 a unit in the same order.
template <bool A4>
__global__ __launch_bounds__(kPackWaves * kLanes)
void rx_pack_kernel(const int8_t* __restrict__ X, const float* __restrict__ XS,
                    uint8_t* __restrict__ Q, float* __restrict__ QS,
                    const uint32_t* __restrict__ tab, uint32_t M, uint32_t nkb, uint32_t x_ld,
                    uint32_t xs_ld) {
    const uint32_t tid = threadIdx.x, lane = tid & (kLanes - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kLanes);
    const uint32_t kb = blockIdx.x * kPackWaves + wave, tt = blockIdx.y;
    if (kb >= nkb) return;
    const uint32_t tl = lane & 15u, half = lane >> 4;
    const uint32_t tok = tt * 16u + tl;
    const size_t unit = (size_t)tt * nkb + kb;

    i32x4 v[4];
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) v[i] = i32x4(0);
    float as = 0.0f;
    if (tok < M) {
        const int8_t* src = X + (size_t)tok * x_ld + kb * kUnit + half * 64u;
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) v[i] = r3dh_ldg((const i32x4*)(src + 16u * i));
        as = r3dh_ldg(XS + (size_t)tok * xs_ld + kb);
    }
    if (!A4 || !plain_grid(tab)) {
        uint8_t* dst = Q + unit * kUnit8 + half * 1024u + tl * 16u;
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) *(i32x4*)(dst + 256u * i) = v[i];
        if (half == 0u) QS[unit * 16u + tl] = as;
        return;
    }
    if constexpr (A4) {
        float f[64];
#pragma unroll
        for (uint32_t i = 0; i < 64; ++i)
            f[i] = (float)(int8_t)((uint32_t)v[i / 16u][(i / 4u) % 4u] >> (8u * (i % 4u)));
        float best = 0.0f, step = 1.0f;
#pragma unroll
        for (uint32_t s = 0; s < kNSteps; ++s) {
            const float st = kSteps[s], inv = 1.0f / kSteps[s];
            float e = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < 64; ++i) {
                const float q = __builtin_fminf(__builtin_fmaxf(__builtin_rintf(f[i] * inv), -7.0f), 7.0f);
                const float d = __builtin_fmaf(-q, st, f[i]);
                e = __builtin_fmaf(d, d, e);
            }
            // a token's two halves add their errors in both lanes' order-free sum: both see it
            e += r3dh_xor_lane<16>(e);
            const bool take = s == 0u || e < best;
            best = take ? e : best;
            step = take ? st : step;
        }
        const float inv = 1.0f / step;
        uint8_t* dst = Q + unit * kUnit4 + half * 512u + tl * 16u;
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
            i32x4 o;
#pragma unroll
            for (uint32_t w = 0; w < 4; ++w) {
                uint32_t d = 0;
#pragma unroll
                for (uint32_t n = 0; n < 8; ++n) {
                    const float q = __builtin_fminf(
                        __builtin_fmaxf(__builtin_rintf(f[(i * 4u + w) * 8u + n] * inv), -7.0f), 7.0f);
                    d |= ((uint32_t)(int)q & 15u) << (4u * n);
                }
                o[w] = (int)d;
            }
            *(i32x4*)(dst + 256u * i) = o;
        }
        if (half == 0u) QS[unit * 16u + tl] = as * step;
    }
}

// ------------------------------------------------------------------------------------ the GEMM

template <class F, uint32_t MI>
struct Weights {
    using D = Dec<F>;
    typename D::Raw r[MI];
    __device__ __forceinline__ void fetch(const Ctx& c, uint32_t rt0, uint32_t kb, uint32_t lane,
                                          bool live) {
#pragma unroll
        for (uint32_t mi = 0; mi < MI; ++mi) r[mi] = D::fetch(c, rt0 + mi, kb, lane, live);
    }
    // One 16 x 128 unit a weight tile into LDS as int8, each row its 128 columns in order.
    __device__ __forceinline__ void put8(const Ctx& c, uint8_t* dst, uint32_t lane) const {
#pragma unroll
        for (uint32_t mi = 0; mi < MI; ++mi) {
            uint32_t w[16];
            D::rows(r[mi], c, 1.0f, w);
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q)
                *(uint32_t*)(dst + mi * kTrBytes + q * kTrPitch + 4u * lane) = w[q];
        }
    }
    // The same unit as nibbles: a lane holds four columns of 16 rows, 16 bits a row.
    __device__ __forceinline__ void put4(uint8_t* dst, uint32_t lane) const {
        if constexpr (F::KIND == kTable && F::B == 4) {
#pragma unroll
            for (uint32_t mi = 0; mi < MI; ++mi)
#pragma unroll
                for (uint32_t d = 0; d < 8; ++d) {
                    const uint32_t v = r[mi].d[d] ^ 0x88888888u;
                    uint8_t* p = dst + mi * kTrBytes + 2u * d * kPitch4 + 2u * lane;
                    *(uint16_t*)p = (uint16_t)v;
                    *(uint16_t*)(p + kPitch4) = (uint16_t)(v >> 16);
                }
        }
    }
};

template <uint32_t NJ>
struct Tokens {
    size_t unit0[NJ];   // tile j's first stored unit
    template <uint32_t UB>
    __device__ __forceinline__ i32x4 frag(const uint8_t* Q, uint32_t j, uint32_t step,
                                          uint32_t tl) const {
        return r3dh_ldg((const i32x4*)(Q + unit0[j] * UB + (size_t)step * 256u + tl * 16u));
    }
};

// One block's sums, folded as they come.
template <class F, uint32_t MI, uint32_t NJ>
struct Sums {
    static constexpr bool ROWF = F::SC == kRowF32;
    f32x8 out[MI][NJ];
    float corr[NJ];
    uint32_t n;
    __device__ __forceinline__ void clear() {
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) {
            corr[j] = 0.0f;
#pragma unroll
            for (uint32_t mi = 0; mi < MI; ++mi) out[mi][j] = f32x8(0.0f);
        }
        n = 0;
    }
    __device__ __forceinline__ void unbias() {
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) {
#pragma unroll
            for (uint32_t mi = 0; mi < MI; ++mi)
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t)
                    out[mi][j][t] = __builtin_fmaf(-kBiasF, corr[j], out[mi][j][t]);
            corr[j] = 0.0f;
        }
        n = 0;
    }
    __device__ __forceinline__ void fold(const Ctx& c, uint32_t rt0, uint32_t kb, uint32_t half,
                                         const i32x8 (&raw)[MI][NJ], const float (&as)[NJ]) {
        if constexpr (ROWF) {
            const float sw = fold_f32<F>(c, 0u, kb);
#pragma unroll
            for (uint32_t j = 0; j < NJ; ++j) {
                const float s = sw * as[j];
                corr[j] += s;
#pragma unroll
                for (uint32_t mi = 0; mi < MI; ++mi)
#pragma unroll
                    for (uint32_t t = 0; t < 8; ++t)
                        out[mi][j][t] = __builtin_fmaf(__int_as_float(raw[mi][j][t]), s, out[mi][j][t]);
            }
            if (++n == kFlush) unbias();
        } else {
#pragma unroll
            for (uint32_t mi = 0; mi < MI; ++mi) {
                // the tile's sixteen bf16 row scales; slot t takes row 2 t + half
                const uint8_t* sp = c.S + (((size_t)(rt0 + mi)) * c.nkb + kb) * 32u;
                const i32x4 s0 = r3dh_ldg((const i32x4*)sp), s1 = r3dh_ldg((const i32x4*)(sp + 16));
#pragma unroll
                for (uint32_t t = 0; t < 8; ++t) {
                    const uint32_t pr = (uint32_t)(t < 4u ? s0[t & 3u] : s1[t & 3u]);
                    const float ws = __uint_as_float((pr >> (16u * half)) << 16);
#pragma unroll
                    for (uint32_t j = 0; j < NJ; ++j)
                        out[mi][j][t] = __builtin_fmaf((float)raw[mi][j][t], ws * as[j], out[mi][j][t]);
                }
            }
        }
    }
};

// The K loop. A4: 4-bit weights against 4-bit activations; else int8 against int8.
//
// BUF 1 stages a window, multiplies it, and barriers between the two. BUF 2 stages the next window
// while the current one is multiplied, one barrier a window for twice the LDS.
template <class F, uint32_t MI, uint32_t NJ, uint32_t BUF, bool A4>
__device__ __forceinline__ void k_loop(const Ctx& c, const uint8_t* Q, const float* QS,
                                       uint8_t* lds, uint32_t rt0, const Tokens<NJ>& tk,
                                       bool active, uint32_t lane, uint32_t wave,
                                       Sums<F, MI, NJ>& sum) {
    constexpr uint32_t kSlot = MI * kTrBytes;               // one unit of every weight tile
    constexpr uint32_t kSteps128 = A4 ? 4u : 8u;            // activation k steps a unit
    constexpr uint32_t kGrp = A4 ? 1u : 2u;                 // steps issued together: 32 K
    constexpr uint32_t kUB = A4 ? kUnit4 : kUnit8;
    constexpr uint32_t kPitch = A4 ? kPitch4 : kTrPitch;
    const uint32_t tl = lane & 15u, half = lane >> 4;
    const uint32_t nkb = c.nkb, last = nkb * kSteps128 - kGrp;

    Weights<F, MI> cur, nxt;
    cur.fetch(c, rt0, wave, lane, wave < nkb);
    if constexpr (BUF == 2u) {
        if (wave < nkb) {
            if constexpr (A4) cur.put4(lds + wave * kSlot, lane);
            else cur.put8(c, lds + wave * kSlot, lane);
        }
        lds_barrier();
        cur.fetch(c, rt0, wave + kWaves, lane, wave + kWaves < nkb);
    }
    // the next 32 K of every token tile, always one group ahead of the multiply
    i32x4 b[kGrp][NJ], bn[kGrp][NJ];
#pragma unroll
    for (uint32_t g = 0; g < kGrp; ++g)
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) b[g][j] = tk.template frag<kUB>(Q, j, g, tl);

    uint32_t bi = 0;
    for (uint32_t kw = 0; kw < nkb; kw += kWaves) {
        const uint32_t mine = kw + wave + (BUF - 1u) * kWaves;
        nxt.fetch(c, rt0, mine + kWaves, lane, mine + kWaves < nkb);
        if (mine < nkb) {
            uint8_t* d = lds + ((BUF == 2u ? (bi ^ 1u) * kWaves : 0u) + wave) * kSlot;
            if constexpr (A4) cur.put4(d, lane);
            else cur.put8(c, d, lane);
        }
        if constexpr (BUF == 1u) lds_barrier();
        if (active) {
#pragma nounroll
            for (uint32_t u = 0; u < kWaves; ++u) {
                const uint32_t kb = kw + u;
                if (kb >= nkb) break;
                const uint8_t* wt = lds + (bi * kWaves + u) * kSlot + tl * kPitch;
                float as[NJ];
#pragma unroll
                for (uint32_t j = 0; j < NJ; ++j)
                    as[j] = r3dh_ldg(QS + (tk.unit0[j] + kb) * 16u + tl);
                i32x8 raw[MI][NJ];
#pragma unroll
                for (uint32_t mi = 0; mi < MI; ++mi)
#pragma unroll
                    for (uint32_t j = 0; j < NJ; ++j)
                        raw[mi][j] = i32x8(Sums<F, MI, NJ>::ROWF ? kBias : 0);
#pragma unroll
                for (uint32_t k32 = 0; k32 < 4; ++k32) {
                    const uint32_t want = (kb * 4u + k32 + 1u) * kGrp;
                    const uint32_t at = want < last ? want : last;
#pragma unroll
                    for (uint32_t g = 0; g < kGrp; ++g)
#pragma unroll
                        for (uint32_t j = 0; j < NJ; ++j)
                            bn[g][j] = tk.template frag<kUB>(Q, j, at + g, tl);
                    if constexpr (A4) {
                        i32x2 a[MI][2];
#pragma unroll
                        for (uint32_t mi = 0; mi < MI; ++mi)
#pragma unroll
                            for (uint32_t g = 0; g < 2; ++g)
                                a[mi][g] = *(const i32x2*)(wt + mi * kTrBytes + (k32 * 2u + g) * 8u);
#pragma unroll
                        for (uint32_t g = 0; g < 2; ++g)
#pragma unroll
                            for (uint32_t mi = 0; mi < MI; ++mi)
#pragma unroll
                                for (uint32_t j = 0; j < NJ; ++j) {
                                    const i32x2 bb = g ? b[0][j].hi : b[0][j].lo;
                                    raw[mi][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
                                        true, a[mi][g], true, bb, raw[mi][j], false);
                                }
                    } else {
                        i32x4 a[MI][2];
#pragma unroll
                        for (uint32_t mi = 0; mi < MI; ++mi)
#pragma unroll
                            for (uint32_t g = 0; g < 2; ++g)
                                a[mi][g] = *(const i32x4*)(wt + mi * kTrBytes + (k32 * 2u + g) * 16u);
#pragma unroll
                        for (uint32_t g = 0; g < 2; ++g)
#pragma unroll
                            for (uint32_t mi = 0; mi < MI; ++mi)
#pragma unroll
                                for (uint32_t j = 0; j < NJ; ++j)
                                    raw[mi][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                                        true, a[mi][g], true, b[g][j], raw[mi][j], false);
                    }
#pragma unroll
                    for (uint32_t g = 0; g < kGrp; ++g)
#pragma unroll
                        for (uint32_t j = 0; j < NJ; ++j) b[g][j] = bn[g][j];
                }
                sum.fold(c, rt0, kb, half, raw, as);
            }
        }
        lds_barrier();
        if constexpr (BUF == 2u) bi ^= 1u;
        cur = nxt;
    }
}

template <class F, uint32_t MI, uint32_t NJ, uint32_t BUF, bool A4>
// Six waves a SIMD leave the 32-row by 64-token tile 240 registers, which it needs to run without
// spilling; the smaller tiles fit in the 192 that eight waves leave.
__global__ __launch_bounds__(kWaves * kLanes) R3DH_WAVES(MI * NJ >= 8u ? 6 : 8)
void rx_tile_kernel(Ctx c0, const uint8_t* __restrict__ Q, const float* __restrict__ QS,
                    uint16_t* __restrict__ Y, uint32_t N, uint32_t M) {
    using D = Dec<F>;
    static_assert((D::MAD || F::KIND == kTable) && F::LRB == 0, "the forms libr3d stores");
    __shared__ __attribute__((aligned(16))) int8_t s_tab[D::kTab];
    __shared__ __attribute__((aligned(16))) uint8_t s_w[BUF * kWaves * MI * kTrBytes];
    const uint32_t tid = threadIdx.x, lane = tid & (kLanes - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kLanes);
    Ctx c = c0;
    if constexpr (!D::MAD) {
        c.tab = s_tab;
        D::stage(s_tab, c, tid, kWaves * kLanes);
        lds_barrier();
    }
    const uint32_t rt0 = blockIdx.x * MI;
    const uint32_t tiles = (M + 15u) / 16u;
    const uint32_t tt0 = (blockIdx.y * kWaves + wave) * NJ;
    const bool active = tt0 < tiles;
    // A tile past the last repeats it, so the loop has no branch a tile; it is not stored.
    Tokens<NJ> tk;
#pragma unroll
    for (uint32_t j = 0; j < NJ; ++j) {
        const uint32_t tt = tt0 + j < tiles ? tt0 + j : tiles - 1u;
        tk.unit0[j] = (size_t)tt * c.nkb;
    }
    Sums<F, MI, NJ> sum;
    sum.clear();
    bool four = false;
    if constexpr (A4) {
        static_assert(F::KIND == kTable && F::B == 4, "4-bit weights only");
        constexpr Form f{ F::KIND, F::B, F::LV, F::L, F::LRB, F::SC, 0 };
        four = plain_grid((const uint32_t*)(c.W + aux_off(f, c.N, (int64_t)c.nkb * kUnit)));
        if (four) k_loop<F, MI, NJ, BUF, true>(c, Q, QS, s_w, rt0, tk, active, lane, wave, sum);
    }
    if (!four) k_loop<F, MI, NJ, BUF, false>(c, Q, QS, s_w, rt0, tk, active, lane, wave, sum);
    if (!active) return;

    if constexpr (Sums<F, MI, NJ>::ROWF) sum.unbias();
    const uint32_t tl = lane & 15u, half = lane >> 4;
#pragma unroll
    for (uint32_t mi = 0; mi < MI; ++mi) {
        const uint32_t row0 = (rt0 + mi) * 16u;
        float rs[8];
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) rs[t] = row_scale<F>(c, row0 + 2u * t + half);
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) {
            const uint32_t tok = (tt0 + j) * 16u + tl;
            if (tok >= M) continue;
            uint16_t* y = Y + (size_t)tok * N + row0;
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) y[2u * t + half] = f32_to_bf16(sum.out[mi][j][t] * rs[t]);
        }
    }
}

// ------------------------------------------------------------------------------------ launching

template <class F>
int launch_form(const Op& g, RadStream stream) {
    Ctx c{};
    c.W = (const uint8_t*)g.b;
    c.S = (const uint8_t*)g.bs;
    c.N = g.N;
    c.nkb = g.nkb;
    const Form f = form(g.word);
    c.run_tiles = is_trellis(f.kind) ? (1u << f.lrun) / 16u : 1u;
    constexpr bool CAN4 = F::KIND == kTable && F::B == 4;
    const bool four = CAN4 && g.act_bits == 4;
    const uint32_t* tab = (const uint32_t*)(c.W + aux_off(f, g.N, (int64_t)g.nkb * kUnit));
    const uint32_t tiles = (g.M + 15u) / 16u;

    int rc;
    const dim3 pg((g.nkb + kPackWaves - 1u) / kPackWaves, tiles), pb(kPackWaves * kLanes);
    if (four)
        rc = R3DH_EMIT(stream, (rx_pack_kernel<true>), pg, pb, 0, g.a, g.as, g.q, g.qs, tab, g.M,
                       g.nkb, g.a_ld, g.as_ld);
    else
        rc = R3DH_EMIT(stream, (rx_pack_kernel<false>), pg, pb, 0, g.a, g.as, g.q, g.qs, tab, g.M,
                       g.nkb, g.a_ld, g.as_ld);
    if (rc != RAD_OK) return rc;

    const dim3 blk(kWaves * kLanes);
    rc = RAD_E_INVAL;
#define RX_GO(mi_, nj_, buf_)                                                                      \
    do {                                                                                           \
        const dim3 grid(g.N / (16u * mi_), (tiles + kWaves * nj_ - 1u) / (kWaves * nj_));          \
        if constexpr (CAN4) {                                                                      \
            if (four) {                                                                            \
                rc = R3DH_EMIT(stream, (rx_tile_kernel<F, mi_, nj_, buf_, true>), grid, blk, 0, c, \
                               g.q, g.qs, g.y, g.N, g.M);                                          \
                break;                                                                             \
            }                                                                                      \
        }                                                                                          \
        rc = R3DH_EMIT(stream, (rx_tile_kernel<F, mi_, nj_, buf_, false>), grid, blk, 0, c, g.q,   \
                       g.qs, g.y, g.N, g.M);                                                       \
    } while (0)
    if (tiles <= kWaves * 2u) RX_GO(2u, 2u, 1u);        // up to 128 tokens fit one short block
    else if (g.mi == 2 && g.buf == 1) RX_GO(2u, 4u, 1u);
    else if (g.mi == 2 && g.buf == 2) RX_GO(2u, 4u, 2u);
    else if (g.mi == 1 && g.buf == 1) RX_GO(1u, 4u, 1u);
    else if (g.mi == 1 && g.buf == 2) RX_GO(1u, 4u, 2u);
#undef RX_GO
    return rc;
}

}  // namespace rx
