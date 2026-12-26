// rx_rows.cpp -- what the add-on declares to Radiance: one gemm_nt_q row for prefill, two tuning
// axes and one option.
//
// The row takes M > 64 and leaves every shorter launch (writing, draft verification) to libr3d.
// Both read the same stored weight, so the row's layout hooks ARE libr3d's: r3dh_iqr_layout.cpp is
// compiled into this plugin from the Radiance source tree it is built against. A weight is stored
// once, under the tag libr3d gives it, whichever library's hook the loader happens to call.

#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_plugin.h"
#include "r3dh_args.h"
#include "r3dh_iqr.h"
#include "rx_op.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iterator>

// libr3d/r3dh_iqr_layout.cpp
extern "C" int r3dh_rad_layout_iqr(const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, RadLayout*);
extern "C" int r3dh_rad_relayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*,
                                     const RadTensor*, int, void*, int64_t);
extern "C" int r3dh_rad_unrelayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*,
                                       const void*, int64_t, const RadTensor*, int);

namespace {

using rx::Op;

constexpr int64_t kAlign = 256;
int64_t up(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

// A launch taller than this runs as several, one after another over the same scratch, so a large
// max-num-batched-tokens does not grow the arena: 2048 tokens of ffn_down (K 17408) take 35 MiB.
// A multiple of the tile kernel's 256-token block.
constexpr int64_t kChunk = 2048;

// The repacked activation at its widest (8 bits), then its scales. Whole 16-token tiles.
int64_t act_bytes(int64_t M, int64_t K) { return up(up(std::min(M, kChunk), 16) * K, kAlign); }
int64_t scale_bytes_of(int64_t M, int64_t K) {
    return up(up(std::min(M, kChunk), 16) * (K / 128) * 4, kAlign);
}

int64_t scratch(const RadArgs* a) {
    const long long M = rad_args_geti_or(a, "M", 0), K = rad_args_geti_or(a, "K", 0);
    if (M < 1 || K < 128) return 0;
    return act_bytes(M, K) + scale_bytes_of(M, K);
}

// The option, resolved once an instance; RX_ACT_BITS overrides it for tools that run no model.
struct Instance { int act_bits; };
const Instance kEight{ 8 }, kFour{ 4 };

int init(const RadParam* p, int n_p, int, int, void** out) {
    const char* v = std::getenv("RX_ACT_BITS");
    if (!v || !*v) v = rad_param_gets(p, n_p, RAD_OPTION_PARAM_PREFIX "act-bits", "8");
    if (std::strcmp(v, "8") && std::strcmp(v, "4")) return RAD_E_INVAL;
    *out = (void*)(v[0] == '4' ? &kFour : &kEight);
    return RAD_OK;
}

int launch(const RadArgs* a, RadStream stream) {
    const RadTensor *x = r3dh_opt(a, 0), *xs = r3dh_opt(a, 1), *b = r3dh_opt(a, 2),
                    *bs = r3dh_opt(a, 3), *y = r3dh_opt(a, 4);
    if (!x || !xs || !b || !bs || !y) return R3DH_NO(RAD_E_INVAL);
    if (x->dtype != RAD_I8 || xs->dtype != RAD_F32 || y->dtype != RAD_BF16) return R3DH_NO(RAD_E_DTYPE);
    if (!r3dh_iqr::is_weight_dtype(b->dtype) || !r3dh_iqr::is_scale_dtype(bs->dtype) ||
        ((b->dtype ^ bs->dtype) & r3dh_iqr::kWordMask))
        return R3DH_NO(RAD_E_DTYPE);
    if (x->rank < 2 || xs->rank != 2 || b->rank != 2 || y->rank < 2) return R3DH_NO(RAD_E_SHAPE);

    const long long M = y->shape[0], N = b->shape[0], K = b->shape[1];
    const long long x_ld = r3dh_row_pitch(x), xs_ld = r3dh_row_pitch(xs);
    if (M < 1 || N < 128 || N % 128 || K < 256 || K % 256) return R3DH_NO(RAD_E_SHAPE);
    if (r3dh_numel(y) != M * N || r3dh_numel(x) != M * K || x->shape[0] != M) return R3DH_NO(RAD_E_SHAPE);
    if (xs->shape[0] != M || xs->shape[1] != K / 128) return R3DH_NO(RAD_E_SHAPE);
    if (x_ld < K || x_ld % 16 || xs_ld < K / 128 || r3dh_row_pitch(y) != N) return R3DH_NO(RAD_E_STRIDE);
    if (!r3dh_aligned(x->data, 16) || !r3dh_aligned(b->data, 256)) return R3DH_NO(RAD_E_ALIGN);
    const r3dh_iqr::Form f = r3dh_iqr::form(b->dtype & r3dh_iqr::kWordMask);
    if (r3dh_iqr::is_trellis(f.kind) && N % (1ll << f.lrun)) return R3DH_NO(RAD_E_SHAPE);
    if (!a->scratch || a->scratch_bytes < act_bytes(M, K) + scale_bytes_of(M, K)) return R3DH_NO(RAD_E_SCRATCH);
    if (!r3dh_aligned(a->scratch, 256)) return R3DH_NO(RAD_E_ALIGN);

    Op g;
    g.a = (const int8_t*)x->data;
    g.as = (const float*)xs->data;
    g.b = b->data;
    g.bs = bs->data;
    g.y = (uint16_t*)y->data;
    g.q = (uint8_t*)a->scratch;
    g.qs = (float*)(g.q + act_bytes(M, K));
    g.N = (uint32_t)N;
    g.nkb = (uint32_t)(K / 128);
    g.a_ld = (uint32_t)x_ld;
    g.as_ld = (uint32_t)xs_ld;
    g.word = b->dtype & r3dh_iqr::kWordMask;
    g.act_bits = a->instance ? ((const Instance*)a->instance)->act_bits : 8;
    g.mi = (int)rad_args_geti_or(a, "mi", 2);
    g.buf = (int)rad_args_geti_or(a, "buf", 1);
    for (auto* unit : { rx::launch_trellis_row_lo, rx::launch_trellis_row_hi, rx::launch_trellis_grp,
                        rx::launch_table }) {
        for (long long m0 = 0; m0 < M; m0 += kChunk) {
            Op c = g;
            c.M = (uint32_t)std::min<long long>(M - m0, kChunk);
            c.a += m0 * x_ld;
            c.as += m0 * xs_ld;
            c.y += m0 * N;
            const int rc = unit(c, stream);
            if (rc == rx::kNotMine) break;
            if (rc != RAD_OK) return R3DH_NO(rc);
            if (m0 + kChunk >= M) return RAD_OK;
        }
    }
    return R3DH_NO(RAD_E_UNSUPPORTED);
}

// Operand sizes, for tools that call the row cold.
int shape(const RadParam* p, int n, int operand, RadOpdDesc* out) {
    const long long M = rad_param_geti(p, n, "M", 0), N = rad_param_geti(p, n, "N", 0),
                    K = rad_param_geti(p, n, "K", 0);
    if (!out || operand < 0 || operand > 6) return RAD_E_INVAL;
    if (M < 1 || N < 128 || N % 128 || K < 256 || K % 256) return RAD_E_SHAPE;
    *out = RadOpdDesc{};
    out->idx_const = -1;
    if (operand > 4) { out->flags = RAD_OPD_F_ABSENT; return RAD_OK; }
    const bool weight = operand == 2 || operand == 3, scale = operand == 1 || operand == 3;
    out->rank = 2;
    out->dtype = operand == 4 ? RAD_BF16 : scale ? RAD_F32 : RAD_I8;
    out->shape[0] = weight ? N : M;
    out->shape[1] = operand == 4 ? N : scale ? K / 128 : K;
    if (scale) out->fill = RAD_FILL_SIGMOID;
    return RAD_OK;
}

const RadConstraint kWhere[] = {
    { "dtype", RAD_C_IN, 0, "i8a8h" }, { "group", RAD_C_EQ, 128 }, { "M", RAD_C_GE, 65 },
    { "K", RAD_C_GE, 256 }, { "K", RAD_C_DIV, 256 }, { "N", RAD_C_GE, 128 }, { "N", RAD_C_DIV, 128 } };

const int64_t kMi[] = { 1, 2 }, kBuf[] = { 1, 2 };
const RadTunable kAxes[] = {
    { "mi", kMi, 2, 2, "16-row weight tiles a wave multiplies: 2 uses each activation load twice, 1 takes fewer registers" },
    { "buf", kBuf, 2, 1, "weight windows in LDS: 2 decodes the next while multiplying this one, for twice the LDS" } };

const RadKernelInfo kRow = {
    "gemm_nt_q_iqr_rx", "gemm_nt_q", "gemm",
    "prefill GEMM over an IQR weight: activations repacked into contiguous wave-matrix fragments, "
    "each weight window decoded once for 256 tokens; optionally 4-bit activations on "
    "v_wmma_i32_16x16x16_iu4 where the weight is a plain 4-bit grid",
    "M > 64, K a multiple of 256, N a multiple of 128 (and of the trellis run), group 128",
    "i8a8h: i8 A with an f32 scale per (row, 128 K), the weight in libr3d's stored form (tag "
    "r3dh.iqr.w), bf16 C; at 8 bits within f32 rounding of quant_dot, at 4 bits an approximation",
    RAD_DOMAIN_DEVICE, 50, kWhere, (int)std::size(kWhere), kAxes, (int)std::size(kAxes), nullptr,
    init, nullptr, launch, scratch, r3dh_rad_layout_iqr, r3dh_rad_relayout_iqr, shape,
    r3dh_rad_unrelayout_iqr, nullptr, 0 };

const char* const kBits[] = { "8", "4" };
const RadOptionSpec kOption = {
    "act-bits", RAD_OPT_ENUM, "8", kBits, 2,
    "prefill activation width on plain 4-bit weights: 8, or 4 for the native 4-bit matrix "
    "instruction (faster, less accurate); other weights always use 8" };

}  // namespace

extern "C" {

uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT

const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo i = { RAD_PLUGIN_KERNEL, "rdna3_int4", "0.1.0",
        "RDNA3 prefill GEMM for rotated low-bit weights, with a native 4-bit mode", "gfx1100" };
    return &i;
}

int rad_kernel_schema_count(void) { return 0; }
const RadOpSchema* rad_kernel_schema_at(int) { return nullptr; }
int rad_kernel_count(void) { return 1; }
const RadKernelInfo* rad_kernel_at(int i) { return i == 0 ? &kRow : nullptr; }

int rad_plugin_option_count(void) { return 1; }
const RadOptionSpec* rad_plugin_option_at(int i) { return i == 0 ? &kOption : nullptr; }

}
