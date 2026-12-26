// rx_op.h -- one resolved launch, and the launchers each device unit provides. No HIP here: the
// row table and its tests include it.
#pragma once

#include "rad_abi.h"
#include <cstdint>

namespace rx {

struct Op {
    const int8_t* a = nullptr;      // [M, K] int8 activation, a_ld bytes a row
    const float* as = nullptr;      // [M, K / 128] its scales
    const void* b = nullptr;        // the weight as libr3d stores it
    const void* bs = nullptr;       // its scales
    uint16_t* y = nullptr;          // [M, N] bf16
    uint8_t* q = nullptr;           // scratch: the repacked activation
    float* qs = nullptr;            // scratch: its scales
    uint32_t M = 0, N = 0, nkb = 0, a_ld = 0, as_ld = 0;
    uint32_t word = 0;              // the weight's form (rad_gpu_iqr.h)
    int act_bits = 8;
    int mi = 2, buf = 1;            // the tuning axes
};

// Not this unit's form: ask the next.
constexpr int kNotMine = 1;

int launch_trellis_row_lo(const Op&, RadStream);   // u2, u3, u4 under one f32 scale a row
int launch_trellis_row_hi(const Op&, RadStream);   // u5, u6, u7
int launch_trellis_grp(const Op&, RadStream);      // u4 .. u7 under a bf16 scale a (row, 128)
int launch_table(const Op&, RadStream);            // 2- to 5-bit tables, and the 4-bit path

}  // namespace rx
