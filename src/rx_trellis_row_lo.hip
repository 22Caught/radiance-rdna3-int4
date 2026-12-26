// rx_trellis_row_lo.hip -- computed trellis, one f32 scale a row, 2 to 4 bits.
#include "rx_tile.h"

namespace rx {

int launch_trellis_row_lo(const Op& g, RadStream stream) {
    const uint32_t kw = kernel_word(g.word);
#define RX_FORM(k, b, lv, l, lrb, sc) \
    if (kw == FormT<k, b, lv, l, lrb, sc>::word()) return launch_form<FormT<k, b, lv, l, lrb, sc>>(g, stream);
    RX_FORM(kTrellisMad, 2, 0, 16, 0, kRowF32)
    RX_FORM(kTrellisMad, 2, 0, 15, 0, kRowF32)
    RX_FORM(kTrellisMad, 3, 0, 16, 0, kRowF32)
    RX_FORM(kTrellisMad, 4, 0, 16, 0, kRowF32)
#undef RX_FORM
    return kNotMine;
}

}  // namespace rx
