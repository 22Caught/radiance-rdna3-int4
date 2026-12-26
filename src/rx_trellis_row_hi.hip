// rx_trellis_row_hi.hip -- computed trellis, one f32 scale a row, 5 to 7 bits.
#include "rx_tile.h"

namespace rx {

int launch_trellis_row_hi(const Op& g, RadStream stream) {
    const uint32_t kw = kernel_word(g.word);
#define RX_FORM(k, b, lv, l, lrb, sc) \
    if (kw == FormT<k, b, lv, l, lrb, sc>::word()) return launch_form<FormT<k, b, lv, l, lrb, sc>>(g, stream);
    RX_FORM(kTrellisMad, 5, 0, 16, 0, kRowF32)
    RX_FORM(kTrellisMad, 6, 0, 16, 0, kRowF32)
    RX_FORM(kTrellisMad, 7, 0, 16, 0, kRowF32)
#undef RX_FORM
    return kNotMine;
}

}  // namespace rx
