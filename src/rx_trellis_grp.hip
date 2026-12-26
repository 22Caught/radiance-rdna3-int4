// rx_trellis_grp.hip -- computed trellis, a bf16 scale a (row, 128), 4 to 7 bits.
#include "rx_tile.h"

namespace rx {

int launch_trellis_grp(const Op& g, RadStream stream) {
    const uint32_t kw = kernel_word(g.word);
#define RX_FORM(k, b, lv, l, lrb, sc) \
    if (kw == FormT<k, b, lv, l, lrb, sc>::word()) return launch_form<FormT<k, b, lv, l, lrb, sc>>(g, stream);
    RX_FORM(kTrellisMad, 4, 0, 16, 0, kBf16)
    RX_FORM(kTrellisMad, 5, 0, 16, 0, kBf16)
    RX_FORM(kTrellisMad, 6, 0, 16, 0, kBf16)
    RX_FORM(kTrellisMad, 7, 0, 16, 0, kBf16)
#undef RX_FORM
    return kNotMine;
}

}  // namespace rx
