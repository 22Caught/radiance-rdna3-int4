// rx_table.hip -- 2- to 5-bit tables, and the native 4-bit path on a plain 4-bit grid.
#include "rx_tile.h"

namespace rx {

int launch_table(const Op& g, RadStream stream) {
    const uint32_t kw = kernel_word(g.word);
#define RX_FORM(k, b, lv, l, lrb, sc) \
    if (kw == FormT<k, b, lv, l, lrb, sc>::word()) return launch_form<FormT<k, b, lv, l, lrb, sc>>(g, stream);
    RX_FORM(kTable, 2, 0, 0, 0, kBf16)
    RX_FORM(kTable, 3, 0, 0, 0, kBf16)
    RX_FORM(kTable, 4, 0, 0, 0, kBf16)
    RX_FORM(kTable, 5, 0, 0, 0, kBf16)
#undef RX_FORM
    return kNotMine;
}

}  // namespace rx
