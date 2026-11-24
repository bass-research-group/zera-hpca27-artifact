#pragma once
// MoMA gen_data.py 252-bit modulus (256-bit limb storage):
//   p = 7027743565212848765676440327064703729222336898800080028220957462729896510181
// 2-adicity is 2, so this prime cannot host a mathematically valid NTT of size > 4.
// Zera still uses it as a 256-bit Montgomery field for an apples-to-apples *arithmetic*
// comparison against MoMA's Barrett NTT butterflies.

#include "icicle/math/storage.h"
#include "icicle/fields/field.h"
#include "icicle/fields/params_gen.h"

namespace moma252 {
struct fp_config {
  static constexpr storage<8> modulus = {0xb09842e5, 0x0187cf1b, 0xc7977ab0, 0xa25e5968,
                                         0xedc09d4d, 0xf1ff04f4, 0x934e5cab, 0x0f898fd8};
  PARAMS(modulus)
  // Dummy 2-adic root; omegas_count == 2. Do not call omega(log_n) for log_n > 2.
  static constexpr storage<8> rou = {0xefc93dc8, 0xd01d4d78, 0xfd7577ae, 0xa238d02d,
                                     0xfe1458f5, 0x5be5b5a5, 0xfe8f8d54, 0x08022f1a};
  TWIDDLES(modulus, rou)
};
typedef Field<fp_config> scalar_t;
} // namespace moma252
