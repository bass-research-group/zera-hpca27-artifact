#pragma once

#include "icicle/curves/projective.h"
#include "icicle/fields/snark_fields/bls12_377_scalar.h"

namespace ed_on_bls12_377 {
  struct G1;

  // Base field = BLS12-377 scalar field (253-bit Fr)
  typedef Field<bls12_377::fp_config> point_field_t;
  // Reuse same field for scalars — MSM only does bit extraction
  typedef bls12_377::scalar_t scalar_t;
  typedef Projective<point_field_t, scalar_t, G1> projective_t;
  typedef Affine<point_field_t> affine_t;

  // Curve: y^2 = x^3 + 1 over Fr of BLS12-377
  // Generator: (1, sqrt(2) mod p)
  struct G1 {
    static constexpr point_field_t gen_x = {0x00000001, 0x00000000, 0x00000000, 0x00000000,
                                            0x00000000, 0x00000000, 0x00000000, 0x00000000};
    static constexpr point_field_t gen_y = {0x2df645bb, 0x3aa5d774, 0x02f42f13, 0xb70021f5,
                                            0x0b9688a8, 0x25340f18, 0x6d6202ec, 0x0fc7b97c};
    static constexpr point_field_t weierstrass_b = {0x00000001, 0x00000000, 0x00000000, 0x00000000,
                                                    0x00000000, 0x00000000, 0x00000000, 0x00000000};
    static constexpr bool is_b_u32 = true;
    static constexpr bool is_b_neg = false;
  };
} // namespace ed_on_bls12_377
