// Verify C++ produces same result as expected
#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <vector>

using namespace bn254;

inline scalar_t comb_func_cubic(const scalar_t& eq, const scalar_t& az, 
                                 const scalar_t& bz, const scalar_t& cz) {
    return eq * (az * bz - cz);
}

int main() {
    // Use deterministic values for verification
    // Create 4 elements: a=1, b=2, c=3, eq=4
    scalar_t a1 = scalar_t::one();
    scalar_t a2 = a1 + a1;  // 2
    scalar_t b1 = a1;       // 1
    scalar_t b2 = a2 + a1;  // 3
    scalar_t c1 = a2;       // 2
    scalar_t c2 = a2 + a2;  // 4
    scalar_t eq1 = a1;      // 1
    scalar_t eq2 = a2;      // 2
    
    // For n=4, half=2:
    // eval_0 = eq[0]*(a[0]*b[0]-c[0]) + eq[1]*(a[1]*b[1]-c[1])
    //        = 1*(1*1-2) + 2*(2*3-4)
    //        = 1*(-1) + 2*(2)
    //        = -1 + 4 = 3
    
    scalar_t e0_0 = eq1 * (a1 * b1 - c1);  // 1*(1*1-2) = -1
    scalar_t e0_1 = eq2 * (a2 * b2 - c2);  // 2*(2*3-4) = 4
    scalar_t sum_0 = e0_0 + e0_1;          // 3
    
    std::cout << "BN254 modulus (first limb): 0x" << std::hex << 0xf0000001 << std::endl;
    std::cout << "Expected eval_0 = 3" << std::endl;
    std::cout << "Computed eval_0 = ";
    
    // Print the scalar value
    scalar_t three = a1 + a1 + a1;
    if (sum_0 == three) {
        std::cout << "3 (CORRECT)" << std::endl;
    } else {
        std::cout << "WRONG!" << std::endl;
    }
    
    // Print modulus for verification
    std::cout << "\nField info: BN254 scalar field (Fr)" << std::endl;
    std::cout << "Modulus r = 21888242871839275222246405745257275088548364400416034343698204186575808495617" << std::endl;
    
    return 0;
}
