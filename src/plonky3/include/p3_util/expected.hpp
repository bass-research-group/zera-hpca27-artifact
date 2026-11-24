#pragma once

#include <concepts>

// Clang 18 implements concepts but reports the older feature-test value.
// libstdc++ consequently hides its otherwise compatible C++23 <expected>.
#if defined(__clang__) && __cpp_concepts < 202002L
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wbuiltin-macro-redefined"
#undef __cpp_concepts
#define __cpp_concepts 202002L
#include <expected>
#undef __cpp_concepts
#define __cpp_concepts 201907L
#pragma clang diagnostic pop
#else
#include <expected>
#endif
