#pragma once
#include <cstdio>
namespace spdlog {
template <typename... A> inline void info(A &&...) {}
}
