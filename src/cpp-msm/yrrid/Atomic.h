#pragma once
#include <stdint.h>

void thread_fence();
uint32_t atomic_add(uint32_t *address, uint32_t amount);
uint32_t atomic_or(uint32_t *address, uint32_t amount);
uint32_t atomic_and(uint32_t *address, uint32_t amount);
