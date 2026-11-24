/***

Copyright (c) 2023-2024, Yrrid Software, Inc. and Snarkify Inc.  All rights reserved.
Dual licensed under the MIT License or the Apache License, Version 2.0.
See LICENSE for details.

Author(s):  Niall Emmart
            Antony Suresh
            Sougata Bhattacharya

***/

#include "Atomic.h"

#ifdef _MSC_VER
#include <intrin.h>
#endif

void thread_fence() {
#ifdef _MSC_VER
    _ReadWriteBarrier();
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

uint32_t atomic_add(uint32_t *address, uint32_t amount) {
#ifdef _MSC_VER
    return _InterlockedExchangeAdd((volatile long *)address,
                                   amount); // NOLINT(*-narrowing-conversions)
#else
    return __atomic_fetch_add(address, amount, __ATOMIC_ACQ_REL);
#endif
}

uint32_t atomic_or(uint32_t *address, uint32_t amount) {
#ifdef _MSC_VER
    return _InterlockedOr((volatile long *)address, amount); // NOLINT(*-narrowing-conversions)
#else
    return __atomic_fetch_or(address, amount, __ATOMIC_ACQ_REL);
#endif
}

uint32_t atomic_and(uint32_t *address, uint32_t amount) {
#ifdef _MSC_VER
    return _InterlockedAnd((volatile long *)address, amount); // NOLINT(*-narrowing-conversions)
#else
    return __atomic_fetch_and(address, amount, __ATOMIC_ACQ_REL);
#endif
}
