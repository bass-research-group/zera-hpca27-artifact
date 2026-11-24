#include "fixed_vec.hpp"
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#ifdef CUDA_ENABLED
#include <cuda_runtime.h>

auto get_device_id() -> int {
    static int device_id = cudaCpuDeviceId;
    if (device_id == cudaCpuDeviceId) {
        CUDA_CHECK(cudaGetDevice(&device_id));
    }
    return device_id;
}
#endif

// NOLINTBEGIN(*-magic-numbers)

TEST_CASE("FixedVec operations", "[fixed_vec]") {
    SECTION("Construction and size") {
        FixedVec<int> vec(5);
        REQUIRE(vec.size() == 5);
        REQUIRE(vec.max_size() == 5);
        REQUIRE_FALSE(vec.empty());
    }

    SECTION("Element access") {
        FixedVec<int> vec(3);
        vec[0] = 1;
        vec[1] = 2;
        vec[2] = 3;

        REQUIRE(vec[0] == 1);
        REQUIRE(vec[1] == 2);
        REQUIRE(vec[2] == 3);

        REQUIRE(vec.front() == 1);
        REQUIRE(vec.back() == 3);
    }

    SECTION("At method bounds checking") {
        FixedVec<int> vec(2);
        vec[0] = 1;
        vec[1] = 2;

        REQUIRE(vec.at(0) == 1);
        REQUIRE(vec.at(1) == 2);
        REQUIRE_THROWS_AS(vec.at(2), std::out_of_range);
    }

    SECTION("Iterator functionality") {
        FixedVec<int> vec(3);
        vec[0] = 1;
        vec[1] = 2;
        vec[2] = 3;

        int sum = 0;
        for (const auto &element : vec) {
            sum += element;
        }

        REQUIRE(sum == 6);
    }

    SECTION("Copy construction") {
        FixedVec<int> vec1(2);
        vec1[0] = 1;
        vec1[1] = 2;

        FixedVec<int> vec2(vec1);

        REQUIRE(vec1.size() == vec2.size());
        REQUIRE(vec1[0] == vec2[0]);
        REQUIRE(vec1[1] == vec2[1]);
    }

    SECTION("Move construction") {
        FixedVec<int> vec1(2);
        vec1[0] = 1;
        vec1[1] = 2;

        FixedVec<int> vec2(std::move(vec1));

        REQUIRE(vec2.size() == 2);
        REQUIRE(vec2[0] == 1);
        REQUIRE(vec2[1] == 2);
        REQUIRE(vec1.size() == 0); // NOLINT: testing moved-from state
        REQUIRE(vec1.empty());     // NOLINT: testing moved-from state
    }

    SECTION("Assignment operator") {
        FixedVec<int> vec1(2);
        vec1[0] = 1;
        vec1[1] = 2;

        FixedVec<int> vec2(3); // Different size
        vec2 = vec1;

        REQUIRE(vec2.size() == 2);
        REQUIRE(vec2[0] == 1);
        REQUIRE(vec2[1] == 2);
    }

    SECTION("Move assignment") {
        FixedVec<int> vec1(2);
        vec1[0] = 1;
        vec1[1] = 2;

        FixedVec<int> vec2(3);
        vec2 = std::move(vec1);

        REQUIRE(vec2.size() == 2);
        REQUIRE(vec2[0] == 1);
        REQUIRE(vec2[1] == 2);
        REQUIRE(vec1.size() == 0); // NOLINT: testing moved-from state
        REQUIRE(vec1.empty());     // NOLINT: testing moved-from state
    }

    SECTION("Reverse iterators") {
        FixedVec<int> vec(3);
        vec[0] = 1;
        vec[1] = 2;
        vec[2] = 3;

        auto rit = vec.rbegin();
        REQUIRE(*rit == 3);
        ++rit;
        REQUIRE(*rit == 2);
        ++rit;
        REQUIRE(*rit == 1);
    }
}

// NOLINTEND(*-magic-numbers)
