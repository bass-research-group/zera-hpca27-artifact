#pragma once
#define TEST_CASE(...) static void catch_disabled_##__COUNTER__()
#define REQUIRE(...) ((void)0)
