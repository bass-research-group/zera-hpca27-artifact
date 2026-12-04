#pragma once

#include <cstdlib>
#include <sstream>
#include <vector>

inline std::vector<int> benchmark_sizes(int min_logn, int max_logn) {
    const char* sizes = std::getenv("ORION_SIZES");
    if (!sizes)
        return {16, 17, 18, 19, 20, 21};

    std::istringstream input(sizes);
    std::vector<int> result;
    while (input >> std::ws && !input.eof()) {
        int logn;
        if (!(input >> logn) || logn < min_logn || logn > max_logn)
            return {};
        result.push_back(logn);
    }
    return result;
}
