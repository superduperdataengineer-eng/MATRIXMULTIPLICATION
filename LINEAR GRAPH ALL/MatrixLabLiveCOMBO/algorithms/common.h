#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace ml {
using Matrix = std::vector<std::vector<int>>;
inline Matrix zeros(int m, int n) { return Matrix(m, std::vector<int>(n, 0)); }
inline Matrix randomMatrix(int m, int n, std::uint32_t seed, int maxValue) {
    Matrix a = zeros(m, n);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(1, maxValue);
    for (auto& row : a) for (auto& v : row) v = dist(rng);
    return a;
}
inline std::uint32_t seedA(std::uint32_t seed) { return seed ^ 0x9e3779b9u; }
inline std::uint32_t seedB(std::uint32_t seed) { return seed ^ 0x85ebca6bu; }
inline int nextPowerOfTwo(int n) { int s=1; while(s<n) s*=2; return s; }
// Join every worker, including if a later thread creation fails; propagate worker errors.
inline void runThreads(const std::vector<std::function<void()>>& jobs) {
    std::vector<std::thread> workers;
    std::vector<std::exception_ptr> errors(jobs.size());
    workers.reserve(jobs.size());
    try {
        for (std::size_t i=0; i<jobs.size(); ++i)
            workers.emplace_back([&,i] { try { jobs[i](); } catch (...) { errors[i]=std::current_exception(); } });
    } catch (...) {
        for(auto& t:workers) t.join();
        throw;
    }
    for(auto& t:workers) t.join();
    for(auto& e:errors) if(e) std::rethrow_exception(e);
}
}
