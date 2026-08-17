#include <cudalern/Containers/NdArray.hpp>

#include <benchtools/Benchmark/Benchmark.hpp>

#include <array>
#include <iostream>

using namespace cudalern;

static const std::array<size_t, 2> dims = {1024, 1024};

auto main() -> int {
    cudalern::internal::InitializeContext(0);

    static auto A = NdArray<float, 2>::random_uniform(dims);
    static auto B = NdArray<float, 2>::random_uniform(dims);
    auto test = [&]() { auto C = A * B; };

    auto profile =
        benchtools::benchmark::Profile{.warmupIterations = 2,
                                       .iterations = 1000,
                                       .policy = benchtools::benchmark::Policy::Wall};

    benchtools::benchmark::runBenchmark(profile, test);

    std::clog
        << std::endl;  // to get rid of the shitty ass % terminal content wrapper thingy
    return 0;
}