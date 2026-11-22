#pragma once

#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <format>
#include <print>
#include <source_location>
#include <string_view>

#define CUDALERN_ERROR_MESSAGE 1
namespace cudalern {

using cudalernErr = cudaError_t;
inline void printErr(std::string_view str, cudalernErr errState,
                     std::source_location loc = std::source_location::current()) {
#if CUDALERN_ERROR_MESSAGE
    if (errState == cudaSuccess) [[likely]]
        return;
    std::println("cudalern: {} {} ({}) at {} {}:{}:{}", str, cudaGetErrorName(errState),
                 cudaGetErrorString(errState), loc.file_name(), loc.function_name(),
                 loc.line(), loc.column());
#endif
}

namespace internal {

    /** @brief Log a non-CUDA error in the same format as printErr. */
    inline void logError(std::string_view msg,
                         std::source_location loc = std::source_location::current()) {
#if CUDALERN_ERROR_MESSAGE
        std::println("cudalern: {} at {} {}:{}", msg, loc.file_name(),
                     loc.function_name(), loc.line());
#endif
    }
}  // namespace internal
};  // namespace cudalern