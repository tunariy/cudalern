#pragma once

#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>

#include <cstdint>
#include <format>

namespace cudalern {

namespace internal {
    /** @brief value for default device for the device contexts */
    inline static constexpr auto DEFAULT_DEVICE = 0;

    inline static constexpr auto B = 1u;
    inline static constexpr auto MB = B * 1024;
    inline static constexpr auto KB = MB * 1024;
    inline static constexpr auto GB = KB * 1024;
};  // namespace internal

/** @brief enum for setting memcpy kind*/
enum class memcpyKind : uint8_t {
    HostToDevice = cudaMemcpyKind::cudaMemcpyHostToDevice,
    DeviceToHost = cudaMemcpyKind::cudaMemcpyDeviceToHost,
    DeviceToDevice = cudaMemcpyKind::cudaMemcpyDeviceToDevice,
    HostToHost = cudaMemcpyKind::cudaMemcpyHostToHost,
};

/** @brief enum for setting the allocation kind */
enum class allocKind : uint8_t {
    // device only allocation
    Device,
    // shared device and host allocation (cudaMallocHost)
    HostMapped,
    // managed allocation between device and host
    Managed,
};
}  // namespace cudalern

template <>
struct std::formatter<cudalern::allocKind> {
    constexpr auto parse(format_parse_context& context) { return context.begin(); }

    template <typename FormatContext>
    auto format(const cudalern::allocKind& kind, FormatContext& context) {
        using namespace cudalern;
        switch (kind) {
        case cudalern::allocKind::Device:
            return std::format_to(context.out(), "{}", "allocation kind: Device");
        case cudalern::allocKind::HostMapped:
            return std::format_to(context.out(), "{}", "allocation kind: HostMapped");
        case cudalern::allocKind::Managed:
            return std::format_to(context.out(), "{}", "allocation kind: Managed");
            break;
        }
        return "Unknown";
    }
};

template <>
struct std::formatter<cudalern::memcpyKind> {
    constexpr auto parse(format_parse_context& context) { return context.begin(); }

    template <typename FormatContext>
    auto format(const cudalern::memcpyKind& kind, FormatContext& context) {
        using namespace cudalern;
        switch (kind) {

        case cudalern::memcpyKind::HostToDevice:
            return std::format_to(context.out(), "{}", "memcpy kind: Managed");
        case cudalern::memcpyKind::DeviceToHost:
            return std::format_to(context.out(), "{}", "memcpy kind: Managed");
        case cudalern::memcpyKind::DeviceToDevice:
            return std::format_to(context.out(), "{}", "memcpy kind: Managed");
        case cudalern::memcpyKind::HostToHost:
            return std::format_to(context.out(), "{}", "memcpy kind: Managed");
            break;
        }
        return "Unknown";
    }
};