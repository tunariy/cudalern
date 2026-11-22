#include "cudalern/core.hpp"
#include "cudalern/device/memory.hpp"
#include <array>

#include <cudalern/device/stream.hpp>

#include <print>

int main() {
#if 1
    cudalern::Stream stream;

    std::println("stream valid: {}", stream.valid());

    auto ptr = cudalern::allocate<int>(4, cudalern::allocKind::Device, stream);

    std::println("sync?: {}", !stream.synchronize() ? true : false);

    std::println("ptr: {}", (void*)ptr);

    std::array<int, 4> _{1, 2, 3, 4};

    cudalern::memcpy(ptr, _.data(), 4, cudalern::memcpyKind::HostToDevice, stream);

    std::println("sync?: {}", !stream.synchronize() ? true : false);
    std::array<int, 4> res{};

    cudalern::memcpy(res.data(), ptr, 4, cudalern::memcpyKind::DeviceToHost, stream);

    std::println("sync?: {}", !stream.synchronize() ? true : false);

    for (const auto& x : res) {
        std::println("{}", x);
    }

    cudalern::memset(ptr, 0, 4 * sizeof(int));

    cudalern::memcpy(res.data(), ptr, 4, cudalern::memcpyKind::DeviceToHost, stream);

    std::println("sync?: {}", !stream.synchronize() ? true : false);

    for (const auto& x : res) {
        std::println("{}", x);
    }
    cudalern::deallocate(ptr, cudalern::allocKind::Device, stream);
#endif
}
