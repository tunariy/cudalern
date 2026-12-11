#pragma once

#include <cudalern/concepts.hpp>
#include <cudalern/core.hpp>
#include <cudalern/device/stream.hpp>
#include <cudalern/err.hpp>

#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <new>

namespace cudalern {

namespace internal {
    /**
     * @brief Allocate `n` elements of `kind` memory, owned by a shared_ptr.
     */
    template <class T>
        requires(CUDACompatible<T>)
    [[nodiscard]] std::shared_ptr<T> makeShared(std::size_t n, allocKind kind,
                                                Stream stream) {
        T* ptr = allocate<T>(n, kind, stream);
        return std::shared_ptr<T>(ptr, [kind, stream](T* p) mutable {
            if (p) deallocate(p, kind, stream);
        });
    }
}  // namespace internal

template <class T>
    requires(CUDACompatible<T>)
[[nodiscard]] T* allocate(std::size_t n, allocKind memKind, Stream& stream) noexcept(0) {
    static constexpr auto SIZE = sizeof(T);
    T* ptr{};
    cudalernErr errState{cudaSuccess};
    switch (memKind) {
    case allocKind::Device: {
        errState = cudaMallocAsync(&ptr, n * SIZE, stream);
        break;
    }
    case allocKind::HostMapped: {
        errState = cudaMallocHost(&ptr, n * SIZE);
        break;
    }
    case allocKind::Managed: {
        errState = cudaMallocManaged(&ptr, n * SIZE);
        break;
    }
    }

    printErr("cudalern::allocate failed :", errState);
    if (errState) throw std::bad_alloc();

    return (!errState ? ptr : nullptr);
}

template <class T>
    requires(CUDACompatible<T>)
auto deallocate(T* ptr, allocKind memKind, Stream& stream) noexcept(0) {
    cudalernErr errState{cudaSuccess};
    switch (memKind) {
    case allocKind::Device: {
        errState = cudaFreeAsync(ptr, stream);
        break;
    }
    case allocKind::HostMapped: {
        errState = cudaFreeHost(ptr);
        break;
    }
    case allocKind::Managed: {
        errState = cudaFree(ptr);
        break;
    }
    };

    printErr("cudalern::deallocate failed :", errState);
}

template <class T>
    requires(CUDACompatible<T>)
auto memcpy(T* dst, const T* src, std::size_t n, memcpyKind copyKind,
            Stream& stream) noexcept(0) {
    cudalernErr errState{cudaSuccess};
    errState =
        cudaMemcpyAsync(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src),
                        n * sizeof(T), static_cast<cudaMemcpyKind>(copyKind), stream);
    printErr("cudalern::memcpy failed:", errState);
}

template <class T>
    requires(CUDACompatible<T>)
auto memset(T* ptr, int val, std::size_t size,
            cudaStream_t stream = nullptr) noexcept(0) {
    cudalernErr errState{cudaSuccess};
    errState = cudaMemsetAsync((void*)ptr, val, size, stream);

    printErr("cudalern::memset failed :", errState);
}

}  // namespace cudalern
