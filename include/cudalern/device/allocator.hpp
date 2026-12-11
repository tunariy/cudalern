#pragma once

#include "cuda_runtime.h"
#include "cudalern/device/memory.hpp"
#include <cudalern/core.hpp>
#include <cudalern/device/stream.hpp>

#include <cuda_runtime_api.h>
#include <driver_types.h>

#include <cstddef>
#include <cstdint>

namespace cudalern {

namespace internal {
    class EBO {};
}  // namespace internal

inline Stream globalStream{nullptr};

enum class allocatorPolicy : uint8_t {
    Device = static_cast<uint8_t>(allocKind::Device),
    HostMapped = static_cast<uint8_t>(allocKind::HostMapped),
    Managed = static_cast<uint8_t>(allocKind::Managed)
};

template <class T>
class allocator : internal::EBO {
  public:
    using value_type = T;

  public:
    allocator() noexcept = default;

    allocator(const allocator&) = delete;
    allocator& operator=(const allocator&) = delete;

    allocator(allocator&&) noexcept = delete;
    allocator& operator=(allocator&&) noexcept = delete;

    template <class U>
    allocator(allocator<U> other) = delete;

    [[nodiscard]] static T* operator()(std::size_t n,
                                       allocatorPolicy policy = allocatorPolicy::Device,
                                       Stream& stream = globalStream) noexcept(0) {
        return allocate<T>(n, policy, stream);
    }

    // Instance allocation with policy and stream
    [[nodiscard]] static T* allocate(std::size_t n,
                                     allocatorPolicy policy = allocatorPolicy::Device,
                                     Stream& stream = globalStream) noexcept(0) {
        return ::cudalern::allocate<T>(n, policy, stream);
    }

    // Static deallocation with policy and stream
    static void deallocate(T* ptr, allocatorPolicy policy, Stream& stream) noexcept(0) {
        ::cudalern::deallocate(ptr, policy, stream);
    }
};

template <class T>
struct DeviceDeleter {
    explicit DeviceDeleter(Stream& s) noexcept(0) : m_Stream(s) {}

    void operator()(T* _) noexcept(0) {
        allocator<T>::deallocate(_, allocatorPolicy::Device, m_Stream);
    }

  private:
    Stream& m_Stream;
};

template <class T>
struct HostMappedDeleter {
    void operator()(T* _) noexcept(0) {
        allocator<T>::deallocate(_, allocatorPolicy::HostMapped);
    }
};

template <class T>
struct ManagedDeleter {
    explicit ManagedDeleter(Stream& s) noexcept(0) : m_Stream(s) {}

    void operator()(T* _) noexcept(0) {
        allocator<T>::deallocate(_, allocatorPolicy::Managed, m_Stream);
    }

  private:
    Stream& m_Stream;
};

}  // namespace cudalern

namespace cudalern {

template <class T>
    requires(CUDACompatible<T>)
class pool_allocator {
  public:
    pool_allocator(int device = cudalern::internal::DEFAULT_DEVICE) {
        cudaMemPoolProps poolProps = {};
        poolProps_.allocType = cudaMemAllocationTypePinned;
        poolProps_.location.id = device;
        poolProps_.location.type = cudaMemLocationTypeDevice;

        cudaMemPoolCreate(&memPool_, &poolProps);
    }

    pool_allocator(const pool_allocator&) = delete;
    pool_allocator& operator=(const pool_allocator&) = delete;

    pool_allocator(pool_allocator&&) noexcept = default;
    pool_allocator& operator=(pool_allocator&&) noexcept = default;

    T* allocate(std::size_t n) noexcept(0) {
        cudalernErr errState{cudaSuccess};
        T* temp;

        errState = cudaMallocAsync(&temp, n, memPool_, stream_);

        if (errState) throw std::bad_alloc();
    }

    void deallocate(T* ptr) noexcept(0) {
    }

  private:
    cudaMemPool_t memPool_;
    cudaMemPoolProps poolProps_{};
    Stream& stream_;
};

}  // namespace cudalern