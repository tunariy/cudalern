#pragma once

#include "cudalern/device/memory.hpp"
#include <cudalern/core.hpp>
#include <cudalern/device/stream.hpp>

#include <cuda_runtime_api.h>
#include <driver_types.h>

#include <cstddef>
#include <cstdint>

namespace cudalern {

inline Stream globalStream{nullptr};

enum class allocatorPolicy : uint8_t {
    Device = static_cast<uint8_t>(allocKind::Device),
    HostMapped = static_cast<uint8_t>(allocKind::HostMapped),
    Managed = static_cast<uint8_t>(allocKind::Managed)
};

template <class T>
class allocator {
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
    explicit DeviceDeleter(Stream& s) : m_Stream(s) {}

    void operator()(T* ptr) noexcept(0) {
        allocator<T>::deallocate(ptr, allocatorPolicy::Device, m_Stream);
    }

  private:
    Stream& m_Stream;
};

template <class T>
struct HostMappedDeleter {
    void operator()(T* ptr) noexcept(0) {
        allocator<T>::deallocate(ptr, allocatorPolicy::HostMapped);
    }
};

template <class T>
struct ManagedDeleter {
    explicit ManagedDeleter(Stream& s) : m_Stream(s) {}

    void operator()(T* ptr) noexcept(0) {
        allocator<T>::deallocate(ptr, allocatorPolicy::Managed, m_Stream);
    }

  private:
    Stream& m_Stream;
};
}  // namespace cudalern