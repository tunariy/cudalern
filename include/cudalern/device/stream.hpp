#pragma once

#include "cudalern/err.hpp"
#include <cuda_runtime_api.h>
#include <driver_types.h>

#include <memory>

namespace cudalern {
using cudalernErr = cudaError_t;

class Stream {
  public:
    Stream();

    explicit Stream(cudaStream_t stream);

    Stream(const Stream& other) = default;

    Stream& operator=(const Stream& other) = default;

    Stream(Stream&& other) noexcept;

    Stream& operator=(Stream&& other) noexcept;

    ~Stream();

    operator cudaStream_t() const noexcept(0);

    [[nodiscard]] auto operator*() const noexcept(0) -> cudaStream_t;

    [[nodiscard]] auto get() const noexcept(0) -> cudaStream_t;

    [[nodiscard]] auto synchronize() const noexcept(0) -> cudalernErr;

    [[nodiscard]] auto wait(cudaEvent_t event) const noexcept(0) -> cudalernErr;

    [[nodiscard]] auto valid() const noexcept(0) -> bool;

    [[nodiscard]] auto reset() noexcept(0) -> cudalernErr;

    auto take(cudaStream_t stream) noexcept -> void;

    [[nodiscard]] auto release() noexcept -> cudaStream_t = delete;

  private:
    std::shared_ptr<cudaStream_t> m_Stream{};
};

}  // namespace cudalern