#include <cudalern/device/stream.hpp>

#include <cuda_runtime_api.h>
#include <cudalern/err.hpp>

#include <memory>
#include <utility>

namespace cudalern {

struct StreamDeleter {
    void operator()(cudaStream_t* ptr) const noexcept {
        if (ptr && *ptr) {
            auto errState = cudaStreamDestroy(*ptr);
            if (errState) printErr("cudalern Failed to destroy stream", errState);
            return;
        }
    }
};

Stream::Stream() {
    cudaStream_t raw = nullptr;
    cudaStreamCreate(&raw);
    m_Stream = std::shared_ptr<cudaStream_t>(new cudaStream_t(raw), StreamDeleter());
}

Stream::Stream(cudaStream_t stream)
    : m_Stream(std::shared_ptr<cudaStream_t>(new cudaStream_t(stream), StreamDeleter())) {
}

Stream::Stream(Stream&& other) noexcept : m_Stream(std::move(other.m_Stream)) {}

Stream& Stream::operator=(Stream&& other) noexcept {
    if (this != &other) m_Stream = std::move(other.m_Stream);

    return *this;
}

Stream::~Stream() = default;

Stream::operator cudaStream_t() const noexcept(0) {
    return valid() ? *m_Stream : nullptr;
}

auto Stream::operator*() const noexcept(0) -> cudaStream_t {
    return valid() ? *m_Stream : nullptr;
}

auto Stream::get() const noexcept(0) -> cudaStream_t {
    return valid() ? *m_Stream : nullptr;
}

auto Stream::synchronize() const -> cudalernErr {
    if (!valid()) return cudaErrorInvalidValue;
    return cudaStreamSynchronize(*m_Stream);
}

auto Stream::valid() const -> bool {
    return m_Stream && *m_Stream;
}

auto Stream::wait(cudaEvent_t event) const noexcept(0) -> cudalernErr {
    auto errState = cudaStreamWaitEvent(this->get(), event);
    printErr("Failed on waiting for event", errState);

    return errState;
}

auto Stream::reset() -> cudalernErr {
    cudaStream_t raw = nullptr;
    auto errState = cudaStreamCreate(&raw);
    if (errState == cudaSuccess)
        m_Stream = std::shared_ptr<cudaStream_t>(new cudaStream_t(raw), StreamDeleter());

    printErr("Failed to reset stream!", errState);

    return errState;
}

auto Stream::take(cudaStream_t stream) noexcept -> void {
    m_Stream = std::shared_ptr<cudaStream_t>(new cudaStream_t(stream), StreamDeleter());
}

}  // namespace cudalern