#pragma once

#include <cudalern/concepts.hpp>
#include <cudalern/core.hpp>
#include <cudalern/err.hpp>

#include <cudalern/device/device.hpp>
#include <cudalern/device/kernel/kernel.cuh>
#include <cudalern/device/kernel/kernel_wrappers.hpp>
#include <cudalern/device/memory.hpp>
#include <cudalern/device/stream.hpp>

#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cudalern {

namespace internal {
    /**
     * @brief Allocate `n` elements of `kind` memory, owned by a shared_ptr.
     * The deleter keeps its own copy of the stream, so the buffer can outlive
     * the object that allocated it.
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

template <class T, std::size_t Rank>
class NdView {
    std::weak_ptr<T> m_Data;
    Stream m_Stream;
    std::size_t m_Offset{};
    std::array<std::size_t, Rank> m_Dimensions{};
    std::array<std::size_t, Rank> m_Strides{};

  public:
    NdView() = default;

    explicit NdView(std::shared_ptr<T> data, Stream stream, std::size_t offset,
                    const std::array<std::size_t, Rank>& dims,
                    const std::array<std::size_t, Rank>& strides)
        : m_Data(data), m_Stream(std::move(stream)), m_Offset(offset), m_Dimensions(dims),
          m_Strides(strides) {}

    [[nodiscard]] NdView<T, Rank - 1> operator[](std::size_t idx) const noexcept {
        static_assert(Rank > 0);
        if (idx >= m_Dimensions[0]) return {};

        std::size_t newOffset = m_Offset + idx * m_Strides[0];
        std::array<std::size_t, Rank - 1> newDims{};
        std::array<std::size_t, Rank - 1> newStrides{};
        for (std::size_t i = 1; i < Rank; ++i) {
            newDims[i - 1] = m_Dimensions[i];
            newStrides[i - 1] = m_Strides[i];
        }
        return NdView<T, Rank - 1>(m_Data.lock(), m_Stream, newOffset, newDims,
                                   newStrides);
    }

    [[nodiscard]] const auto& dims() const noexcept { return m_Dimensions; }
    [[nodiscard]] const auto& strides() const noexcept { return m_Strides; }
    [[nodiscard]] std::size_t offset() const noexcept { return m_Offset; }
    [[nodiscard]] const Stream& stream() const noexcept { return m_Stream; }
    [[nodiscard]] std::shared_ptr<T> getShared() const { return m_Data.lock(); }
};

template <class T>
class NdView<T, 0> {
    std::weak_ptr<T> m_Data;
    mutable Stream m_Stream;
    std::size_t m_Offset{};

  public:
    NdView() = default;

    explicit NdView(std::shared_ptr<T> data, Stream stream, std::size_t offset,
                    const std::array<std::size_t, 0>& = {},
                    const std::array<std::size_t, 0>& = {})
        : m_Data(data), m_Stream(std::move(stream)), m_Offset(offset) {}

    T get() const {
        auto ptr = m_Data.lock();
        if (!ptr) return T{};
        T val{};
        memcpy(&val, ptr.get() + m_Offset, 1, memcpyKind::DeviceToHost, m_Stream);
        printErr("NdView::get failed to synchronize", m_Stream.synchronize());
        return val;
    }

    void set(const T& val) const {
        auto ptr = m_Data.lock();
        if (!ptr) return;
        memcpy(ptr.get() + m_Offset, &val, 1, memcpyKind::HostToDevice, m_Stream);
        printErr("NdView::set failed to synchronize", m_Stream.synchronize());
    }

    operator T() const { return get(); }

    NdView& operator=(const T& val) {
        set(val);
        return *this;
    }
};

template <class T, std::size_t Rank>
    requires(CUDACompatible<T>)
class NdArray {
    static_assert(Rank > 0, "Use NdArray<T, 0> specialization for scalars!");

    using ScalarKernel = void (*)(T*, const T*, T, uint32_t);
    using BinaryKernel = void (*)(T*, const T*, const T*, uint32_t);

    std::shared_ptr<T> m_Data{};
    // Stream is a shared handle; mutable so const members can enqueue work on it.
    mutable Stream m_Stream{};
    std::array<std::size_t, Rank> m_Dimensions{};
    std::array<std::size_t, Rank> m_Strides{};
    std::size_t m_Size{0};

  public:
    NdArray() = default;

    ~NdArray() noexcept { cleanup(); }

    /**
     * Construct from dimensions.
     * @param dims Dimensions array.
     */
    explicit NdArray(const std::array<std::size_t, Rank>& dims) : m_Dimensions(dims) {
        m_Size = computeSize(m_Dimensions);
        this->computeStrides();

        m_Data = internal::makeShared<T>(m_Size, allocKind::Device, m_Stream);
        this->synchronize();
    }

    /**
     * Construct from existing shared data.
     * @param data Shared pointer to device data.
     * @param dims Dimensions array.
     * @param stream Stream to associate with the array.
     */
    explicit NdArray(std::shared_ptr<T> data, const std::array<std::size_t, Rank>& dims,
                     Stream stream = Stream{}) noexcept
        : m_Data(std::move(data)), m_Stream(std::move(stream)), m_Dimensions(dims) {
        m_Size = computeSize(m_Dimensions);
        this->computeStrides();
    }

    /**
     * Deep-copy from an NdView.
     * @param view Source view to copy.
     */
    explicit NdArray(const NdView<T, Rank>& view) {
        auto srcData = view.getShared();
        if (!srcData) {
            internal::logError(
                "Cannot construct NdArray from NdView: source data has expired");
            return;
        }

        m_Dimensions = view.dims();
        m_Stream = view.stream();
        m_Size = computeSize(m_Dimensions);
        this->computeStrides();

        m_Data = internal::makeShared<T>(m_Size, allocKind::Device, m_Stream);
        memcpy(m_Data.get(), srcData.get() + view.offset(), m_Size,
               memcpyKind::DeviceToDevice, m_Stream);
        this->synchronize();
    }

    /**
     * Construct from nested initializer sequences.
     * @tparam Sequence_t Pack of iterable sequences.
     * @throws std::invalid_argument if the nested sequences are not rectangular.
     */
    template <class... Sequence_t>
        requires((sizeof...(Sequence_t) <= Rank && ElementIterable<Sequence_t>) && ...)
    explicit NdArray(Sequence_t... args) {
        if constexpr (sizeof...(Sequence_t) == 1) {
            this->deduceDimensions<0>(std::get<0>(std::tuple(args...)), m_Dimensions);
        } else {
            m_Dimensions[0] = sizeof...(Sequence_t);
            this->deduceDimensions<1>(std::get<0>(std::tuple(args...)), m_Dimensions);
        }

        this->computeStrides();
        m_Size = computeSize(m_Dimensions);

        std::vector<T> hostData(m_Size);
        std::size_t offset = 0;

        if constexpr (sizeof...(Sequence_t) == 1) {
            decomposeRanges<0>(std::get<0>(std::tuple(args...)), hostData, offset);
        } else {
            (decomposeRanges<1>(args, hostData, offset), ...);
        }

        if (offset != m_Size)
            throw std::invalid_argument("NdArray: element count mismatch");

        m_Data = internal::makeShared<T>(m_Size, allocKind::Device, m_Stream);
        memcpy(m_Data.get(), hostData.data(), m_Size, memcpyKind::HostToDevice, m_Stream);
        this->synchronize();
    }

    NdArray(const NdArray<T, Rank>& rhs) {
        if (!rhs.m_Size) return;

        m_Size = rhs.m_Size;
        m_Stream = rhs.m_Stream;
        m_Dimensions = rhs.m_Dimensions;
        m_Strides = rhs.m_Strides;

        m_Data = internal::makeShared<T>(m_Size, allocKind::Device, m_Stream);
        memcpy(m_Data.get(), rhs.m_Data.get(), m_Size, memcpyKind::DeviceToDevice,
               m_Stream);
        this->synchronize();
    }

    NdArray& operator=(const NdArray<T, Rank>& rhs) {
        if (this == &rhs) return *this;
        if (!rhs.m_Size) return *this;

        if (m_Size) cleanup();

        m_Size = rhs.m_Size;
        m_Stream = rhs.m_Stream;
        m_Dimensions = rhs.m_Dimensions;
        m_Strides = rhs.m_Strides;

        m_Data = internal::makeShared<T>(m_Size, allocKind::Device, m_Stream);
        memcpy(m_Data.get(), rhs.m_Data.get(), m_Size, memcpyKind::DeviceToDevice,
               m_Stream);
        this->synchronize();

        return *this;
    }

    NdArray(NdArray<T, Rank>&& rhs) noexcept {
        if (!rhs.m_Size) return;

        m_Size = rhs.m_Size;
        m_Stream = std::move(rhs.m_Stream);
        m_Dimensions = rhs.m_Dimensions;
        m_Strides = rhs.m_Strides;
        m_Data = std::move(rhs.m_Data);

        rhs.m_Data.reset();
        rhs.m_Size = 0;
        rhs.m_Dimensions.fill(0);

        this->synchronize();
    }

    NdArray& operator=(NdArray<T, Rank>&& rhs) noexcept {
        if (this == &rhs) return *this;
        if (!rhs.m_Size) return *this;

        this->m_Data.reset();
        this->m_Size = 0;
        this->m_Dimensions.fill(0);

        m_Size = rhs.m_Size;
        m_Stream = std::move(rhs.m_Stream);
        m_Dimensions = rhs.m_Dimensions;
        m_Strides = rhs.m_Strides;
        m_Data = std::move(rhs.m_Data);

        rhs.m_Data.reset();
        rhs.m_Size = 0;
        rhs.m_Dimensions.fill(0);

        this->synchronize();
        return *this;
    }

  public:
    /**
     * Batched matrix multiplication.
     * @tparam diffRank must equal Rank and be at least 2
     */
    template <std::size_t diffRank>
        requires(Rank == diffRank && Rank >= 2)
    NdArray<T, Rank> operator*(const NdArray<T, diffRank>& rhs) const {
        if (!m_Data || !rhs.m_Data) return {};

        if constexpr (Rank > 2) {
            for (std::size_t d = 0; d < Rank - 2; ++d)
                if (m_Dimensions[d] != rhs.m_Dimensions[d]) return {};
        }

        std::size_t M = m_Dimensions[Rank - 2];
        std::size_t K = m_Dimensions[Rank - 1];
        std::size_t N = rhs.m_Dimensions[Rank - 1];
        if (K != rhs.m_Dimensions[Rank - 2]) return {};

        std::array<std::size_t, Rank> resultDims = m_Dimensions;
        resultDims[Rank - 2] = M;
        resultDims[Rank - 1] = N;

        std::size_t totalElems = computeSize(resultDims);
        if (totalElems == 0) return {};

        NdArray<T, Rank> result(
            internal::makeShared<T>(totalElems, allocKind::Device, m_Stream), resultDims,
            m_Stream);

        // Upload shape metadata. Buffers are freed stream-ordered on m_Stream,
        // so they stay valid until the kernel below has finished.
        auto upload = [this](const std::array<std::size_t, Rank>& src) {
            auto buf =
                internal::makeShared<std::size_t>(Rank, allocKind::Device, m_Stream);
            memcpy(buf.get(), src.data(), Rank, memcpyKind::HostToDevice, m_Stream);
            return buf;
        };

        auto dimsA = upload(m_Dimensions);
        auto dimsB = upload(rhs.m_Dimensions);
        auto dimsC = upload(result.m_Dimensions);
        auto stridesA = upload(m_Strides);
        auto stridesB = upload(rhs.m_Strides);
        auto stridesC = upload(result.m_Strides);

        cudalernErr err = launchKernel1D(
            kernel::batched_matmul_kernel<T, Rank>, 0, m_Stream, totalElems,
            static_cast<const T*>(m_Data.get()), static_cast<const T*>(rhs.m_Data.get()),
            result.m_Data.get(), static_cast<const std::size_t*>(dimsA.get()),
            static_cast<const std::size_t*>(dimsB.get()),
            static_cast<const std::size_t*>(dimsC.get()),
            static_cast<const std::size_t*>(stridesA.get()),
            static_cast<const std::size_t*>(stridesB.get()),
            static_cast<const std::size_t*>(stridesC.get()), M, K, N, totalElems);
        printErr("NdArray batched matmul launch failed", err);

        this->synchronize();

        if (err != cudaSuccess) return {};
        return result;
    }

    /**
     * Vector element-wise multiplication (Rank 1).
     * @tparam diffRank Must equal Rank and be 1.
     */
    template <std::size_t diffRank>
        requires(Rank == diffRank && Rank == 1)
    NdArray<T, Rank> operator*(const NdArray<T, diffRank>& rhs) const {
        if (!sameShape(rhs)) return {};
        return elementwise(static_cast<BinaryKernel>(kernel::mul<T>),
                           static_cast<const T*>(rhs.m_Data.get()));
    }

    /** Element-wise negation. */
    NdArray<T, Rank> operator-() const { return elementwise(kernel::negate_kernel<T>); }

    /** Element-wise addition with scalar. */
    NdArray<T, Rank> operator+(const T& val) const {
        return elementwise(static_cast<ScalarKernel>(kernel::add<T>), val);
    }

    /** Element-wise subtraction with scalar. */
    NdArray<T, Rank> operator-(const T& val) const {
        return elementwise(static_cast<ScalarKernel>(kernel::sub<T>), val);
    }

    /** Element-wise multiplication with scalar. */
    NdArray<T, Rank> operator*(const T& val) const {
        return elementwise(static_cast<ScalarKernel>(kernel::mul<T>), val);
    }

    /** Element-wise division with scalar. */
    NdArray<T, Rank> operator/(const T& val) const {
        return elementwise(static_cast<ScalarKernel>(kernel::div<T>), val);
    }

    /** Element-wise modulo with scalar. */
    NdArray<T, Rank> operator%(const T& val) const {
        return elementwise(kernel::mod_kernel<T>, val);
    }

    /** Element-wise addition. */
    NdArray<T, Rank> operator+(const NdArray<T, Rank>& rhs) const {
        if (!sameShape(rhs)) return {};
        return elementwise(static_cast<BinaryKernel>(kernel::add<T>),
                           static_cast<const T*>(rhs.m_Data.get()));
    }

    /** Element-wise subtraction. */
    NdArray<T, Rank> operator-(const NdArray<T, Rank>& rhs) const {
        if (!sameShape(rhs)) return {};
        return elementwise(static_cast<BinaryKernel>(kernel::sub<T>),
                           static_cast<const T*>(rhs.m_Data.get()));
    }

    /** Element-wise division. */
    NdArray<T, Rank> operator/(const NdArray<T, Rank>& rhs) const {
        if (!sameShape(rhs)) return {};
        return elementwise(static_cast<BinaryKernel>(kernel::div<T>),
                           static_cast<const T*>(rhs.m_Data.get()));
    }

    /** In-place scalar addition. */
    void operator+=(const T& val) const noexcept {
        inplace(static_cast<ScalarKernel>(kernel::add<T>), val);
    }

    /** In-place scalar subtraction. */
    void operator-=(const T& val) const noexcept {
        inplace(static_cast<ScalarKernel>(kernel::sub<T>), val);
    }

    /** In-place scalar multiplication. */
    void operator*=(const T& val) const noexcept {
        inplace(static_cast<ScalarKernel>(kernel::mul<T>), val);
    }

    /** In-place scalar division. */
    void operator/=(const T& val) const noexcept {
        inplace(static_cast<ScalarKernel>(kernel::div<T>), val);
    }

    /** In-place element-wise addition. */
    void operator+=(const NdArray<T, Rank>& rhs) const noexcept {
        inplace(rhs, static_cast<BinaryKernel>(kernel::add<T>), "add");
    }

    /** In-place element-wise subtraction. */
    void operator-=(const NdArray<T, Rank>& rhs) const noexcept {
        inplace(rhs, static_cast<BinaryKernel>(kernel::sub<T>), "sub");
    }

    /** In-place element-wise multiplication. */
    void operator%=(const NdArray<T, Rank>& rhs) const noexcept {
        inplace(rhs, static_cast<BinaryKernel>(kernel::mul<T>), "mul");
    }

    /** In-place element-wise multiplication (alias). */
    void operator*=(const NdArray<T, Rank>& rhs) const noexcept { (*this) %= rhs; }

    /** In-place element-wise division. */
    void operator/=(const NdArray<T, Rank>& rhs) const noexcept {
        inplace(rhs, static_cast<BinaryKernel>(kernel::div<T>), "div");
    }

    /** Element-wise equality comparison. */
    NdArray<T, Rank> operator==(const NdArray<T, Rank>& rhs) const {
        return compare(rhs, kernel::eq_kernel<T>);
    }

    /** Element-wise inequality comparison. */
    NdArray<T, Rank> operator!=(const NdArray<T, Rank>& rhs) const {
        return compare(rhs, kernel::ne_kernel<T>);
    }

    /** Element-wise less-than comparison. */
    NdArray<T, Rank> operator<(const NdArray<T, Rank>& rhs) const {
        return compare(rhs, kernel::lt_kernel<T>);
    }

    /** Element-wise greater-than comparison. */
    NdArray<T, Rank> operator>(const NdArray<T, Rank>& rhs) const {
        return compare(rhs, kernel::gt_kernel<T>);
    }

    /** Element-wise less-than-or-equal comparison. */
    NdArray<T, Rank> operator<=(const NdArray<T, Rank>& rhs) const {
        return compare(rhs, kernel::le_kernel<T>);
    }

    /** Element-wise greater-than-or-equal comparison. */
    NdArray<T, Rank> operator>=(const NdArray<T, Rank>& rhs) const {
        return compare(rhs, kernel::ge_kernel<T>);
    }

    /** Element-wise power. */
    NdArray<T, Rank> pow(T exponent) const {
        return elementwise(kernel::pow_kernel<T>, exponent);
    }

    /** Element-wise exponential. */
    NdArray<T, Rank> exp() const { return elementwise(kernel::exp_kernel<T>); }

    /** Element-wise natural logarithm. */
    NdArray<T, Rank> log() const { return elementwise(kernel::log_kernel<T>); }

    /** Element-wise square root. */
    NdArray<T, Rank> sqrt() const { return elementwise(kernel::sqrt_kernel<T>); }

    /** Element-wise absolute value. */
    NdArray<T, Rank> abs() const { return elementwise(kernel::abs_kernel<T>); }

    /** Element-wise ReLU activation. */
    NdArray<T, Rank> relu() const { return elementwise(kernel::relu<T>); }

    /** Element-wise leaky ReLU activation. */
    NdArray<T, Rank> leaky_relu(T alpha = static_cast<T>(0.01)) const {
        return elementwise(kernel::leaky_relu<T>, alpha);
    }

    /** Element-wise sigmoid activation. */
    NdArray<T, Rank> sigmoid() const { return elementwise(kernel::sigmoid<T>); }

    /** Element-wise hyperbolic tangent. */
    NdArray<T, Rank> tanh() const { return elementwise(kernel::tanh_kernel<T>); }

  public:
    /**
     * Read element at indices.
     * @tparam Args Index types.
     * @return Element value.
     */
    template <class... Args>
        requires(sizeof...(Args) == Rank)
    T operator()(Args... dims) const {
        return read(
            std::array<std::size_t, sizeof...(Args)>{static_cast<std::size_t>(dims)...});
    }

    /**
     * Index into the first dimension.
     * @param idx Index.
     * @return Sub-dimensional view.
     */
    NdView<T, Rank - 1> operator[](std::size_t idx) {
        std::array<std::size_t, Rank - 1> newDims{};
        std::array<std::size_t, Rank - 1> newStrides{};
        for (std::size_t i = 1; i < Rank; ++i) {
            newDims[i - 1] = m_Dimensions[i];
            newStrides[i - 1] = m_Strides[i];
        }

        std::size_t newOffset = idx * m_Strides[0];
        return NdView<T, Rank - 1>(m_Data, m_Stream, newOffset, newDims, newStrides);
    }

    /**
     * Read element at indices.
     * @tparam Args Index types.
     * @return Element value.
     */
    template <class... Args>
        requires(sizeof...(Args) == Rank)
    [[nodiscard]] T read(Args... dims) const {
        return read(
            std::array<std::size_t, sizeof...(Args)>{static_cast<std::size_t>(dims)...});
    }

    /**
     * Read element at coordinate array.
     * @param dims Coordinate indices.
     * @return Element value.
     */
    [[nodiscard]] T read(std::array<std::size_t, Rank> dims) const {
        std::size_t offset{};
        for (std::size_t i = 0; i < Rank; ++i)
            offset += m_Strides[i] * dims[i];

        T temp{};
        memcpy(&temp, m_Data.get() + offset, 1, memcpyKind::DeviceToHost, m_Stream);
        this->synchronize();

        return temp;
    }

    /**
     * Copy all data to host vector.
     * @return Host vector copy.
     */
    [[nodiscard]] std::vector<T> data() const {
        std::vector<T> out(m_Size);
        if (!m_Size) return out;

        memcpy(out.data(), m_Data.get(), m_Size, memcpyKind::DeviceToHost, m_Stream);
        this->synchronize();

        return out;
    }

    /**
     * Copy all data to host vector.
     * @param out Output host vector.
     */
    void to_host(std::vector<T>& out) const { out = data(); }

    /**
     * Release ownership of device pointer.
     * @return Raw device pointer.
     */
    [[nodiscard]] T* release() noexcept {
        auto temp{m_Data.get()};
        m_Data = std::shared_ptr<T>{nullptr, [](T*) {}};
        m_Size = {};

        return temp;
    }

    /**
     * Synchronize the associated stream.
     */
    void synchronize() const noexcept {
        printErr("Error synchronizing the stream!", m_Stream.synchronize());
    }

    /**
     * Check if array is empty.
     * @return True if empty.
     */
    [[nodiscard]] bool empty() const noexcept { return m_Size == 0; }

    /**
     * Check if storage is contiguous.
     * @return True if contiguous.
     */
    [[nodiscard]] bool is_contiguous() const {
        std::size_t expected = 1;
        for (int i{Rank - 1}; i >= 0; --i) {
            if (m_Strides[i] != expected) return false;
            expected *= m_Dimensions[i];
        }
        return true;
    }

    /**
     * Total bytes allocated.
     * @return Size in bytes.
     */
    [[nodiscard]] std::size_t nbytes() const noexcept { return m_Size * sizeof(T); }

    /**
     * Diagnostic string with shape and memory info.
     * @return Info string.
     */
    [[nodiscard]] std::string info() const {
        std::stringstream ss;

        ss << "Size: " << m_Size << "\n";
        ss << "Taking up " << nbytes() << " bytes of space\n";

        ss << "Dimensions:\n";
        auto iteration{0};
        for (const auto& dim : m_Dimensions) {
            ss << dim << (iteration != m_Dimensions.size() ? "x" : "\n");
            iteration++;
        }

        ss << "Strides:\n";
        iteration = 0;
        for (const auto& dim : m_Strides) {
            ss << dim << (iteration != m_Dimensions.size() ? "x" : "\n");
            iteration++;
        }

        ss << "Memory location: " << "TODO!\n";

        return ss.str();
    }

    [[nodiscard]] std::string print() const {
        if (!m_Size) return "[]";

        const auto hostData = data();

        std::ostringstream oss;
        std::size_t flatIdx = 0;

        auto printDim = [&](auto& self, std::size_t startDim) -> void {
            oss << '[';
            for (std::size_t i = 0; i < m_Dimensions[startDim]; ++i) {
                if (i != 0) oss << ", ";
                if (startDim + 1 < Rank)
                    self(self, startDim + 1);
                else
                    oss << hostData[flatIdx++];
            }
            oss << ']';
        };
        printDim(printDim, 0);

        return oss.str();
    }

  public:
    /** Create array filled with zeros. */
    static NdArray zeros(const std::array<std::size_t, Rank>& dims) {
        return full(dims, static_cast<T>(0));
    }

    /** Create array filled with ones. */
    static NdArray ones(const std::array<std::size_t, Rank>& dims) {
        return full(dims, static_cast<T>(1));
    }

    /**
     * Create array filled with a constant value.
     * @param dims Dimensions.
     * @param value Fill value.
     */
    static NdArray full(const std::array<std::size_t, Rank>& dims, T value) {
        NdArray arr(dims);
        arr.fill(value);
        arr.synchronize();
        return arr;
    }

    /**
     * Create 1D range array.
     * @param start Start value.
     * @param stop Stop value.
     * @param step Step size.
     */
    static NdArray arange(T start, T stop, T step = 1) {
        static_assert(Rank == 1, "arange only valid for Rank=1");
        auto n = static_cast<std::size_t>((stop - start) / step);
        NdArray arr(std::array<std::size_t, 1>{n});

        auto err = launchKernel1D(kernel::arange<T>, 0, arr.m_Stream, arr.m_Size,
                                  arr.m_Data.get(), arr.m_Size, start, step);
        printErr("Failed to generate arange NdArray", err);
        arr.synchronize();
        return arr;
    }

    /**
     * Create 2D identity matrix.
     * @param n Matrix size.
     */
    static NdArray eye(std::size_t n) {
        static_assert(Rank == 2, "eye only valid for Rank=2");
        NdArray arr(std::array<std::size_t, 2>{n, n});

        auto err = launchKernel1D(kernel::eye<T>, 0, arr.m_Stream, arr.size(),
                                  arr.m_Data.get(), n, n);
        printErr("Failed to construct the NdArray during the kernel stage", err);
        arr.synchronize();
        return arr;
    }

    /**
     * Create array with uniform random values.
     * @param dims Dimensions.
     * @param low Minimum value.
     * @param high Maximum value.
     */
    static NdArray random_uniform(const std::array<std::size_t, Rank>& dims, T low = 0,
                                  T high = 1) {
        NdArray arr(dims);

        static unsigned int seed_counter = 0;
        auto seed = static_cast<unsigned int>(std::time(nullptr)) + seed_counter++;

        auto err = launchKernel1D(kernel::random_uniform<T>, 0, arr.m_Stream, arr.m_Size,
                                  arr.m_Data.get(), arr.m_Size, low, high, seed);
        printErr("Failed to generate random_uniform NdArray", err);
        arr.synchronize();
        return arr;
    }

    /**
     * Create array with normal-distributed random values.
     * @param dims Dimensions.
     * @param mean Distribution mean.
     * @param std Distribution standard deviation.
     */
    static NdArray random_normal(const std::array<std::size_t, Rank>& dims, T mean = 0,
                                 T std = 1) {
        NdArray arr(dims);

        static unsigned int seed_counter = 0;
        auto seed = static_cast<unsigned int>(std::time(nullptr)) + seed_counter++;

        auto err = launchKernel1D(kernel::random_normal<T>, 0, arr.m_Stream, arr.m_Size,
                                  arr.m_Data.get(), arr.m_Size, mean, std, seed);
        printErr("Failed to generate random_normal NdArray", err);
        arr.synchronize();
        return arr;
    }

    /**
     * Create array from host data.
     * @param data Host vector.
     * @param dims Dimensions.
     * @throws std::invalid_argument if data.size() does not match dims.
     */
    static NdArray fromHost(const std::vector<T>& data,
                            const std::array<std::size_t, Rank>& dims) {
        if (data.size() != computeSize(dims))
            throw std::invalid_argument(
                "NdArray::fromHost: data size does not match dims");

        NdArray arr(dims);
        memcpy(arr.m_Data.get(), data.data(), data.size(), memcpyKind::HostToDevice,
               arr.m_Stream);
        arr.synchronize();
        return arr;
    }

    /**
     * Create host-mapped (pinned) array.
     * @param dims Dimensions.
     */
    static NdArray pinned(const std::array<std::size_t, Rank>& dims) {
        return fromAlloc(dims, allocKind::HostMapped);
    }

    /**
     * Create managed-memory array.
     * @param dims Dimensions.
     */
    static NdArray managed(const std::array<std::size_t, Rank>& dims) {
        return fromAlloc(dims, allocKind::Managed);
    }

  public:
    /** Number of dimensions. */
    [[nodiscard]] constexpr auto rank() const noexcept { return Rank; }

    /** Total element count. */
    [[nodiscard]] auto size() const noexcept { return m_Size; }

    /** Associated CUDA stream (shared handle, implicitly converts to cudaStream_t). */
    [[nodiscard]] const Stream& stream() const noexcept { return m_Stream; }

    /** Dimension sizes. */
    [[nodiscard]] const auto& dims() const noexcept { return m_Dimensions; }

    /** Stride values. */
    [[nodiscard]] auto strides() const noexcept { return m_Strides; }

  private:
    [[nodiscard]] static constexpr std::size_t
    computeSize(const std::array<std::size_t, Rank>& dims) noexcept {
        std::size_t size = 1;
        for (const auto d : dims)
            size *= d;
        return size;
    }

    [[nodiscard]] bool sameShape(const NdArray<T, Rank>& rhs) const noexcept {
        return m_Data && rhs.m_Data && m_Dimensions == rhs.m_Dimensions;
    }

    static NdArray fromAlloc(const std::array<std::size_t, Rank>& dims, allocKind kind) {
        Stream stream{};
        auto data = internal::makeShared<T>(computeSize(dims), kind, stream);
        NdArray result(std::move(data), dims, std::move(stream));
        result.synchronize();
        return result;
    }

    /**
     * Launch `kernel(out, m_Data, args..., size)` on this array's stream and wait.
     */
    template <class Kernel, class... Args>
    cudalernErr launchElementwise(T* out, Kernel kernel, Args... args) const noexcept {
        auto err = launchKernel1D(kernel, 0, m_Stream, m_Size, out,
                                  static_cast<const T*>(m_Data.get()), args...,
                                  static_cast<uint32_t>(m_Size));
        printErr("NdArray element-wise kernel launch failed", err);
        if (!err) this->synchronize();
        return err;
    }

    /** Out-of-place element-wise op; returns an empty array on failure. */
    template <class Kernel, class... Args>
    NdArray<T, Rank> elementwise(Kernel kernel, Args... args) const {
        if (!m_Data || m_Size == 0) return {};
        NdArray<T, Rank> result(m_Dimensions);
        if (launchElementwise(result.m_Data.get(), kernel, args...)) return {};
        return result;
    }

    /** In-place scalar op. */
    void inplace(ScalarKernel kernel, const T& val) const noexcept {
        if (!m_Data || m_Size == 0) return;
        [[maybe_unused]] auto err = launchElementwise(m_Data.get(), kernel, val);
    }

    /** In-place array op with shape check. */
    void inplace(const NdArray<T, Rank>& rhs, BinaryKernel kernel,
                 std::string_view opName) const noexcept {
        if (!sameShape(rhs)) {
            internal::logError(std::string("Shape mismatch for in-place ") +
                               std::string(opName));
            return;
        }
        [[maybe_unused]] auto err = launchElementwise(
            m_Data.get(), kernel, static_cast<const T*>(rhs.m_Data.get()));
    }

    NdArray<T, Rank> compare(const NdArray<T, Rank>& rhs, BinaryKernel kernel) const {
        if (!sameShape(rhs)) return {};
        return elementwise(kernel, static_cast<const T*>(rhs.m_Data.get()));
    }

    /**
     * Recursively decompose nested sequences into flat host data.
     * @tparam I Dimension index.
     * @param range Input sequence.
     * @param host_data Output flat vector.
     * @param offset Current write offset.
     */
    template <std::size_t I>
    void decomposeRanges(const auto& range, std::vector<T>& host_data,
                         std::size_t& offset) const {
        static_assert(I < Rank, "Dimension index out of bounds");

        if (std::ranges::size(range) != m_Dimensions[I])
            throw std::invalid_argument("NdArray: dimension size mismatch at level " +
                                        std::to_string(I));

        if constexpr (I == Rank - 1)
            for (const auto& elem : range)
                host_data[offset++] = static_cast<T>(elem);
        else
            for (const auto& sub : range)
                decomposeRanges<I + 1>(sub, host_data, offset);
    }

    /**
     * Recursively deduce dimensions from nested sequences.
     * @tparam I Dimension index.
     * @param range Input sequence.
     * @param dims Output dimensions array.
     */
    template <std::size_t I>
    void deduceDimensions(const auto& range, std::array<std::size_t, Rank>& dims) const {
        dims[I] = std::ranges::size(range);

        if constexpr (I + 1 < Rank) {
            if (dims[I] == 0)
                throw std::invalid_argument("NdArray: dimension " + std::to_string(I) +
                                            " has zero size");
            deduceDimensions<I + 1>(*std::ranges::begin(range), dims);
        }
    }

    /**
     * Fill array with a value.
     * @param value Fill value.
     */
    void fill(const T& value) noexcept {
        if (m_Size == 0 || !m_Data) return;

        if constexpr (std::is_integral_v<T> && sizeof(T) == 1) {
            memset(m_Data.get(), static_cast<int>(value), m_Size * sizeof(T), m_Stream);
        } else {
            auto err = launchKernel1D(kernel::fill<T>, 0, m_Stream, m_Size, m_Data.get(),
                                      m_Size, value);
            printErr("Failed to fill NdArray during kernel launch", err);
        }
    }

    /**
     * Compute row-major strides from dimensions.
     */
    void computeStrides() noexcept {
        m_Strides[Rank - 1] = 1;
        for (std::size_t i = Rank - 1; i > 0; --i)
            m_Strides[i - 1] = m_Strides[i] * m_Dimensions[i];
    }

    /**
     * Release resources and reset state.
     */
    void cleanup() noexcept {
        m_Data.reset();
        m_Size = 0;
        m_Dimensions.fill(0);
    }
};

/**
 * Scalar NdArray specialization.
 * @tparam T Element type.
 */
template <class T>
    requires(CUDACompatible<T>)
class NdArray<T, 0> {};

}  // namespace cudalern
