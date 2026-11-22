#pragma once

#include <device_types.h>

#ifndef CUDALERN_KERNEL_CUH
    #define CUDALERN_KERNEL_CUH

    #include "cudalern/concepts.hpp"

    #ifdef __CUDACC__
        #include <cuda_runtime.h>
        #include <device_launch_parameters.h>
    #endif

    #include <cstdint>
    #include <math.h>
    #include <numbers>

namespace cudalern {
namespace kernel {
    /**
     * @brief Empty kernel call to speed up the initial kernel call
     */
    __global__ void emptyCall();

    /**
     * @brief Fills an array with a constant value.
     * @tparam T Element type.
     * @param data Pointer to device array.
     * @param n Number of elements.
     * @param value Constant value.
     */
    template <typename T>
    __global__ void fill(T* data, size_t n, T value);

    /**
     * @brief Fills a 1D array with values start, start+step, start+2*step, ...
     * @tparam T Element type.
     * @param data Pointer to device array.
     * @param n Number of elements.
     * @param start Starting value.
     * @param step Increment step.
     */
    template <typename T>
    __global__ void arange(T* data, size_t n, T start, T step);

    /**
     * @brief Creates an identity matrix (eye) in row‑major order.
     * @tparam T Element type.
     * @param data Pointer to device array (size rows*cols).
     * @param rows Number of rows.
     * @param cols Number of columns (must equal rows for identity).
     */
    template <typename T>
    __global__ void eye(T* data, size_t rows, size_t cols);

    /**
     * @brief Fills array with random numbers from a uniform distribution.
     * @tparam T Element type.
     * @param data Pointer to device array.
     * @param n Number of elements.
     * @param low Lower bound (inclusive).
     * @param high Upper bound (exclusive).
     * @param seed Base seed for PRNG.
     */
    template <typename T>
    __global__ void random_uniform(T* data, size_t n, T low, T high, unsigned int seed);

    /**
     * @brief Fills array with random numbers from a normal distribution.
     * @tparam T Element type.
     * @param data Pointer to device array.
     * @param n Number of elements.
     * @param mean Mean of the distribution.
     * @param std Standard deviation.
     * @param seed Base seed for PRNG.
     */
    template <typename T>
    __global__ void random_normal(T* data, size_t n, T mean, T std, unsigned int seed);

    /**
     * @brief Element‑wise addition of two arrays: c[i] = a[i] + b[i].
     * @tparam T Element type.
     * @param c Output array.
     * @param a First input array.
     * @param b Second input array.
     * @param size Number of elements.
     */
    template <class T>
        requires(CUDACompatible<T>)
    __global__ void add(T* c, const T* a, const T* b, uint32_t size);

    /**
     * @brief Element‑wise subtraction: c[i] = a[i] - b[i].
     * @tparam T Element type.
     * @param c Output array.
     * @param a First input array.
     * @param b Second input array.
     * @param size Number of elements.
     */
    template <class T>
        requires(CUDACompatible<T>)
    __global__ void sub(T* c, const T* a, const T* b, uint32_t size);

    /**
     * @brief Element‑wise multiplication: c[i] = a[i] * b[i].
     * @tparam T Element type.
     * @param c Output array.
     * @param a First input array.
     * @param b Second input array.
     * @param size Number of elements.
     */
    template <class T>
        requires(CUDACompatible<T>)
    __global__ void mul(T* c, const T* a, const T* b, uint32_t size);

    /**
     * @brief Element‑wise division: c[i] = a[i] / b[i].
     * @tparam T Element type.
     * @param c Output array.
     * @param a First input array.
     * @param b Second input array.
     * @param size Number of elements.
     */
    template <class T>
        requires(CUDACompatible<T>)
    __global__ void div(T* c, const T* a, const T* b, uint32_t size);

    /**
     * @brief Element‑wise addition with scalar: c[i] = a[i] + b.
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param b Scalar value.
     * @param size Number of elements.
     */
    template <class T>
        requires(CUDACompatible<T>)
    __global__ void add(T* c, const T* a, T b, uint32_t size);

    /**
     * @brief Element‑wise subtraction with scalar: c[i] = a[i] - b.
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param b Scalar value.
     * @param size Number of elements.
     */
    template <class T>
        requires(CUDACompatible<T>)
    __global__ void sub(T* c, const T* a, T b, uint32_t size);

    /**
     * @brief Element‑wise multiplication with scalar: c[i] = a[i] * b.
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param b Scalar value.
     * @param size Number of elements.
     */
    template <class T>
        requires(CUDACompatible<T>)
    __global__ void mul(T* c, const T* a, T b, uint32_t size);

    /**
     * @brief Element‑wise division with scalar: c[i] = a[i] / b.
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param b Scalar value.
     * @param size Number of elements.
     */
    template <class T>
        requires(CUDACompatible<T>)
    __global__ void div(T* c, const T* a, T b, uint32_t size);

    /**
     * @brief Element‑wise power: c[i] = pow(a[i], exponent).
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param exponent Exponent.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void pow_kernel(T* c, const T* a, T exponent, uint32_t size);

    /**
     * @brief Element‑wise modulo (integer only): c[i] = a[i] % modulus.
     * @tparam T Element type (integral).
     * @param c Output array.
     * @param a Input array.
     * @param modulus Modulus value.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void mod_kernel(T* c, const T* a, T modulus, uint32_t size);

    /**
     * @brief Element‑wise equality: c[i] = (a[i] == b[i]) ? 1 : 0.
     * @tparam T Element type.
     * @param c Output array.
     * @param a First input array.
     * @param b Second input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void eq_kernel(T* c, const T* a, const T* b, uint32_t size);

    /**
     * @brief Element‑wise inequality: c[i] = (a[i] != b[i]) ? 1 : 0.
     * @tparam T Element type.
     * @param c Output array.
     * @param a First input array.
     * @param b Second input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void ne_kernel(T* c, const T* a, const T* b, uint32_t size);

    /**
     * @brief Element‑wise less‑than: c[i] = (a[i] < b[i]) ? 1 : 0.
     * @tparam T Element type.
     * @param c Output array.
     * @param a First input array.
     * @param b Second input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void lt_kernel(T* c, const T* a, const T* b, uint32_t size);

    /**
     * @brief Element‑wise greater‑than: c[i] = (a[i] > b[i]) ? 1 : 0.
     * @tparam T Element type.
     * @param c Output array.
     * @param a First input array.
     * @param b Second input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void gt_kernel(T* c, const T* a, const T* b, uint32_t size);

    /**
     * @brief Element‑wise less‑than‑or‑equal: c[i] = (a[i] <= b[i]) ? 1 : 0.
     * @tparam T Element type.
     * @param c Output array.
     * @param a First input array.
     * @param b Second input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void le_kernel(T* c, const T* a, const T* b, uint32_t size);

    /**
     * @brief Element‑wise greater‑than‑or‑equal: c[i] = (a[i] >= b[i]) ? 1 : 0.
     * @tparam T Element type.
     * @param c Output array.
     * @param a First input array.
     * @param b Second input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void ge_kernel(T* c, const T* a, const T* b, uint32_t size);

    /**
     * @brief Element‑wise negation: c[i] = -a[i].
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void negate_kernel(T* c, const T* a, uint32_t size);

    /**
     * @brief Element‑wise absolute value: c[i] = abs(a[i]).
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void abs_kernel(T* c, const T* a, uint32_t size);

    /**
     * @brief Element‑wise square root: c[i] = sqrt(a[i]).
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void sqrt_kernel(T* c, const T* a, uint32_t size);

    /**
     * @brief Element‑wise exponential: c[i] = exp(a[i]).
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void exp_kernel(T* c, const T* a, uint32_t size);

    /**
     * @brief Element‑wise natural logarithm: c[i] = log(a[i]).
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void log_kernel(T* c, const T* a, uint32_t size);

    /**
     * @brief
     *
     * @tparam T
     * @tparam Rank
     * @param A
     * @param B
     * @param C
     * @param dimsA
     * @param stridesA
     * @param stridesB
     * @param stridesC
     * @param M
     * @param K
     * @param N
     * @param totalElems
     */
    template <typename T, std::size_t Rank>
    __global__ void batched_matmul_kernel(const T* A, const T* B, T* C,
                                          const size_t* dimsA, const size_t* dimsB,
                                          const size_t* dimsC, const size_t* stridesA,
                                          const size_t* stridesB, const size_t* stridesC,
                                          size_t M, size_t K, size_t N,
                                          size_t totalElems);

    /**
     * @brief ReLU activation: c[i] = max(0, a[i]).
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void relu(T* c, const T* a, uint32_t size);

    /**
     * @brief Leaky ReLU activation: c[i] = (a[i] > 0) ? a[i] : alpha * a[i].
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param alpha Slope for negative part.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void leaky_relu(T* c, const T* a, T alpha, uint32_t size);

    /**
     * @brief Sigmoid activation: c[i] = 1 / (1 + exp(-a[i])).
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void sigmoid(T* c, const T* a, uint32_t size);

    /**
     * @brief Tanh activation: c[i] = tanh(a[i]).
     * @tparam T Element type.
     * @param c Output array.
     * @param a Input array.
     * @param size Number of elements.
     */
    template <typename T>
    __global__ void tanh_kernel(T* c, const T* a, uint32_t size);

    // Device‑side implementations
    #ifdef __CUDACC__

    static __device__ unsigned int xorshift32(unsigned int& state) {
        unsigned int x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }

    static __device__ float uniform_rand(unsigned int& state) {
        return static_cast<float>(xorshift32(state)) / 4294967295.0f;
    }

    static __device__ float normal_rand(unsigned int& state) {
        float u1 = uniform_rand(state);
        float u2 = uniform_rand(state);
        float r = sqrtf(-2.0f * logf(u1 + 1e-20f));
        float theta = 2.0f * std::numbers::pi * u2;
        return r * cosf(theta);
    }

    template <typename T>
    __global__ void fill(T* data, size_t n, T value) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) data[idx] = value;
    }

    template <typename T>
    __global__ void arange(T* data, size_t n, T start, T step) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) data[idx] = start + static_cast<T>(idx) * step;
    }

    template <typename T>
    __global__ void eye(T* data, size_t rows, size_t cols) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        size_t total = rows * cols;
        if (idx < total) {
            size_t row = idx / cols;
            size_t col = idx % cols;
            data[idx] = (row == col) ? static_cast<T>(1) : static_cast<T>(0);
        }
    }

    template <typename T>
    __global__ void random_uniform(T* data, size_t n, T low, T high, unsigned int seed) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            unsigned int state = seed + idx * 2654435761u;
            float val = low + (high - low) * uniform_rand(state);
            data[idx] = static_cast<T>(val);
        }
    }

    template <typename T>
    __global__ void random_normal(T* data, size_t n, T mean, T std, unsigned int seed) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            unsigned int state = seed + idx * 2654435761u;
            float val = mean + std * normal_rand(state);
            data[idx] = static_cast<T>(val);
        }
    }

    template <class T>
        requires(CUDACompatible<T>)
    __global__ void add(T* c, const T* a, const T* b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = a[i] + b[i];
    }

    template <class T>
        requires(CUDACompatible<T>)
    __global__ void sub(T* c, const T* a, const T* b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = a[i] - b[i];
    }

    template <class T>
        requires(CUDACompatible<T>)
    __global__ void mul(T* c, const T* a, const T* b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = a[i] * b[i];
    }

    template <class T>
        requires(CUDACompatible<T>)
    __global__ void div(T* c, const T* a, const T* b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = a[i] / b[i];
    }

    template <class T>
        requires(CUDACompatible<T>)
    __global__ void add(T* c, const T* a, T b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = a[i] + b;
    }

    template <class T>
        requires(CUDACompatible<T>)
    __global__ void sub(T* c, const T* a, T b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = a[i] - b;
    }

    template <class T>
        requires(CUDACompatible<T>)
    __global__ void mul(T* c, const T* a, T b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = a[i] * b;
    }

    template <class T>
        requires(CUDACompatible<T>)
    __global__ void div(T* c, const T* a, T b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = a[i] / b;
    }

    template <typename T>
    __global__ void pow_kernel(T* c, const T* a, T exponent, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = powf(a[i], exponent);
    }

    template <typename T>
    __global__ void mod_kernel(T* c, const T* a, T modulus, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = a[i] % modulus;
    }

    template <typename T>
    __global__ void eq_kernel(T* c, const T* a, const T* b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = (a[i] == b[i]) ? static_cast<T>(1) : static_cast<T>(0);
    }

    template <typename T>
    __global__ void ne_kernel(T* c, const T* a, const T* b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = (a[i] != b[i]) ? static_cast<T>(1) : static_cast<T>(0);
    }

    template <typename T>
    __global__ void lt_kernel(T* c, const T* a, const T* b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = (a[i] < b[i]) ? static_cast<T>(1) : static_cast<T>(0);
    }

    template <typename T>
    __global__ void gt_kernel(T* c, const T* a, const T* b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = (a[i] > b[i]) ? static_cast<T>(1) : static_cast<T>(0);
    }

    template <typename T>
    __global__ void le_kernel(T* c, const T* a, const T* b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = (a[i] <= b[i]) ? static_cast<T>(1) : static_cast<T>(0);
    }

    template <typename T>
    __global__ void ge_kernel(T* c, const T* a, const T* b, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = (a[i] >= b[i]) ? static_cast<T>(1) : static_cast<T>(0);
    }

    template <typename T>
    __global__ void negate_kernel(T* c, const T* a, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = -a[i];
    }

    template <typename T>
    __global__ void abs_kernel(T* c, const T* a, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = fabsf(a[i]);
    }

    template <typename T>
    __global__ void sqrt_kernel(T* c, const T* a, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = sqrtf(a[i]);
    }

    template <typename T>
    __global__ void exp_kernel(T* c, const T* a, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = expf(a[i]);
    }

    template <typename T>
    __global__ void log_kernel(T* c, const T* a, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = logf(a[i]);
    }

    template <typename T, std::size_t Rank>
    __global__ void batched_matmul_kernel(const T* A, const T* B, T* C,
                                          const size_t* dimsA, const size_t* dimsB,
                                          const size_t* dimsC, const size_t* stridesA,
                                          const size_t* stridesB, const size_t* stridesC,
                                          size_t M, size_t K, size_t N,
                                          size_t totalElems) {
        size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid >= totalElems) return;

        size_t batch_idx = tid / (M * N);
        size_t local = tid % (M * N);
        size_t i = local / N;
        size_t j = local % N;

        size_t offsetA = 0, offsetB = 0, offsetC = 0;
        if constexpr (Rank > 2) {
            size_t tmp = batch_idx;
            for (int d = static_cast<int>(Rank) - 3; d >= 0; --d) {
                size_t idx = tmp % dimsA[d];
                tmp /= dimsA[d];
                offsetA += idx * stridesA[d];
                offsetB += idx * stridesB[d];
                offsetC += idx * stridesC[d];
            }
        }

        size_t sA_row = stridesA[Rank - 2];
        size_t sA_col = stridesA[Rank - 1];
        size_t sB_row = stridesB[Rank - 2];
        size_t sB_col = stridesB[Rank - 1];
        size_t sC_row = stridesC[Rank - 2];
        size_t sC_col = stridesC[Rank - 1];

        T sum = 0;
        for (size_t k = 0; k < K; ++k) {
            sum += A[offsetA + i * sA_row + k * sA_col] *
                   B[offsetB + k * sB_row + j * sB_col];
        }
        C[offsetC + i * sC_row + j * sC_col] = sum;
    }

    template <typename T>
    __global__ void relu(T* c, const T* a, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = (a[i] > 0) ? a[i] : (T)0;
    }

    template <typename T>
    __global__ void leaky_relu(T* c, const T* a, T alpha, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = (a[i] > 0) ? a[i] : alpha * a[i];
    }

    template <typename T>
    __global__ void sigmoid(T* c, const T* a, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = (T)1 / ((T)1 + expf(-a[i]));
    }

    template <typename T>
    __global__ void tanh_kernel(T* c, const T* a, uint32_t size) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < size) c[i] = tanhf(a[i]);
    }

    #endif  // __CUDACC__

}  // namespace kernel
}  // namespace cudalern

#endif  // CUDALERN_KERNEL_CUH