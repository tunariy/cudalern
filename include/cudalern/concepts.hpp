#pragma once

#include <cstddef>
#include <cstdint>
#include <ranges>
#include <type_traits>

namespace cudalern {

template <class T>
concept ElementIterable = std::ranges::range<T>;

template <class T>
concept SizeValue = std::is_same_v<T, std::size_t> || std::is_same_v<T, size_t> ||
                    std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>;

template <typename T>
concept CUDACompatible = std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>;

template <typename T>
concept CUDAIntegral = std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>;

template <typename T>
concept Arithmetic = std::is_arithmetic_v<T>;

}  // namespace cudalern