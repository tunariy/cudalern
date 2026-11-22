#include <cudalern/containers/NdArray.hpp>
#include <cudalern/device/device.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

// -----------------------------------------------------------------------------
// Ensure a warmed up kernel
// -----------------------------------------------------------------------------
class NdArrayTest : public ::testing::Test {
  protected:
    static void SetUpTestSuite() { cudalern::internal::InitializeContext(0); }
};

// -----------------------------------------------------------------------------
// Scalar arithmetic tests
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, ScalarAdd) {
    auto arr = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    auto result = arr + 3;
    auto host = result.data();
    std::vector<int> expected = {8, 8, 8, 8};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, ScalarSub) {
    auto arr = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    auto result = arr - 3;
    auto host = result.data();
    std::vector<int> expected = {2, 2, 2, 2};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, ScalarMul) {
    auto arr = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    auto result = arr * 3;
    auto host = result.data();
    std::vector<int> expected = {15, 15, 15, 15};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, ScalarDiv) {
    auto arr = cudalern::NdArray<int, 2>::full({2, 2}, 10);
    auto result = arr / 2;
    auto host = result.data();
    std::vector<int> expected = {5, 5, 5, 5};
    EXPECT_EQ(host, expected);
}

// -----------------------------------------------------------------------------
// Array-array elementwise arithmetic tests
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, ArrayAdd) {
    auto A = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    auto B = cudalern::NdArray<int, 2>::full({2, 2}, 3);
    auto C = A + B;
    auto host = C.data();
    std::vector<int> expected = {8, 8, 8, 8};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, ArraySub) {
    auto A = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    auto B = cudalern::NdArray<int, 2>::full({2, 2}, 3);
    auto C = A - B;
    auto host = C.data();
    std::vector<int> expected = {2, 2, 2, 2};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, ArrayModElementwise) {
    auto A = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    auto B = 2;
    auto C = A % B;
    auto host = C.data();
    std::vector<int> expected = {1, 1, 1, 1};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, ArrayMulElementwise) {
    // operator* is matmul for Rank >= 2; element-wise multiply is %= / *=
    auto A = cudalern::NdArray<int, 3>::full({3, 3, 3}, 5);
    auto B = cudalern::NdArray<int, 3>::full({3, 3, 3}, 5);
    A %= B;
    auto host = A.data();
    std::vector<int> expected(27, 25);
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, BatchedMatmulFull) {
    auto A = cudalern::NdArray<int, 3>::full({3, 3, 3}, 5);
    auto B = cudalern::NdArray<int, 3>::full({3, 3, 3}, 5);
    auto C = A * B;  // each element: sum_k 5 * 5 over K = 3
    std::vector<int> expected(27, 75);
    EXPECT_EQ(C.data(), expected);
}

TEST_F(NdArrayTest, ArrayDiv) {
    auto A = cudalern::NdArray<int, 2>::full({2, 2}, 10);
    auto B = cudalern::NdArray<int, 2>::full({2, 2}, 2);
    auto C = A / B;
    auto host = C.data();
    std::vector<int> expected = {5, 5, 5, 5};
    EXPECT_EQ(host, expected);
}

// -----------------------------------------------------------------------------
// In-place scalar arithmetic
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, InplaceScalarAdd) {
    auto arr = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    arr += 3;
    auto host = arr.data();
    std::vector<int> expected = {8, 8, 8, 8};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, InplaceScalarSub) {
    auto arr = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    arr -= 3;
    auto host = arr.data();
    std::vector<int> expected = {2, 2, 2, 2};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, InplaceScalarMul) {
    auto arr = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    arr *= 3;
    auto host = arr.data();
    std::vector<int> expected = {15, 15, 15, 15};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, InplaceScalarDiv) {
    auto arr = cudalern::NdArray<int, 2>::full({2, 2}, 10);
    arr /= 2;
    auto host = arr.data();
    std::vector<int> expected = {5, 5, 5, 5};
    EXPECT_EQ(host, expected);
}

// -----------------------------------------------------------------------------
// In-place array-array arithmetic
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, InplaceArrayAdd) {
    auto A = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    auto B = cudalern::NdArray<int, 2>::full({2, 2}, 3);
    A += B;
    auto host = A.data();
    std::vector<int> expected = {8, 8, 8, 8};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, InplaceArraySub) {
    auto A = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    auto B = cudalern::NdArray<int, 2>::full({2, 2}, 3);
    A -= B;
    auto host = A.data();
    std::vector<int> expected = {2, 2, 2, 2};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, InplaceArrayMul) {
    auto A = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    auto B = cudalern::NdArray<int, 2>::full({2, 2}, 3);
    A *= B;
    auto host = A.data();
    std::vector<int> expected = {15, 15, 15, 15};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, InplaceArrayDiv) {
    auto A = cudalern::NdArray<int, 2>::full({2, 2}, 10);
    auto B = cudalern::NdArray<int, 2>::full({2, 2}, 2);
    A /= B;
    auto host = A.data();
    std::vector<int> expected = {5, 5, 5, 5};
    EXPECT_EQ(host, expected);
}

// -----------------------------------------------------------------------------
// Unary negation
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, UnaryNegate) {
    auto arr = cudalern::NdArray<int, 2>::full({2, 2}, 5);
    auto result = -arr;
    auto host = result.data();
    std::vector<int> expected = {-5, -5, -5, -5};
    EXPECT_EQ(host, expected);
}

// -----------------------------------------------------------------------------
// Comparison operators
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, CompareEqual) {
    auto A = cudalern::NdArray<int, 2>::ones({2, 2});
    auto B = cudalern::NdArray<int, 2>::ones({2, 2});
    auto C = (A == B);
    auto host = C.data();
    std::vector<int> expected = {1, 1, 1, 1};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, CompareNotEqual) {
    auto A = cudalern::NdArray<int, 2>::ones({2, 2});
    auto B = cudalern::NdArray<int, 2>::full({2, 2}, 2);
    auto C = (A != B);
    auto host = C.data();
    std::vector<int> expected = {1, 1, 1, 1};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, CompareLess) {
    auto A = cudalern::NdArray<int, 2>::full({2, 2}, 2);
    auto B = cudalern::NdArray<int, 2>::full({2, 2}, 3);
    auto C = (A < B);
    auto host = C.data();
    std::vector<int> expected = {1, 1, 1, 1};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, CompareGreater) {
    auto A = cudalern::NdArray<int, 2>::full({2, 2}, 3);
    auto B = cudalern::NdArray<int, 2>::full({2, 2}, 2);
    auto C = (A > B);
    auto host = C.data();
    std::vector<int> expected = {1, 1, 1, 1};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, CompareLessEqual) {
    auto A = cudalern::NdArray<int, 2>::full({2, 2}, 2);
    auto B = cudalern::NdArray<int, 2>::full({2, 2}, 2);
    auto C = (A <= B);
    auto host = C.data();
    std::vector<int> expected = {1, 1, 1, 1};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, CompareGreaterEqual) {
    auto A = cudalern::NdArray<int, 2>::full({2, 2}, 3);
    auto B = cudalern::NdArray<int, 2>::full({2, 2}, 3);
    auto C = (A >= B);
    auto host = C.data();
    std::vector<int> expected = {1, 1, 1, 1};
    EXPECT_EQ(host, expected);
}

// -----------------------------------------------------------------------------
// Math functions
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, MathPow) {
    auto arr = cudalern::NdArray<int, 2>::full({2, 2}, 2);
    auto result = arr.pow(3);
    auto host = result.data();
    std::vector<int> expected = {8, 8, 8, 8};
    EXPECT_EQ(host, expected);
}

TEST_F(NdArrayTest, MathExp) {
    auto arr = cudalern::NdArray<float, 2>::full({2, 2}, 0.0f);
    auto result = arr.exp();
    auto host = result.data();
    for (float v : host) {
        EXPECT_FLOAT_EQ(v, 1.0f);
    }
}

TEST_F(NdArrayTest, MathLog) {
    auto arr = cudalern::NdArray<float, 2>::full({2, 2}, std::exp(1.0f));
    auto result = arr.log();
    auto host = result.data();
    for (float v : host) {
        EXPECT_FLOAT_EQ(v, 1.0f);
    }
}

TEST_F(NdArrayTest, MathSqrt) {
    auto arr = cudalern::NdArray<float, 2>::full({2, 2}, 4.0f);
    auto result = arr.sqrt();
    auto host = result.data();
    for (float v : host) {
        EXPECT_FLOAT_EQ(v, 2.0f);
    }
}

TEST_F(NdArrayTest, MathAbs) {
    auto arr = cudalern::NdArray<int, 2>::full({2, 2}, -5);
    auto result = arr.abs();
    auto host = result.data();
    std::vector<int> expected = {5, 5, 5, 5};
    EXPECT_EQ(host, expected);
}

// -----------------------------------------------------------------------------
// Activation functions
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, ActivationRelu) {
    std::vector<std::vector<float>> data = {{-1.0f, 0.5f}, {2.0f, -0.5f}};
    auto arr = cudalern::NdArray<float, 2>(data);
    auto result = arr.relu();
    auto host = result.data();
    std::vector<float> expected = {0.0f, 0.5f, 2.0f, 0.0f};
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(host[i], expected[i]);
    }
}

TEST_F(NdArrayTest, ActivationLeakyRelu) {
    std::vector<std::vector<float>> data = {{-1.0f, 0.5f}, {2.0f, -0.5f}};
    auto arr = cudalern::NdArray<float, 2>(data);
    auto result = arr.leaky_relu(0.1f);
    auto host = result.data();
    std::vector<float> expected = {-0.1f, 0.5f, 2.0f, -0.05f};
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(host[i], expected[i]);
    }
}

TEST_F(NdArrayTest, ActivationSigmoid) {
    auto arr = cudalern::NdArray<float, 2>::full({2, 2}, 0.0f);
    auto result = arr.sigmoid();
    auto host = result.data();
    for (float v : host) {
        EXPECT_FLOAT_EQ(v, 0.5f);
    }
}

TEST_F(NdArrayTest, ActivationTanh) {
    auto arr = cudalern::NdArray<float, 2>::full({2, 2}, 0.0f);
    auto result = arr.tanh();
    auto host = result.data();
    for (float v : host) {
        EXPECT_FLOAT_EQ(v, 0.0f);
    }
}

// -----------------------------------------------------------------------------
// Elementwise multiply for Rank=1 (ensure no conflict with matrix multiply)
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, ElementwiseMulRank1) {
    auto A = cudalern::NdArray<int, 1>::full({3}, 2);
    auto B = cudalern::NdArray<int, 1>::full({3}, 3);
    auto C = A * B;  // should be elementwise, not matrix multiply (rank=1)
    auto host = C.data();
    std::vector<int> expected = {6, 6, 6};
    EXPECT_EQ(host, expected);
}

// -----------------------------------------------------------------------------
// Matrix multiplication
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, Matmul2D) {
    cudalern::NdArray<float, 2> A(std::vector<std::vector<float>>{{1, 2}, {3, 4}});
    auto C = A * A;
    std::vector<float> expected = {7, 10, 15, 22};
    EXPECT_EQ(C.data(), expected);
}

TEST_F(NdArrayTest, MatmulIdentity) {
    cudalern::NdArray<float, 2> A(std::vector<std::vector<float>>{{1, 2}, {3, 4}});
    auto I = cudalern::NdArray<float, 2>::eye(2);
    EXPECT_EQ((A * I).data(), A.data());
}

TEST_F(NdArrayTest, MatmulNonSquare) {
    cudalern::NdArray<float, 2> A(std::vector<std::vector<float>>{{1, 2, 3}, {4, 5, 6}});
    cudalern::NdArray<float, 2> B(
        std::vector<std::vector<float>>{{7, 8}, {9, 10}, {11, 12}});
    auto C = A * B;
    EXPECT_EQ(C.dims(), (std::array<std::size_t, 2>{2, 2}));
    std::vector<float> expected = {58, 64, 139, 154};
    EXPECT_EQ(C.data(), expected);
}

TEST_F(NdArrayTest, MatmulBatched) {
    cudalern::NdArray<float, 3> A(std::vector<std::vector<std::vector<float>>>{
        {{1, 2}, {3, 4}}, {{2, 0}, {0, 2}}});
    auto C = A * A;
    std::vector<float> expected = {7, 10, 15, 22, 4, 0, 0, 4};
    EXPECT_EQ(C.data(), expected);
}

TEST_F(NdArrayTest, MatmulShapeMismatchReturnsEmpty) {
    auto A = cudalern::NdArray<float, 2>::ones({2, 3});
    auto B = cudalern::NdArray<float, 2>::ones({2, 3});
    EXPECT_TRUE((A * B).empty());
}

// -----------------------------------------------------------------------------
// Factories
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, FactoryZerosOnes) {
    EXPECT_EQ((cudalern::NdArray<int, 2>::zeros({2, 2}).data()), std::vector<int>(4, 0));
    EXPECT_EQ((cudalern::NdArray<int, 2>::ones({2, 2}).data()), std::vector<int>(4, 1));
}

TEST_F(NdArrayTest, FactoryFullByteType) {
    // 1-byte types take the memset path
    auto arr = cudalern::NdArray<int8_t, 1>::full({5}, 7);
    EXPECT_EQ(arr.data(), std::vector<int8_t>(5, 7));
}

TEST_F(NdArrayTest, FactoryArange) {
    auto arr = cudalern::NdArray<float, 1>::arange(0, 5);
    std::vector<float> expected = {0, 1, 2, 3, 4};
    EXPECT_EQ(arr.data(), expected);
}

TEST_F(NdArrayTest, FactoryEye) {
    auto arr = cudalern::NdArray<int, 2>::eye(3);
    std::vector<int> expected = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    EXPECT_EQ(arr.data(), expected);
}

TEST_F(NdArrayTest, FactoryRandomUniformInRange) {
    auto arr = cudalern::NdArray<float, 1>::random_uniform({1000}, -2.0f, 3.0f);
    for (float v : arr.data()) {
        EXPECT_GE(v, -2.0f);
        EXPECT_LE(v, 3.0f);
    }
}

TEST_F(NdArrayTest, FactoryFromHost) {
    std::vector<int> host = {1, 2, 3, 4, 5, 6};
    auto arr = cudalern::NdArray<int, 2>::fromHost(host, {2, 3});
    EXPECT_EQ(arr.data(), host);
    EXPECT_EQ(arr(1, 2), 6);
}

TEST_F(NdArrayTest, FactoryFromHostSizeMismatchThrows) {
    std::vector<int> host = {1, 2, 3};
    EXPECT_THROW((cudalern::NdArray<int, 2>::fromHost(host, {2, 2})),
                 std::invalid_argument);
}

TEST_F(NdArrayTest, FactoryPinnedAndManaged) {
    auto pinned = cudalern::NdArray<float, 1>::pinned({8});
    auto managed = cudalern::NdArray<float, 1>::managed({8});
    EXPECT_EQ(pinned.size(), 8u);
    EXPECT_EQ(managed.size(), 8u);

    // kernels must be able to operate on both
    pinned += 1.0f;
    managed += 1.0f;
}

// -----------------------------------------------------------------------------
// Construction, copy and move
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, ConstructFromNestedVectors) {
    std::vector<std::vector<int>> data = {{1, 2, 3}, {4, 5, 6}};
    cudalern::NdArray<int, 2> arr(data);
    EXPECT_EQ(arr.dims(), (std::array<std::size_t, 2>{2, 3}));
    EXPECT_EQ(arr.strides(), (std::array<std::size_t, 2>{3, 1}));
    EXPECT_EQ(arr.data(), (std::vector<int>{1, 2, 3, 4, 5, 6}));
}

TEST_F(NdArrayTest, ConstructRaggedThrows) {
    std::vector<std::vector<int>> ragged = {{1, 2}, {3}};
    EXPECT_THROW((cudalern::NdArray<int, 2>(ragged)), std::invalid_argument);
}

TEST_F(NdArrayTest, CopyIsDeep) {
    auto A = cudalern::NdArray<int, 1>::full({4}, 1);
    auto B = A;
    B += 1;
    EXPECT_EQ(A.data(), std::vector<int>(4, 1));
    EXPECT_EQ(B.data(), std::vector<int>(4, 2));
}

TEST_F(NdArrayTest, MoveLeavesSourceEmpty) {
    auto A = cudalern::NdArray<int, 1>::full({4}, 3);
    auto B = std::move(A);
    EXPECT_TRUE(A.empty());
    EXPECT_EQ(B.data(), std::vector<int>(4, 3));
}

TEST_F(NdArrayTest, ResultOutlivesSource) {
    // device buffers keep their own stream handle, so they free safely
    cudalern::NdArray<int, 1> result;
    {
        auto tmp = cudalern::NdArray<int, 1>::full({4}, 9);
        result = tmp + 1;
    }
    EXPECT_EQ(result.data(), std::vector<int>(4, 10));
}

// -----------------------------------------------------------------------------
// Indexing and views
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, IndexRead) {
    std::vector<std::vector<int>> data = {{1, 2}, {3, 4}};
    cudalern::NdArray<int, 2> arr(data);
    EXPECT_EQ(arr(0, 1), 2);
    EXPECT_EQ(arr.read(1, 0), 3);
    EXPECT_EQ(arr.read(std::array<std::size_t, 2>{1, 1}), 4);
}

TEST_F(NdArrayTest, ViewGetSet) {
    std::vector<std::vector<int>> data = {{1, 2}, {3, 4}};
    cudalern::NdArray<int, 2> arr(data);
    EXPECT_EQ(arr[1][0].get(), 3);

    arr[1][0] = 42;
    EXPECT_EQ(arr(1, 0), 42);
}

TEST_F(NdArrayTest, ArrayFromView) {
    std::vector<std::vector<int>> data = {{1, 2}, {3, 4}};
    cudalern::NdArray<int, 2> arr(data);
    cudalern::NdArray<int, 1> row(arr[1]);
    EXPECT_EQ(row.data(), (std::vector<int>{3, 4}));
}

TEST_F(NdArrayTest, Print) {
    std::vector<std::vector<int>> data = {{1, 2}, {3, 4}};
    cudalern::NdArray<int, 2> arr(data);
    EXPECT_EQ(arr.print(), "[[1, 2], [3, 4]]");
    EXPECT_EQ((cudalern::NdArray<int, 1>().print()), "[]");
}

// -----------------------------------------------------------------------------
// Shape mismatches
// -----------------------------------------------------------------------------

TEST_F(NdArrayTest, ElementwiseShapeMismatchReturnsEmpty) {
    auto A = cudalern::NdArray<int, 2>::ones({2, 2});
    auto B = cudalern::NdArray<int, 2>::ones({4, 1});
    EXPECT_TRUE((A + B).empty());
    EXPECT_TRUE((A == B).empty());
}

TEST_F(NdArrayTest, InplaceShapeMismatchIsNoop) {
    auto A = cudalern::NdArray<int, 2>::ones({2, 2});
    auto B = cudalern::NdArray<int, 2>::ones({4, 1});
    A += B;
    EXPECT_EQ(A.data(), std::vector<int>(4, 1));
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}