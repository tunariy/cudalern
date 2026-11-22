#include <cudalern/device/device.hpp>
#include <cudalern/device/memory.hpp>
#include <cudalern/device/stream.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

using cudalern::allocKind;
using cudalern::memcpyKind;
using cudalern::Stream;

// -----------------------------------------------------------------------------
// Test fixture – initializes CUDA context once for all tests
// -----------------------------------------------------------------------------
class MemoryTest : public ::testing::Test {
  protected:
    static void SetUpTestSuite() { cudalern::internal::InitializeContext(0); }

    // memcpy/memset only print on failure, so check the sticky error state too
    void TearDown() override { EXPECT_EQ(cudaGetLastError(), cudaSuccess); }
};

// -----------------------------------------------------------------------------
// Stream tests
// -----------------------------------------------------------------------------

TEST_F(MemoryTest, StreamDefaultConstruction) {
    Stream stream;
    EXPECT_TRUE(stream.valid());
    EXPECT_NE(stream.get(), nullptr);
    EXPECT_EQ(stream.synchronize(), cudaSuccess);
}

TEST_F(MemoryTest, StreamCopyAndAssignment) {
    Stream s1;
    Stream s2(s1);  // copy constructor
    EXPECT_TRUE(s2.valid());
    EXPECT_EQ(s1.get(), s2.get());  // shared handle, same underlying stream

    Stream s3;
    s3 = s1;  // copy assignment
    EXPECT_TRUE(s3.valid());
    EXPECT_EQ(s1.get(), s3.get());
}

TEST_F(MemoryTest, StreamMoveSemantics) {
    Stream s1;
    cudaStream_t raw = s1.get();

    Stream s2(std::move(s1));
    EXPECT_TRUE(s2.valid());
    EXPECT_EQ(s2.get(), raw);
    EXPECT_FALSE(s1.valid());  // moved-from is invalid

    Stream s3;
    s3 = std::move(s2);
    EXPECT_TRUE(s3.valid());
    EXPECT_EQ(s3.get(), raw);
    EXPECT_FALSE(s2.valid());
}

TEST_F(MemoryTest, StreamTake) {
    Stream stream;
    EXPECT_NE(stream.get(), nullptr);

    cudaStream_t newRaw;
    ASSERT_EQ(cudaStreamCreate(&newRaw), cudaSuccess);
    stream.take(newRaw);  // stream now owns newRaw
    EXPECT_TRUE(stream.valid());
    EXPECT_EQ(stream.get(), newRaw);
}

TEST_F(MemoryTest, StreamReset) {
    Stream stream;
    Stream shared(stream);
    EXPECT_EQ(stream.reset(), cudaSuccess);
    EXPECT_TRUE(stream.valid());
    EXPECT_NE(stream.get(), shared.get());  // reset detaches from the old stream
}

// -----------------------------------------------------------------------------
// allocate / deallocate
// -----------------------------------------------------------------------------

TEST_F(MemoryTest, AllocateDevice) {
    Stream stream;
    int* ptr = cudalern::allocate<int>(100, allocKind::Device, stream);
    ASSERT_NE(ptr, nullptr);

    cudalern::memset(ptr, 0, 100 * sizeof(int), stream);
    EXPECT_EQ(stream.synchronize(), cudaSuccess);

    cudalern::deallocate(ptr, allocKind::Device, stream);
    EXPECT_EQ(stream.synchronize(), cudaSuccess);
}

TEST_F(MemoryTest, AllocateHostMapped) {
    Stream stream;
    const std::size_t n = 100;
    int* ptr = cudalern::allocate<int>(n, allocKind::HostMapped, stream);
    ASSERT_NE(ptr, nullptr);

    // host-mapped memory is directly accessible from the host
    for (std::size_t i = 0; i < n; ++i)
        ptr[i] = static_cast<int>(i);
    for (std::size_t i = 0; i < n; ++i)
        EXPECT_EQ(ptr[i], static_cast<int>(i));

    cudalern::deallocate(ptr, allocKind::HostMapped, stream);
}

TEST_F(MemoryTest, AllocateManaged) {
    Stream stream;
    const std::size_t n = 100;
    float* ptr = cudalern::allocate<float>(n, allocKind::Managed, stream);
    ASSERT_NE(ptr, nullptr);

    for (std::size_t i = 0; i < n; ++i)
        ptr[i] = static_cast<float>(i) * 1.5f;
    EXPECT_EQ(stream.synchronize(), cudaSuccess);
    for (std::size_t i = 0; i < n; ++i)
        EXPECT_FLOAT_EQ(ptr[i], static_cast<float>(i) * 1.5f);

    cudalern::deallocate(ptr, allocKind::Managed, stream);
}

TEST_F(MemoryTest, AllocateTooLargeThrows) {
    Stream stream;
    const std::size_t huge = static_cast<std::size_t>(1) << 62;
    EXPECT_THROW((void)cudalern::allocate<char>(huge, allocKind::Device, stream),
                 std::bad_alloc);
    (void)cudaGetLastError();  // clear the expected error
}

// -----------------------------------------------------------------------------
// memcpy
// -----------------------------------------------------------------------------

TEST_F(MemoryTest, MemcpyHostToDeviceAndBack) {
    const std::size_t n = 1024;
    std::vector<int> hostSrc(n);
    for (std::size_t i = 0; i < n; ++i)
        hostSrc[i] = static_cast<int>(i % 100);

    Stream stream;
    int* dev = cudalern::allocate<int>(n, allocKind::Device, stream);
    ASSERT_NE(dev, nullptr);

    cudalern::memcpy(dev, hostSrc.data(), n, memcpyKind::HostToDevice, stream);

    std::vector<int> hostDst(n);
    cudalern::memcpy(hostDst.data(), dev, n, memcpyKind::DeviceToHost, stream);
    EXPECT_EQ(stream.synchronize(), cudaSuccess);

    EXPECT_EQ(hostSrc, hostDst);
    cudalern::deallocate(dev, allocKind::Device, stream);
}

TEST_F(MemoryTest, MemcpyDeviceToDevice) {
    const std::size_t n = 512;
    Stream stream;
    float* devSrc = cudalern::allocate<float>(n, allocKind::Device, stream);
    float* devDst = cudalern::allocate<float>(n, allocKind::Device, stream);
    ASSERT_NE(devSrc, nullptr);
    ASSERT_NE(devDst, nullptr);

    std::vector<float> hostSrc(n, 3.14f);
    cudalern::memcpy(devSrc, hostSrc.data(), n, memcpyKind::HostToDevice, stream);
    cudalern::memcpy(devDst, devSrc, n, memcpyKind::DeviceToDevice, stream);

    std::vector<float> hostDst(n);
    cudalern::memcpy(hostDst.data(), devDst, n, memcpyKind::DeviceToHost, stream);
    EXPECT_EQ(stream.synchronize(), cudaSuccess);

    for (float v : hostDst)
        EXPECT_FLOAT_EQ(v, 3.14f);

    cudalern::deallocate(devSrc, allocKind::Device, stream);
    cudalern::deallocate(devDst, allocKind::Device, stream);
}

TEST_F(MemoryTest, MemcpyHostToHost) {
    const std::size_t n = 100;
    std::vector<double> src(n, 2.718);
    std::vector<double> dst(n, 0.0);

    Stream stream;
    cudalern::memcpy(dst.data(), src.data(), n, memcpyKind::HostToHost, stream);
    EXPECT_EQ(stream.synchronize(), cudaSuccess);
    EXPECT_EQ(src, dst);
}

TEST_F(MemoryTest, MemcpyZeroSize) {
    Stream stream;
    int* dev = cudalern::allocate<int>(1, allocKind::Device, stream);
    ASSERT_NE(dev, nullptr);

    int hostVal = 42;
    cudalern::memcpy(dev, &hostVal, 0, memcpyKind::HostToDevice, stream);
    EXPECT_EQ(stream.synchronize(), cudaSuccess);

    cudalern::deallocate(dev, allocKind::Device, stream);
}

// -----------------------------------------------------------------------------
// memset (size is in bytes)
// -----------------------------------------------------------------------------

TEST_F(MemoryTest, MemsetDevice) {
    const std::size_t n = 256;
    Stream stream;
    auto* dev = cudalern::allocate<unsigned char>(n, allocKind::Device, stream);
    ASSERT_NE(dev, nullptr);

    const unsigned char pattern = 0xAB;
    cudalern::memset(dev, pattern, n, stream);

    std::vector<unsigned char> host(n);
    cudalern::memcpy(host.data(), dev, n, memcpyKind::DeviceToHost, stream);
    EXPECT_EQ(stream.synchronize(), cudaSuccess);

    for (auto v : host)
        EXPECT_EQ(v, pattern);

    cudalern::deallocate(dev, allocKind::Device, stream);
}

TEST_F(MemoryTest, MemsetZeroCount) {
    Stream stream;
    int* dev = cudalern::allocate<int>(1, allocKind::Device, stream);
    ASSERT_NE(dev, nullptr);

    cudalern::memset(dev, 0, 0, stream);
    EXPECT_EQ(stream.synchronize(), cudaSuccess);

    cudalern::deallocate(dev, allocKind::Device, stream);
}

// -----------------------------------------------------------------------------
// Mixed usage
// -----------------------------------------------------------------------------

TEST_F(MemoryTest, MultipleStreamsAndCopies) {
    const std::size_t n = 1000;
    std::vector<int> hostSrc(n);
    for (std::size_t i = 0; i < n; ++i)
        hostSrc[i] = static_cast<int>(i);

    Stream s1, s2;
    int* dev = cudalern::allocate<int>(n, allocKind::Device, s1);
    ASSERT_NE(dev, nullptr);

    cudalern::memcpy(dev, hostSrc.data(), n, memcpyKind::HostToDevice, s1);
    EXPECT_EQ(s1.synchronize(), cudaSuccess);

    cudalern::memset(dev, 0x00, n * sizeof(int), s2);
    EXPECT_EQ(s2.synchronize(), cudaSuccess);

    std::vector<int> hostDst(n);
    cudalern::memcpy(hostDst.data(), dev, n, memcpyKind::DeviceToHost, s1);
    EXPECT_EQ(s1.synchronize(), cudaSuccess);

    for (int v : hostDst)
        EXPECT_EQ(v, 0);

    cudalern::deallocate(dev, allocKind::Device, s1);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
