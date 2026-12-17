////////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (c) 2026, NVIDIA Corporation
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
/////////////////////////////////////////////////////////////////////////////////

#include "matx.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <limits>

using namespace matx;

namespace {

void ExpectDim3(const dim3 &actual, unsigned int x, unsigned int y, unsigned int z)
{
  EXPECT_EQ(actual.x, x);
  EXPECT_EQ(actual.y, y);
  EXPECT_EQ(actual.z, z);
}

} // namespace

TEST(GridDimTests, ComputesStandardGridDimsAcrossRanks)
{
  dim3 blocks{};
  dim3 threads{};

  bool stride = detail::get_grid_dims<0>(blocks, threads, cuda::std::array<index_t, 0>{}, 1, 8);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 1, 1, 1);
  ExpectDim3(threads, 1, 1, 1);

  stride = detail::get_grid_dims<1>(blocks, threads, cuda::std::array<index_t, 1>{17}, 2, 8);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 2, 1, 1);
  ExpectDim3(threads, 8, 1, 1);

  stride = detail::get_grid_dims<2>(blocks, threads, cuda::std::array<index_t, 2>{7, 4}, 1, 16);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 1, 2, 1);
  ExpectDim3(threads, 4, 4, 1);

  stride = detail::get_grid_dims<3>(blocks, threads, cuda::std::array<index_t, 3>{5, 1, 1}, 1, 8);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 1, 1, 1);
  ExpectDim3(threads, 1, 1, 8);

  stride = detail::get_grid_dims<4>(blocks, threads, cuda::std::array<index_t, 4>{5, 3, 2, 4}, 1, 64);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 1, 1, 3);
  ExpectDim3(threads, 4, 8, 2);

  stride = detail::get_grid_dims<5>(blocks, threads, cuda::std::array<index_t, 5>{2, 3, 4, 5, 6}, 1, 64);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 12, 1, 1);
  ExpectDim3(threads, 64, 1, 1);
}

TEST(GridDimTests, ClampsStandardGridDimsAtCudaLimits)
{
  dim3 blocks{};
  dim3 threads{};

  bool stride = detail::get_grid_dims<2>(blocks, threads, cuda::std::array<index_t, 2>{70000, 1}, 1, 1);
  EXPECT_TRUE(stride);
  ExpectDim3(blocks, 1, 65535, 1);
  ExpectDim3(threads, 1, 1, 1);

  stride = detail::get_grid_dims<3>(blocks, threads, cuda::std::array<index_t, 3>{70000, 70000, 1}, 1, 1);
  EXPECT_TRUE(stride);
  ExpectDim3(blocks, 1, 65535, 65535);
  ExpectDim3(threads, 1, 1, 1);

  stride = detail::get_grid_dims<3>(blocks, threads, cuda::std::array<index_t, 3>{1000, 1, 1}, 1, 1024);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 1, 1, 16);
  ExpectDim3(threads, 1, 1, 64);

  stride = detail::get_grid_dims<4>(blocks, threads, cuda::std::array<index_t, 4>{70000, 70000, 2, 1}, 1, 1);
  EXPECT_TRUE(stride);
  ExpectDim3(blocks, 1, 65535, 65535);
  ExpectDim3(threads, 1, 1, 1);

  stride = detail::get_grid_dims<4>(blocks, threads, cuda::std::array<index_t, 4>{1000, 1, 1, 1}, 1, 1024);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 1, 1, 16);
  ExpectDim3(threads, 1, 1, 64);
}

TEST(GridDimTests, ComputesBlockGridDimsAcrossRanks)
{
  dim3 blocks{};
  dim3 threads{};

  bool stride = detail::get_grid_dims_block<0>(blocks, threads, cuda::std::array<index_t, 0>{}, 1, 1, 8);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 1, 1, 1);
  ExpectDim3(threads, 1, 1, 1);

  stride = detail::get_grid_dims_block<1>(blocks, threads, cuda::std::array<index_t, 1>{17}, 2, 1, 8);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 1, 1, 1);
  ExpectDim3(threads, 8, 1, 1);

  stride = detail::get_grid_dims_block<1>(blocks, threads, cuda::std::array<index_t, 1>{17}, 2, 1, 128, true);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 1, 1, 1);
  ExpectDim3(threads, 128, 1, 1);

  stride = detail::get_grid_dims_block<2>(blocks, threads, cuda::std::array<index_t, 2>{8, 17}, 2, 4, 8);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 2, 1, 1);
  ExpectDim3(threads, 8, 4, 1);

  stride = detail::get_grid_dims_block<2>(blocks, threads, cuda::std::array<index_t, 2>{8, 17}, 2, 1, 8);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 8, 1, 1);
  ExpectDim3(threads, 8, 1, 1);

  stride = detail::get_grid_dims_block<3>(blocks, threads, cuda::std::array<index_t, 3>{3, 5, 9}, 1, 1, 8);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 5, 3, 1);
  ExpectDim3(threads, 8, 1, 1);

  stride = detail::get_grid_dims_block<4>(blocks, threads, cuda::std::array<index_t, 4>{3, 4, 5, 9}, 1, 1, 8);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 5, 4, 3);
  ExpectDim3(threads, 8, 1, 1);
}

TEST(GridDimTests, ClampsBlockGridDimsAtCudaLimits)
{
  dim3 blocks{};
  dim3 threads{};

  bool stride = detail::get_grid_dims_block<3>(
      blocks, threads, cuda::std::array<index_t, 3>{70000, 140000, 10}, 1, 2, 8);
  EXPECT_TRUE(stride);
  ExpectDim3(blocks, 65535, 65535, 1);
  ExpectDim3(threads, 8, 2, 1);

  stride = detail::get_grid_dims_block<4>(
      blocks, threads, cuda::std::array<index_t, 4>{70000, 70000, 140000, 10}, 1, 2, 8);
  EXPECT_TRUE(stride);
  ExpectDim3(blocks, 65535, 65535, 65535);
  ExpectDim3(threads, 8, 2, 1);
}

TEST(GridDimTests, ComputesBlock2DGridDims)
{
  dim3 blocks{};
  dim3 threads{};

  bool stride = detail::get_grid_dims_block_2d<2>(blocks, threads, cuda::std::array<index_t, 2>{8, 16}, 32);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 1, 1, 1);
  ExpectDim3(threads, 32, 1, 1);

  stride = detail::get_grid_dims_block_2d<3>(blocks, threads, cuda::std::array<index_t, 3>{7, 8, 16}, 64);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 7, 1, 1);
  ExpectDim3(threads, 64, 1, 1);

  stride = detail::get_grid_dims_block_2d<4>(blocks, threads, cuda::std::array<index_t, 4>{3, 5, 8, 16}, 128);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 5, 3, 1);
  ExpectDim3(threads, 128, 1, 1);
}

TEST(GridDimTests, ComputesBlockReduceGridDims)
{
  dim3 blocks{};
  dim3 threads{};

  bool stride = detail::get_grid_dims_block_reduce<2>(
      blocks, threads, cuda::std::array<index_t, 2>{7, 3}, 4, 64);
  EXPECT_FALSE(stride);
  ExpectDim3(blocks, 6, 1, 1);
  ExpectDim3(threads, 64, 4, 1);
}

TEST(GridDimTests, RejectsInvalidBlockGridDims)
{
#ifndef NDEBUG
  auto invalid_groups_per_block = []() {
    dim3 blocks{};
    dim3 threads{};
    detail::get_grid_dims_block<2>(blocks, threads, cuda::std::array<index_t, 2>{7, 17}, 1, 4, 8);
  };
  EXPECT_THROW(invalid_groups_per_block(), matx::detail::matxException);
#endif

  auto oversized_batch_dim = []() {
    dim3 blocks{};
    dim3 threads{};
    detail::get_grid_dims_block_2d<3>(blocks, threads, cuda::std::array<index_t, 3>{70000, 8, 16}, 32);
  };
  EXPECT_THROW(oversized_batch_dim(), matx::detail::matxException);

#ifndef MATX_INDEX_32_BIT
  // A 32-bit index_t cannot represent more than INT_MAX outputs, so this
  // overflow path is only reachable with 64-bit sizes.
  auto oversized_block_reduce_grid = []() {
    dim3 blocks{};
    dim3 threads{};
    constexpr index_t too_many_outputs = static_cast<index_t>(2147483647) + 1;
    detail::get_grid_dims_block_reduce<1>(
        blocks, threads, cuda::std::array<index_t, 1>{too_many_outputs}, 1, 1);
  };
  EXPECT_THROW(oversized_block_reduce_grid(), matx::detail::matxException);
#endif
}

TEST(GridDimTests, StandardGridCountsVectorElementsAcrossRanks)
{
  const auto check = []<size_t Rank>(const cuda::std::array<index_t, Rank> &sizes,
                                    index_t ept) {
    dim3 blocks{}, threads{};
    detail::get_grid_dims<static_cast<int>(Rank)>(blocks, threads, sizes, ept, 256);
    const index_t elements_per_block = static_cast<index_t>(threads.x) * ept;
    // Cover the complete last dimension without launching any empty x blocks.
    EXPECT_GE(static_cast<index_t>(blocks.x) * elements_per_block, sizes[Rank - 1]);
    EXPECT_LT(static_cast<index_t>(blocks.x - 1) * elements_per_block, sizes[Rank - 1]);
    EXPECT_LE(static_cast<index_t>(threads.x) * threads.y * threads.z, 256);
    EXPECT_LE(threads.z, 64u);
    // Fill x using vector groups, then use the remaining threads for batching.
    if (threads.x > 1) {
      EXPECT_LT(static_cast<index_t>(threads.x / 2) * ept, sizes[Rank - 1]);
    }
  };
  for (index_t ept : {1, 2, 4, 8, 16, 32}) {
    for (index_t length : {1, 7, 32, 257, 1028, 4096}) {
      SCOPED_TRACE(::testing::Message() << "EPT=" << ept << " length=" << length);
      check(cuda::std::array<index_t, 1>{length}, ept);
      check(cuda::std::array<index_t, 2>{7, length}, ept);
      check(cuda::std::array<index_t, 3>{5, 7, length}, ept);
      check(cuda::std::array<index_t, 4>{3, 5, 7, length}, ept);
    }
  }
}

TEST(GridDimTests, RoundsLargeLastDimensionsWithoutSignedOverflow)
{
  // Host-only arithmetic: no allocation or kernel launch is needed, even for
  // dimensions near INT32_MAX. Run with MATX_INDEX_32_BIT to exercise overflow.
  constexpr index_t max_32_bit_size = std::numeric_limits<int32_t>::max();
  for (index_t length : {max_32_bit_size - 255, max_32_bit_size - 127, max_32_bit_size}) {
    for (index_t ept : {1, 2, 4, 8, 16, 32}) {
      SCOPED_TRACE(::testing::Message() << "length=" << length << " EPT=" << ept);
      const int64_t span = static_cast<int64_t>(ept) * 256;
      const auto expected_blocks = static_cast<unsigned int>(
          (static_cast<int64_t>(length) + span - 1) / span);
      dim3 blocks{}, threads{};
      EXPECT_FALSE(detail::get_grid_dims<3>(
          blocks, threads, cuda::std::array<index_t, 3>{1, 1, length}, ept, 256));
      ExpectDim3(blocks, expected_blocks, 1, 1);
      ExpectDim3(threads, 256, 1, 1);
      EXPECT_FALSE(detail::get_grid_dims<4>(
          blocks, threads, cuda::std::array<index_t, 4>{1, 1, 1, length}, ept, 256));
      ExpectDim3(blocks, expected_blocks, 1, 1);
      ExpectDim3(threads, 256, 1, 1);
    }
  }
}

TEST(GridDimTests, VectorizedRankThreeAndFourGridsClampBatchDimensions)
{
  dim3 blocks{}, threads{};
  EXPECT_TRUE(detail::get_grid_dims<3>(
      blocks, threads, cuda::std::array<index_t, 3>{70000, 70000, 16}, 4, 1));
  ExpectDim3(blocks, 4, 65535, 65535);
  EXPECT_TRUE(detail::get_grid_dims<4>(
      blocks, threads, cuda::std::array<index_t, 4>{70000, 35000, 2, 16}, 4, 1));
  ExpectDim3(blocks, 4, 65535, 65535);
}

namespace {

template <size_t Rank>
void CheckVectorizedGridAssignment(const cuda::std::array<index_t, Rank> &shape,
                                    int max_threads)
{
  index_t count = 1;
  for (auto size : shape) count *= size;
  auto input = make_tensor<float>(shape);
  auto output = make_tensor<float>(shape);
  for (index_t i = 0; i < count; ++i) {
    input.Data()[i] = static_cast<float>(i % 1009);
    output.Data()[i] = -1.0f;
  }
  auto assignment = (output = input + input);
  dim3 blocks{}, threads{};
  const bool stride = detail::get_grid_dims<static_cast<int>(Rank)>(
      blocks, threads, shape, 4, max_threads);
  using Cap = detail::CapabilityParams<detail::ElementsPerThread::FOUR, false, true>;
  if constexpr (Rank == 3) {
    if (stride) {
      detail::matxOpT3StrideKernel<Cap><<<blocks, threads>>>(assignment, shape[0], shape[1], shape[2]);
    } else {
      detail::matxOpT3Kernel<Cap><<<blocks, threads>>>(assignment, shape[0], shape[1], shape[2]);
    }
  } else {
    static_assert(Rank == 4);
    if (stride) {
      detail::matxOpT4StrideKernel<Cap><<<blocks, threads>>>(assignment, shape[0], shape[1], shape[2], shape[3]);
    } else {
      detail::matxOpT4Kernel<Cap><<<blocks, threads>>>(assignment, shape[0], shape[1], shape[2], shape[3]);
    }
  }
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  index_t errors = 0;
  for (index_t i = 0; i < count; ++i) {
    if (output.Data()[i] != 2.0f * input.Data()[i]) ++errors;
  }
  EXPECT_EQ(errors, 0);
}

} // namespace

TEST(GridDimTests, VectorizedAssignmentsCoverPartialBlocksAndGridStrideBatches)
{
  CheckVectorizedGridAssignment(cuda::std::array<index_t, 3>{2, 3, 1028}, 256);
  CheckVectorizedGridAssignment(cuda::std::array<index_t, 4>{2, 3, 5, 1028}, 256);
  // A one-thread block exercises y/z clamping with small allocations.
  CheckVectorizedGridAssignment(cuda::std::array<index_t, 3>{2, 65536, 4}, 1);
  CheckVectorizedGridAssignment(cuda::std::array<index_t, 3>{65536, 1, 4}, 1);
  CheckVectorizedGridAssignment(cuda::std::array<index_t, 4>{2, 257, 256, 4}, 1);
  CheckVectorizedGridAssignment(cuda::std::array<index_t, 4>{65536, 1, 1, 4}, 1);
}
