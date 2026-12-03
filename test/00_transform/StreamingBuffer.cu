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

// Tests for the streaming objects' two-segment input
// (matx/streaming/stream_detail.h): which reader VisitStreamBuffer passes to
// the transform, that both readers return [head | tail], the head_offset
// overload, and SplitUnitStride1DOp's ALIASED_MEMORY
// capability. The streaming transform tests match either reader, so they
// cannot tell whether the two-segment path was taken.

#include "matx.h"
#include "matx/streaming/stream_detail.h"

#include "gtest/gtest.h"

#include <type_traits>
#include <utility>
#include <vector>

using namespace matx;

namespace {

template <typename Buf>
constexpr bool is_split_v = detail::is_split_unit_stride_input_v<cuda::std::remove_cvref_t<Buf>>;

// Fills head with 0, 1, ... and tail with 100, 101, ...
template <typename HeadT, typename TailT>
void fill(HeadT &head, TailT &tail)
{
  for (index_t i = 0; i < head.Size(0); i++) head(i) = static_cast<float>(i);
  for (index_t i = 0; i < tail.Size(0); i++) tail(i) = static_cast<float>(100 + i);
}

// Checks that buf reads as [head[head_offset:] | tail].
template <typename Buf, typename HeadT, typename TailT>
void expect_buffer(const Buf &buf, const HeadT &head, index_t head_offset, const TailT &tail)
{
  const index_t hn = head.Size(0) - head_offset;
  ASSERT_EQ(buf.Size(0), hn + tail.Size(0));
  for (index_t i = 0; i < hn; i++) {
    EXPECT_EQ(buf(i), head(head_offset + i)) << "i=" << i;
  }
  for (index_t i = 0; i < tail.Size(0); i++) {
    EXPECT_EQ(buf(hn + i), tail(i)) << "i=" << hn + i;
  }
}

} // namespace

TEST(StreamingBuffer, UnitStrideCudaUsesSplitReader)
{
  auto head = make_tensor<float>({5});
  auto tail = make_tensor<float>({7});
  fill(head, tail);
  bool called = false;
  detail::VisitStreamBuffer<cudaExecutor>(head, tail, [&](const auto &buf) {
    called = true;
    EXPECT_TRUE(is_split_v<decltype(buf)>);
    expect_buffer(buf, head, 0, tail);
  });
  EXPECT_TRUE(called);

  // A unit-stride slice is still a unit-stride tensor view.
  auto base = make_tensor<float>({20});
  for (index_t i = 0; i < 20; i++) base(i) = static_cast<float>(200 + i);
  auto tail_slice = slice(base, {3}, {10});
  detail::VisitStreamBuffer<cudaExecutor>(head, tail_slice, [&](const auto &buf) {
    EXPECT_TRUE(is_split_v<decltype(buf)>);
    expect_buffer(buf, head, 0, tail_slice);
  });
}

TEST(StreamingBuffer, StridedSegmentUsesConcat)
{
  auto head = make_tensor<float>({5});
  auto base = make_tensor<float>({14});
  for (index_t i = 0; i < 14; i++) base(i) = static_cast<float>(100 + i);
  auto tail = slice(base, {0}, {14}, {2});
  for (index_t i = 0; i < 5; i++) head(i) = static_cast<float>(i);
  detail::VisitStreamBuffer<cudaExecutor>(head, tail, [&](const auto &buf) {
    EXPECT_FALSE(is_split_v<decltype(buf)>);
    expect_buffer(buf, head, 0, tail);
  });
}

TEST(StreamingBuffer, HostExecutorUsesConcat)
{
  auto head = make_tensor<float>({5});
  auto tail = make_tensor<float>({7});
  fill(head, tail);
  detail::VisitStreamBuffer<SingleThreadedHostExecutor>(head, tail, [&](const auto &buf) {
    EXPECT_FALSE(is_split_v<decltype(buf)>);
    expect_buffer(buf, head, 0, tail);
  });
}

TEST(StreamingBuffer, HeadOffset)
{
  auto head = make_tensor<float>({5});
  auto tail = make_tensor<float>({7});
  fill(head, tail);
  auto base = make_tensor<float>({14});
  for (index_t i = 0; i < 14; i++) base(i) = static_cast<float>(100 + i);
  auto strided_tail = slice(base, {0}, {14}, {2});

  for (index_t off : {index_t(0), index_t(2), index_t(5)}) {
    detail::VisitStreamBuffer<cudaExecutor>(head, off, tail, [&](const auto &buf) {
      EXPECT_TRUE(is_split_v<decltype(buf)>);
      expect_buffer(buf, head, off, tail);
    });
    detail::VisitStreamBuffer<cudaExecutor>(head, off, strided_tail, [&](const auto &buf) {
      EXPECT_FALSE(is_split_v<decltype(buf)>);
      expect_buffer(buf, head, off, strided_tail);
    });
  }
}

// The multi-element evaluation path is never selected (the op reports
// ELEMENTS_PER_THREAD == ONE) but is compiled for every EPT; it must gather the
// same elements a tensor would rather than return zeros. idx is in units of EPT.
TEST(StreamingBuffer, MultiElementEvaluationGathers)
{
  auto head = make_tensor<float>({5});
  auto tail = make_tensor<float>({7});
  fill(head, tail);
  detail::SplitUnitStride1DOp<float> op(head.Data(), 5, tail.Data(), 7);
  using Cap4 = detail::CapabilityParams<detail::ElementsPerThread::FOUR, false>;
  for (index_t v = 0; v < 3; v++) {
    const auto vec = op.template operator()<Cap4>(v);
    for (int k = 0; k < 4; k++) {
      EXPECT_EQ(vec.data[k], op(4 * v + k)) << "v=" << v << " k=" << k;
    }
  }
}

// The split reader indexes Data() as a dense array, so segments whose storage
// is not one (sparse tensors, planar-complex element types) must use concat.
TEST(StreamingBuffer, NonDenseStorageIsIneligible)
{
  using Dense = tensor_t<float, 1>;
  using Planar = tensor_t<matxFp16ComplexPlanar, 1>;
  using Sparse = experimental::sparse_tensor_t<float, index_t, index_t, experimental::SpVec>;
  EXPECT_TRUE((detail::split_stream_buffer_eligible_v<cudaExecutor, Dense, Dense>));
  EXPECT_FALSE((detail::split_stream_buffer_eligible_v<cudaExecutor, Planar, Planar>));
  EXPECT_FALSE((detail::split_stream_buffer_eligible_v<cudaExecutor, Dense, Sparse>));
  EXPECT_FALSE((detail::split_stream_buffer_eligible_v<SingleThreadedHostExecutor, Dense, Dense>));
}

TEST(StreamingBuffer, SplitReaderReportsAliasedMemory)
{
  auto head = make_tensor<float>({5});
  auto tail = make_tensor<float>({7});
  auto other = make_tensor<float>({4});
  detail::SplitUnitStride1DOp<float> op(head.Data(), 5, tail.Data(), 7);

  auto query = [&](float *start, index_t n) {
    detail::AliasedMemoryQueryInput q{false, false, static_cast<void *>(start),
                                      static_cast<void *>(start + n)};
    return op.template get_capability<detail::OperatorCapability::ALIASED_MEMORY>(q);
  };
  EXPECT_TRUE(query(head.Data() + 2, 1));
  EXPECT_TRUE(query(tail.Data(), 7));
  EXPECT_TRUE(query(tail.Data() + 6, 4));  // partial overlap at the end of the tail
  EXPECT_FALSE(query(other.Data(), 4));
  EXPECT_FALSE(query(head.Data() + 5, 1)); // one past the end of the head

  // An empty head (head_offset == head.Size(0)) aliases nothing.
  detail::SplitUnitStride1DOp<float> tail_only(head.Data() + 5, 0, tail.Data(), 7);
  detail::AliasedMemoryQueryInput q{false, false, static_cast<void *>(head.Data()),
                                    static_cast<void *>(head.Data() + 5)};
  EXPECT_FALSE(tail_only.template get_capability<detail::OperatorCapability::ALIASED_MEMORY>(q));
}

// ---------------------------------------------------------------------------
// Batched (rank > 1) buffers: each batch row reads as [head row | tail row].
// ---------------------------------------------------------------------------

namespace {

// Fills head row r with 1000 r + i and tail row r with 1000 r + 100 + i.
template <typename HeadT, typename TailT>
void fill_rows(HeadT &head, TailT &tail)
{
  for (index_t r = 0; r < head.Size(0); r++) {
    for (index_t i = 0; i < head.Size(1); i++) head(r, i) = static_cast<float>(1000 * r + i);
    for (index_t i = 0; i < tail.Size(1); i++) tail(r, i) = static_cast<float>(1000 * r + 100 + i);
  }
}

// Checks that buf(r, :) reads as [head(r, head_offset:) | tail(r, :)] for every row.
template <typename Buf, typename HeadT, typename TailT>
void expect_rows(const Buf &buf, const HeadT &head, index_t head_offset, const TailT &tail)
{
  const index_t hn = head.Size(1) - head_offset;
  ASSERT_EQ(buf.Size(0), head.Size(0));
  ASSERT_EQ(buf.Size(1), hn + tail.Size(1));
  for (index_t r = 0; r < head.Size(0); r++) {
    for (index_t i = 0; i < hn; i++) {
      EXPECT_EQ(buf(r, i), head(r, head_offset + i)) << "r=" << r << " i=" << i;
    }
    for (index_t i = 0; i < tail.Size(1); i++) {
      EXPECT_EQ(buf(r, hn + i), tail(r, i)) << "r=" << r << " i=" << hn + i;
    }
  }
}

} // namespace

// Unit-stride rows on a CUDA executor take the split reader even when the head
// and tail rows sit at different strides (a slice of a wider tensor).
TEST(StreamingBuffer, BatchedUnitStrideCudaUsesSplitReader)
{
  auto head = make_tensor<float>({3, 5});
  auto tail_base = make_tensor<float>({3, 12});
  auto tail = slice(tail_base, {0, 2}, {3, 9}); // rows of 7 at row stride 12
  fill_rows(head, tail);
  for (index_t off : {index_t(0), index_t(2), index_t(5)}) {
    bool called = false;
    detail::VisitStreamBuffer<cudaExecutor>(head, off, tail, [&](const auto &buf) {
      called = true;
      EXPECT_TRUE(is_split_v<decltype(buf)>);
      EXPECT_EQ(cuda::std::remove_cvref_t<decltype(buf)>::Rank(), 2);
      expect_rows(buf, head, off, tail);
    });
    EXPECT_TRUE(called);
  }

  // Rank-3 batches address rows through both batch strides.
  auto head3 = make_tensor<float>({2, 3, 4});
  auto tail3 = make_tensor<float>({2, 3, 6});
  for (index_t a = 0; a < 2; a++) {
    for (index_t b = 0; b < 3; b++) {
      for (index_t i = 0; i < 4; i++) head3(a, b, i) = static_cast<float>(100 * (3 * a + b) + i);
      for (index_t i = 0; i < 6; i++) tail3(a, b, i) = static_cast<float>(100 * (3 * a + b) + 50 + i);
    }
  }
  detail::VisitStreamBuffer<cudaExecutor>(head3, tail3, [&](const auto &buf) {
    EXPECT_TRUE(is_split_v<decltype(buf)>);
    for (index_t a = 0; a < 2; a++) {
      for (index_t b = 0; b < 3; b++) {
        for (index_t i = 0; i < 4; i++) EXPECT_EQ(buf(a, b, i), head3(a, b, i));
        for (index_t i = 0; i < 6; i++) EXPECT_EQ(buf(a, b, 4 + i), tail3(a, b, i));
        // The per-row segment pointers the kernels' range reader uses.
        if constexpr (is_split_v<decltype(buf)>) {
          const index_t row[] = {a, b};
          EXPECT_EQ(buf.split_head_row(row), &head3(a, b, 0));
          EXPECT_EQ(buf.split_tail_row(row), &tail3(a, b, 0));
        }
      }
    }
  });
}

// A non-unit time stride, or a host executor, reads through concat along the
// last dimension.
TEST(StreamingBuffer, BatchedStridedOrHostUsesConcat)
{
  auto head = make_tensor<float>({3, 5});
  auto tail_base = make_tensor<float>({3, 14});
  auto tail = slice(tail_base, {0, 0}, {3, 14}, {1, 2});
  fill_rows(head, tail);
  auto dense_tail = make_tensor<float>({3, 7});
  fill_rows(head, dense_tail);
  for (index_t off : {index_t(0), index_t(3)}) {
    detail::VisitStreamBuffer<cudaExecutor>(head, off, tail, [&](const auto &buf) {
      EXPECT_FALSE(is_split_v<decltype(buf)>);
      expect_rows(buf, head, off, tail);
    });
    detail::VisitStreamBuffer<SingleThreadedHostExecutor>(head, off, dense_tail, [&](const auto &buf) {
      EXPECT_FALSE(is_split_v<decltype(buf)>);
      expect_rows(buf, head, off, dense_tail);
    });
  }
}

// The batched multi-element evaluation path gathers along the time dimension
// (the last index is in units of EPT), like the 1D op.
TEST(StreamingBuffer, BatchedMultiElementEvaluationGathers)
{
  auto head = make_tensor<float>({2, 5});
  auto tail = make_tensor<float>({2, 7});
  fill_rows(head, tail);
  detail::SplitUnitStrideOp<float, 2> op(head.Data(), 5, {head.Stride(0)},
                                         tail.Data(), 7, {tail.Stride(0)}, {2});
  using Cap4 = detail::CapabilityParams<detail::ElementsPerThread::FOUR, false>;
  for (index_t r = 0; r < 2; r++) {
    for (index_t v = 0; v < 3; v++) {
      const auto vec = op.template operator()<Cap4>(r, v);
      for (int k = 0; k < 4; k++) {
        EXPECT_EQ(vec.data[k], op(r, 4 * v + k)) << "r=" << r << " v=" << v << " k=" << k;
      }
    }
  }
}

// A batched op aliases memory anywhere between its first element and the end
// of its last row in either segment.
TEST(StreamingBuffer, BatchedSplitReaderReportsAliasedMemory)
{
  auto head_base = make_tensor<float>({3, 8});
  auto tail = make_tensor<float>({3, 7});
  auto other = make_tensor<float>({4});
  auto head = slice(head_base, {0, 0}, {3, 5}); // rows of 5 at row stride 8
  detail::SplitUnitStrideOp<float, 2> op(head.Data(), 5, {8}, tail.Data(), 7, {7}, {3});

  auto query = [&](float *start, index_t n) {
    detail::AliasedMemoryQueryInput q{false, false, static_cast<void *>(start),
                                      static_cast<void *>(start + n)};
    return op.template get_capability<detail::OperatorCapability::ALIASED_MEMORY>(q);
  };
  EXPECT_TRUE(query(&head_base(2, 4), 1));  // last element of the last head row
  EXPECT_FALSE(query(&head_base(2, 5), 3)); // past the end of the last head row
  EXPECT_TRUE(query(&tail(2, 6), 1));       // last element of the tail
  EXPECT_FALSE(query(other.Data(), 4));
}

// Head and tail rows must pair up: mismatched batch extents throw in every
// build, before fn is called.
TEST(StreamingBuffer, BatchedMismatchedHeadTailThrows)
{
  auto head = make_tensor<float>({3, 5});
  auto tail = make_tensor<float>({4, 7});
  bool called = false;
  EXPECT_THROW(detail::VisitStreamBuffer<cudaExecutor>(head, tail, [&](const auto &) { called = true; }),
               detail::matxException);
  EXPECT_FALSE(called);
}

// The 1D split op carries no batch geometry (two pointers and two lengths, as
// before batching), so unbatched kernels get the same argument they always did.
// Compared against a struct with those members so padding matches for any
// index_t width.
TEST(StreamingBuffer, UnbatchedSplitOpHasNoBatchStorage)
{
  struct TwoSegments {
    const float *head;
    const float *tail;
    index_t head_len;
    index_t tail_len;
  };
  EXPECT_EQ(sizeof(detail::SplitUnitStrideOp<float, 1>), sizeof(TwoSegments));
}

// The split reader addresses batch rows in offset_t. A segment whose rows lie
// beyond that range, possible with an explicit 64-bit-stride descriptor when
// offset_t is 32-bit (MATX_BUILD_32_BIT_STRIDES), is read through concat
// instead. In other builds the same stride fits and the split reader is used.
// The segment is never read, so its stride can exceed its allocation.
TEST(StreamingBuffer, BatchedWideStrideNeedsOffsetRange)
{
  auto head = make_tensor<float>({2, 5});
  auto store = make_tensor<float>({8});
  using WideStrides = tensor_desc_cr_ds_t<index_t, long long, 2>;
  constexpr long long row_stride = 1LL << 32;
  auto tail = make_tensor<float>(
      store.Data(), WideStrides{cuda::std::array<index_t, 2>{2, 4},
                                cuda::std::array<long long, 2>{row_stride, 1}});
  const bool fits = std::in_range<offset_t>(row_stride + 4);
  bool called = false;
  detail::VisitStreamBuffer<cudaExecutor>(head, tail, [&](const auto &buf) {
    called = true;
    EXPECT_EQ(is_split_v<decltype(buf)>, fits);
  });
  EXPECT_TRUE(called);
}

// A segment whose rows are reversed (a negative batch stride) is read through
// concat: the split reader assumes every row starts at or after the first
// element. The values still read correctly.
TEST(StreamingBuffer, BatchedReversedRowsUseConcat)
{
  auto head = make_tensor<float>({3, 5});
  auto store = make_tensor<float>({3, 8});
  for (index_t r = 0; r < 3; r++) {
    for (index_t i = 0; i < 8; i++) store(r, i) = static_cast<float>(1000 * (2 - r) + 100 + i);
    for (index_t i = 0; i < 5; i++) head(r, i) = static_cast<float>(1000 * r + i);
  }
  // Row r of the view is row 2 - r of store, so it holds 1000 r + 100 + i.
  const index_t shape[2] = {3, 8};
  const offset_t strides[2] = {-8, 1};
  auto tail = make_tensor<float>(&store(2, 0), shape, strides);
  for (index_t off : {index_t(0), index_t(2)}) {
    bool called = false;
    detail::VisitStreamBuffer<cudaExecutor>(head, off, tail, [&](const auto &buf) {
      called = true;
      EXPECT_FALSE(is_split_v<decltype(buf)>);
      expect_rows(buf, head, off, tail);
    });
    EXPECT_TRUE(called);
  }
}

// The CUDA launchers count batches from the leading extents, never from
// TotalSize, so the count is right even when the total element count overflows
// index_t: with a 32-bit index_t a [32768, 66046] buffer has 2.16e9 elements.
// Generators need no storage.
TEST(StreamingBuffer, BatchCountUsesLeadingExtents)
{
  EXPECT_EQ(detail::BatchCount(ones<float>({32768, 66046})), 32768);
  EXPECT_EQ(detail::BatchCount(ones<float>({256, 256, 4})), 65536);
  // e.g. [batch..., blocks, channels]
  EXPECT_EQ(detail::BatchCount(ones<float>({4, 5, 6, 7}), /*inner_dims=*/2), 20);
  EXPECT_EQ(detail::BatchCount(ones<float>({9})), 1);
}
