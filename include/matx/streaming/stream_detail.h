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

// Shared internal helpers for the streaming polyphase objects.

#pragma once

#include "matx/core/operator_options.h"
#include "matx/core/type_utils.h"
#include "matx/operators/base_operator.h"
#include "matx/operators/concat.h"
#include "matx/operators/slice.h"

#include <utility>

namespace matx {
namespace detail {

// Output plan for one streaming feed()/flush() call: the number of outputs this
// call owns and the start index of that window in the local output grid.
// Computed from sizes alone (no segment data), so a feed() can validate the
// output buffer BEFORE running the segment operator's lifecycle.
struct StreamSlicePlan {
  index_t lo;
  index_t cnt;
};

// RAII balance for an explicitly-run operator lifecycle. Construction runs the
// operand's PreRun (materializing any operator that stages into a temporary)
// and destruction runs the matching PostRun on every exit path, including
// exceptions. A throw between the two (e.g. from exec.Exec, or a size check)
// therefore neither leaks the temporary nor leaves a half-run lifecycle. Both
// calls are guarded by is_matx_op, so a non-MatX operand is a no-op.
template <typename Op, typename ExecT>
class SegmentLifecycleGuard {
public:
  SegmentLifecycleGuard(const Op &op, ExecT &exec) : op_(op), exec_(exec)
  {
    if constexpr (is_matx_op<Op>()) {
      op_.PreRun(NoShape{}, exec_);
    }
  }

  ~SegmentLifecycleGuard()
  {
    if constexpr (is_matx_op<Op>()) {
      op_.PostRun(NoShape{}, exec_);
    }
  }

  SegmentLifecycleGuard(const SegmentLifecycleGuard &) = delete;
  SegmentLifecycleGuard &operator=(const SegmentLifecycleGuard &) = delete;

private:
  const Op &op_;
  ExecT &exec_;
};

// Batched streams. A streaming object constructed with a batch shape of rank
// BATCH_RANK runs that many independent streams: segments and
// outputs carry the batch dimensions first and time last, and the retained
// history is one [batch..., history] tensor. Every stream shares the filter,
// the segment sizes, and therefore all of the object's scalar state, so a
// single transform launch serves the whole batch.

// Window [start, end) of dimension dim of op, keeping every other dimension
// whole. For a 1D op this is slice(op, {start}, {end}).
template <typename Op>
__MATX_INLINE__ auto SliceDim(const Op &op, int dim, index_t start, index_t end)
{
  constexpr int RANK = Op::Rank();
  cuda::std::array<index_t, RANK> starts{};
  cuda::std::array<index_t, RANK> ends{};
  for (int d = 0; d < RANK; d++) {
    ends[d] = matxEnd;
  }
  starts[dim] = start;
  ends[dim] = end;
  return slice(op, starts, ends);
}

// Window [start, end) of the last (time) dimension, keeping the batch dimensions.
template <typename Op>
__MATX_INLINE__ auto SliceLastDim(const Op &op, index_t start, index_t end)
{
  return SliceDim(op, Op::Rank() - 1, start, end);
}

// Shape [batch_shape..., len].
template <int BATCH_RANK>
cuda::std::array<index_t, BATCH_RANK + 1> StreamBufferShape(
    const cuda::std::array<index_t, BATCH_RANK> &batch_shape, index_t len)
{
  cuda::std::array<index_t, BATCH_RANK + 1> shape{};
  if constexpr (BATCH_RANK > 0) {
    for (int d = 0; d < BATCH_RANK; d++) {
      shape[d] = batch_shape[d];
    }
  }
  shape[BATCH_RANK] = len;
  return shape;
}

// Throws matxInvalidParameter unless every batch extent is positive.
template <int BATCH_RANK>
void ValidateStreamBatchShape([[maybe_unused]] const cuda::std::array<index_t, BATCH_RANK> &batch_shape,
                              [[maybe_unused]] const char *msg)
{
  if constexpr (BATCH_RANK > 0) {
    for (int d = 0; d < BATCH_RANK; d++) {
      if (batch_shape[d] <= 0) {
        MATX_THROW(matxInvalidParameter, msg);
      }
    }
  }
}

// Throws matxInvalidSize unless the leading BATCH_RANK dimensions of op equal
// batch_shape.
template <int BATCH_RANK, typename Op>
void CheckStreamBatchShape([[maybe_unused]] const Op &op,
                           [[maybe_unused]] const cuda::std::array<index_t, BATCH_RANK> &batch_shape,
                           [[maybe_unused]] const char *msg)
{
  if constexpr (BATCH_RANK > 0) {
    for (int d = 0; d < BATCH_RANK; d++) {
      if (op.Size(d) != batch_shape[d]) {
        MATX_THROW(matxInvalidSize, msg);
      }
    }
  }
}

// Batch geometry of a SplitUnitStrideOp (below): per batch dimension, the
// head's and tail's strides and the extent. Strides are offset_t and extents
// index_t, as for tensors. SplitUnitStrideOp inherits SplitBatchGeometry. The
// specialization below for BATCH_RANK = 0 is empty to prevent zero-length array
// members from taking space for 1D kernel arguments.
template <int BATCH_RANK>
struct SplitBatchGeometry {
  cuda::std::array<offset_t, BATCH_RANK> head_strides_; // head's batch strides (elements)
  cuda::std::array<offset_t, BATCH_RANK> tail_strides_; // tail's batch strides (elements)
  cuda::std::array<index_t, BATCH_RANK> batch_sizes_;   // batch extents
};

template <>
struct SplitBatchGeometry<0> {};

// View of two unit-stride segments in separate allocations, head followed by
// tail, read as one signal. The streaming objects use it in place of
// concat(RANK-1, retain, segment) when both are tensors with unit last-dim
// stride: each read is a pointer select and a single load, where ConcatOp
// branches between the operands' accessors. Transforms that recognize it
// (is_split_unit_stride_input_v) keep their raw-pointer fast paths for the
// other operands, and kernels that re-read input in an inner loop can read a
// whole index range from one segment through the segment accessors (see
// detail::WithInputRangeReader). VisitStreamBuffer selects it only for CUDA
// executors (host executors get concat), though operator() also works on the
// host for host-accessible memory. Construct it through VisitStreamBuffer,
// which checks the strides.
//
// RANK > 1 adds leading batch dimensions: every batch row reads as
// [head row | tail row], where the head and tail rows sit at their own batch
// strides (for the streaming objects, rows of the retain buffer and of the fed
// segment). Only the last dimension needs unit stride.
template <typename T, int RANK = 1>
class SplitUnitStrideOp : public BaseOp<SplitUnitStrideOp<T, RANK>>,
                          private SplitBatchGeometry<RANK - 1> {
  static_assert(RANK >= 1, "SplitUnitStrideOp requires rank >= 1");
  static constexpr int BATCH_RANK = RANK - 1;
  using Geometry = SplitBatchGeometry<BATCH_RANK>;

public:
  using value_type = T;
  using matx_split_unit_stride_input = bool;
  using batch_array = cuda::std::array<index_t, BATCH_RANK>;   // batch extents or indices
  using stride_array = cuda::std::array<offset_t, BATCH_RANK>; // batch strides (elements)

  SplitUnitStrideOp(const T *head, index_t head_len, const T *tail, index_t tail_len)
    requires (RANK == 1)
      : head_(head), tail_(tail), head_len_(head_len), tail_len_(tail_len) {}

  // batch_sizes[d] is the extent of batch dimension d; head_strides[d] and
  // tail_strides[d] are the segments' strides (in elements) along it.
  SplitUnitStrideOp(const T *head, index_t head_len, const stride_array &head_strides,
                    const T *tail, index_t tail_len, const stride_array &tail_strides,
                    const batch_array &batch_sizes)
    requires (RANK > 1)
      : Geometry{head_strides, tail_strides, batch_sizes},
        head_(head), tail_(tail), head_len_(head_len), tail_len_(tail_len) {}

  __MATX_INLINE__ std::string str() const
  {
    return RANK == 1 ? "split_unit_stride_1d" : "split_unit_stride_" + std::to_string(RANK) + "d";
  }

  static __MATX_INLINE__ constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() { return RANK; }

  constexpr __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ index_t Size([[maybe_unused]] int dim) const
  {
    if constexpr (RANK == 1) {
      return head_len_ + tail_len_;
    } else {
      return (dim < BATCH_RANK) ? this->batch_sizes_[dim] : head_len_ + tail_len_;
    }
  }

  // Index arithmetic stays in the caller's index type: kernels that pass
  // 32-bit indices have already checked that the whole buffer fits.
  template <typename Idx>
    requires (RANK == 1)
  __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ T operator()(Idx idx) const
  {
    const Idx head_len = static_cast<Idx>(head_len_);
    const T *p = (idx < head_len) ? (head_ + idx) : (tail_ + (idx - head_len));
    return *p;
  }

  // Batched read: batch indices, then the time index. Row offsets are formed in
  // offset_t (see batch_offset), since kernels' 32-bit checks cover only the
  // time dimension; the time index stays in the caller's type, as for the 1D
  // read.
  template <typename... Is>
    requires (RANK > 1 && sizeof...(Is) == RANK)
  __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ T operator()(Is... is) const
  {
    using Idx = cuda::std::tuple_element_t<RANK - 1, cuda::std::tuple<Is...>>;
    const index_t idx_arr[RANK] = {static_cast<index_t>(is)...};
    const Idx idx = static_cast<Idx>(idx_arr[RANK - 1]);
    const Idx head_len = static_cast<Idx>(head_len_);
    const T *p = (idx < head_len) ? (split_head_row(idx_arr) + idx)
                                  : (split_tail_row(idx_arr) + (idx - head_len));
    return *p;
  }

  // Raw segment access that is_split_unit_stride_input_v promises (see
  // detail::WithInputRangeReader). Indices in [0, split_head_len()) read the
  // head; the rest read the tail at idx - split_head_len(). A 1D op's segments
  // are split_head() and split_tail(). A batched op's segments are per batch
  // row: split_head_row(b) and split_tail_row(b), where the first RANK-1
  // entries of b are the row's batch indices (later entries are ignored).
  __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ const T *split_head() const requires (RANK == 1) { return head_; }
  __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ const T *split_tail() const requires (RANK == 1) { return tail_; }
  __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ index_t split_head_len() const { return head_len_; }

  template <typename BatchIdx>
  __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ const T *split_head_row(const BatchIdx &b) const
  {
    return head_ + batch_offset(b, this->head_strides_);
  }

  template <typename BatchIdx>
  __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ const T *split_tail_row(const BatchIdx &b) const
  {
    return tail_ + batch_offset(b, this->tail_strides_);
  }

  // Executor entry point (e.g. when a transform materializes its input).
  // get_capability pins ELEMENTS_PER_THREAD to ONE, but the CUDA executor
  // instantiates its kernel for every EPT and picks one at runtime, so the
  // multi-element form must still compile. It gathers element by element
  // (the time index is in units of EPT, as for tensors) rather than returning
  // zeros.
  template <typename CapType, typename Idx>
    requires (RANK == 1)
  __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ auto operator()(Idx idx) const
  {
    if constexpr (CapType::ept == ElementsPerThread::ONE) {
      return (*this)(idx);
    } else {
      constexpr int N = static_cast<int>(CapType::ept);
      Vector<T, N> v;
      MATX_LOOP_UNROLL
      for (int k = 0; k < N; k++) {
        v.data[k] = (*this)(idx * static_cast<Idx>(N) + static_cast<Idx>(k));
      }
      return v;
    }
  }

  template <typename CapType, typename... Is>
    requires (RANK > 1 && sizeof...(Is) == RANK)
  __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ auto operator()(Is... is) const
  {
    if constexpr (CapType::ept == ElementsPerThread::ONE) {
      return (*this)(is...);
    } else {
      constexpr int N = static_cast<int>(CapType::ept);
      cuda::std::array<index_t, RANK> idx{static_cast<index_t>(is)...};
      const index_t base = idx[RANK - 1] * static_cast<index_t>(N);
      Vector<T, N> v;
      MATX_LOOP_UNROLL
      for (int k = 0; k < N; k++) {
        idx[RANK - 1] = base + static_cast<index_t>(k);
        v.data[k] = cuda::std::apply([this](auto... i) { return (*this)(i...); }, idx);
      }
      return v;
    }
  }

  template <OperatorCapability Cap, typename InType>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability([[maybe_unused]] InType &in) const
  {
    if constexpr (Cap == OperatorCapability::ELEMENTS_PER_THREAD) {
      return cuda::std::array<ElementsPerThread, 2>{ElementsPerThread::ONE, ElementsPerThread::ONE};
    } else if constexpr (Cap == OperatorCapability::ALIASED_MEMORY) {
      static_assert(cuda::std::is_same_v<remove_cvref_t<InType>, detail::AliasedMemoryQueryInput>,
                    "ALIASED_MEMORY capability requires AliasedMemoryQueryInput");
      // Either segment overlapping the queried range [start_ptr, end_ptr)
      // aliases. A batched segment is bounded by its first element and the
      // end of its last row (see segment_span).
      auto overlaps = [&in](const T *p, index_t n, offset_t span) {
        if (n <= 0) {
          return false;
        }
        const void *start = static_cast<const void *>(p);
        const void *end = static_cast<const void *>(p + span);
        return start < in.end_ptr && in.start_ptr < end;
      };
      return overlaps(head_, head_len_, segment_span(head_len_, /*head=*/true)) ||
             overlaps(tail_, tail_len_, segment_span(tail_len_, /*head=*/false));
    } else {
      return capability_attributes<Cap>::default_value;
    }
  }

private:
  // Elements from a segment's first element to the end of its last row, for
  // rows of n elements (batch strides are non-negative); n for a 1D op. A
  // memory offset, so offset_t, which can be wider than index_t.
  __MATX_INLINE__ __MATX_HOST__ offset_t segment_span(index_t n, [[maybe_unused]] bool head) const
  {
    offset_t span = static_cast<offset_t>(n);
    if constexpr (BATCH_RANK > 0) {
      const stride_array &strides = head ? this->head_strides_ : this->tail_strides_;
      for (int d = 0; d < BATCH_RANK; d++) {
        span += static_cast<offset_t>(this->batch_sizes_[d] - 1) * strides[d];
      }
    }
    return span;
  }

  // Element offset of batch row b from a segment's first row. A memory offset,
  // so offset_t: with 32-bit sizes (index_t) and 64-bit offsets, a row can
  // start beyond the index_t range.
  template <typename BatchIdx>
  __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ offset_t batch_offset(
      [[maybe_unused]] const BatchIdx &b, [[maybe_unused]] const stride_array &strides) const
  {
    offset_t off = 0;
    if constexpr (BATCH_RANK > 0) {
      MATX_LOOP_UNROLL
      for (int d = 0; d < BATCH_RANK; d++) {
        off += static_cast<offset_t>(b[d]) * strides[d];
      }
    }
    return off;
  }

  const T *head_;
  const T *tail_;
  index_t head_len_;
  index_t tail_len_;
};

template <typename T>
using SplitUnitStride1DOp = SplitUnitStrideOp<T, 1>;

// Whether VisitStreamBuffer may read [head | tail] through SplitUnitStrideOp
// for these types. The split reader indexes Data() as a dense array, so sparse
// tensors and planar-complex element types (separate real and imaginary
// planes) are excluded. Both segments' last-dim strides are still checked at
// runtime.
template <typename Exec, typename HeadTensor, typename TailOp>
inline constexpr bool split_stream_buffer_eligible_v =
    is_cuda_executor_v<Exec> && is_tensor_view_v<HeadTensor> && is_tensor_view_v<TailOp> &&
    HeadTensor::Rank() >= 1 && HeadTensor::Rank() == TailOp::Rank() &&
    !is_sparse_tensor_v<HeadTensor> && !is_sparse_tensor_v<TailOp> &&
    !is_planar_complex_v<typename HeadTensor::value_type> &&
    !is_planar_complex_v<typename TailOp::value_type>;

// Whether a batched segment's rows can all be addressed from its first element
// in offset_t, as SplitUnitStrideOp does. Its batch strides must be
// non-negative, so every row starts at or after the first element (the split
// op and its aliasing span assume this), and each stride, and the offset of the
// end of the last row, must fit offset_t. A tensor whose descriptor has a wider
// stride type than offset_t (an explicit 64-bit-stride tensor in a
// MATX_BUILD_32_BIT_STRIDES build) or reversed rows can fail this.
template <typename Tensor>
bool SplitRowsFitOffset(const Tensor &t)
{
  constexpr int RANK = Tensor::Rank();
  long long span = static_cast<long long>(t.Size(RANK - 1));
  for (int d = 0; d < RANK - 1; d++) {
    const long long stride = static_cast<long long>(t.Stride(d));
    if (stride < 0 || !std::in_range<offset_t>(stride)) {
      return false;
    }
    span += static_cast<long long>(t.Size(d) - 1) * stride;
  }
  return std::in_range<offset_t>(span);
}

// If [head[..., head_offset:] | tail] can be read through SplitUnitStrideOp (a
// CUDA executor, dense tensor views with unit last-dim stride, and non-negative
// batch strides with rows addressable in offset_t), calls fn with it and
// returns true; otherwise returns false without calling fn.
template <typename Exec, typename HeadTensor, typename TailOp, typename Fn>
bool VisitSplitStreamBuffer([[maybe_unused]] const HeadTensor &head, [[maybe_unused]] index_t head_offset,
                            [[maybe_unused]] const TailOp &tail, [[maybe_unused]] Fn &fn)
{
  if constexpr (split_stream_buffer_eligible_v<Exec, HeadTensor, TailOp>) {
    constexpr int RANK = TailOp::Rank();
    using T = typename TailOp::value_type;
    if (head.Stride(RANK - 1) == 1 && tail.Stride(RANK - 1) == 1) {
      if constexpr (RANK == 1) {
        fn(SplitUnitStrideOp<T, 1>(
            head.Data() + head_offset, head.Size(0) - head_offset, tail.Data(), tail.Size(0)));
      } else {
        for (int d = 0; d < RANK - 1; d++) {
          // Checked in every build: the split op takes its batch extents from
          // the tail, so a shorter head would be read past its last row.
          if (head.Size(d) != tail.Size(d)) {
            MATX_THROW(matxInvalidSize,
                       "VisitStreamBuffer: head and tail batch dimensions must match");
          }
        }
        // Rows the split op cannot address (reversed, or beyond offset_t) are
        // read through concat, which indexes each tensor with its own strides.
        if (!SplitRowsFitOffset(head) || !SplitRowsFitOffset(tail)) {
          return false;
        }
        typename SplitUnitStrideOp<T, RANK>::stride_array head_strides, tail_strides;
        typename SplitUnitStrideOp<T, RANK>::batch_array batch_sizes;
        for (int d = 0; d < RANK - 1; d++) {
          head_strides[d] = static_cast<offset_t>(head.Stride(d));
          tail_strides[d] = static_cast<offset_t>(tail.Stride(d));
          batch_sizes[d] = tail.Size(d);
        }
        fn(SplitUnitStrideOp<T, RANK>(
            head.Data() + head_offset, head.Size(RANK - 1) - head_offset, head_strides,
            tail.Data(), tail.Size(RANK - 1), tail_strides, batch_sizes));
      }
      return true;
    }
  }
  return false;
}

// Calls fn(buf) exactly once, where buf reads as [head | tail] along the last
// dimension: a SplitUnitStrideOp when the executor is CUDA and both segments
// are dense tensor views with unit last-dim stride, otherwise
// concat(RANK-1, head, tail).
template <typename Exec, typename HeadTensor, typename TailOp, typename Fn>
void VisitStreamBuffer(const HeadTensor &head, const TailOp &tail, Fn &&fn)
{
  if (!VisitSplitStreamBuffer<Exec>(head, index_t(0), tail, fn)) {
    fn(concat(TailOp::Rank() - 1, head, tail));
  }
}

// Same, but buf reads as [head[..., head_offset:] | tail]. head must be
// non-empty and head_offset must be in [0, head.Size(RANK-1)]. This is a
// separate overload so callers that never trim the head do not instantiate the
// sliced fallback.
template <typename Exec, typename HeadTensor, typename TailOp, typename Fn>
void VisitStreamBuffer(const HeadTensor &head, index_t head_offset, const TailOp &tail, Fn &&fn)
{
  constexpr int RANK = TailOp::Rank();
  MATX_ASSERT_STR(head_offset >= 0 && head_offset <= head.Size(RANK - 1), matxInvalidParameter,
                  "VisitStreamBuffer: head_offset must be in [0, head.Size(RANK-1)]");
  if (!VisitSplitStreamBuffer<Exec>(head, head_offset, tail, fn)) {
    auto buf = concat(RANK - 1, head, tail);
    fn(SliceLastDim(buf, head_offset, buf.Size(RANK - 1)));
  }
}

}  // namespace detail
}  // namespace matx
