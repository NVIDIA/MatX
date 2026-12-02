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

// Streaming object for the 1D polyphase resampler. Feed samples in segments and
// obtain outputs equivalent to a single one-shot resample_poly over the
// concatenated stream.
//
// Streaming is implemented as a pure wrapper over the existing one-shot
// implementation. The only state is the retained history; its length is
// chosen after each segment so that the concatenated [retain | new] buffer
// starts at a global sample index that is a multiple of down_reduced = down /
// gcd(up, down). That start alignment makes the local output grid a
// subset of the global output grid; each output's filter phase then matches
// automatically.
//
// Batching. An object built with a batch shape runs that many independent
// streams with a shared filter: segments are [batch..., n], outputs
// [batch..., count], and the retained history is one [batch..., history]
// tensor. All streams see the same segment sizes, so the retain length and
// output window are shared scalars, and each feed()/flush() is one batched
// resample_poly launch rather than one per stream.
//
// Reproducibility note. The streamed outputs match a single one-shot
// resample_poly to floating-point tolerance, but are not guaranteed
// bit-for-bit identical. resample_poly selects its kernel from the output
// length and that kernel selection can differ between a streaming run and
// a one-shot run over the full input. If exact reproducibility is ever required,
// the kernel selection can be forced to always choose the same kernel. Feel free
// to file an issue with the MatX project if this need arises. This only impacts
// reproducibility between a streaming run and a one-shot run over the full input;
// repeating two streaming runs with the same input sizes will yield the same
// kernel selection heuristics.

#pragma once

#include "matx/core/make_tensor.h"
#include "matx/core/tensor.h"
#include "matx/core/type_utils.h"
#include "matx/executors/cuda.h"
#include "matx/generators/zeros.h"
#include "matx/operators/concat.h"
#include "matx/operators/resample_poly.h"
#include "matx/operators/slice.h"
#include "matx/streaming/stream_detail.h"

#include <numeric>

namespace matx {

/**
 * @brief Construction-time parameters for a streaming polyphase resampler
 * object.
 *
 * Aggregate with designated-initializer support, e.g.
 * `make_resample_poly_stream<float>(h, {.up = 3, .down = 2}, exec)`. A params
 * struct is used so future options can be added without changing call sites.
 */
struct ResamplePolyStreamParams {
  index_t up = 1;   ///< Upsample factor (must be positive)
  index_t down = 1; ///< Downsample factor (must be positive)
};

/**
 * @brief Streaming polyphase resampler object; construct via
 * make_resample_poly_stream().
 *
 * Resamples an arbitrarily long signal delivered in segments of any (possibly
 * varying) size. The only stream state is a small retained-history buffer; no
 * allocation scales with the segment size. All work runs asynchronously on the
 * executor bound at construction. An object serves one stream (or, when
 * batched, one batch of streams) at a time and is not thread-safe.
 *
 * @tparam BATCH_RANK Number of leading batch dimensions (0 for a single
 *   stream). A batched object resamples every stream of its batch shape with
 *   a shared filter: segments are [batch..., n] and outputs [batch..., count].
 */
template <typename InType, typename FilterOp, typename Exec, int BATCH_RANK = 0>
class ResamplePolyStream {
  static_assert(BATCH_RANK >= 0, "ResamplePolyStream: BATCH_RANK must be non-negative");
  // Rank of segments, outputs, and the retain buffer: batch dims, then time.
  static constexpr int RANK = BATCH_RANK + 1;

public:
  /// Shape of the batch dimensions (empty for an unbatched stream)
  using batch_shape_type = cuda::std::array<index_t, BATCH_RANK>;

  // An unbatched stream needs no batch shape; a batched one must be given its
  // shape, so omitting it is a compile error rather than an empty batch.
  ResamplePolyStream(const FilterOp &filter,
                           const ResamplePolyStreamParams &params,
                           Exec exec)
    requires (BATCH_RANK == 0)
      : ResamplePolyStream(filter, params, exec, batch_shape_type{}) {}

  ResamplePolyStream(const FilterOp &filter,
                           const ResamplePolyStreamParams &params,
                           Exec exec,
                           const batch_shape_type &batch_shape)
      : exec_(exec), batch_shape_(batch_shape)
  {
    static_assert(is_cuda_executor_v<Exec> || is_host_executor_v<Exec>,
        "ResamplePolyStream supports CUDA and host executors");
    static_assert(FilterOp::Rank() == 1, "ResamplePolyStream supports 1D filters");
    detail::ValidateStreamBatchShape<BATCH_RANK>(batch_shape_,
        "ResamplePolyStream: each batch extent must be positive");
    if (params.up <= 0 || params.down <= 0) {
      MATX_THROW(matxInvalidParameter,
          "ResamplePolyStream: up and down must be positive");
    }
    L_ = filter.Size(FilterOp::Rank() - 1);
    if (L_ < 1) {
      MATX_THROW(matxInvalidParameter,
          "ResamplePolyStream: filter length must be >= 1");
    }
    // Only the gcd-reduced factors are stored
    const index_t g = std::gcd(params.up, params.down);
    ur_ = params.up / g;
    dr_ = params.down / g;
    // up == down (after reduction): resample_poly copies its input and ignores
    // the filter, so each feed() passes its segment straight through. No
    // history is retained, flush() emits nothing, and the filter is never read,
    // so neither the retain buffer nor a filter copy is allocated.
    if (identity()) {
      H_ = 0;
      history_len_ = 0;
      reset();
      return;
    }
    // Filter footprint in input samples: floor((L-1)/ur). This rounds down to
    // 0 when L <= ur, but the streaming frame still needs one retained sample:
    // outputs positioned between the previous run's last sample and this run's
    // first sample belong to this feed (their windows reach forward to the new
    // sample), and a buffer that starts at the new sample cannot emit output
    // positions before its start. One sample suffices since half < ur here.
    H_ = cuda::std::max((L_ - 1) / ur_, index_t(1));
    // Max retain length: the retain update adds at most nonneg_mod(...) <= dr-1
    // to H. This is also the per-half capacity of the double-buffered retain,
    // so the allocation is exactly 2 * history_len(). One allocation, but the
    // retention is double-buffered and ping-pongs between two halves of the buffer.
    history_len_ = H_ + dr_ - 1;
    // Batched streams get one retain row each: [batch..., 2 * history_len()].
    const auto retain_shape = detail::StreamBufferShape<BATCH_RANK>(batch_shape_, 2 * history_len_);
    if constexpr (is_cuda_executor_v<Exec>) {
      make_tensor(retain_buf_, retain_shape, MATX_ASYNC_DEVICE_MEMORY, exec_.getStream());
      make_tensor(filter_, {L_}, MATX_ASYNC_DEVICE_MEMORY, exec_.getStream());
    } else {
      make_tensor(retain_buf_, retain_shape, MATX_HOST_MALLOC_MEMORY);
      make_tensor(filter_, {L_}, MATX_HOST_MALLOC_MEMORY);
    }
    // Materialize the filter once. The assignment runs the full operator
    // lifecycle, so any filter operator (including transform expressions) is
    // evaluated here, and the object owns the result for its lifetime.
    (filter_ = filter).run(exec_);
    reset();
    // Synchronize to ensure full filter ownership before return
    exec_.sync();
  }

  /// Streaming objects are not copyable: a copy would share the retained
  /// history buffer while tracking its state independently, corrupting both
  /// streams. Move construction/assignment transfers ownership and is allowed.
  ResamplePolyStream(const ResamplePolyStream &) = delete;
  /// @copydoc ResamplePolyStream(const ResamplePolyStream &)
  ResamplePolyStream &operator=(const ResamplePolyStream &) = delete;
  /// Move-construct, transferring ownership of the stream state.
  ResamplePolyStream(ResamplePolyStream &&) = default;
  /// Move-assign, transferring ownership of the stream state.
  ResamplePolyStream &operator=(ResamplePolyStream &&) = default;

  /**
   * @brief Maximum number of trailing input samples retained between calls.
   *
   * Informational; the caller does not size anything with it. feed()
   * concatenates the retained history internally. 0 when up == down (after
   * reducing by their gcd), since then no history is retained.
   *
   * @return Maximum retained history length in samples
   */
  index_t history_len() const { return history_len_; }

  /**
   * @brief Upper bound on the outputs a single feed() or flush() call can
   * produce.
   *
   * Size one reusable output buffer with max_output(largest segment size); it is
   * then large enough for every feed() of up to that many samples and for
   * flush().
   *
   * @param new_len Largest segment size that will be passed to feed()
   * @return Maximum outputs a single call may produce
   */
  index_t max_output(index_t new_len) const
  {
    const index_t worst_buf = new_len + history_len_;
    return (worst_buf * ur_ + dr_ - 1) / dr_;
  }

  /**
   * @brief Shape of the batch dimensions given at construction.
   *
   * Empty for an unbatched stream. Segments passed to feed() and outputs passed
   * to feed()/flush() carry these leading dimensions.
   *
   * @return Batch shape
   */
  const batch_shape_type &batch_shape() const { return batch_shape_; }

  /**
   * @brief Restart the stream for a new input signal.
   *
   * Drops all retained history and clears the end-of-stream state set by
   * flush(). A batched object restarts every stream of its batch.
   */
  void reset()
  {
    if (!identity()) {
      (retain_buf_ = zeros<InType>(retain_buf_.Shape())).run(exec_);
    }
    retain_len_ = 0;
    retain_buf_ind_ = 0;
    flushed_ = false;
  }

  /**
   * @brief Feed a segment of new samples and receive the number of outputs it
   * produces.
   *
   * Emits every not-yet-emitted output whose input samples have fully arrived;
   * the per-call count varies with the resampling ratio and segment size (it can
   * be zero). When up == down (after reducing by their gcd), resample_poly is a
   * copy of its input, so each call writes the segment unchanged and returns its
   * length. Outputs are written to the front of `out`'s last dimension, and the
   * return value is the number written. Consume the produced region,
   * `slice(out, {0}, {count})`, before reusing `out`. For a batched object with
   * a batch of B streams, the produced region is `slice(out, {0, 0}, {B, count})`.
   *
   * Runs asynchronously on the object's executor. Throws matxInvalidParameter
   * if called after flush(). Use reset() to start a new stream.
   *
   * @tparam InOp Input operator type (deduced)
   * @tparam OutTensor Output tensor type (deduced)
   * @param new_samples New signal samples (non-empty), 1D or, for a batched
   *   object, [batch..., n] with the construction batch shape. Any MatX
   *   operator is accepted and its lifecycle is run each call. A
   *   transform-valued segment (e.g. ifft(...)) therefore works but allocates
   *   and evaluates a per-call temporary; for hot streaming loops prefer a
   *   directly-evaluable segment (a tensor, view, or generator) or materialize
   *   once and reuse.
   * @param out Output buffer with last-dim size >= max_output(input_segment_size)
   *   and, for a batched object, the construction batch shape; throws
   *   matxInvalidSize if smaller than the produced count or if its batch shape
   *   differs
   * @return Number of outputs written to the front of `out`, which may be 0.
   *   A zero-length slice is not valid, so slice out the produced region only
   *   when count > 0.
   */
  template <typename InOp, typename OutTensor>
  index_t feed(const InOp &new_samples, OutTensor &out)
  {
    static_assert(InOp::Rank() == RANK,
        "ResamplePolyStream::feed expects a 1D segment, or [batch..., n] for a batched stream");
    static_assert(cuda::std::is_same_v<typename InOp::value_type, InType>,
        "ResamplePolyStream::feed: input operator value_type must match the stream's "
        "InType (wrap the input in an explicit cast operator to convert)");
    static_assert(OutTensor::Rank() == RANK,
        "ResamplePolyStream::feed expects 1D output, or [batch..., count] for a batched stream");
    static_assert(is_tensor_v<OutTensor>,
        "ResamplePolyStream::feed: output must be a tensor or tensor view (writable, "
        "storage-backed); a transform or expression operator cannot be an output");
    if (flushed_) {
      MATX_THROW(matxInvalidParameter,
          "ResamplePolyStream::feed: stream already flushed; call reset() first");
    }
    detail::CheckStreamBatchShape<BATCH_RANK>(new_samples, batch_shape_,
        "ResamplePolyStream::feed: segment batch dimensions must match the stream's batch shape");
    detail::CheckStreamBatchShape<BATCH_RANK>(out, batch_shape_,
        "ResamplePolyStream::feed: output batch dimensions must match the stream's batch shape");
    const index_t nl = new_samples.Size(RANK - 1);
    MATX_ASSERT_STR(nl > 0, matxInvalidSize, "ResamplePolyStream::feed: empty segment");

    if (identity()) {
      // up == down: resample_poly copies its input, so every sample is an
      // output as soon as it arrives. Copy via exec_.Exec, not run(), so the
      // guard owns the segment's lifecycle (as below).
      if (out.Size(RANK - 1) < nl) {
        MATX_THROW(matxInvalidSize,
            "ResamplePolyStream: output buffer smaller than the produced count");
      }
      detail::SegmentLifecycleGuard<InOp, Exec> segment_guard(new_samples, exec_);
      auto copy = (detail::SliceLastDim(out, 0, nl) = new_samples);
      exec_.Exec(copy);
      return nl;
    }

    const index_t buf_len = retain_len_ + nl;
    const index_t retain_len_next = cuda::std::min(
        H_ + nonneg_mod(retain_len_ + nl - H_, dr_), buf_len);
    // New retain is written into the other ping-pong half (disjoint from the
    // half the concat buffer reads), so no aliasing.
    const index_t nxt = (1 - retain_buf_ind_) * history_len_;
    auto next_retain = detail::SliceLastDim(retain_buf_, nxt, nxt + retain_len_next);

    // Validate the output before running the segment's lifecycle. The count
    // depends only on sizes, not segment data, so an undersized buffer throws
    // here -- before any segment temporary is allocated or filled.
    const auto plan = resample_plan(buf_len, /*is_flush=*/false, nl);
    if (out.Size(RANK - 1) < plan.cnt) {
      MATX_THROW(matxInvalidSize,
          "ResamplePolyStream: output buffer smaller than the produced count");
    }

    // Materialize the segment for the two reads below (the internal resample and
    // the retain-buffer update). The guard runs PreRun now and the matching
    // PostRun on every exit -- including an exception from exec_.Exec -- so the
    // lifecycle stays balanced and any temporary is freed. A directly-evaluable
    // segment (tensor, slice, generator) has a no-op lifecycle. The retain update
    // uses exec_.Exec (not run()) so it does not re-enter the segment's lifecycle.
    detail::SegmentLifecycleGuard<InOp, Exec> segment_guard(new_samples, exec_);

    if (retain_len_ == 0) {
      if (plan.cnt > 0) { resample_fir(new_samples, plan.lo, plan.cnt, out); }
      auto new_tail = detail::SliceLastDim(new_samples, nl - retain_len_next, nl);
      auto retain_copy = (next_retain = new_tail);
      exec_.Exec(retain_copy);
    } else {
      auto retain = cur_retain();
      if (plan.cnt > 0) {
        detail::VisitStreamBuffer<Exec>(retain, new_samples,
            [&](const auto &in) { resample_fir(in, plan.lo, plan.cnt, out); });
      }
      auto buf = concat(RANK - 1, retain, new_samples);
      auto buf_tail = detail::SliceLastDim(buf, buf_len - retain_len_next, buf_len);
      auto retain_copy = (next_retain = buf_tail);
      exec_.Exec(retain_copy);
    }

    retain_buf_ind_ = 1 - retain_buf_ind_;
    retain_len_ = retain_len_next;
    return plan.cnt;
  }

  /**
   * @brief Emit the end-of-stream trailing outputs.
   *
   * Produces the remaining outputs whose filter windows extend past the last
   * input sample (computed with implicit zero padding on the right), matching
   * the trailing outputs of the one-shot resample_poly. The first call emits
   * the trailing outputs and ends the stream. Subsequent calls return 0, and
   * feed() throws until reset() starts a new stream. A flush() that throws (for
   * example, an undersized output buffer) does not end the stream and can be
   * retried. Runs asynchronously on the object's executor. A batched object
   * flushes every stream of its batch.
   *
   * @tparam OutTensor Output tensor type (deduced)
   * @param out Output buffer with last-dim size >= max_output(input_segment_size)
   *   and, for a batched object, the construction batch shape; throws
   *   matxInvalidSize if smaller than the produced count or if its batch shape
   *   differs
   * @return Number of outputs written to the front of `out`, which may be 0.
   *   A zero-length slice is not valid, so slice out the produced region (as
   *   for feed()) only when count > 0.
   */
  template <typename OutTensor>
  index_t flush(OutTensor &out)
  {
    static_assert(OutTensor::Rank() == RANK,
        "ResamplePolyStream::flush expects 1D output, or [batch..., count] for a batched stream");
    static_assert(is_tensor_v<OutTensor>,
        "ResamplePolyStream::flush: output must be a tensor or tensor view (writable, "
        "storage-backed); a transform or expression operator cannot be an output");
    detail::CheckStreamBatchShape<BATCH_RANK>(out, batch_shape_,
        "ResamplePolyStream::flush: output batch dimensions must match the stream's batch shape");
    if (flushed_ || retain_len_ == 0) {
      flushed_ = true;
      return index_t(0);
    }
    // flush() reads the retain buffer (a tensor), not an operator segment, so
    // there is no segment lifecycle to run here. Validate before committing
    // end-of-stream so a failed flush() (e.g. an undersized buffer) can be
    // retried.
    const auto plan = resample_plan(retain_len_, /*is_flush=*/true, 0);
    if (out.Size(RANK - 1) < plan.cnt) {
      MATX_THROW(matxInvalidSize,
          "ResamplePolyStream: output buffer smaller than the produced count");
    }
    if (plan.cnt > 0) { resample_fir(cur_retain(), plan.lo, plan.cnt, out); }
    flushed_ = true;
    return plan.cnt;
  }

private:
  // up == down after gcd reduction: feed() passes segments straight through.
  bool identity() const { return ur_ == 1 && dr_ == 1; }

  // Non-negative modulo: result in [0, m) for any integer a (including negative a).
  // C++ truncated modulo reduces the magnitude, so a single +m correction suffices.
  static constexpr index_t nonneg_mod(index_t a, index_t m)
  {
    const index_t r = a % m;
    return (r < 0) ? (r + m) : r;
  }

  // View of the active retain half (of every batch row):
  // [retain_buf_ind_*history_len_, retain_buf_ind_*history_len_ + retain_len_).
  auto cur_retain() const
  {
    const index_t base = retain_buf_ind_ * history_len_;
    return detail::SliceLastDim(retain_buf_, base, base + retain_len_);
  }

  // Compute the output window this call owns (start index lo and count cnt)
  detail::StreamSlicePlan resample_plan(index_t buf_len, bool is_flush,
                                        index_t nl) const
  {
    // ceil(buf_len*up/down); equals the raw-ratio value, so it matches the
    // one-shot output-length convention.
    const index_t Mloc = (buf_len * ur_ + dr_ - 1) / dr_;
    // Filter centering, (L-1)/2 (named to avoid shadowing the CUDA fp16
    // `half` type under -Wshadow).
    const index_t half_len = (L_ - 1) / 2;
    const index_t lo_num = retain_len_ * ur_ - 1 - half_len;
    // lo = # outputs already emitted (footprint newest inside the retain)
    const index_t lo = (lo_num < 0) ? index_t(0) : (lo_num / dr_ + 1);

    // hi = last output to emit (interior: newest input in the new segment;
    //      flush: through the local end, i.e. the trailing padded outputs)
    index_t hi;
    if (is_flush) {
      hi = Mloc - 1;
    } else {
      const index_t hi_num = (retain_len_ + nl) * ur_ - 1 - half_len;
      hi = (hi_num < 0) ? index_t(-1) : (hi_num / dr_);
      if (hi > Mloc - 1) { hi = Mloc - 1; }
    }

    const index_t cnt = (hi >= lo) ? (hi - lo + 1) : index_t(0);
    return {lo, cnt};
  }

  // Run one-shot resample_poly over `buf`, writing outputs [lo, lo+cnt) of the
  // full grid into the first cnt elements of `out` (of each batch row: the
  // resampler batches over the leading dimensions). `out` must already be
  // validated to hold cnt (see resample_plan); cnt must be > 0. Not used for
  // up == down, which feed() passes straight through.
  template <typename BufOp, typename OutTensor>
  void resample_fir(const BufOp &buf, index_t lo, index_t cnt, OutTensor &out)
  {
    auto os = detail::SliceLastDim(out, 0, cnt);
    if constexpr (is_cuda_executor_v<Exec>) {
      detail::matxResamplePoly1DInternal(os, buf, filter_, ur_, dr_, exec_.getStream(), lo);
    } else {
      detail::matxResamplePoly1DInternal(os, buf, filter_, ur_, dr_, exec_, lo);
    }
  }

  // Materialized copy of the filter (owned; see the constructor).
  matx::tensor_t<typename FilterOp::value_type, 1> filter_;
  Exec exec_;
  index_t L_;
  index_t ur_, dr_;       // reduced factors (up/gcd, down/gcd) for phase math
  index_t H_;             // history = floor((L-1)/ur)
  index_t history_len_;   // max retain length == per-half retain capacity
  batch_shape_type batch_shape_; // leading dims of segments, outputs, and the retain
  // One alloc, two ping-pong halves along the last dim (one row per batch stream)
  matx::tensor_t<InType, RANK> retain_buf_;
  index_t retain_len_ = 0; // current retained length (encodes phase alignment)
  int retain_buf_ind_ = 0; // active ping-pong half of retain_buf_ (0 or 1)
  bool flushed_ = false;   // end-of-stream reached; cleared by reset()
};

/**
 * @brief Create a streaming polyphase resampler object.
 *
 * The object resamples an arbitrarily long signal by `params.up` / `params.down`,
 * delivered in segments of any (possibly varying) size. Feed segments via @ref matx::ResamplePolyStream::feed "feed()"
 * and call @ref matx::ResamplePolyStream::flush "flush()" once at end of stream. The concatenation of the produced
 * outputs equals a single one-shot
 * `resample_poly(signal, filter, params.up, params.down)` over the whole
 * signal.
 *
 * When `params.up == params.down` (after reducing by their gcd), resample_poly
 * returns a copy of its input and ignores the filter. The stream then passes
 * each segment straight through: @ref matx::ResamplePolyStream::feed "feed()"
 * writes the segment unchanged and returns its length,
 * @ref matx::ResamplePolyStream::flush "flush()" returns 0, and no history is
 * retained.
 *
 * The streamed outputs match the one-shot to floating-point tolerance but are
 * not guaranteed bit-for-bit identical: `resample_poly` selects its kernel from
 * the output length, and a streaming call (which computes a smaller window of
 * outputs) can select a kernel with a different summation order than the
 * full-length one-shot. Repeating a streaming run with the same segment sizes
 * produces reproducible results given an identical GPU on the same system.
 *
 * The object owns a small retained-history buffer sized from the filter and
 * the reduced resampling ratio. No allocation scales with the segment size.
 * The output buffer provided to @ref matx::ResamplePolyStream::feed "feed()" / @ref matx::ResamplePolyStream::flush "flush()" must be large enough to hold the
 * maximum number of outputs that can be produced by a single call. This value
 * is returned by @ref matx::ResamplePolyStream::max_output "max_output(max_input_segment_size)". If the maximum segment size
 * is known a priori, then a single output buffer can be allocated and reused for
 * all calls.
 *
 * Each @ref matx::ResamplePolyStream::feed "feed()" / @ref matx::ResamplePolyStream::flush "flush()" call writes the outputs to the front of the
 * output buffer and returns the number written (which may be 0), so no dynamic
 * memory is allocated during the call. Consume the produced region
 * `slice(out, {0}, {count})` before reusing the output buffer. A zero-length
 * slice is not valid, so create and use the slice only when count > 0.
 *
 * @tparam InType Sample type of the input stream (as in make_tensor<T>)
 * @tparam FilterOp Type of the filter operator (deduced)
 * @tparam Exec Executor type (CUDA or host; deduced, cudaExecutor by default)
 * @param filter FIR prototype filter (1D, length >= 1). The object
 *   materializes a copy of the filter at construction, so any filter operator
 *   (including a transform expression) is evaluated once and need not outlive
 *   the object. When up == down (after reducing by their gcd) the filter is
 *   unused and is not evaluated.
 * @param params Stream parameters; see ResamplePolyStreamParams
 * @param exec Executor bound to this stream's lifetime. All @ref matx::ResamplePolyStream::feed "feed()"/@ref matx::ResamplePolyStream::flush "flush()"
 *   work runs on it. For CUDA executors the retain buffer is stream-ordered
 *   device memory. For host executors the retain buffer is system-allocated
 *   memory. The executor (and, for CUDA, its stream) must outlive the object.
 * @return A streaming object exposing @ref matx::ResamplePolyStream::feed "feed()", @ref matx::ResamplePolyStream::flush "flush()", @ref matx::ResamplePolyStream::max_output "max_output()", @ref matx::ResamplePolyStream::reset "reset()",
 *   and @ref matx::ResamplePolyStream::history_len "history_len()"
 */
template <typename InType, typename FilterOp, typename Exec = cudaExecutor>
auto make_resample_poly_stream(const FilterOp &filter,
                               const ResamplePolyStreamParams &params,
                               Exec exec = {})
{
  return ResamplePolyStream<InType, FilterOp, Exec>(filter, params, exec);
}

/**
 * @brief Create a batched streaming polyphase resampler object.
 *
 * Same as the unbatched make_resample_poly_stream(), but the object resamples a
 * batch of independent streams, each with the same filter and
 * ratio. Segments passed to @ref matx::ResamplePolyStream::feed "feed()" are
 * shaped [batch_shape..., n] and outputs [batch_shape..., >= max_output(n)];
 * every stream of the batch receives n new samples per call, and each call
 * returns one count that applies to every stream. Each call runs one batched
 * resample_poly over the whole batch rather than one per stream, and the
 * streamed result of each batch row equals a one-shot `resample_poly` over that
 * row's concatenated signal. The retain buffer holds one history row per
 * stream.
 *
 * Example, resampling 8 channels:
 * @code
 * auto rs = make_resample_poly_stream<float>(h, {.up = 3, .down = 2}, {8}, exec);
 * auto out = make_tensor<float>({8, rs.max_output(chunk)});
 * index_t cnt = rs.feed(segment_8xchunk, out);   // out[:, 0:cnt] is new output
 * @endcode
 *
 * @tparam InType Sample type of the input streams (as in make_tensor<T>)
 * @tparam FilterOp Type of the filter operator (deduced)
 * @tparam BATCH_RANK Number of batch dimensions (deduced from batch_shape)
 * @tparam Exec Executor type (CUDA or host; deduced from exec)
 * @param filter FIR prototype filter (1D, length >= 1), shared by every stream;
 *   see the unbatched overload
 * @param params Stream parameters; see ResamplePolyStreamParams
 * @param batch_shape Extents of the leading batch dimensions (each positive)
 * @param exec Executor bound to this stream's lifetime; see the unbatched
 *   overload. Unlike there, it is required: a braced third argument without
 *   it, such as `{0}`, selects the unbatched overload and constructs its
 *   executor.
 * @return A batched streaming object with the same interface as the unbatched
 *   object
 */
template <typename InType, typename FilterOp, int BATCH_RANK, typename Exec = cudaExecutor>
auto make_resample_poly_stream(const FilterOp &filter,
                               const ResamplePolyStreamParams &params,
                               const index_t (&batch_shape)[BATCH_RANK],
                               Exec exec)
{
  return ResamplePolyStream<InType, FilterOp, Exec, BATCH_RANK>(
      filter, params, exec, detail::to_array(batch_shape));
}

/**
 * @brief Create a batched streaming polyphase resampler object, with the batch
 * shape given as a cuda::std::array; otherwise the same as the overload taking
 * a braced list.
 */
template <typename InType, typename FilterOp, size_t BATCH_RANK, typename Exec = cudaExecutor>
auto make_resample_poly_stream(const FilterOp &filter,
                               const ResamplePolyStreamParams &params,
                               const cuda::std::array<index_t, BATCH_RANK> &batch_shape,
                               Exec exec = {})
{
  return ResamplePolyStream<InType, FilterOp, Exec, static_cast<int>(BATCH_RANK)>(
      filter, params, exec, batch_shape);
}

} // namespace matx
