////////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (c) 2021, NVIDIA Corporation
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

#pragma once

#include <any>
#include <cstring>
#include <string_view>
#include <typeindex>
#include <typeinfo>
#include <utility>
#include <cuda/std/array>
#include <cstdio>
#include <stdint.h>
#include <type_traits>
#include <vector>

#include "matx/core/error.h"
#include "matx/core/nvtx.h"
#include "matx/core/tensor.h"
#include "matx/transforms/conv.h"
#include "matx/operators/conv.h"
#include "matx/kernels/filter.cuh"

namespace matx {
namespace detail {

/**
 * Whether a MATX_ASYNC_DEVICE_MEMORY allocation on stream is stream ordered,
 * following the same rule as matxAlloc. On a device without memory pools,
 * matxAlloc falls back to cudaMalloc, which runs immediately even while the
 * stream is being captured, so such an allocation cannot be owned by a graph.
 */
inline bool AsyncAllocIsStreamOrdered(cudaStream_t stream)
{
  return AllDevicesSupportMemoryPools() ||
         GetDeviceAttributes(GetStreamDevice(stream)).memory_pools_supported;
}

// Query for whether asynchronous allocations on a stream are stream ordered.
// Tests pass their own to the plan's ExecInternal() to emulate a device without
// memory pools.
using StreamOrderedAllocQuery = bool (*)(cudaStream_t);

/**
 * Signal length and number of signals for a filter operand. The last dimension
 * is filtered and all leading dimensions are batches.
 */
template <typename Op>
std::pair<index_t, index_t> FilterSignalShape(const Op &op)
{
  constexpr int RANK = Op::Rank();
  index_t batches = 1;
  for (int d = 0; d < RANK - 1; d++) {
    batches *= op.Size(d);
  }
  return {op.Size(RANK - 1), batches};
}

template <typename T>
inline constexpr bool is_filter_value_v =
    std::is_same_v<T, float> || std::is_same_v<T, double> ||
    std::is_same_v<T, cuda::std::complex<float>> ||
    std::is_same_v<T, cuda::std::complex<double>>;

template <typename T>
struct filter_scalar {
  using type = T;
};

template <typename T>
struct filter_scalar<cuda::std::complex<T>> {
  using type = T;
};

template <typename T>
using filter_scalar_t = typename filter_scalar<T>::type;

/**
 * Filter plan. It holds only what depends on the coefficients (the
 * non-recursive taps and the recursive correction factors), so one plan serves
 * any signal shape, rank and tensor type. Look-back state for the recursive
 * kernel is per launch and lives in the executor stream's workspace.
 */
template <size_t num_recursive, size_t num_non_recursive, typename FilterType>
class matxFilter_t {
  // FIR-only filters go straight to conv1d, which accepts other types
  static_assert(num_recursive == 0 || is_filter_value_v<FilterType>,
                "filter() recursive coefficients must be float, double, "
                "cuda::std::complex<float> or cuda::std::complex<double>");
  static_assert(num_non_recursive >= 1,
                "filter() needs at least one non-recursive coefficient");
  static_assert(num_recursive <= detail_filter::MAX_RECURSIVE_COEFFS,
                "filter() supports at most 4 recursive coefficients");
  static_assert(num_recursive == 0 || num_non_recursive <= detail_filter::MAX_NON_RECURSIVE_COEFFS,
                "filter() supports at most 4 non-recursive coefficients when there are "
                "recursive coefficients");
  // Without recursive coefficients filter() is direct conv1d in SAME mode,
  // which supports at most CONV1D_MAX_MIN_DIMENSION_DIRECT taps
  static_assert(num_recursive > 0 ||
                    num_non_recursive <= static_cast<size_t>(CONV1D_MAX_MIN_DIMENSION_DIRECT),
                "filter() without recursive coefficients supports at most 1024 non-recursive "
                "coefficients. For longer FIR filters use "
                "conv1d(x, taps, MATX_C_MODE_SAME, MATX_C_METHOD_FFT)");

  // Layout of the coefficient tables
  static constexpr size_t NREC_OFFSET = 0;
  static constexpr size_t CORR_OFFSET = num_non_recursive;
  static constexpr size_t TRANS_OFFSET = CORR_OFFSET + num_recursive * detail_filter::CORR_COLS;
  static constexpr size_t TABLE_ELEMS = TRANS_OFFSET + num_recursive * num_recursive;

public:
  /**
   * Build a plan for one set of coefficients. The coefficient tables are
   * computed on the host and copied to the current device on a private
   * stream. The constructor waits only for that copy, not for work on the
   * caller's streams, and the plan can then be used on any stream.
   *
   * The plan can be built while a stream is being captured into a CUDA graph,
   * including from inside a larger expression, whose PreRun() cannot report an
   * error. The tables belong to the plan cache, not to the graph, so the
   * allocation and copy are kept out of the capture: this thread switches to
   * relaxed capture mode for them, which allows cudaMalloc and waiting on the
   * private stream, and then restores its mode. Neither touches a stream that
   * is being captured.
   */
  matxFilter_t(const cuda::std::array<FilterType, num_recursive> &h_rec,
               const cuda::std::array<FilterType, num_non_recursive> &h_nonrec)
  {
    MATX_NVTX_START("", matx::MATX_NVTX_LOG_INTERNAL)

    std::vector<FilterType> h_tables(TABLE_ELEMS);
    for (size_t k = 0; k < num_non_recursive; k++) {
      h_tables[NREC_OFFSET + k] = h_nonrec[k];
    }
    ComputeCorrectionFactors(h_rec, h_tables);

    struct RelaxedCaptureMode {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      RelaxedCaptureMode() { MATX_CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode)); }
      ~RelaxedCaptureMode() { cudaThreadExchangeStreamCaptureMode(&mode); }
    } relaxed;

    const size_t table_bytes = sizeof(FilterType) * TABLE_ELEMS;
    matxAlloc(reinterpret_cast<void **>(&d_tables_), table_bytes, MATX_DEVICE_MEMORY);

    // Not the legacy default stream: a copy there would synchronize with any
    // blocking stream, which is an error if that stream is being captured
    cudaStream_t copy_stream = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking);
    if (err == cudaSuccess) {
      err = cudaMemcpyAsync(d_tables_, h_tables.data(), table_bytes, cudaMemcpyHostToDevice,
                            copy_stream);
      if (err == cudaSuccess) {
        err = cudaStreamSynchronize(copy_stream);
      }
      cudaStreamDestroy(copy_stream);
    }
    if (err != cudaSuccess) {
      matxFree(d_tables_);
      d_tables_ = nullptr;
      MATX_CUDA_CHECK(err);
    }
  }

  matxFilter_t(const matxFilter_t &) = delete;
  matxFilter_t &operator=(const matxFilter_t &) = delete;

  ~matxFilter_t()
  {
    // The free waits for outstanding work that may still read the tables
    if (d_tables_ != nullptr) {
      matxFree(d_tables_);
    }
  }

  template <typename OutType, typename InType>
  void Exec(OutType &o, const InType &i, const cudaExecutor &exec)
  {
    ExecInternal(o, i, exec, &AsyncAllocIsStreamOrdered);
  }

  // Exec() with the memory pool query injected, so tests can exercise the
  // rejection for devices without memory pools on devices that have them.
  template <typename OutType, typename InType>
  void ExecInternal(OutType &o, const InType &i, const cudaExecutor &exec,
                    [[maybe_unused]] StreamOrderedAllocQuery alloc_is_stream_ordered)
  {
#ifndef __CUDACC__
    MATX_THROW(matxNotSupported, "convolution not supported on host");
#else
    MATX_NVTX_START("", matx::MATX_NVTX_LOG_INTERNAL)

    static_assert(OutType::Rank() == InType::Rank(),
                  "filter() input and output must have the same rank");
    static_assert(InType::Rank() >= 1, "filter() needs an input of rank 1 or more");
    // Always checked: the kernel sizes its work from the input and writes the
    // output, so a smaller output would be written out of bounds
    for (int d = 0; d < InType::Rank(); d++) {
      if (o.Size(d) != i.Size(d)) {
        MATX_THROW(matxInvalidSize, "filter() output shape must match the input shape");
      }
    }

    const cudaStream_t stream = exec.getStream();

    if constexpr (num_recursive > 0) {
      using value_t = typename InType::value_type;
      static_assert(is_filter_value_v<value_t>,
                    "filter() input must be float, double, cuda::std::complex<float> or "
                    "cuda::std::complex<double>");
      static_assert(!is_complex_v<FilterType> || is_complex_v<value_t>,
                    "filter() with complex coefficients needs a complex input");
      static_assert(!is_complex_v<value_t> ||
                        std::is_same_v<filter_scalar_t<value_t>, filter_scalar_t<FilterType>>,
                    "filter() with a complex input needs coefficients of the same precision");

      const auto [sig_len, batches] = FilterSignalShape(i);
      if (sig_len == 0 || batches == 0) {
        return;
      }

      const index_t num_chunks = (sig_len + detail_filter::RECURSIVE_CHUNK_SIZE - 1) / detail_filter::RECURSIVE_CHUNK_SIZE;
      if (num_chunks > static_cast<index_t>(cuda::std::numeric_limits<int>::max())) {
        MATX_THROW(matxInvalidSize, "filter() signal is too long");
      }

      // The grid's y dimension is the batch, so very large batch counts are
      // split across several launches.
      const index_t launch_batches = cuda::std::min(batches, detail_filter::MAX_BATCHES_PER_LAUNCH);

      // The look-back state (chunk status flags, per-batch chunk counters and
      // carries) belongs to a single launch. Outside graph capture it lives in
      // the stream's shared workspace, which work on the same stream uses in
      // order and other streams do not share. The flags and counters are
      // cleared before every launch so a reused plan never sees a previous
      // run's state.
      const size_t num_status = static_cast<size_t>(num_chunks * launch_batches);
      const auto align = [](size_t bytes) { return (bytes + 255) & ~static_cast<size_t>(255); };
      const size_t flag_bytes = align(sizeof(int) * (num_status + static_cast<size_t>(launch_batches)));
      const size_t carry_bytes = align(sizeof(value_t) * num_recursive * num_status);
      const size_t scratch_bytes = flag_bytes + 2 * carry_bytes;

      // Under CUDA graph capture the shared workspace cannot be used: the
      // graph would keep its pointer, and a later call on the stream that
      // needs a bigger workspace frees it, while graphs captured from the
      // same stream could also run concurrently on other streams. Instead
      // the state is allocated and freed in stream order, which capture
      // records in the graph, so each graph owns its own.
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      MATX_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
      const bool captured = capture != cudaStreamCaptureStatusNone;
      // Under relaxed capture, a cudaMalloc fallback and the free below would
      // both run during capture, leaving the graph with a freed pointer.
      // Checked before allocating, so the capture is left intact.
      if (captured && !alloc_is_stream_ordered(stream)) {
        MATX_THROW(matxInvalidParameter,
                   "filter() with recursive coefficients cannot be captured into a CUDA graph on "
                   "a device without CUDA memory pool support");
      }

      void *scratch = nullptr;
      if (captured) {
        matxAlloc(&scratch, scratch_bytes, MATX_ASYNC_DEVICE_MEMORY, stream);
      }
      else {
        scratch = GetCache().GetStreamAlloc(stream, scratch_bytes);
      }
      // Frees the graph-owned state after the launches, or on an error. Outside
      // capture the pointer is null and the shared workspace is left alone.
      auto free_scratch = [stream](void *p) { matxFree(p, stream); };
      std::unique_ptr<void, decltype(free_scratch)> scratch_owner(captured ? scratch : nullptr, free_scratch);

      auto *d_status = static_cast<int *>(scratch);
      auto *d_chunk_counter = reinterpret_cast<unsigned int *>(d_status + num_status);
      auto *d_full_carries = reinterpret_cast<value_t *>(static_cast<char *>(scratch) + flag_bytes);
      auto *d_part_carries = reinterpret_cast<value_t *>(static_cast<char *>(scratch) + flag_bytes + carry_bytes);

      auto kernel = detail_filter::RecursiveFilter<num_recursive, num_non_recursive, OutType, InType, FilterType>;
      // The correction table moves to global memory when it would not fit, so
      // the kernel never needs more than the default shared memory per block.
      constexpr size_t smem_bytes =
          detail_filter::FilterSharedBytes<value_t, FilterType, num_recursive, num_non_recursive>();
      static_assert(smem_bytes <= detail_filter::FILTER_SMEM_LIMIT, "filter() shared memory exceeds the default limit");

      // Advance by the batches actually processed so the counter never steps
      // past batches, which could overflow a 32-bit index_t
      for (index_t first = 0; first < batches;) {
        const index_t count = cuda::std::min(launch_batches, batches - first);
        MATX_CUDA_CHECK(cudaMemsetAsync(scratch, 0, flag_bytes, stream));
        const dim3 grid(static_cast<unsigned int>(num_chunks), static_cast<unsigned int>(count));
        kernel<<<grid, detail_filter::BLOCK_SIZE_RECURSIVE, smem_bytes, stream>>>(
            o, i, d_tables_ + NREC_OFFSET, d_tables_ + CORR_OFFSET, d_full_carries,
            d_part_carries, sig_len, first, d_status, d_chunk_counter,
            d_tables_ + TRANS_OFFSET);
        first += count;
      }
    }
    else {
      // SAME mode produces max(signal length, taps) samples, but the output
      // matches the input, so the signal must be at least as long as the taps.
      const auto [sig_len, batches] = FilterSignalShape(i);
      if (sig_len == 0 || batches == 0) {
        return;
      }
      if (sig_len < static_cast<index_t>(num_non_recursive)) {
        MATX_THROW(matxInvalidSize,
                   "filter() without recursive coefficients needs a signal at least as long as "
                   "h_nonrec");
      }
      auto taps = make_tensor<FilterType>(d_tables_ + NREC_OFFSET,
                                          {static_cast<index_t>(num_non_recursive)});
      // Broadcast the taps and call direct convolution without instantiating
      // the FFT path, which requires matching input and coefficient precision.
      auto shape = Shape(i);
      shape.back() = matxKeepDim;
      auto batched_taps = clone<InType::Rank()>(taps, shape);
      matxDirectConv1DInternal<base_type_t<OutType>, base_type_t<InType>, base_type_t<decltype(batched_taps)>>(
          o, i, batched_taps, MATX_C_MODE_SAME, exec);
    }
#endif
  }

private:
  void ComputeCorrectionFactors(const cuda::std::array<FilterType, num_recursive> &coeffs,
                                std::vector<FilterType> &h_tables)
  {
    MATX_NVTX_START("", matx::MATX_NVTX_LOG_API)

    if constexpr (num_recursive > 0) {
      // Accumulate in double precision: the chunk transition factors come
      // from a recursion that runs over a full chunk.
      using acc_t = std::conditional_t<is_complex_v<FilterType>,
                                       cuda::std::complex<double>, double>;

      constexpr size_t chunk = detail_filter::RECURSIVE_CHUNK_SIZE;

      // resp[j * chunk + n] is the zero-input response at position n of a
      // chunk whose preceding outputs are y[-j-1] = 1 and all others 0.
      std::vector<acc_t> resp(num_recursive * chunk);
      for (size_t j = 0; j < num_recursive; j++) {
        for (size_t n = 0; n < chunk; n++) {
          acc_t res{};
          for (size_t k = 0; k < num_recursive; k++) {
            const int64_t prev = static_cast<int64_t>(n) - static_cast<int64_t>(k) - 1;
            if (prev >= 0) {
              res += static_cast<acc_t>(coeffs[k]) * resp[j * chunk + static_cast<size_t>(prev)];
            }
            else if (prev == -static_cast<int64_t>(j) - 1) {
              res += static_cast<acc_t>(coeffs[k]);
            }
          }
          resp[j * chunk + n] = res;
        }
      }

      // In-block correction factors cover one 1024-sample sub-block.
      for (size_t j = 0; j < num_recursive; j++) {
        for (size_t n = 0; n < detail_filter::CORR_COLS; n++) {
          h_tables[CORR_OFFSET + j * detail_filter::CORR_COLS + n] =
              static_cast<FilterType>(resp[j * chunk + n]);
        }
      }

      // Chunk transition matrix used by the inter-chunk look-back. With the
      // carried state s[i] = y[end - 1 - i] (newest first), the full state at
      // the end of a chunk is s_next[i] = partial[i] + sum_j T[i][j] * s_prev[j],
      // where T[i][j] is the response at position chunk - 1 - i to y[-j-1] = 1.
      for (size_t i = 0; i < num_recursive; i++) {
        for (size_t j = 0; j < num_recursive; j++) {
          h_tables[TRANS_OFFSET + i * num_recursive + j] =
              static_cast<FilterType>(resp[j * chunk + chunk - 1 - i]);
        }
      }
    }
  }

  FilterType *d_tables_ = nullptr;
};

/**
 * Parameters needed to execute a recursive filter.
 */
struct FilterParams_t {
  std::vector<uint8_t> rec;    // Raw bytes of the recursive coefficients
  std::vector<uint8_t> nonrec; // Raw bytes of the non-recursive coefficients
  std::type_index plan_type{typeid(void)}; // Filter type and tap counts
  size_t hash;
};

template <typename T, size_t N>
std::vector<uint8_t> FilterCoeffBytes(const cuda::std::array<T, N> &c)
{
  std::vector<uint8_t> bytes(sizeof(T) * N);
  if constexpr (N > 0) {
    std::memcpy(bytes.data(), c.data(), bytes.size());
  }
  return bytes;
}

/**
 * Hash on the filter key. Collisions are resolved by FilterParamsKeyEq.
 */
struct FilterParamsKeyHash {
  std::size_t operator()(const FilterParams_t &k) const noexcept
  {
    return k.hash;
  }
};

/**
 * Test filter parameters for equality. Unlike the hash, all parameters must
 * match: the plan holds coefficient-derived correction factors.
 */
struct FilterParamsKeyEq {
  bool operator()(const FilterParams_t &l, const FilterParams_t &t) const
      noexcept
  {
    return l.plan_type == t.plan_type && l.rec == t.rec && l.nonrec == t.nonrec;
  }
};

using filter_cache_t = std::unordered_map<FilterParams_t, std::any, FilterParamsKeyHash, FilterParamsKeyEq>;

} // end namspace detail


/**
 * FIR and IIR filtering
 *
 * matxFilter_t provides an interface for executing recursive (IIR) and
 *non-recursive (FIR) filters. The IIR filter uses the algorithm from "S. Maleki
 *and M. Burtscher. "Automatic Hierarchical Parallelization of Linear
 *Recurrences." 23rd ACM International Conference on Architectural Support for
 *Programming Languages and Operating Systems. March 2018." for an optimized
 *implementation on highly-parallel processors. While the IIR implementation is
 *fast for recursive filters, it is inefficient for non-recursive filtering. If
 *the number of recursive coefficients is 0, the filter operation will revert to
 *use an algorithm optimized for non-recursive filters.
 *
 * @note If you are only using non-recursive filters, it's advised to use the
 *convolution API directly instead since it can be easier to use.
 *
 * The returned plan depends only on the coefficients. Its Exec() accepts any
 * output and input tensors of matching shape, filtering the last dimension
 * and treating the leading dimensions as batches.
 *
 * @tparam NR
 *   Number of recursive coefficients
 * @tparam NNR
 *   Number of non-recursive coefficients
 * @tparam OutType
 *   Ouput type
 * @tparam InType
 *   Input type
 * @tparam FilterType
 *   Filter type
 *
 * @param o
 *   Output tensor. Not used by the plan; kept for API compatibility.
 * @param i
 *   Input tensor. Not used by the plan; kept for API compatibility.
 * @param h_rec
 *   Vector of recursive coefficients
 * @param h_nonrec
 *   Vector of non-recursive coefficients
 **/
template <size_t NR, size_t NNR, typename OutType, typename InType,
          typename FilterType>
auto matxMakeFilter([[maybe_unused]] OutType &o, [[maybe_unused]] const InType &i,
                           const cuda::std::array<FilterType, NR> &h_rec,
                           const cuda::std::array<FilterType, NNR> &h_nonrec)
{
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_API)

  return std::make_shared<detail::matxFilter_t<NR, NNR, FilterType>>(h_rec, h_nonrec);
}


/**
 * FIR and IIR filtering without a plan
 *
 * matxFilter_t provides an interface for executing recursive (IIR) and
 *non-recursive (FIR) filters. The IIR filter uses the algorithm from "S. Maleki
 *and M. Burtscher. "Automatic Hierarchical Parallelization of Linear
 *Recurrences." 23rd ACM International Conference on Architectural Support for
 *Programming Languages and Operating Systems. March 2018." for an optimized
 *implementation on highly-parallel processors. While the IIR implementation is
 *fast for recursive filters, it is inefficient for non-recursive filtering. If
 *the number of recursive coefficients is 0, the filter operation will revert to
 *use an algorithm optimized for non-recursive filters.
 *
 * @note If you are only using non-recursive filters, it's advised to use the
 *convolution API directly instead since it can be easier to use.
 *
 * @tparam NR
 *   Number of recursive coefficients
 * @tparam NNR
 *   Number of non-recursive coefficients
 * @tparam RANK
 *   Rank of input and output signal
 * @tparam OutType
 *   Ouput type
 * @tparam InType
 *   Input type
 * @tparam FilterType
 *   Filter type
 *
 * @param o
 *   Output tensor
 * @param i
 *   Input tensor
 * @param h_rec
 *   Vector of recursive coefficients
 * @param h_nonrec
 *   Vector of non-recursive coefficients
 * @param exec
 *   CUDA Executor
 *
 **/
// TODO: Update later once we support compile-time shapes
template <size_t NR, size_t NNR, typename OutType, typename InType,
          typename FilterType>
void filter_impl([[maybe_unused]] OutType &o, [[maybe_unused]] const InType &i,
            [[maybe_unused]] const cuda::std::array<FilterType, NR> h_rec,
            [[maybe_unused]] const cuda::std::array<FilterType, NNR> h_nonrec, [[maybe_unused]] const cudaExecutor &exec)
{
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_API)

  using cache_val_type = detail::matxFilter_t<NR, NNR, FilterType>;

  // The plan depends only on the filter type, tap counts and coefficients
  auto params = detail::FilterParams_t();
  params.rec = detail::FilterCoeffBytes(h_rec);
  params.nonrec = detail::FilterCoeffBytes(h_nonrec);
  params.plan_type = std::type_index(typeid(cache_val_type));

  const auto combine = [](size_t seed, size_t v) {
    return seed ^ (v + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
  };
  const auto bytes_hash = [](const std::vector<uint8_t> &b) {
    return std::hash<std::string_view>()(
        std::string_view(reinterpret_cast<const char *>(b.data()), b.size()));
  };
  size_t hash = params.plan_type.hash_code();
  hash = combine(hash, bytes_hash(params.rec));
  hash = combine(hash, bytes_hash(params.nonrec));
  params.hash = hash;

  auto cache_id = detail::GetCacheIdFromType<detail::filter_cache_t>();
  MATX_LOG_DEBUG("Filter transform: cache_id={}, NR={}, NNR={}", cache_id, NR, NNR);
  detail::GetCache().LookupAndExec<detail::filter_cache_t>(
    cache_id,
    params,
    [&]() {
      return matxMakeFilter(o, i, h_rec, h_nonrec);
    },
    [&](std::shared_ptr<cache_val_type> ctype) {
      ctype->Exec(o, i, exec);
    },
    exec
  );
}

} // end namespace matx
