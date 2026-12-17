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

#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <numeric>
#include <type_traits>

#include <cuda/std/array>
#include <cuda/std/tuple>

#include "matx/core/error.h"
#include "matx/core/nvtx.h"
#include "matx/core/tensor.h"
#include "matx/executors/host.h"
#include "matx/operators/clone.h"
#include "matx/kernels/resample_poly.cuh"
#include "matx/kernels/tensor_accessor.h"

namespace matx {
namespace detail {

template <typename Op, size_t RANK>
__MATX_INLINE__ decltype(auto) ApplyOpWithIdx(Op &&op,
  const cuda::std::array<index_t, RANK> &idx)
{
  return cuda::std::apply(
    [&op](auto... indices) -> decltype(auto) {
      return op(indices...);
    }, idx);
}

// out_offset selects a window of the full resample grid: the output tensor `o`
// is sized to the window length and receives the outputs whose *global* indices
// are [out_offset, out_offset + o.Size(Rank-1)). out_offset == 0 (the default)
// reproduces the full-grid behavior exactly. The streaming resampler object uses
// this to compute only the outputs it owns instead of the whole grid + slice.
template <typename OutType, typename InType, typename FilterType>
inline void matxResamplePoly1DInternal(OutType &o, const InType &i,
                                     const FilterType &filter, index_t up, index_t down,
                                     cudaStream_t stream, index_t out_offset = 0)
{
#ifdef __CUDACC__
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_INTERNAL)

  using filter_t = typename FilterType::value_type;
  using output_t = typename OutType::value_type;
  using shape_type = typename OutType::shape_type;

  // Even-length filters will be prepended with a single 0 to make them odd-length
  const shape_type filter_len = filter.Size(FilterType::Rank()-1);
  const index_t max_phase_len = (filter_len % 2 == 0) ?
    ((filter_len + 1 + up - 1) / up) :
    ((filter_len + up - 1) / up);

  auto downcast_to_32b_index = [&i, filter_len, up, down]() -> bool {
      if constexpr (sizeof(index_t) == 4) {
        // The index is already 32 bits
        return false;
      } else {
        return
          // + 1 because we may include a zero padded after the last input element
          (i.Size(i.Rank() - 1)+1) * up <= std::numeric_limits<int32_t>::max() &&
          (filter_len+1) <= std::numeric_limits<int32_t>::max() &&
          down <= std::numeric_limits<int32_t>::max();
      }
  };

  const index_t output_len = o.Size(OutType::Rank()-1);
  // The output is a window [out_offset, out_offset + output_len) of the full
  // resample grid (the full grid when out_offset == 0 and the output is
  // full-length); require only that the window fits within the grid.
  MATX_ASSERT_STR(output_len + out_offset <=
      (i.Size(i.Rank() - 1) * up + down - 1) / down, matxInvalidDim,
      "resample_poly: output window exceeds the full output size");

  // We default to the ElemBlock kernel as it tends to work well for general problems.
  enum class ResampleKernel {
    ElemBlock,
    WarpCentric,
  } kernel = ResampleKernel::ElemBlock;

  // The WarpCentric kernel currently uses cg::reduce(), which requires trivially-copyable types.
  if constexpr (cuda::std::is_trivially_copyable_v<output_t>) {
    // There are a couple cases where a warp-centric resampler tends to be faster:
    // 1. When we have a small number of output points, handling one or a few points per warp is an effective
    // way to achieve higher occupancy.
    // 2. When we have many filter taps per output point, each thread in the warp will be able to read
    // multiple elements and the warp will tend to achieve coalesced reads. This helps to prevent loop
    // overhead and barrier stalls from dominating.
    if (output_len <= 2048 || max_phase_len > 256) {
      kernel = ResampleKernel::WarpCentric;
    }
  }

  // We select only ElemBlock or WarpCentric. The former is fastest for the
  // general many-output case; the latter wins when there are few output points
  // (occupancy) or many taps per output (coalesced reads + warp reduction).

  // Desired number of blocks to reach high occupancy
  constexpr index_t DESIRED_MIN_GRID_SIZE = 8192;
  // Batches go in grid.x. Count them from the leading extents: the input's
  // total size can exceed index_t even when each extent fits.
  const int num_batches = static_cast<int>(detail::BatchCount(i));
  dim3 grid(num_batches, 1, 1);
  // comp_unit is either a thread or a warp, depending on the kernel. It is the size of the computational
  // unit that collectively computes a single output value.
  auto compute_elems_per_comp_unit = [&grid](index_t max_outlen_per_cta, int cta_comp_unit_count) -> index_t {
    const int start_batch_size = grid.x * grid.y;
    const index_t desired_extra_batches = (DESIRED_MIN_GRID_SIZE + start_batch_size - 1) /
      start_batch_size;
    const index_t max_outlen_per_comp_unit = (max_outlen_per_cta + cta_comp_unit_count - 1) /
      cta_comp_unit_count;
    grid.z = static_cast<uint32_t>(std::min(desired_extra_batches, max_outlen_per_comp_unit));
    return (max_outlen_per_cta + cta_comp_unit_count * grid.z - 1) / (cta_comp_unit_count * grid.z);
  };

  // Unit-stride fast path: only viable when every hot operand is a tensor view
  // (Data()/Stride() callable) with last-dim stride 1, or, for the input, a
  // two-segment split view (is_split_unit_stride_input_v).
  // The TensorAccessor in the kernel takes the fast pointer-arithmetic path for
  // tensor views when IsUnitStride is true; otherwise, including for the split
  // view, it forwards to operator() and works for any MatX op (computed ops
  // included). Both the ElemBlock and WarpCentric kernels read the split view's
  // segments directly through detail::WithInputRangeReader.
  constexpr bool fast_path_eligible =
      is_tensor_view_v<OutType> &&
      (is_tensor_view_v<InType> || is_split_unit_stride_input_v<InType>) &&
      is_tensor_view_v<FilterType>;

  bool is_unit_stride = false;
  if constexpr (fast_path_eligible) {
    is_unit_stride = get_operator_capability<OperatorCapability::UNIT_STRIDE_LAST>(o) &&
                     get_operator_capability<OperatorCapability::UNIT_STRIDE_LAST>(i) &&
                     get_operator_capability<OperatorCapability::UNIT_STRIDE_LAST>(filter);
  }

  constexpr int THREADS = MATX_RESAMPLE_POLY_MAX_NUM_THREADS;
  auto dispatch_kernel = [&](auto is_unit_c) {
    constexpr bool IsUnitStride = decltype(is_unit_c)::value;
    if (kernel == ResampleKernel::ElemBlock) {
      const size_t filter_sz_bytes = (filter_len % 2 == 0) ? sizeof(filter_t)*(filter_len+1) : sizeof(filter_t)*filter_len;
      const size_t smemBytes = (filter_sz_bytes <= MATX_RESAMPLE_POLY_MAX_SMEM_BYTES) ? filter_sz_bytes : 0;
      const index_t elems_per_thread = compute_elems_per_comp_unit(output_len, THREADS);
      if (downcast_to_32b_index()) {
        ResamplePoly1D_ElemBlock<THREADS, IsUnitStride, OutType, InType, FilterType, int32_t><<<grid, THREADS, smemBytes, stream>>>(
          o, i, filter, static_cast<int32_t>(up), static_cast<int32_t>(down),
          static_cast<int32_t>(elems_per_thread), static_cast<int32_t>(out_offset));
      } else {
        ResamplePoly1D_ElemBlock<THREADS, IsUnitStride, OutType, InType, FilterType, index_t><<<grid, THREADS, smemBytes, stream>>>(
          o, i, filter, up, down, elems_per_thread, out_offset);
      }
    } else {
      // We only select the WarpCentric kernel for trivially copyable types, but we need this
      // constexpr if to avoid instantiating the kernel with inappropriate types.
      if constexpr (cuda::std::is_trivially_copyable_v<output_t>) {
        const size_t filter_sz_bytes = (filter_len % 2 == 0) ? sizeof(filter_t)*(filter_len+1) : sizeof(filter_t)*filter_len;
        const size_t smemBytes = (filter_sz_bytes <= MATX_RESAMPLE_POLY_MAX_SMEM_BYTES) ? filter_sz_bytes : 0;
        static_assert(THREADS % WARP_SIZE == 0);
        const index_t elems_per_warp = compute_elems_per_comp_unit(output_len, THREADS/WARP_SIZE);
        if (downcast_to_32b_index()) {
          ResamplePoly1D_WarpCentric<THREADS, IsUnitStride, OutType, InType, FilterType, int32_t><<<grid, THREADS, smemBytes, stream>>>(
            o, i, filter, static_cast<int32_t>(up), static_cast<int32_t>(down),
            static_cast<int32_t>(elems_per_warp), static_cast<int32_t>(out_offset));
        } else {
          ResamplePoly1D_WarpCentric<THREADS, IsUnitStride, OutType, InType, FilterType, index_t><<<grid, THREADS, smemBytes, stream>>>(
            o, i, filter, up, down, elems_per_warp, out_offset);
        }
      }
    }
  };

  if (is_unit_stride) {
    dispatch_kernel(cuda::std::bool_constant<true>{});
  } else {
    dispatch_kernel(cuda::std::bool_constant<false>{});
  }
#endif
}

// See the CUDA overload for out_offset window semantics.
template <typename OutType, typename InType, typename FilterType, ThreadsMode MODE>
inline void matxResamplePoly1DInternal(OutType &o, const InType &i,
                                     const FilterType &filter, index_t up, index_t down,
                                     [[maybe_unused]] const HostExecutor<MODE> &exec,
                                     index_t out_offset = 0)
{
  using filter_t = typename FilterType::value_type;
  using filter_inner_t = typename inner_op_type_t<filter_t>::type;
  using output_t = typename OutType::value_type;

  constexpr int RANK = InType::Rank();
  const index_t output_len = o.Size(RANK - 1);
  const index_t input_len = i.Size(RANK - 1);
  // Same window-fits-grid requirement as the CUDA overload.
  MATX_ASSERT_STR(output_len + out_offset <= (input_len * up + down - 1) / down,
      matxInvalidDim, "resample_poly: output window exceeds the full output size");
  index_t filter_len = filter.Size(FilterType::Rank() - 1);
  const bool is_even_filter = (filter_len % 2) == 0;

  if (is_even_filter) {
    filter_len++;
  }

  const index_t filter_len_half = filter_len / 2;
  const index_t filter_central_tap = (filter_len - 1) / 2;
  const index_t max_input_ind = input_len - 1;
  const index_t batch_count = detail::BatchCount(o);
  const filter_t scale = static_cast<filter_t>(static_cast<filter_inner_t>(up));

  auto run_batch = [&](index_t batch_idx) {
    auto input_idx = BlockToIdx(o, batch_idx, 1);
    auto output_idx = input_idx;

    for (index_t out_ind = 0; out_ind < output_len; out_ind++) {
      const index_t up_ind = (out_ind + out_offset) * down;
      const index_t up_start = (up_ind > filter_len_half) ?
        up_ind - filter_len_half : 0;
      const index_t up_end = cuda::std::min(max_input_ind * up,
        up_ind + filter_len_half);
      const index_t x_start = (up_start + up - 1) / up;
      const index_t x_end = up_end / up;
      index_t h_ind = filter_central_tap + (up_ind - up * x_start);

      output_t accum {};
      for (index_t in_ind = x_start; in_ind <= x_end; in_ind++) {
        if (!is_even_filter || h_ind > 0) {
          input_idx[RANK - 1] = in_ind;
          const auto in_val = ApplyOpWithIdx(i, input_idx);
          const index_t filter_ind = is_even_filter ? h_ind - 1 : h_ind;
          accum += in_val * filter(filter_ind);
        }
        h_ind -= up;
      }

      output_idx[RANK - 1] = out_ind;
      ApplyOpWithIdx(o, output_idx) = accum * scale;
    }
  };

#ifdef MATX_EN_OMP
  if (exec.GetNumThreads() > 1) {
    #pragma omp parallel for num_threads(exec.GetNumThreads())
    for (index_t batch_idx = 0; batch_idx < batch_count; batch_idx++) {
      run_batch(batch_idx);
    }
  }
  else
#endif
  {
    for (index_t batch_idx = 0; batch_idx < batch_count; batch_idx++) {
      run_batch(batch_idx);
    }
  }
}

} // end namespace detail


/**
 * @brief 1D polyphase resampler
 *
 * @tparam OutType Type of output
 * @tparam InType Type of input
 * @tparam FilterType Type of filter
 * @param out Output tensor
 * @param in Input operator
 * @param f Filter operator
 * @param up Factor by which to upsample
 * @param down Factor by which to downsample
 * @param exec Executor on which to run the resampler
 */
template <typename OutType, typename InType, typename FilterType, typename Executor>
  requires is_executor<Executor>
inline void resample_poly_impl(OutType &out, const InType &in, const FilterType &f,
                   index_t up, index_t down, Executor &&exec) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_API)

  constexpr int RANK = InType::Rank();

  MATX_STATIC_ASSERT(OutType::Rank() == InType::Rank(), matxInvalidDim);
  // Currently only support 1D filters.
  MATX_STATIC_ASSERT(FilterType::Rank() == 1, matxInvalidDim);

  MATX_ASSERT_STR(up > 0, matxInvalidParameter, "up must be positive");
  MATX_ASSERT_STR(down > 0, matxInvalidParameter, "down must be positive");

  for(int i = 0 ; i < RANK-1; i++) {
    MATX_ASSERT_STR(out.Size(i) == in.Size(i), matxInvalidDim, "resample_poly: input/output must have matched batch sizes");
  }

  [[maybe_unused]] const index_t up_size = in.Size(RANK-1) * up;
  [[maybe_unused]] const index_t outlen = up_size / down + ((up_size % down) ? 1 : 0);
  MATX_ASSERT_STR(out.Size(RANK-1) == outlen, matxInvalidDim, "resample_poly: output size mismatch");

  const index_t g = std::gcd(up, down);
  up /= g;
  down /= g;

  // There are two ways to interpret resampling when up == down == 1. One is
  // that it is a no-op and thus we should just return a copy of the input
  // tensor. Another is that polyphase resampling is logically equivalent to
  // upsampling, convolving with a filter kernel, and then downsampling, in
  // which case up == down == 1 is equivalent to convolution. We apply the
  // first interpretation and return a copy of the input tensor. This matches
  // the behavior of scipy.
  if (up == 1 && down == 1) {
    (out = in).run(exec);
    return;
  }

  if constexpr (is_cuda_executor_v<Executor>) {
    matxResamplePoly1DInternal(out, in, f, up, down, exec.getStream());
  }
  else if constexpr (is_host_executor_v<Executor>) {
    matxResamplePoly1DInternal(out, in, f, up, down, exec);
  }
  else {
    static_assert(is_cuda_executor_v<Executor> || is_host_executor_v<Executor>,
      "resample_poly_impl() only supports CUDA and host executors");
  }
}

template <typename OutType, typename InType, typename FilterType>
inline void resample_poly_impl(OutType &out, const InType &in, const FilterType &f,
                   index_t up, index_t down, cudaStream_t stream = 0) {
  resample_poly_impl(out, in, f, up, down, cudaExecutor(stream));
}

} // end namespace matx
