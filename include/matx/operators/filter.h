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


#include <atomic>

#include "matx/core/type_utils.h"
#include "matx/core/nvtx.h"
#include "matx/core/operator_utils.h"
#include "matx/operators/conv.h"
#include "matx/transforms/filter.h"

namespace matx
{

namespace detail {
  /**
   * Host-owned filter coefficients, shared by copies of a filter() operator.
   *
   * The coefficients are only used on the host, so only a pointer travels with
   * the operator: up to 1024 FIR taps (16 KB of complex<double>) would
   * otherwise take half of a kernel's parameter space, and be copied by every
   * thread of a kernel that copies the operator. Kernels may copy the operator
   * on the device (conv1d's direct kernel copies its filter operand, for
   * example), so copying and destroying a reference must be valid in device
   * code. The reference count is only touched on the host, and device code
   * never dereferences the pointer: device copies are plain pointer copies,
   * so it does not matter that a kernel can still be running after the host
   * operator, and the coefficients, have been destroyed.
   */
  template <typename FilterType, size_t NR, size_t NNR>
  class FilterCoeffsRef {
    public:
      struct Coeffs {
        cuda::std::array<FilterType, NR> rec;
        cuda::std::array<FilterType, NNR> nonrec;
        std::atomic<int> refs{1};
      };

      __MATX_HOST__ FilterCoeffsRef(const cuda::std::array<FilterType, NR> &rec,
                                    const cuda::std::array<FilterType, NNR> &nonrec)
          : p_(new Coeffs{rec, nonrec}) {}

      __MATX_HOST__ __MATX_DEVICE__ FilterCoeffsRef(const FilterCoeffsRef &other) : p_(other.p_)
      {
#ifndef __CUDA_ARCH__
        Retain();
#endif
      }

      __MATX_HOST__ __MATX_DEVICE__ FilterCoeffsRef(FilterCoeffsRef &&other) noexcept : p_(other.p_)
      {
        other.p_ = nullptr;
      }

      __MATX_HOST__ __MATX_DEVICE__ FilterCoeffsRef &operator=(const FilterCoeffsRef &other)
      {
        if (this != &other) {
#ifndef __CUDA_ARCH__
          Release();
#endif
          p_ = other.p_;
#ifndef __CUDA_ARCH__
          Retain();
#endif
        }
        return *this;
      }

      __MATX_HOST__ __MATX_DEVICE__ FilterCoeffsRef &operator=(FilterCoeffsRef &&other) noexcept
      {
        if (this != &other) {
#ifndef __CUDA_ARCH__
          Release();
#endif
          p_ = other.p_;
          other.p_ = nullptr;
        }
        return *this;
      }

      __MATX_HOST__ __MATX_DEVICE__ ~FilterCoeffsRef()
      {
#ifndef __CUDA_ARCH__
        Release();
#endif
      }

      __MATX_HOST__ const cuda::std::array<FilterType, NR> &Rec() const { return p_->rec; }
      __MATX_HOST__ const cuda::std::array<FilterType, NNR> &NonRec() const { return p_->nonrec; }

    private:
      __MATX_HOST__ void Retain() const
      {
        if (p_ != nullptr) {
          p_->refs.fetch_add(1, std::memory_order_relaxed);
        }
      }

      __MATX_HOST__ void Release()
      {
        if (p_ != nullptr && p_->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          delete p_;
        }
        p_ = nullptr;
      }

      Coeffs *p_ = nullptr;
  };

  template<typename OpA, typename FilterType, size_t NR, size_t NNR>
  class FilterOp : public BaseOp<FilterOp<OpA, FilterType, NR, NNR>>
  {
    private:
      typename detail::base_type_t<OpA> a_;
      FilterCoeffsRef<FilterType, NR, NNR> coeffs_;
      mutable uint8_t lifecycle_depth_ = 0;
      cuda::std::array<index_t, OpA::Rank()> out_dims_;

      // FIR-only filters use conv1d. IIR state uses the input sample type.
      using input_t = typename remove_cvref_t<OpA>::value_type;
      using out_t = cuda::std::conditional_t<NR == 0, conv1d_output_t<input_t, FilterType>, input_t>;
      mutable detail::tensor_impl_t<out_t, OpA::Rank()> tmp_out_;
      mutable out_t *ptr = nullptr;

    public:
      using matxop = bool;
      using value_type = out_t;
      using matx_transform_op = bool;
      using filter_xform_op = bool;

      __MATX_INLINE__ std::string str() const { 
        return "filter(" + get_type_str(a_) + ")";
      }
      __MATX_INLINE__ FilterOp(const OpA &a, const cuda::std::array<FilterType, NR> h_rec,
            const cuda::std::array<FilterType, NNR> h_nonrec) : a_(a), coeffs_(h_rec, h_nonrec) {
        MATX_LOG_TRACE("{} constructor: rank={}, NR={}, NNR={}", str(), Rank(), NR, NNR);
        for (int r = 0; r < Rank(); r++) {
          out_dims_[r] = a_.Size(r);
        }
        // Checked here as well as in the plan: inside a larger expression the
        // plan runs from the noexcept PreRun(), where a throw would terminate.
        // An empty input is a no-op, whatever its signal length, as in the plan.
        if constexpr (NR == 0) {
          bool empty = false;
          for (int r = 0; r < Rank(); r++) {
            empty = empty || out_dims_[r] == 0;
          }
          const index_t sig_len = a_.Size(Rank() - 1);
          if (!empty && sig_len < static_cast<index_t>(NNR)) {
            MATX_THROW(matxInvalidSize,
                       "filter() without recursive coefficients needs a signal at least as long as "
                       "h_nonrec");
          }
        }
      }

      constexpr __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ index_t Size(int dim) const
      {
        return a_.Size(dim);
      }      

      template <typename CapType, typename... Is>
      __MATX_INLINE__ __MATX_DEVICE__ __MATX_HOST__ decltype(auto) operator()(Is... indices) const {
        return tmp_out_.template operator()<CapType>(indices...);
      }

      template <typename... Is>
      __MATX_INLINE__ __MATX_DEVICE__ __MATX_HOST__ decltype(auto) operator()(Is... indices) const {
        return this->operator()<DefaultCapabilities>(indices...);
      }

      template <OperatorCapability Cap, typename InType>
      __MATX_INLINE__ __MATX_HOST__ auto get_capability([[maybe_unused]] InType& in) const {
        auto self_has_cap = capability_attributes<Cap>::default_value;
        return combine_capabilities<Cap>(self_has_cap, detail::get_operator_capability<Cap>(a_, in));
      }

      __MATX_HOST__ __MATX_INLINE__ auto Data() const noexcept { return ptr; }
      template <typename Out, typename Executor>
      void Exec(Out &&out, Executor &&ex) const {
        static_assert(is_cuda_executor_v<Executor>, "filter() only supports the CUDA executor currently");   

#ifdef MATX_EN_UNSAFE_ALIAS_DETECTION
        // filter() reads input samples from other positions than the one it
        // writes (each block reads the previous block's last inputs), so even
        // an output with the input's exact layout is unsafe. Checked here, where
        // the real output is known: inside a larger expression it is a fresh
        // temporary, and assigned directly it is the caller's tensor. The check
        // is conservative: a transform inside the input forwards the query to
        // its own inputs, so filter(conv1d(x, ...)) assigned to x is flagged
        // even though conv1d writes a temporary first.
        {
          const auto &o = cuda::std::get<0>(out);
          bool empty = false;
          for (int r = 0; r < Rank(); r++) {
            empty = empty || o.Size(r) == 0;
          }
          if (!empty) {
            auto range = detail::get_memory_range(o, false);
            if (range.start_ptr != nullptr) {
              range.permutes_input_output = true;
              if (detail::get_operator_capability<OperatorCapability::ALIASED_MEMORY>(a_, range)) {
                // A direct assignment has already run InnerPreRun() on the
                // input; undo it so nested temporaries are freed and their
                // lifecycle depths are restored before throwing.
                InnerPostRun(o.Shape(), ex);
                MATX_THROW(matxInvalidParameter,
                           "Possible aliased memory detected: filter() output overlaps its input");
              }
            }
          }
        }
#endif

        filter_impl(cuda::std::get<0>(out), a_, coeffs_.Rec(), coeffs_.NonRec(), ex);
      }

      static __MATX_INLINE__ constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank()
      {
        return OpA::Rank();
      }

      template <typename ShapeType, typename Executor>
      __MATX_INLINE__ void InnerPreRun([[maybe_unused]] ShapeType &&shape, Executor &&ex) const noexcept
      {
        if constexpr (is_matx_op<OpA>()) {
          a_.PreRun(std::forward<ShapeType>(shape), std::forward<Executor>(ex));
        }         
      }      

      template <typename ShapeType, typename Executor>
      __MATX_INLINE__ void PreRun([[maybe_unused]] ShapeType &&shape, Executor &&ex) const noexcept
      {
        // Direct convolution accumulates in its destination type. An integral
        // temporary would truncate every partial sum for floating-point samples.
        static_assert(!(cuda::std::is_integral_v<out_t> &&
                        cuda::std::is_floating_point_v<promote_half_t<input_t>>),
                      "Nested FIR filter() with floating-point samples and integral taps is unsupported. "
                      "Use floating-point taps or assign filter() directly to a floating-point tensor.");

        if (!detail::EnterLifecycle(lifecycle_depth_)) {
          return;
        }

        InnerPreRun(std::forward<ShapeType>(shape), std::forward<Executor>(ex));     

        detail::AllocateTempTensor(tmp_out_, std::forward<Executor>(ex), out_dims_, &ptr);

        Exec(cuda::std::make_tuple(tmp_out_), std::forward<Executor>(ex));
      }
    
      template <typename ShapeType, typename Executor>
      __MATX_INLINE__ void InnerPostRun(ShapeType &&shape, Executor &&ex) const noexcept
      {
        if constexpr (is_matx_op<OpA>()) {
          a_.PostRun(std::forward<ShapeType>(shape), std::forward<Executor>(ex));
        }
      }

      template <typename ShapeType, typename Executor>
      __MATX_INLINE__ void PostRun(ShapeType &&shape, Executor &&ex) const noexcept
      {
        if (!detail::ExitLifecycle(lifecycle_depth_)) {
          return;
        }

        InnerPostRun(std::forward<ShapeType>(shape), std::forward<Executor>(ex));

        matxFree(ptr);
        ptr = nullptr;
      }        
  };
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
 * @tparam OpA
 *   Input type
 * @tparam NR
 *   Number of recursive coefficients
 * @tparam NNR
 *   Number of non-recursive coefficients
 * @tparam FilterType
 *   Type of filter
 *
 * @param a
 *   Input operator
 * @param h_rec
 *   Recursive coefficients
 * @param h_nonrec
 *   Non-recursive coefficients
 *
 **/
  template <typename OpA, size_t NR, size_t NNR, typename FilterType>
  __MATX_INLINE__ auto filter(const OpA &a, 
            const cuda::std::array<FilterType, NR> h_rec,
            const cuda::std::array<FilterType, NNR> h_nonrec) {
    return detail::FilterOp(a, h_rec, h_nonrec);
  }

}
