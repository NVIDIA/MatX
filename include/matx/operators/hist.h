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


#include "matx/core/type_utils.h"
#include "matx/operators/base_operator.h"
#include "matx/transforms/cub.h"

namespace matx {



namespace detail {
  template<typename OpA>
  class HistOp : public BaseOp<HistOp<OpA>>
  {
    private:
      typename detail::base_type_t<OpA> a_;
      typename OpA::value_type lower_;
      typename OpA::value_type upper_;
      int num_levels_;
      mutable uint8_t lifecycle_depth_ = 0;
      cuda::std::array<index_t, OpA::Rank()> out_dims_;
      // TODO: Support index_t as an accumulation type for hist().
      mutable detail::tensor_impl_t<int, OpA::Rank()> tmp_out_;
      mutable int *ptr = nullptr;

    public:
      using matxop = bool;
      using value_type = int;
      using matx_transform_op = bool;
      using hist_xform_op = bool;

      __MATX_INLINE__ std::string str() const { return "hist()"; }
      __MATX_INLINE__ HistOp(const OpA &a, typename OpA::value_type lower, typename OpA::value_type upper, int num_levels) : 
          a_(a), lower_(lower), upper_(upper), num_levels_(num_levels) { 
        MATX_LOG_TRACE("{} constructor: num_levels={}", str(), num_levels);
        for (int r = 0; r < Rank(); r++) {
          out_dims_[r] = a_.Size(r);
        }

        out_dims_[out_dims_.size() - 1] = num_levels_ - 1;
      }

      __MATX_HOST__ __MATX_INLINE__ auto Data() const noexcept { return ptr; }

      template <typename CapType, typename... Is>
      __MATX_INLINE__ __MATX_DEVICE__ __MATX_HOST__ decltype(auto) operator()(Is... indices) const {
        return tmp_out_.template operator()<CapType>(indices...);
      };

      template <typename... Is>
      __MATX_INLINE__ __MATX_DEVICE__ __MATX_HOST__ decltype(auto) operator()(Is... indices) const {
        return this->operator()<DefaultCapabilities>(indices...);
      };

      template <OperatorCapability Cap, typename InType>
      __MATX_INLINE__ __MATX_HOST__ auto get_capability([[maybe_unused]] InType& in) const {
        auto self_has_cap = capability_attributes<Cap>::default_value;
        return combine_capabilities<Cap>(self_has_cap, detail::get_operator_capability<Cap>(a_, in));
      }

      constexpr __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ index_t Size(int dim) const
      {
        return out_dims_[dim];
      }

      static __MATX_INLINE__ constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank()
      {
        return OpA::Rank();
      }

      template <typename Out, typename Executor>
      void Exec(Out &&out, Executor &&ex) const {
        static_assert(is_cuda_executor_v<Executor>, "hist() only supports the CUDA executor currently"); 

        hist_impl(cuda::std::get<0>(out), a_, lower_, upper_, num_levels_, ex.getStream());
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
 * Compute a histogram of rows in a tensor
 *
 * Computes a histogram with the given number of levels and upper/lower limits.
 * The number of levels is explicitly passed in, and the output must be large
 * enough to hold all levels.
 * Each bin contains elements falling within idx*(upper-lower)/a.out.Lsize(). In 
 * other words, each bin is as large as the difference between the upper and lower
 * bounds and the number of bins
 *
 * @tparam InputOperator
 *   Type of histogram input
 * @param a
 *   Input operator
 * @param lower
 *   Lower limit
 * @param upper
 *   Upper limit
 * @param num_levels
 *   Number of levels
 */
template <typename InputOperator>
__MATX_INLINE__ auto hist(const InputOperator &a,
          const typename InputOperator::value_type lower,
          const typename InputOperator::value_type upper,
          int num_levels) {
  return detail::HistOp(a, lower, upper, num_levels);
}

}
