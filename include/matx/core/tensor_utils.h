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

#include <cuda/std/tuple>
#include <cuda/std/__algorithm/copy.h>
#include <functional>

#include "matx/core/nvtx.h"
#include "matx/core/dlpack.h"
#include "matx/core/capabilities.h"
#include "matx/core/make_tensor.h"
#include "matx/transforms/copy.h"
#include <cuda/std/__algorithm/max.h>

namespace matx
{


  static constexpr bool PRINT_ON_DEVICE = false;      ///< print() uses printf on device
  inline unsigned int PRINT_PRECISION = 4;            ///< control PrintVal()'s precision

  /**
   * Print formatting type specifier.  Default: MATX_PRINT_FORMAT_DEFAULT
   */
  enum PrintFormatType
  {
    /// Original MATX print formatting
    MATX_PRINT_FORMAT_DEFAULT,

    /// Print formatting allowing cut&paste as MATLAB or Octave multi-dimensional matrix
    MATX_PRINT_FORMAT_MLAB,

    /// Print formatting allowing cut&paste as Python list or list of lists
    MATX_PRINT_FORMAT_PYTHON
  };
  inline enum PrintFormatType PRINT_FORMAT_TYPE = MATX_PRINT_FORMAT_DEFAULT;

    /**
   * @brief Returns Total Size of the Operation
   *
   * @param op Operator
   * @return size_t size of data
   */
  template <typename Op>
  index_t TotalSize(const Op &op) {
    MATX_NVTX_START("", matx::MATX_NVTX_LOG_API)

    if constexpr (is_tensor_view_v<Op>) {
      return static_cast<index_t>(op.TotalSize());
    }
    else {
      index_t total = 1;
      for (int i = 0; i < op.Rank(); i++) {
        total *= op.Size(i);
      }

      return total;
    }
  }

  namespace detail {
  /**
   * @brief Number of batches of a transform over the last inner_dims dimensions
   * of op: the product of its other (leading) extents.
   *
   * The count must itself fit index_t. That always holds with a 64-bit index_t,
   * and for storage-backed operands when offset_t is also 32-bit. With
   * MATX_BUILD_32_BIT_SIZES (32-bit index_t, 64-bit offset_t) it means fewer
   * than 2^31 batches, which the kernels' index_t batch indexing assumes too.
   *
   * @param op Operator
   * @param inner_dims Number of trailing dimensions each batch covers
   * @return Batch count
   */
  template <typename Op>
  index_t BatchCount(const Op &op, int inner_dims = 1)
  {
    index_t batches = 1;
    for (int d = 0; d < op.Rank() - inner_dims; d++) {
      batches *= op.Size(d);
    }
    return batches;
  }
  } // namespace detail


  /**
   * @brief finds the size of the largest dim of the tensor
   *core/tensor_utils.h
   * @param op Operator
   * @return size of largest dim
   */
  template <typename Op>
  index_t LargestDimSize(const Op &op) {
    MATX_NVTX_START("", matx::MATX_NVTX_LOG_API)
    index_t maxSize = op.Size(0);

    for (int i = 1; i < op.Rank(); i++)
    {
      maxSize = cuda::std::max(op.Size(i), maxSize);
    }

    return maxSize;
  }

  namespace detail {


    template <typename T> __MATX_INLINE__ std::string to_short_str() {
      if constexpr (!is_complex_v<T>) {
        if constexpr (cuda::std::is_same_v<T, bool>)
          return "b";
        if constexpr (cuda::std::is_same_v<T, int32_t>)
          return "i32";
        if constexpr (cuda::std::is_same_v<T, uint32_t>)
          return "u32";
        if constexpr (cuda::std::is_same_v<T, int64_t>)
          return "i64";
        if constexpr (cuda::std::is_same_v<T, uint64_t>)
          return "u64";
        if constexpr (cuda::std::is_same_v<T, float>)
          return "f32";
        if constexpr (cuda::std::is_same_v<T, double>)
          return "f64";
        if constexpr (cuda::std::is_same_v<T, matxFp16>)
          return "f16";
        if constexpr (cuda::std::is_same_v<T, matxBf16>)
          return "bf16";
        else
          return "x" + std::to_string(sizeof(T)*8);
      }
      else {
        if constexpr (cuda::std::is_same_v<T, matxFp16ComplexPlanar>)
          return "f16cp";
        if constexpr (cuda::std::is_same_v<T, matxBf16ComplexPlanar>)
          return "bf16cp";
        if constexpr (cuda::std::is_same_v<T, matxFp16Complex>)
          return "f16c";
        if constexpr (cuda::std::is_same_v<T, matxBf16Complex>)
          return "bf16c";
        if constexpr (cuda::std::is_same_v<typename T::value_type, int32_t>)
          return "i32c";
        if constexpr (cuda::std::is_same_v<typename T::value_type, uint32_t>)
          return "u32c";
        if constexpr (cuda::std::is_same_v<typename T::value_type, int64_t>)
          return "i64c";
        if constexpr (cuda::std::is_same_v<typename T::value_type, uint64_t>)
          return "u64c";
        if constexpr (cuda::std::is_same_v<typename T::value_type, float>)
          return "f32c";
        if constexpr (cuda::std::is_same_v<typename T::value_type, double>)
          return "f64c";
        else
          return "x" + std::to_string(sizeof(typename T::value_type)*8) + "c";
      }
    }

    template <class T>
    __MATX_INLINE__ __MATX_HOST__  auto get_type_str( [[maybe_unused]] T op) {
      if constexpr (is_matx_op<T>()) {
        return op.str();
      } else {
        // This should be a scalar value
        return "S_" + to_short_str<T>();
      }
    }


    template <typename T, typename I, int32_t R>
    void UpdateIndices(const T& op, cuda::std::array<I, R> &idx, int res) {
      for (int32_t r = T::Rank() - res - 1; r >= 0; r--) {
        idx[r]++;
        if (idx[r] == op.Size(r)) {
          idx[r] = 0;
        }
        else {
          return;
        }
      }
    }


    template <typename T> constexpr DLDataType TypeToDLPackType()
    {
      using BaseT = cuda::std::remove_cv_t<T>;
      using LaneInfo = DLPackLaneInfo<BaseT>;
      using ScalarT = typename LaneInfo::scalar_type;
      constexpr uint16_t lanes = LaneInfo::lanes;

      if constexpr (cuda::std::is_same_v<ScalarT, cuda::std::complex<float>> ||
                    cuda::std::is_same_v<ScalarT, std::complex<float>>)
        return {kDLComplex, 64, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, cuda::std::complex<double>> ||
                    cuda::std::is_same_v<ScalarT, std::complex<double>>)
        return {kDLComplex, 128, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, matxFp16>)
        return {kDLFloat, 16, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, matxBf16>)
        return {kDLBfloat, 16, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, matxFp16Complex>)
        return {kDLComplex, 32, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, matxBf16Complex>)
        return {kDLComplex, 32, lanes}; // Wrong, but no other choice
      if constexpr (cuda::std::is_same_v<ScalarT, matxFp16ComplexPlanar>)
        return {kDLComplex, 32, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, matxBf16ComplexPlanar>)
        return {kDLComplex, 32, lanes}; // Wrong, but no other choice
      if constexpr (cuda::std::is_same_v<ScalarT, float>)
        return {kDLFloat, 32, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, double>)
        return {kDLFloat, 64, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, int8_t>)
        return {kDLInt, 8, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, int16_t>)
        return {kDLInt, 16, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, int32_t>)
        return {kDLInt, 32, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, int64_t>)
        return {kDLInt, 64, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, uint8_t>)
        return {kDLUInt, 8, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, uint16_t>)
        return {kDLUInt, 16, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, uint32_t>)
        return {kDLUInt, 32, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, uint64_t>)
        return {kDLUInt, 64, lanes};
      if constexpr (cuda::std::is_same_v<ScalarT, bool>)
  #if DLPACK_VERSION >= 80
        return {kDLBool, 8, lanes};
  #else
        return {kDLUInt, 8, lanes};
  #endif

      return {kDLOpaqueHandle, 1, lanes};
    }


  template <typename Op, typename Executor>
  auto OpToTensor(Op &&op, [[maybe_unused]] const Executor &exec) {
    if constexpr (is_matx_transform_op<Op>()) {
      // We can assume that if a transform is passed to the input then PreRun has already completed
      // on the transform and we can use the internal pointer
      return make_tensor<typename Op::value_type>(op.Data(), Shape(op));
    }
    else if constexpr (!is_tensor_view_v<Op>) {
      if constexpr (is_cuda_executor_v<Executor>) {
        return make_tensor<remove_cvref_t<Op>>(op.Shape(), MATX_ASYNC_DEVICE_MEMORY, exec.getStream());
      } else {
        return make_tensor<remove_cvref_t<Op>>(op.Shape(), MATX_HOST_MALLOC_MEMORY);
      }
    } else {
      return op;
    }
  }

  /**
   * Get a transposed view of a tensor or operator into a user-supplied buffer
   *
   * @param tp
   *   Pointer to pre-allocated memory
   * @param a
   *   Tensor to transpose
   * @param exec
   *   Executor
   */
  template <typename TensorType, typename Executor>
  __MATX_INLINE__ auto
  TransposeCopy(typename TensorType::value_type *tp, const TensorType &a, const Executor &exec)
  {
    MATX_NVTX_START("", matx::MATX_NVTX_LOG_INTERNAL)

    auto pa = transpose_matrix(a);
    auto tv = make_tensor(tp, pa.Shape());
    matx::copy(tv, pa, exec);
    return tv;
  }

  }

}
