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

#pragma once

#include "matx/generators/generator1d.h"
#include "matx/core/bessel.h"
#include "matx/core/log.h"
#include <format>
#include <limits>
#include <string>
#include <type_traits>

namespace matx
{
  namespace detail {
    template <typename T> class Kaiser : public BaseOp<Kaiser<T>> {
      static_assert(cuda::std::is_same_v<T, float> || cuda::std::is_same_v<T, double>,
                    "kaiser() supports float and double window types");

      private:
        index_t size_;
        index_t len_;   // Length of the symmetric window the samples come from: size_, or size_ + 1 when periodic
        T beta_;
        T norm_;        // KaiserWindowNorm(beta_), computed once in T so the center sample is exactly 1

      public:
        using value_type = T;
        using matxop = bool;

#ifdef MATX_EN_JIT
        struct JIT_Storage {
          // No runtime members - size, beta and the normalization are made constexpr
        };

        JIT_Storage ToJITStorage() const {
          return JIT_Storage{};
        }

        // The normalization depends on T, so the class name includes it
        __MATX_INLINE__ std::string get_jit_class_name() const {
          return std::format("JITKaiser_{}_size{}_len{}_beta{}", type_to_string<T>(), size_, len_,
                             number_to_symbol(beta_));
        }

        __MATX_INLINE__ auto get_jit_op_str() const {
          std::string func_name = get_jit_class_name();

          // A float converts to double exactly, and std::format prints the shortest digits that convert back
          return cuda::std::make_tuple(
            func_name,
            std::format("template <typename T> struct {} {{\n"
                "  using value_type = T;\n"
                "  using matxop = bool;\n"
                "  constexpr static index_t size_ = {};\n"
                "  constexpr static index_t len_ = {};\n"
                "  constexpr static T beta_ = static_cast<T>({});\n"
                "  constexpr static T norm_ = static_cast<T>({});\n"
                "  template <typename CapType>\n"
                "  __MATX_INLINE__ __MATX_DEVICE__ auto operator()(index_t i) const\n"
                "  {{\n"
                "    return detail::ApplyGeneratorVecFunc<CapType, T>([](index_t idx) {{\n"
                "      if (size_ == 1) {{ return T(1); }}\n"
                "      return detail::KaiserWindowSample<T>(idx, len_, beta_, norm_);\n"
                "    }}, i);\n"
                "  }}\n"
                "  static __MATX_INLINE__ constexpr __MATX_DEVICE__ int32_t Rank() {{ return 1; }}\n"
                "  constexpr __MATX_INLINE__ __MATX_DEVICE__ index_t Size([[maybe_unused]] int dim) const {{ return size_; }}\n"
                "}};\n",
                func_name, size_, len_, static_cast<double>(beta_), static_cast<double>(norm_))
          );
        }
#endif

        __MATX_INLINE__ std::string str() const { return "kaiser"; }

        inline Kaiser(index_t size, double beta, bool sym) :
          size_(size),
          len_(sym ? size : size + 1),
          beta_(static_cast<T>(beta)),
          norm_(KaiserWindowNorm(static_cast<T>(beta)))
        {
          MATX_LOG_TRACE("Kaiser constructor: size={}, beta={}, sym={}", size, beta, sym);
        }

        template <typename CapType>
        inline __MATX_HOST__ __MATX_DEVICE__ auto operator()(index_t i) const
        {
          return detail::ApplyGeneratorVecFunc<CapType, T>([this](index_t idx) {
            if (size_ == 1) { return T(1); }
            return KaiserWindowSample<T>(idx, len_, beta_, norm_);
          }, i);
        }

        inline __MATX_HOST__ __MATX_DEVICE__ auto operator()(index_t i) const
        {
          return this->operator()<DefaultCapabilities>(i);
        }

        template <OperatorCapability Cap, typename InType>
        __MATX_INLINE__ __MATX_HOST__ auto get_capability([[maybe_unused]] InType &in) const {
          if constexpr (Cap == OperatorCapability::JIT_TYPE_QUERY) {
#ifdef MATX_EN_JIT
            return get_jit_class_name() + "<" + type_to_string<T>() + ">";
#else
            return "";
#endif
          }
          else if constexpr (Cap == OperatorCapability::SUPPORTS_JIT) {
#ifdef MATX_EN_JIT
            return true;
#else
            return false;
#endif
          }
          else if constexpr (Cap == OperatorCapability::JIT_CLASS_QUERY) {
#ifdef MATX_EN_JIT
            detail::register_jit_class(in, *this);
            return true;
#else
            return false;
#endif
          }
          else {
            return capability_attributes<Cap>::default_value;
          }
        }

        constexpr inline __MATX_HOST__ __MATX_DEVICE__ auto Size([[maybe_unused]] int dim) const
        {
          return size_;
        }
        static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() { return 1; }
    };
  }

  /**
   * Creates a Kaiser window operator of shape s with the window applied along
   * the specified dimension
   *
   * Sample n of an N-point symmetric Kaiser window is
   * I0(beta * sqrt(1 - r^2)) / I0(beta) with r = 2n / (N - 1) - 1, where I0 is
   * the zeroth-order modified Bessel function of the first kind. beta trades
   * mainlobe width for sidelobe level: 0 gives a rectangular window, and larger
   * values lower the sidelobes and widen the mainlobe. A periodic window
   * (sym = false) is the first N samples of an (N + 1)-point symmetric window.
   *
   * Like other separable windows, a 2D window is the product of two 1D
   * windows, e.g. `kaiser<0>({R, C}, 6.0) * kaiser<1>({R, C}, 6.0)`.
   *
   * @tparam Dim
   *   Dimension to create window over
   * @tparam T
   *   Data type of the window (float or double)
   * @tparam ShapeType
   *   Type of the shape, deduced from s
   *
   * @param s
   *   The shape of the tensor
   * @param beta
   *   Shape parameter; must be non-negative and no larger than the largest finite value of T
   * @param sym
   *   When true, generate a symmetric window for filter design. When false, generate a periodic window for
   *   spectral analysis.
   *
   * @throws matxInvalidParameter if beta is negative, NaN, or larger than the largest finite value of T
   *
   * Returns values for a Kaiser window across the selected dimension.
   */
  template <int Dim, typename T = float, typename ShapeType>
    requires (!cuda::std::is_array_v<remove_cvref_t<ShapeType>>)
  inline auto kaiser(ShapeType &&s, double beta, bool sym = true)
  {
    constexpr int RANK = cuda::std::tuple_size<cuda::std::decay_t<ShapeType>>::value;
    static_assert(RANK > Dim);
    // beta is converted to T, so it must also be finite in T: a larger value would not convert to a finite number
    if (!(beta >= 0.0 && beta <= static_cast<double>(std::numeric_limits<T>::max()))) {
      MATX_THROW(matxInvalidParameter, "kaiser: beta must be non-negative and no larger than the largest finite T");
    }
    detail::Kaiser<T> k(*(s.begin() + Dim), beta, sym);
    return detail::matxGenerator1D_t<detail::Kaiser<T>, Dim, ShapeType>(std::forward<ShapeType>(s), k);
  }

  /**
   * Creates a Kaiser window operator of C-array shape s with the window
   * applied along the specified dimension
   *
   * @tparam Dim
   *   Dimension to create window over
   * @tparam T
   *   Data type of the window (float or double)
   * @tparam RANK
   *   The RANK of the shape, can be deduced from shape
   *
   * @param s
   *   C array representing shape of the tensor
   * @param beta
   *   Shape parameter; must be non-negative and no larger than the largest finite value of T
   * @param sym
   *   When true, generate a symmetric window for filter design. When false, generate a periodic window for
   *   spectral analysis.
   *
   * @throws matxInvalidParameter if beta is negative, NaN, or larger than the largest finite value of T
   *
   * Returns values for a Kaiser window across the selected dimension.
   */
  template <int Dim, typename T = float, int RANK>
  inline auto kaiser(const index_t (&s)[RANK], double beta, bool sym = true)
  {
    return kaiser<Dim, T>(detail::to_array(s), beta, sym);
  }
} // end namespace matx
