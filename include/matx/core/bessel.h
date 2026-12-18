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

// The modified Bessel function I0 and the Kaiser window built on it. Host, device and JIT code share these functions
// (this header is part of matx/core/jit_includes.h), so every executor computes the same values. Each precision is
// evaluated in its own type: the float functions use no double arithmetic.

#include <cuda/std/cmath>
#include <cuda/std/type_traits>
#include "matx/core/defines.h"

namespace matx {
namespace detail {

// I0 is evaluated from its power series below this argument and from its asymptotic expansion at or above it. The
// split points and term counts keep the truncation error of each part below a quarter of the type's epsilon.
template <typename T>
inline constexpr T BesselI0Split = cuda::std::is_same_v<T, float> ? T(12) : T(24);

/**
 * I0(x) = sum_{k>=0} (x^2/4)^k / (k!)^2 for 0 <= x < BesselI0Split<T>, summed in nested form,
 * 1 + q/1^2 (1 + q/2^2 (1 + ... (1 + q/N^2))) with q = x^2/4. Every term is positive, so nothing cancels; the
 * error grows with x like I0's sensitivity to its argument, to about 6 (float) and 13 (double) units in the last
 * place just below the split.
 */
template <typename T>
__MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ T BesselI0Series(T x)
{
  constexpr int NumTerms = cuda::std::is_same_v<T, float> ? 17 : 37;
  const T h = x * T(0.5);
  const T q = h * h;
  T s = T(1);
  MATX_LOOP_UNROLL
  for (int k = NumTerms; k >= 1; k--) {
    // 1 / k^2 is a constant once the loop is unrolled
    s = cuda::std::fma(s, q * (T(1) / static_cast<T>(k * k)), T(1));
  }
  return s;
}

/**
 * e^{-x} I0(x) for x >= BesselI0Split<T>, from the asymptotic expansion
 * e^{-x} I0(x) ~ (2 pi x)^{-1/2} sum_{k>=0} prod_{j=1}^{k} (2j-1)^2 / (8 j x), in nested form like
 * BesselI0Series. Valid for every finite x >= BesselI0Split<T>.
 */
template <typename T>
__MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ T BesselI0eAsymptotic(T x)
{
  constexpr int NumTerms = cuda::std::is_same_v<T, float> ? 8 : 19;
  const T r = T(1) / x;
  T s = T(1);
  MATX_LOOP_UNROLL
  for (int k = NumTerms; k >= 1; k--) {
    s = cuda::std::fma(s, r * (static_cast<T>((2 * k - 1) * (2 * k - 1)) / static_cast<T>(8 * k)), T(1));
  }
  // sqrt(2 pi) sqrt(x) rather than sqrt(2 pi x): 2 pi x overflows for x above the type's maximum / (2 pi)
  return s / (T(2.5066282746310005024157652848110) * cuda::std::sqrt(x));
}

/**
 * Normalization for KaiserWindowSample: I0(beta) when beta < BesselI0Split<T>, else e^{-beta} I0(beta), which
 * is finite and nonzero for every finite beta.
 */
template <typename T>
__MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ T KaiserWindowNorm(T beta)
{
  return beta < BesselI0Split<T> ? BesselI0Series(beta) : BesselI0eAsymptotic(beta);
}

/**
 * Sample idx of a symmetric Kaiser window of len >= 2 points, I0(beta s) / I0(beta) with
 * s = sqrt(1 - r^2) = 2 sqrt(idx (len - 1 - idx)) / (len - 1) and r = 2 idx / (len - 1) - 1. norm is
 * KaiserWindowNorm(beta). s depends on idx only through the symmetric product idx (len - 1 - idx) and r only
 * through its square, so the window is exactly symmetric. At the center (odd len), s is exactly 1 and r is 0, so
 * the sample is exactly 1.
 */
template <typename T>
__MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ T KaiserWindowSample(index_t idx, index_t len, T beta, T norm)
{
  const T s = T(2) * cuda::std::sqrt(static_cast<T>(idx) * static_cast<T>(len - 1 - idx)) / static_cast<T>(len - 1);
  const T a = beta * s;
  if (beta < BesselI0Split<T>) {
    return BesselI0Series(a) / norm;
  }
  // I0(a) / I0(beta) = m e^d / [e^{-beta} I0(beta)], with m = I0(a), d = -beta when a < BesselI0Split<T> and
  // m = e^{-a} I0(a), d = a - beta otherwise. m / norm stays finite. e^d is applied last, as e^{d/2} twice: e^{d/2}
  // is a normal number whenever the sample is representable, so a sample in the subnormal range loses precision only
  // in the final multiply instead of flushing to zero when e^d alone underflows.
  const bool series = a < BesselI0Split<T>;
  const T m = series ? BesselI0Series(a) : BesselI0eAsymptotic(a);
  // a - beta = -beta (1 - s) = -beta r^2 / (1 + s), computed from the distance r to the center. Near the center of a
  // long window s rounds to 1 or within a few epsilons of it, so a - beta itself would keep none of the digits of
  // 1 - s, which beta can scale far above 1.
  const T r = static_cast<T>(2 * idx - (len - 1)) / static_cast<T>(len - 1);
  const T d = series ? -beta : -beta * (r * r / (T(1) + s));
  const T e = cuda::std::exp(T(0.5) * d);
  return m / norm * e * e;
}

} // end namespace detail
} // end namespace matx
