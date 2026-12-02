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

// Test-only helpers for the batched streaming-object tests: per-row test
// signals, the memory layouts feed() segments are drawn from, and the time
// windows of those layouts. Not part of the public MatX headers.

#include "matx.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace matx {
namespace test {

// How batched feed() segments are laid out in memory.
enum class SegLayout {
  Dense,      // time windows of a dense [batch..., N] tensor (the CUDA
              // two-segment input)
  PaddedRows, // time windows of a [batch..., N + 5] tensor: unit time stride,
              // but a row stride unlike both N and the retain buffer's (still
              // the two-segment input)
  Strided,    // stride-2 time views (the concat fallback)
};

inline const char *SegLayoutName(SegLayout l)
{
  switch (l) {
    case SegLayout::Dense: return "dense";
    case SegLayout::PaddedRows: return "padded_rows";
    default: return "strided";
  }
}

template <size_t BATCH_RANK>
index_t BatchRows(const cuda::std::array<index_t, BATCH_RANK> &batch)
{
  index_t rows = 1;
  for (size_t d = 0; d < BATCH_RANK; d++) {
    rows *= batch[d];
  }
  return rows;
}

template <size_t BATCH_RANK>
std::string BatchStr(const cuda::std::array<index_t, BATCH_RANK> &batch)
{
  std::string s = "{";
  for (size_t d = 0; d < BATCH_RANK; d++) {
    s += (d ? "," : "") + std::to_string(batch[d]);
  }
  return s + "}";
}

// Sample i of batch row r (rows in row-major order of the batch dimensions).
// Every row mixes different tones, so a stream that reads another row's
// history or segment shows up as an error.
template <typename T>
T BatchedSample(index_t r, index_t i)
{
  using S = typename inner_op_type_t<T>::type;
  const S t = static_cast<S>(i);
  const S rr = static_cast<S>(r);
  const S re = std::sin(S(0.05) * (S(1) + S(0.13) * rr) * t) +
               S(0.4) * std::sin(S(0.2) * t + S(0.7) * rr) + S(1e-4) * t + S(0.01) * rr;
  if constexpr (is_complex_v<T>) {
    return T{re, std::cos(S(0.03) * (S(1) + S(0.1) * rr) * t) - S(0.05) * rr};
  } else {
    return re;
  }
}

// A [batch..., W] tensor holding BatchedSample(r, i) at time index i * step
// (i < N) of each row, and zeros elsewhere.
template <typename T, size_t BATCH_RANK>
auto MakeBatchedSignal(const cuda::std::array<index_t, BATCH_RANK> &batch, index_t N,
                       index_t W, index_t step)
{
  constexpr int RANK = static_cast<int>(BATCH_RANK) + 1;
  cuda::std::array<index_t, RANK> shape{};
  for (size_t d = 0; d < BATCH_RANK; d++) {
    shape[d] = batch[d];
  }
  shape[RANK - 1] = W;
  auto t = make_tensor<T>(shape);
  T *p = t.Data();
  const index_t rows = BatchRows(batch);
  for (index_t r = 0; r < rows; r++) {
    for (index_t w = 0; w < W; w++) {
      p[r * W + w] = T{};
    }
    for (index_t i = 0; i < N; i++) {
      p[r * W + i * step] = BatchedSample<T>(r, i);
    }
  }
  return t;
}

// Store for `layout` holding N samples per row: [batch..., N], [batch..., N+5]
// or [batch..., 2N] at time stride 2.
template <typename T, size_t BATCH_RANK>
auto MakeSegmentStore(const cuda::std::array<index_t, BATCH_RANK> &batch, index_t N,
                      SegLayout layout)
{
  switch (layout) {
    case SegLayout::PaddedRows: return MakeBatchedSignal<T>(batch, N, N + 5, 1);
    case SegLayout::Strided: return MakeBatchedSignal<T>(batch, N, 2 * N, 2);
    default: return MakeBatchedSignal<T>(batch, N, N, 1);
  }
}

// Returns fn(segment), where segment is the time window [g, g + n) of a store
// made by MakeSegmentStore for `layout`.
template <typename Store, typename Fn>
auto WithSegment(const Store &store, SegLayout layout, index_t g, index_t n, Fn &&fn)
{
  constexpr int RANK = Store::Rank();
  if (layout == SegLayout::Strided) {
    cuda::std::array<index_t, RANK> starts{}, ends{}, strides{};
    for (int d = 0; d < RANK; d++) {
      ends[d] = matxEnd;
      strides[d] = 1;
    }
    starts[RANK - 1] = 2 * g;
    ends[RANK - 1] = 2 * (g + n);
    strides[RANK - 1] = 2;
    return fn(slice(store, starts, ends, strides));
  }
  return fn(detail::SliceLastDim(store, g, g + n));
}

// Shape [batch..., len].
template <size_t BATCH_RANK>
auto BatchedShape(const cuda::std::array<index_t, BATCH_RANK> &batch, index_t len)
{
  return detail::StreamBufferShape<static_cast<int>(BATCH_RANK)>(batch, len);
}

// The larger of a running maximum and x, keeping NaN. std::max(running, NaN)
// returns running, because every comparison with NaN is false, so a NaN output
// would read as zero error. Here the result stays NaN once either value is NaN,
// and the callers' `err < tolerance` checks then fail.
template <typename T>
T NanMax(T running, T x)
{
  if (std::isnan(running) || std::isnan(x)) {
    return std::numeric_limits<T>::quiet_NaN();
  }
  return std::max(running, x);
}

// Largest |a - b| and |b| over the n leading elements of two contiguous
// tensors; NaN if any of them is NaN (see NanMax).
template <typename A, typename B>
void MaxAbsErr(const A &a, const B &b, index_t n, double &max_err, double &max_abs)
{
  max_err = 0.0;
  max_abs = 0.0;
  for (index_t i = 0; i < n; i++) {
    max_abs = NanMax(max_abs, static_cast<double>(cuda::std::abs(b.Data()[i])));
    max_err = NanMax(max_err, static_cast<double>(cuda::std::abs(a.Data()[i] - b.Data()[i])));
  }
}

}  // namespace test
}  // namespace matx
