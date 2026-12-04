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

// Test for the ChannelizePolyStream object. Streaming a signal in chunks
// (feed() ... flush()) and concatenating the produced block outputs must equal a
// single one-shot channelize_poly over the whole input.

#include "matx.h"
#include "matx/streaming/channelize_poly_stream.h"

#include "gtest/gtest.h"
#include "prerun_tester.h"
#include "streaming_batch_utils.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include <cuda/std/complex>

using namespace matx;
using namespace matx::test;

namespace {

// Streams the signal using the cyclic chunk-size schedule `chunks` (a
// single-entry schedule is a fixed chunk size). With `strided`, each segment
// is a stride-2 view, which feed() reads through concat rather than the
// unit-stride two-segment path. The filter and the complex output use the
// input's real scalar precision.
template <typename InT, typename Exec>
bool run_case(Exec &exec, index_t N, index_t M, index_t D, index_t L,
              const std::vector<index_t> &chunks, bool strided = false)
{
  using FiltT = typename inner_op_type_t<InT>::type;
  using OutT = cuda::std::complex<FiltT>;
  std::string sched;
  for (auto c : chunks) { sched += std::to_string(c) + ","; }

  auto h = make_tensor<FiltT>({L});
  for (index_t k = 0; k < L; ++k) {
    h(k) = std::cos(FiltT(0.11) * static_cast<FiltT>(k)) *
           std::exp(FiltT(-0.004) * static_cast<FiltT>(k));
  }
  auto sig = make_tensor<InT>({N});
  for (index_t n = 0; n < N; ++n) {
    const FiltT t = static_cast<FiltT>(n);
    if constexpr (is_complex_v<InT>) {
      sig(n) = InT{std::sin(FiltT(0.05) * t) + FiltT(0.3) * std::sin(FiltT(0.17) * t),
                   std::cos(FiltT(0.03) * t) - FiltT(0.2) * std::sin(FiltT(0.23) * t)};
    } else {
      sig(n) = std::sin(FiltT(0.05) * t) + FiltT(0.3) * std::sin(FiltT(0.17) * t) + FiltT(1e-4) * t;
    }
  }

  tensor_t<InT, 1> sig_strided;
  if (strided) {
    make_tensor(sig_strided, {2 * N});
    (slice(sig_strided, {0}, {2 * N}, {2}) = sig).run(exec);
  }

  const index_t T = (N + D - 1) / D; // full number of output blocks per channel
  auto y_full = make_tensor<OutT>({T, M});
  (y_full = channelize_poly(sig, h, M, D)).run(exec);

  const index_t max_chunk = *std::max_element(chunks.begin(), chunks.end());
  auto stream_obj = make_channelize_poly_stream<InT>(h, {.num_channels = M, .decimation_factor = D}, exec);
  auto frame = make_tensor<OutT>({stream_obj.max_output(max_chunk), M});
  auto acc = make_tensor<OutT>({T, M});

  index_t off = 0;
  size_t ci = 0;
  for (index_t g = 0; g < N; ) {
    const index_t nl = std::min(chunks[ci++ % chunks.size()], N - g);
    const index_t cnt = strided
        ? stream_obj.feed(slice(sig_strided, {2 * g}, {2 * (g + nl)}, {2}), frame)
        : stream_obj.feed(slice(sig, {g}, {g + nl}), frame);
    g += nl;
    if (cnt > 0) {
      (slice(acc, {off, 0}, {off + cnt, M}) = slice(frame, {0, 0}, {cnt, M})).run(exec);
    }
    off += cnt;
  }
  const index_t tcnt = stream_obj.flush(frame);
  if (tcnt > 0) {
    (slice(acc, {off, 0}, {off + tcnt, M}) = slice(frame, {0, 0}, {tcnt, M})).run(exec);
  }
  off += tcnt;
  exec.sync();

  EXPECT_EQ(off, T) << "M=" << M << " D=" << D << " chunks=" << sched << " strided=" << strided;
  if (off != T) return false;

  double max_abs = 0.0, max_err = 0.0;
  for (index_t t = 0; t < T; ++t) {
    for (index_t c = 0; c < M; ++c) {
      const OutT ref = y_full(t, c);
      const OutT got = acc(t, c);
      max_abs = NanMax(max_abs, static_cast<double>(cuda::std::abs(ref)));
      max_err = NanMax(max_err, static_cast<double>(cuda::std::abs(got - ref)));
    }
  }
  const double tol = std::is_same_v<FiltT, double> ? 1e-10 : 1e-3;
  const bool ok = max_err < tol * (1.0 + max_abs);
  EXPECT_TRUE(ok) << "M=" << M << " D=" << D << " chunks=" << sched << " strided=" << strided
                  << " max_err=" << max_err << " max_abs=" << max_abs;
  return ok;
}

// Fixed-chunk convenience wrapper.
template <typename InT, typename Exec>
bool run_case(Exec &exec, index_t N, index_t M, index_t D, index_t L,
              index_t chunk)
{
  return run_case<InT>(exec, N, M, D, L, std::vector<index_t>{chunk});
}

template <typename InT>
void sweep(cudaExecutor &exec)
{
  struct Cfg { index_t M, D; };
  const index_t N = 4096;
  for (Cfg c : {Cfg{4, 4}, Cfg{8, 8},           // maximally decimated
                Cfg{8, 4}, Cfg{8, 2},           // integer oversampled
                Cfg{6, 4}, Cfg{8, 6}, Cfg{9, 6}}) { // rational oversampled
    const index_t L = 4 * c.M; // P = 4 taps/branch
    for (index_t chunk : {index_t(1), index_t(2), index_t(3), index_t(7),
                          index_t(16), index_t(64), index_t(250), index_t(1000)}) {
      run_case<InT>(exec, N, c.M, c.D, L, chunk);
    }
  }
  // Degenerate M==D==1, L==1: history and lcm padding are both zero, so the
  // object's retain capacity floor (avoid a zero-size allocation) is what is
  // exercised here.
  run_case<InT>(exec, 100, 1, 1, 1, 7);
}

// Exercise streaming through every non-fused filter-kernel family. See the
// matching dispatch rationale in ChannelizePoly.cu (OutputElemWindow tests).
// Keep this separate from the small-configuration chunk sweep so the
// large-filter Generic cases do not run thousands of one-sample feeds.
template <typename InT>
void large_dispatch_sweep(cudaExecutor &exec)
{
  struct Cfg { index_t M, D, P; };
  const index_t N = 2051;
  for (Cfg c : {Cfg{12, 12, 8}, Cfg{64, 32, 8}, Cfg{256, 128, 8},
                Cfg{64, 32, 20}, Cfg{64, 64, 192}, Cfg{64, 48, 192}}) {
    const index_t L = c.P * c.M - 1; // partial final polyphase row
    for (index_t chunk : {index_t(7), index_t(113), index_t(509)}) {
      run_case<InT>(exec, N, c.M, c.D, L, chunk);
    }
  }
}

} // namespace

TEST(StreamingChannelize, RealInputMatchesOneShot)
{
  cudaExecutor exec{};
  sweep<float>(exec);
  large_dispatch_sweep<float>(exec);
}

TEST(StreamingChannelize, ComplexInputMatchesOneShot)
{
  cudaExecutor exec{};
  sweep<cuda::std::complex<float>>(exec);
  large_dispatch_sweep<cuda::std::complex<float>>(exec);
}

// Chunk sizes that vary across feeds: the lcm(M,D)-aligned retain length
// changes between consecutive feeds, so every (retain, chunk) handoff must
// keep the buffer start on the alignment lattice. Rational M/D included.
TEST(StreamingChannelize, VaryingChunkSchedule)
{
  cudaExecutor exec{};
  struct Cfg { index_t M, D; };
  const index_t N = 4096;
  const std::vector<std::vector<index_t>> schedules = {
      {1, 7, 64, 3, 1000, 2, 33},
      {1, 2, 3, 4, 5, 6, 7},
      {500, 1, 500, 2},
  };
  for (Cfg c : {Cfg{8, 8}, Cfg{8, 4}, Cfg{9, 6}}) {
    const index_t L = 4 * c.M;
    for (const auto &sched : schedules) {
      run_case<float>(exec, N, c.M, c.D, L, sched);
      run_case<cuda::std::complex<float>>(exec, N, c.M, c.D, L, sched);
    }
  }
}

// Non-unit-stride tensor segments take feed()'s concat fallback instead of
// the unit-stride two-segment input. The fused-leaf configurations come first;
// the rest reuse large_dispatch_sweep's to reach the non-fused filter kernels
// (whole-channel smem, tiled and generic).
TEST(StreamingChannelize, StridedSegmentsMatchOneShot)
{
  cudaExecutor exec{};
  struct Cfg { index_t M, D, P; };
  for (Cfg c : {Cfg{8, 8, 4}, Cfg{8, 4, 4}, Cfg{64, 64, 16}, Cfg{64, 32, 8},
                Cfg{12, 12, 8}, Cfg{256, 128, 8}, Cfg{64, 64, 192}, Cfg{64, 48, 192}}) {
    const index_t L = c.P * c.M;
    run_case<float>(exec, 2051, c.M, c.D, L, {113}, /*strided=*/true);
    run_case<cuda::std::complex<float>>(exec, 2051, c.M, c.D, L, {113}, /*strided=*/true);
  }
}

// The two-segment input for double and complex<double> signals (double filter,
// complex<double> output) through the fused leaves and each non-fused filter
// kernel, plus the concat fallback. complex<double> takes the generic kernel's
// per-element read instead of its per-output segment range (16-byte inputs).
TEST(StreamingChannelize, DoubleInputsMatchOneShot)
{
  cudaExecutor exec{};
  struct Cfg { index_t M, D, P; };
  for (Cfg c : {Cfg{4, 4, 4}, Cfg{8, 4, 4}, Cfg{9, 6, 4}, Cfg{6, 4, 4},
                Cfg{12, 12, 8}, Cfg{64, 32, 8}, Cfg{256, 128, 8},
                Cfg{64, 64, 192}, Cfg{64, 48, 192}}) {
    const index_t L = c.P * c.M - 1;
    for (bool strided : {false, true}) {
      run_case<double>(exec, 2051, c.M, c.D, L, {1, 7, 113, 509}, strided);
      run_case<cuda::std::complex<double>>(exec, 2051, c.M, c.D, L, {1, 7, 113, 509}, strided);
    }
  }
}

// A flush() that throws (mis-shaped output buffer) must not consume the
// stream: retrying with a correct buffer emits the trailing block.
TEST(StreamingChannelize, FlushRetryAfterFailure)
{
  cudaExecutor exec{};
  using T = float;
  using CT = cuda::std::complex<float>;
  const index_t N = 100, M = 4, D = 3, L = 16;
  auto h = make_tensor<T>({L});
  auto x = make_tensor<T>({N});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  for (index_t i = 0; i < N; i++) { x(i) = static_cast<float>(i + 1); }
  auto stream_obj = make_channelize_poly_stream<T>(h, {.num_channels = M, .decimation_factor = D}, exec);
  auto frame = make_tensor<CT>({stream_obj.max_output(N), M});
  auto wrong_width = make_tensor<CT>({stream_obj.max_output(N), M - 1});
  const index_t T_blocks = (N + D - 1) / D;
  const index_t fed = stream_obj.feed(x, frame);
  ASSERT_EQ(T_blocks - fed, 1); // a partial trailing block exists (N % D != 0)
  EXPECT_THROW(stream_obj.flush(wrong_width), detail::matxException);
  // The failed flush did not end the stream; a retry emits the trailing block.
  EXPECT_EQ(stream_obj.flush(frame), 1);
  EXPECT_EQ(stream_obj.flush(frame), 0);
  exec.sync();
}

// flush() ends the stream: a second flush() emits zero rows, feed() throws
// until reset(), and reset() restores the object for a fresh stream that
// reproduces the same counts.
TEST(StreamingChannelize, FlushEndsStream)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 100, M = 4, D = 3, L = 16;
  auto h = make_tensor<T>({L});
  auto x = make_tensor<T>({N});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  for (index_t i = 0; i < N; i++) { x(i) = static_cast<float>(i + 1); }
  auto stream_obj = make_channelize_poly_stream<T>(h, {.num_channels = M, .decimation_factor = D}, exec);
  auto frame = make_tensor<cuda::std::complex<float>>({stream_obj.max_output(N), M});
  const index_t T_blocks = (N + D - 1) / D; // one-shot block count
  const index_t fed = stream_obj.feed(x, frame);
  EXPECT_EQ(fed + stream_obj.flush(frame), T_blocks);
  EXPECT_EQ(stream_obj.flush(frame), 0);
  EXPECT_THROW(stream_obj.feed(x, frame), detail::matxException);
  stream_obj.reset();
  EXPECT_EQ(stream_obj.feed(x, frame), fed);
  EXPECT_EQ(stream_obj.flush(frame), T_blocks - fed);
  exec.sync();
}

// A transform-valued filter must be materialized once at construction, not
// indexed as an unmaterialized temporary, and the transform's arithmetic must
// land in the taps. conv1d(h, 2*ones, SAME) is a nested transform op equal to
// 2h, and channelize is linear in the filter, so the streamed result must be
// twice the one-shot over plain h.
TEST(StreamingChannelize, TransformValuedFilterMaterializes)
{
  cudaExecutor exec{};
  using T = float;
  using CT = cuda::std::complex<float>;
  const index_t N = 512, M = 8, D = 4, L = 4 * M, chunk = 40;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) {
    h(k) = std::cos(0.11f * static_cast<float>(k)) *
           std::exp(-0.004f * static_cast<float>(k));
  }
  auto sig = make_tensor<T>({N});
  for (index_t n = 0; n < N; n++) {
    const float t = static_cast<float>(n);
    sig(n) = std::sin(0.05f * t) + 0.3f * std::sin(0.17f * t) + 1e-4f * t;
  }
  const index_t T_blocks = (N + D - 1) / D;
  auto ref = make_tensor<CT>({T_blocks, M});
  (ref = channelize_poly(sig, h, M, D)).run(exec);

  auto filt_op = conv1d(h, 2.0f * ones<T>({1}), MATX_C_MODE_SAME); // nested transform == 2h
  auto stream_obj = make_channelize_poly_stream<T>(
      filt_op, {.num_channels = M, .decimation_factor = D}, exec);
  auto frame = make_tensor<CT>({stream_obj.max_output(chunk), M});
  auto acc = make_tensor<CT>({T_blocks, M});
  index_t off = 0;
  for (index_t g = 0; g < N; g += chunk) {
    const index_t nl = std::min(chunk, N - g);
    const index_t cnt = stream_obj.feed(slice(sig, {g}, {g + nl}), frame);
    if (cnt > 0) { (slice(acc, {off, 0}, {off + cnt, M}) = slice(frame, {0, 0}, {cnt, M})).run(exec); }
    off += cnt;
  }
  const index_t tcnt = stream_obj.flush(frame);
  if (tcnt > 0) { (slice(acc, {off, 0}, {off + tcnt, M}) = slice(frame, {0, 0}, {tcnt, M})).run(exec); }
  off += tcnt;
  exec.sync();
  ASSERT_EQ(off, T_blocks);
  // Expect twice the plain-h one-shot (the filter is 2h).
  float max_abs = 0.0f, max_err = 0.0f;
  for (index_t t = 0; t < T_blocks; t++) {
    for (index_t c = 0; c < M; c++) {
      const CT expected = 2.0f * ref(t, c);
      max_abs = NanMax(max_abs, cuda::std::abs(expected));
      max_err = NanMax(max_err, cuda::std::abs(acc(t, c) - expected));
    }
  }
  EXPECT_LT(max_err, 1e-3f * (1.0f + max_abs)) << "max_err=" << max_err;
}

// Directly verify the segment operator's PreRun/PostRun lifecycle is run
// exactly once per feed -- not skipped, not duplicated -- using the lifecycle
// probe. This is the contract feed()'s manual bracket must satisfy, and a value
// check alone cannot distinguish one lifecycle from two. The first feed uses
// the segment directly (retain empty); later feeds wrap it in the retain
// concatenation. Both paths must run the lifecycle exactly once. A final
// flush() (which has no segment) then reconstructs the full result, confirming
// the data retained from the operator segments is correct.
TEST(StreamingChannelize, SegmentLifecycleRunExactlyOnce)
{
  cudaExecutor exec{};
  using T = float;
  using CT = cuda::std::complex<float>;
  const index_t N = 200, M = 8, D = 4, L = 4 * M, chunk = 40;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  auto sig = make_tensor<T>({N});
  for (index_t n = 0; n < N; n++) { sig(n) = std::sin(0.11f * static_cast<float>(n)); }
  const index_t T_blocks = (N + D - 1) / D;
  auto ref = make_tensor<CT>({T_blocks, M});
  (ref = channelize_poly(sig, h, M, D)).run(exec);

  auto stream_obj = make_channelize_poly_stream<T>(
      h, {.num_channels = M, .decimation_factor = D}, exec);
  auto frame = make_tensor<CT>({stream_obj.max_output(chunk), M});
  auto acc = make_tensor<CT>({T_blocks, M});

  index_t off = 0;
  for (index_t g = 0; g < N; g += chunk) {
    const index_t nl = std::min(chunk, N - g);
    PreRunLifecycle seg_life;
    auto seg = make_prerun_tester(slice(sig, {g}, {g + nl}), seg_life);
    const index_t cnt = stream_obj.feed(seg, frame);
    if (cnt > 0) { (slice(acc, {off, 0}, {off + cnt, M}) = slice(frame, {0, 0}, {cnt, M})).run(exec); }
    off += cnt;
    // Counters are set host-side during feed(); assert without needing a sync.
    ExpectLifecycleClean(seg_life, "channelize segment feed at " + std::to_string(g));
  }
  // flush() ends the stream; it takes no segment, so nothing to probe here.
  const index_t tcnt = stream_obj.flush(frame);
  if (tcnt > 0) { (slice(acc, {off, 0}, {off + tcnt, M}) = slice(frame, {0, 0}, {tcnt, M})).run(exec); }
  off += tcnt;
  exec.sync();

  ASSERT_EQ(off, T_blocks);
  float max_abs = 0.0f, max_err = 0.0f;
  for (index_t t = 0; t < T_blocks; t++) {
    for (index_t c = 0; c < M; c++) {
      max_abs = NanMax(max_abs, cuda::std::abs(ref(t, c)));
      max_err = NanMax(max_err, cuda::std::abs(acc(t, c) - ref(t, c)));
    }
  }
  EXPECT_LT(max_err, 1e-3f * (1.0f + max_abs)) << "max_err=" << max_err;
}

// A feed rejected for an undersized output must not leave the segment's
// lifecycle unbalanced. The block count is validated before PreRun, so the
// throw happens before the segment lifecycle starts -- no PreRun without a
// matching PostRun, no leaked temporary. (With the old order, the probe would
// show prerun_count == 1 and postrun_count == 0.)
TEST(StreamingChannelize, RejectedFeedLeavesLifecycleBalanced)
{
  cudaExecutor exec{};
  using T = float;
  using CT = cuda::std::complex<float>;
  const index_t N = 80, M = 8, D = 4, L = 4 * M, chunk = 40;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  auto sig = make_tensor<T>({N});
  for (index_t n = 0; n < N; n++) { sig(n) = std::sin(0.11f * static_cast<float>(n)); }

  auto stream_obj = make_channelize_poly_stream<T>(
      h, {.num_channels = M, .decimation_factor = D}, exec);
  // Correct channel dim but far too few rows -> reject on the block count.
  auto tiny = make_tensor<CT>({1, M});
  PreRunLifecycle seg_life;
  auto seg = make_prerun_tester(slice(sig, {0}, {chunk}), seg_life);
  EXPECT_THROW(stream_obj.feed(seg, tiny), detail::matxException);
  // Validation precedes PreRun, so the lifecycle never started (0 calls).
  ExpectLifecycleClean(seg_life, "rejected channelize feed", /*expected_calls=*/0);
}

// A transform-valued SEGMENT must have its lifecycle run inside feed() so its
// temporary is materialized before the internal channelize reads it. Each fed
// segment is conv1d(chunk, [1], SAME) == chunk (a transform op), so the result
// must match a one-shot over the plain signal.
TEST(StreamingChannelize, TransformValuedSegmentMaterializes)
{
  cudaExecutor exec{};
  using T = float;
  using CT = cuda::std::complex<float>;
  const index_t N = 512, M = 8, D = 4, L = 4 * M, chunk = 40;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) {
    h(k) = std::cos(0.11f * static_cast<float>(k)) *
           std::exp(-0.004f * static_cast<float>(k));
  }
  auto sig = make_tensor<T>({N});
  for (index_t n = 0; n < N; n++) {
    const float t = static_cast<float>(n);
    sig(n) = std::sin(0.05f * t) + 0.3f * std::sin(0.17f * t) + 1e-4f * t;
  }
  const index_t T_blocks = (N + D - 1) / D;
  auto ref = make_tensor<CT>({T_blocks, M});
  (ref = channelize_poly(sig, h, M, D)).run(exec);

  auto stream_obj = make_channelize_poly_stream<T>(
      h, {.num_channels = M, .decimation_factor = D}, exec);
  auto frame = make_tensor<CT>({stream_obj.max_output(chunk), M});
  auto acc = make_tensor<CT>({T_blocks, M});
  index_t off = 0;
  for (index_t g = 0; g < N; g += chunk) {
    const index_t nl = std::min(chunk, N - g);
    // Transform-valued segment (equals the plain chunk).
    auto seg = conv1d(slice(sig, {g}, {g + nl}), ones<T>({1}), MATX_C_MODE_SAME);
    const index_t cnt = stream_obj.feed(seg, frame);
    if (cnt > 0) { (slice(acc, {off, 0}, {off + cnt, M}) = slice(frame, {0, 0}, {cnt, M})).run(exec); }
    off += cnt;
  }
  const index_t tcnt = stream_obj.flush(frame);
  if (tcnt > 0) { (slice(acc, {off, 0}, {off + tcnt, M}) = slice(frame, {0, 0}, {tcnt, M})).run(exec); }
  off += tcnt;
  exec.sync();
  ASSERT_EQ(off, T_blocks);
  float max_abs = 0.0f, max_err = 0.0f;
  for (index_t t = 0; t < T_blocks; t++) {
    for (index_t c = 0; c < M; c++) {
      max_abs = NanMax(max_abs, cuda::std::abs(ref(t, c)));
      max_err = NanMax(max_err, cuda::std::abs(acc(t, c) - ref(t, c)));
    }
  }
  EXPECT_LT(max_err, 1e-3f * (1.0f + max_abs)) << "max_err=" << max_err;
}

// Host-executor streaming: same contract on a HostExecutor (retain buffer is
// system-allocated; the host channelizer impl handles the out_elem_offset
// window). Reduced sweep: maximally decimated, integer- and rational-
// oversampled, real (R2C-equivalent) and complex input.
TEST(StreamingChannelize, HostExecutorMatchesOneShot)
{
  SingleThreadedHostExecutor exec{};
  struct Cfg { index_t M, D; };
  const index_t N = 1024;
  for (Cfg c : {Cfg{8, 8}, Cfg{8, 4}, Cfg{9, 6}}) {
    const index_t L = 4 * c.M;
    for (index_t chunk : {index_t(7), index_t(250)}) {
      run_case<float>(exec, N, c.M, c.D, L, chunk);
      run_case<cuda::std::complex<float>>(exec, N, c.M, c.D, L, chunk);
    }
  }
}

// ---------------------------------------------------------------------------
// Batched streams: one object channelizes every row of a [batch..., n] segment
// into [batch..., blocks, M]. Each row is a different signal, and
// the reference is the one-shot channelize_poly over the whole [batch..., N]
// signal, which batches over the same leading dimensions.
// ---------------------------------------------------------------------------

namespace {

// Shape [batch..., rows, M].
template <size_t BATCH_RANK>
auto BlockShape(const cuda::std::array<index_t, BATCH_RANK> &batch, index_t rows, index_t M)
{
  constexpr int R = static_cast<int>(BATCH_RANK) + 2;
  cuda::std::array<index_t, R> shape{};
  for (size_t d = 0; d < BATCH_RANK; d++) { shape[d] = batch[d]; }
  shape[R - 2] = rows;
  shape[R - 1] = M;
  return shape;
}

template <typename InT, size_t BATCH_RANK, typename Exec>
bool run_batched_case(Exec &exec, const cuda::std::array<index_t, BATCH_RANK> &batch,
                      index_t N, index_t M, index_t D, index_t L,
                      const std::vector<index_t> &chunks, SegLayout layout = SegLayout::Dense)
{
  using FiltT = typename inner_op_type_t<InT>::type;
  using OutT = cuda::std::complex<FiltT>;
  constexpr int BLOCK_DIM = static_cast<int>(BATCH_RANK); // output block (time) dimension
  std::string desc = "batch=" + BatchStr(batch) + " M=" + std::to_string(M) +
                     " D=" + std::to_string(D) + " L=" + std::to_string(L) +
                     " layout=" + SegLayoutName(layout) + " chunks=";
  for (auto c : chunks) { desc += std::to_string(c) + ","; }

  auto h = make_tensor<FiltT>({L});
  for (index_t k = 0; k < L; ++k) {
    h(k) = std::cos(FiltT(0.11) * static_cast<FiltT>(k)) *
           std::exp(FiltT(-0.004) * static_cast<FiltT>(k));
  }
  auto sig = MakeBatchedSignal<InT>(batch, N, N, 1);     // reference input
  auto store = MakeSegmentStore<InT>(batch, N, layout);   // what feed() reads

  const index_t T = (N + D - 1) / D; // full number of output blocks per channel
  auto y_full = make_tensor<OutT>(BlockShape(batch, T, M));
  (y_full = channelize_poly(sig, h, M, D)).run(exec);

  const index_t max_chunk = *std::max_element(chunks.begin(), chunks.end());
  auto stream_obj = make_channelize_poly_stream<InT>(
      h, {.num_channels = M, .decimation_factor = D}, batch, exec);
  auto frame = make_tensor<OutT>(BlockShape(batch, stream_obj.max_output(max_chunk), M));
  auto acc = make_tensor<OutT>(BlockShape(batch, T, M));

  index_t off = 0;
  auto collect = [&](index_t cnt) {
    if (cnt > 0 && off + cnt <= T) {
      (detail::SliceDim(acc, BLOCK_DIM, off, off + cnt) =
           detail::SliceDim(frame, BLOCK_DIM, 0, cnt)).run(exec);
    }
    off += cnt;
  };
  size_t ci = 0;
  for (index_t g = 0; g < N; ) {
    const index_t nl = std::min(chunks[ci++ % chunks.size()], N - g);
    collect(WithSegment(store, layout, g, nl,
                        [&](const auto &seg) { return stream_obj.feed(seg, frame); }));
    g += nl;
  }
  collect(stream_obj.flush(frame));
  exec.sync();

  EXPECT_EQ(off, T) << desc;
  if (off != T) return false;

  double max_err, max_abs;
  MaxAbsErr(acc, y_full, BatchRows(batch) * T * M, max_err, max_abs);
  const double tol = std::is_same_v<FiltT, double> ? 1e-10 : 1e-3;
  const bool ok = max_err < tol * (1.0 + max_abs);
  EXPECT_TRUE(ok) << desc << " max_err=" << max_err << " max_abs=" << max_abs;
  return ok;
}

using Batch1 = cuda::std::array<index_t, 1>;
using Batch2 = cuda::std::array<index_t, 2>;

} // namespace

// Maximally decimated, integer- and rational-oversampled configurations with
// fixed and varying feed sizes, for rank-1 and rank-2 batches and real and
// complex inputs.
TEST(StreamingChannelize, BatchedMatchesOneShot)
{
  cudaExecutor exec{};
  struct Cfg { index_t M, D; };
  const index_t N = 2048;
  const std::vector<std::vector<index_t>> schedules = {{1}, {7}, {250}, {1, 7, 64, 3, 1000}};
  for (Cfg c : {Cfg{4, 4}, Cfg{8, 8}, Cfg{8, 4}, Cfg{9, 6}}) {
    const index_t L = 4 * c.M;
    for (const auto &sched : schedules) {
      run_batched_case<float>(exec, Batch1{3}, N, c.M, c.D, L, sched);
      run_batched_case<cuda::std::complex<float>>(exec, Batch2{2, 2}, N, c.M, c.D, L, sched);
    }
  }
  run_batched_case<float>(exec, Batch1{3}, 100, 1, 1, 1, {7}); // M == D == 1, L == 1
}

// The non-fused filter kernels (see large_dispatch_sweep) with batched
// two-segment inputs, padded-row segments, and the strided concat fallback;
// plus double precision.
TEST(StreamingChannelize, BatchedDispatchAndLayouts)
{
  cudaExecutor exec{};
  struct Cfg { index_t M, D, P; };
  const index_t N = 2051;
  for (Cfg c : {Cfg{12, 12, 8}, Cfg{64, 32, 8}, Cfg{256, 128, 8}, Cfg{64, 64, 192},
                Cfg{64, 48, 192}}) {
    const index_t L = c.P * c.M - 1;
    for (SegLayout layout : {SegLayout::Dense, SegLayout::PaddedRows, SegLayout::Strided}) {
      run_batched_case<float>(exec, Batch1{3}, N, c.M, c.D, L, {7, 113, 509}, layout);
      run_batched_case<cuda::std::complex<float>>(exec, Batch1{2}, N, c.M, c.D, L, {113}, layout);
    }
  }
  for (Cfg c : {Cfg{8, 4, 4}, Cfg{9, 6, 4}, Cfg{64, 32, 8}}) {
    const index_t L = c.P * c.M - 1;
    run_batched_case<double>(exec, Batch1{2}, N, c.M, c.D, L, {1, 7, 113, 509});
    run_batched_case<cuda::std::complex<double>>(exec, Batch1{2}, N, c.M, c.D, L,
                                                 {1, 7, 113, 509}, SegLayout::Strided);
  }
}

TEST(StreamingChannelize, BatchedHostExecutorMatchesOneShot)
{
  SingleThreadedHostExecutor exec{};
  struct Cfg { index_t M, D; };
  for (Cfg c : {Cfg{8, 8}, Cfg{8, 4}, Cfg{9, 6}}) {
    for (SegLayout layout : {SegLayout::Dense, SegLayout::Strided}) {
      run_batched_case<float>(exec, Batch1{3}, 1024, c.M, c.D, 4 * c.M, {7, 113}, layout);
      run_batched_case<cuda::std::complex<float>>(exec, Batch2{2, 2}, 1024, c.M, c.D, 4 * c.M,
                                                  {113}, layout);
    }
  }
}

// Batch-shape validation: a zero batch extent is rejected at construction, and
// a segment or output whose batch dimensions differ from the stream's (or an
// output with the wrong channel count) is rejected before the segment's
// lifecycle starts and without consuming the stream.
TEST(StreamingChannelize, BatchedShapeValidation)
{
  cudaExecutor exec{};
  using T = float;
  using CT = cuda::std::complex<float>;
  const index_t B = 3, N = 100, M = 4, D = 3, L = 16;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  // Only an unbatched object can be constructed without a batch shape.
  using Filt = decltype(h);
  static_assert(std::is_constructible_v<ChannelizePolyStream<T, Filt, cudaExecutor>, const Filt &,
                                        const ChannelizePolyStreamParams &, cudaExecutor>);
  static_assert(!std::is_constructible_v<ChannelizePolyStream<T, Filt, cudaExecutor, 1>, const Filt &,
                                         const ChannelizePolyStreamParams &, cudaExecutor>);
  // A braced executor as the third argument still selects the unbatched
  // overload: the braced batched overload requires its executor argument.
  static_assert(std::is_same_v<decltype(make_channelize_poly_stream<T>(h, ChannelizePolyStreamParams{}, {0})),
                               ChannelizePolyStream<T, Filt, cudaExecutor>>);
  static_assert(std::is_same_v<decltype(make_channelize_poly_stream<T>(h, ChannelizePolyStreamParams{}, {0, true})),
                               ChannelizePolyStream<T, Filt, cudaExecutor>>);
  EXPECT_THROW((make_channelize_poly_stream<T>(h, {.num_channels = M, .decimation_factor = D},
                                                {B, 0}, exec)),
               detail::matxException);

  auto sig = MakeBatchedSignal<T>(Batch1{B}, N, N, 1);
  auto wrong_sig = MakeBatchedSignal<T>(Batch1{B - 1}, N, N, 1);
  auto stream_obj = make_channelize_poly_stream<T>(
      h, {.num_channels = M, .decimation_factor = D}, {B}, exec);
  EXPECT_EQ(stream_obj.batch_shape()[0], B);
  const index_t rows = stream_obj.max_output(N);
  auto frame = make_tensor<CT>({B, rows, M});
  auto wrong_batch = make_tensor<CT>({B + 1, rows, M});
  auto wrong_width = make_tensor<CT>({B, rows, M - 1});
  for (int which = 0; which < 3; which++) {
    PreRunLifecycle seg_life;
    if (which == 0) {
      auto seg = make_prerun_tester(wrong_sig, seg_life);
      EXPECT_THROW(stream_obj.feed(seg, frame), detail::matxException);
    } else {
      auto seg = make_prerun_tester(sig, seg_life);
      if (which == 1) {
        EXPECT_THROW(stream_obj.feed(seg, wrong_batch), detail::matxException);
      } else {
        EXPECT_THROW(stream_obj.feed(seg, wrong_width), detail::matxException);
      }
    }
    ExpectLifecycleClean(seg_life, "rejected batched feed " + std::to_string(which),
                         /*expected_calls=*/0);
  }

  const index_t T_blocks = (N + D - 1) / D;
  PreRunLifecycle seg_life;
  auto seg = make_prerun_tester(sig, seg_life);
  const index_t fed = stream_obj.feed(seg, frame);
  ExpectLifecycleClean(seg_life, "batched feed");
  EXPECT_THROW(stream_obj.flush(wrong_batch), detail::matxException);
  EXPECT_EQ(fed + stream_obj.flush(frame), T_blocks);
  exec.sync();
}

// A computed batched segment: remap<0> selects a subset of a wider signal's
// rows. The first feed passes it straight to the channelizer's kernels; later
// feeds read it through the concat fallback.
TEST(StreamingChannelize, BatchedRemappedRowsMatchOneShot)
{
  cudaExecutor exec{};
  using T = float;
  using CT = cuda::std::complex<float>;
  const index_t rows = 6, N = 4096, M = 8, D = 4, L = 32, chunk = 1000;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) {
    h(k) = std::cos(0.11f * static_cast<float>(k)) * std::exp(-0.004f * static_cast<float>(k));
  }
  auto sig = MakeBatchedSignal<T>(Batch1{rows}, N, N, 1);
  auto pick = make_tensor<index_t>({3});
  pick(0) = 4; pick(1) = 0; pick(2) = 3;
  auto picked = make_tensor<T>({3, N});
  (picked = remap<0>(sig, pick)).run(exec);

  const index_t T_blocks = (N + D - 1) / D;
  auto ref = make_tensor<CT>({3, T_blocks, M});
  (ref = channelize_poly(picked, h, M, D)).run(exec);

  auto stream_obj = make_channelize_poly_stream<T>(
      h, {.num_channels = M, .decimation_factor = D}, {3}, exec);
  auto frame = make_tensor<CT>({3, stream_obj.max_output(chunk), M});
  auto acc = make_tensor<CT>({3, T_blocks, M});
  index_t off = 0;
  auto collect = [&](index_t cnt) {
    if (cnt > 0 && off + cnt <= T_blocks) {
      (slice(acc, {0, off, 0}, {3, off + cnt, M}) = slice(frame, {0, 0, 0}, {3, cnt, M})).run(exec);
    }
    off += cnt;
  };
  for (index_t g = 0; g < N; g += chunk) {
    const index_t nl = std::min(chunk, N - g);
    collect(stream_obj.feed(remap<0>(slice(sig, {0, g}, {rows, g + nl}), pick), frame));
  }
  collect(stream_obj.flush(frame));
  exec.sync();
  ASSERT_EQ(off, T_blocks);
  double max_err, max_abs;
  MaxAbsErr(acc, ref, 3 * T_blocks * M, max_err, max_abs);
  EXPECT_LT(max_err, 1e-3 * (1.0 + max_abs)) << "max_err=" << max_err;
}

// More streams than one CUDA channelizer launch covers (65535, the grid.z
// limit): every stream, including those past the first launch's chunk, matches
// a one-shot channelize_poly of its own signal.
TEST(StreamingChannelize, BatchedMoreStreamsThanOneLaunch)
{
  cudaExecutor exec{};
  using T = float;
  using CT = cuda::std::complex<float>;
  const index_t M = 8, D = 4, L = 32, N = 80, n = 40;
  const Batch2 batch{2, 32769};  // 65538 streams
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  auto sig = MakeBatchedSignal<T>(batch, N, N, 1);
  auto stream_obj = make_channelize_poly_stream<T>(
      h, {.num_channels = M, .decimation_factor = D}, batch, exec);
  const index_t T_blocks = (N + D - 1) / D;
  auto frame = make_tensor<CT>({batch[0], batch[1], stream_obj.max_output(n), M});
  auto acc = make_tensor<CT>({batch[0], batch[1], T_blocks, M});
  index_t off = 0;
  auto collect = [&](index_t cnt) {
    if (cnt > 0 && off + cnt <= T_blocks) {
      (slice(acc, {0, 0, off, 0}, {batch[0], batch[1], off + cnt, M}) =
           slice(frame, {0, 0, 0, 0}, {batch[0], batch[1], cnt, M})).run(exec);
    }
    off += cnt;
  };
  for (index_t g = 0; g < N; g += n) {
    collect(stream_obj.feed(slice(sig, {0, 0, g}, {batch[0], batch[1], g + n}), frame));
  }
  collect(stream_obj.flush(frame));
  exec.sync();
  ASSERT_EQ(off, T_blocks);

  // Streams on both sides of the first launch's last batch (65534 is (1, 32765)).
  const index_t check[][2] = {{0, 0}, {1, 32765}, {1, 32766}, {1, 32768}};
  for (const auto &bc : check) {
    auto row = slice<1>(sig, {bc[0], bc[1], 0}, {matxDropDim, matxDropDim, matxEnd});
    auto ref = make_tensor<CT>({T_blocks, M});
    (ref = channelize_poly(row, h, M, D)).run(exec);
    exec.sync();
    for (index_t t = 0; t < T_blocks; t++) {
      for (index_t c = 0; c < M; c++) {
        EXPECT_LT(cuda::std::abs(acc(bc[0], bc[1], t, c) - ref(t, c)),
                  1e-3f * (1.0f + cuda::std::abs(ref(t, c))))
            << "stream (" << bc[0] << "," << bc[1] << ") t=" << t << " c=" << c;
      }
    }
  }
}

// With real input and a real filter, the CUDA channelizer paths that run a
// separate FFT stage the filtered data in the output buffer. A batched frame
// sliced to fewer rows than it holds is not contiguous, but is still reused, so
// steady-state feeds allocate nothing.
TEST(StreamingChannelize, BatchedRealInputFeedsDoNotAllocate)
{
  cudaExecutor exec{};
  using T = float;
  using CT = cuda::std::complex<float>;
  // M = D = 7 runs a separate FFT for real FP32 input (the plan check below
  // confirms it). n is a multiple of lcm(M, D), so every feed after the first
  // produces the same count and reuses the same FFT plan.
  const index_t B = 3, M = 7, D = 7, L = 8 * M - 1, n = 126, feeds = 12;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) {
    h(k) = std::cos(0.11f * static_cast<float>(k)) * std::exp(-0.004f * static_cast<float>(k));
  }
  auto sig = MakeBatchedSignal<T>(Batch1{B}, feeds * n, feeds * n, 1);
  auto stream_obj = make_channelize_poly_stream<T>(
      h, {.num_channels = M, .decimation_factor = D}, {B}, exec);
  auto frame = make_tensor<CT>({B, stream_obj.max_output(n), M});

  // Only a backend that runs a separate FFT stages scratch, so check that the
  // steady-state feeds (n / D blocks read from a [history | segment] buffer)
  // select one; with the fused kernel this test would pass vacuously.
  {
    auto os = detail::SliceDim(frame, 1, 0, n / D);
    // Non-const, as channelize_exec deduces it, so plan selection sees the same type.
    detail::SplitUnitStrideOp<T, 2> buf(sig.Data(), stream_obj.history_len(), {sig.Stride(0)},
                                        sig.Data(), n, {sig.Stride(0)}, {B});
    const auto plan = detail::cpoly::SelectPlan<decltype(os), decltype(buf), decltype(h), float>(
        os, buf, h, M, D);
    ASSERT_TRUE(plan.backend != detail::cpoly::Backend::Fused);
  }

  index_t g = 0;
  auto feed_next = [&]() {
    const index_t cnt = stream_obj.feed(slice(sig, {0, g}, {B, g + n}), frame);
    g += n;
    return cnt;
  };
  for (int i = 0; i < 3; i++) { feed_next(); }  // warm up: FFT plans, first count
  exec.sync();
  size_t current0, total0, max0;
  matxGetMemoryStats(&current0, &total0, &max0);
  for (index_t i = 3; i < feeds; i++) {
    const index_t cnt = feed_next();
    ASSERT_GT(cnt, 0);
    ASSERT_LT(cnt, frame.Size(1)) << "the produced rows must leave a gap between batches";
  }
  exec.sync();
  size_t current1, total1, max1;
  matxGetMemoryStats(&current1, &total1, &max1);
  EXPECT_EQ(total1, total0) << "steady-state feeds allocated " << (total1 - total0) << " bytes";
}
