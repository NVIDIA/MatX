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

// Test for the ResamplePolyStream object. Streaming a signal in chunks
// (feed() ... flush()) and concatenating the produced outputs must equal a single
// one-shot resample_poly over the whole input.
//
// This compares to a floating-point tolerance rather than exact equality (unlike
// StreamingChannelize / StreamingConv, which are bit-exact): resample_poly picks
// its kernel by output length, so small streaming windows / flush can use the
// WarpCentric (warp-reduce) kernel while the large one-shot uses ElemBlock
// (serial), giving ~1e-7 differences in summation order.

#include "matx.h"
#include "matx/streaming/resample_poly_stream.h"

#include "gtest/gtest.h"
#include "prerun_tester.h"
#include "streaming_batch_utils.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <tuple>
#include <vector>

using namespace matx;
using namespace matx::test;

namespace {

// Streams the signal using the cyclic chunk-size schedule `chunks` (a
// single-entry schedule is a fixed chunk size). With `strided`, each segment
// is a stride-2 view, which feed() reads through concat rather than the
// unit-stride two-segment path. T is the signal type; the filter is its real
// scalar type.
template <typename T = float, typename Exec>
bool run_case(Exec &exec, index_t N, index_t up, index_t down,
              index_t L, const std::vector<index_t> &chunks, bool strided = false)
{
  using S = typename inner_op_type_t<T>::type;
  std::string sched;
  for (auto c : chunks) { sched += std::to_string(c) + ","; }
  auto h = make_tensor<S>({L});
  for (index_t k = 0; k < L; ++k) {
    h(k) = std::cos(S(0.12) * static_cast<S>(k)) *
           std::exp(S(-0.02) * static_cast<S>(k)) / static_cast<S>(L);
  }
  auto sig = make_tensor<T>({N});
  for (index_t i = 0; i < N; ++i) {
    const S t = static_cast<S>(i);
    const S re = std::sin(S(0.05) * t) + S(0.4) * std::sin(S(0.2) * t) + S(1e-4) * t;
    if constexpr (is_complex_v<T>) {
      sig(i) = T{re, std::cos(S(0.03) * t)};
    } else {
      sig(i) = re;
    }
  }

  const index_t M = (N * up + down - 1) / down; // ceil(N*up/down)
  auto y_full = make_tensor<T>({M});
  (y_full = resample_poly(sig, h, up, down)).run(exec);

  tensor_t<T, 1> sig_strided;
  if (strided) {
    make_tensor(sig_strided, {2 * N});
    (slice(sig_strided, {0}, {2 * N}, {2}) = sig).run(exec);
  }

  const index_t max_chunk = *std::max_element(chunks.begin(), chunks.end());
  auto stream_obj = make_resample_poly_stream<T>(h, {.up = up, .down = down}, exec);
  auto frame = make_tensor<T>({stream_obj.max_output(max_chunk)});
  auto acc = make_tensor<T>({M});

  index_t off = 0;
  size_t ci = 0;
  for (index_t g = 0; g < N; ) {
    const index_t nl = std::min(chunks[ci++ % chunks.size()], N - g);
    const index_t cnt = strided
        ? stream_obj.feed(slice(sig_strided, {2 * g}, {2 * (g + nl)}, {2}), frame)
        : stream_obj.feed(slice(sig, {g}, {g + nl}), frame);
    g += nl;
    if (cnt > 0) {
      (slice(acc, {off}, {off + cnt}) = slice(frame, {0}, {cnt})).run(exec);
    }
    off += cnt;
  }
  const index_t tcnt = stream_obj.flush(frame);
  if (tcnt > 0) {
    (slice(acc, {off}, {off + tcnt}) = slice(frame, {0}, {tcnt})).run(exec);
  }
  off += tcnt;
  exec.sync();

  EXPECT_EQ(off, M) << "up=" << up << " down=" << down << " chunks=" << sched << " strided=" << strided;
  if (off != M) return false;

  double max_abs = 0.0, max_err = 0.0;
  for (index_t i = 0; i < M; ++i) {
    max_abs = NanMax(max_abs, static_cast<double>(cuda::std::abs(y_full(i))));
    max_err = NanMax(max_err, static_cast<double>(cuda::std::abs(acc(i) - y_full(i))));
  }
  const double tol = std::is_same_v<S, double> ? 1e-10 : 1e-4;
  const bool ok = max_err < tol * (1.0 + max_abs);
  EXPECT_TRUE(ok) << "up=" << up << " down=" << down << " chunks=" << sched << " strided=" << strided
                  << " max_err=" << max_err << " max_abs=" << max_abs;
  return ok;
}

// Fixed-chunk convenience wrapper.
template <typename Exec>
bool run_case(Exec &exec, index_t N, index_t up, index_t down, index_t L,
              index_t chunk)
{
  return run_case(exec, N, up, down, L, std::vector<index_t>{chunk});
}

} // namespace

TEST(StreamingResample, MatchesOneShot)
{
  cudaExecutor exec{};
  struct Cfg { index_t up, down, L; };
  const index_t N = 4096;
  for (Cfg c : {Cfg{3, 2, 61}, Cfg{2, 3, 61}, Cfg{5, 3, 101},
                Cfg{4, 2, 81}, Cfg{2, 4, 81},   // non-coprime
                Cfg{1, 2, 41}, Cfg{2, 1, 41},
                Cfg{1, 1, 41}, Cfg{2, 2, 41},   // up==down: identity copy path
                Cfg{3, 2, 62}, Cfg{2, 3, 60}}) { // even L
    for (index_t chunk : {1, 7, 64, 333, 1000}) {
      run_case(exec, N, c.up, c.down, c.L, chunk);
    }
  }
}

// Feed every fixed chunk size from 1 up to max(up, down). The polyphase phase
// advances by (chunk * up) mod down each feed and the D-aligned retain length
// cycles with period down, so a bug in the alignment/retain math can hide at
// one specific feed size while passing at others. Sweeping all sizes through
// one full period (max(up,down) covers both the up- and down-limited cases)
// pins that down. Several coprime and non-coprime up/down pairs are covered.
TEST(StreamingResample, AllFeedSizesUpToMaxUpDown)
{
  cudaExecutor exec{};
  struct Cfg { index_t up, down, L; };
  const index_t N = 4096;
  for (Cfg c : {Cfg{3, 2, 61}, Cfg{2, 3, 61}, Cfg{5, 3, 101}, Cfg{3, 5, 101},
                Cfg{7, 4, 121}, Cfg{4, 7, 121},
                Cfg{4, 2, 81}, Cfg{2, 4, 81}, Cfg{8, 6, 97}, // non-coprime
                Cfg{9, 4, 131}}) {
    const index_t kmax = std::max(c.up, c.down);
    for (index_t chunk = 1; chunk <= kmax; ++chunk) {
      run_case(exec, N, c.up, c.down, c.L, chunk);
    }
  }
}

// Short filters with large up give a computed history
// H = floor((L-1)/up_reduced) == 0, which requires special handling in the
// streaming implementation.Sweep H==0 configs (plus a couple
// H==1 neighbors to guard the boundary in the other direction) against the
// one-shot, at small chunk sizes and including tiny total streams.
TEST(StreamingResample, ZeroHistoryConfigs)
{
  cudaExecutor exec{};
  struct Cfg { index_t up, down, L; };
  for (index_t N : {index_t(2), index_t(4096)}) {
    for (Cfg c : {Cfg{3, 1, 3}, Cfg{3, 2, 3}, Cfg{5, 2, 3}, Cfg{5, 1, 5},
                  Cfg{8, 3, 5}, Cfg{7, 4, 3},                 // H == 0
                  Cfg{3, 1, 2}, Cfg{5, 2, 4},                 // H == 0, even L
                  Cfg{2, 1, 3}, Cfg{4, 1, 5}}) {              // H == 1
      for (index_t chunk : {index_t(1), index_t(2), index_t(3), index_t(7),
                            index_t(64), index_t(1000)}) {
        run_case(exec, N, c.up, c.down, c.L, chunk);
      }
    }
  }
}

// Chunk sizes that vary across feeds: the dr-aligned retain length changes
// between consecutive feeds, so every (retain, chunk) handoff -- not just the
// steady-state one of a fixed chunk -- must land on the global output grid.
// Includes a zero-history (H==0) config and a non-coprime ratio.
TEST(StreamingResample, VaryingChunkSchedule)
{
  cudaExecutor exec{};
  struct Cfg { index_t up, down, L; };
  const index_t N = 4096;
  const std::vector<std::vector<index_t>> schedules = {
      {1, 7, 64, 3, 1000, 2, 33},
      {1, 2, 3, 4, 5, 6, 7},
      {500, 1, 500, 2},
  };
  for (Cfg c : {Cfg{3, 2, 61}, Cfg{2, 4, 81}, Cfg{7, 4, 121}, Cfg{3, 1, 3}}) {
    for (const auto &sched : schedules) {
      run_case(exec, N, c.up, c.down, c.L, sched);
    }
  }
}

// Every resample_poly kernel path reading the two-segment feed() input. The
// kernels read a filter window from the retained head, the new segment, or
// across both, and each of the four paths below handles that separately. The
// CUDA dispatcher picks WarpCentric for <= 2048 outputs or > 256 taps per
// phase (else ElemBlock), and keeps the filter in global memory when it
// exceeds 11 KiB (> 2815 float taps). Large feeds give ElemBlock and mostly
// new-segment windows; feeds of 1 and 7 samples give WarpCentric and windows
// that lie entirely in the retained head.
TEST(StreamingResample, AllKernelPaths)
{
  cudaExecutor exec{};
  struct Cfg { index_t up, down, L; };
  const index_t N = 20000;
  const std::vector<index_t> sched = {3000, 1, 7, 2500};
  for (Cfg c : {Cfg{3, 2, 61},      // ElemBlock / WarpCentric, smem filter
                Cfg{16, 15, 4001},  // ElemBlock / WarpCentric, global filter (251 taps/phase)
                Cfg{16, 15, 4000},  // same, even L
                Cfg{2, 3, 1025},    // WarpCentric only (513 taps/phase), smem filter
                Cfg{4, 5, 4001}}) { // WarpCentric only (1001 taps/phase), global filter
    run_case(exec, N, c.up, c.down, c.L, sched);
  }
}

// Non-unit-stride tensor segments take feed()'s concat fallback instead of
// the unit-stride two-segment input.
TEST(StreamingResample, StridedSegmentsMatchOneShot)
{
  cudaExecutor exec{};
  struct Cfg { index_t up, down, L; };
  for (Cfg c : {Cfg{3, 2, 31}, Cfg{2, 3, 30}, Cfg{1, 1, 5}}) {
    run_case(exec, 2048, c.up, c.down, c.L, {113}, /*strided=*/true);
    run_case(exec, 2048, c.up, c.down, c.L, {1, 7, 500}, /*strided=*/true);
  }
}

// The two-segment input through every kernel path (see AllKernelPaths) and
// the identity (up == down) copy, for double, complex<float> and
// complex<double> signals with a real filter of the matching precision.
TEST(StreamingResample, OtherTypesMatchOneShot)
{
  cudaExecutor exec{};
  struct Cfg { index_t up, down, L; };
  const index_t N = 20000;
  const std::vector<index_t> sched = {3000, 1, 7, 2500};
  for (Cfg c : {Cfg{3, 2, 61}, Cfg{16, 15, 4001}, Cfg{2, 3, 1025}, Cfg{4, 5, 4001},
                Cfg{1, 1, 5}}) {
    run_case<double>(exec, N, c.up, c.down, c.L, sched);
    run_case<cuda::std::complex<float>>(exec, N, c.up, c.down, c.L, sched);
    run_case<cuda::std::complex<double>>(exec, N, c.up, c.down, c.L, sched);
  }
  run_case<cuda::std::complex<double>>(exec, 2048, 3, 2, 31, {1, 7, 500}, /*strided=*/true);
}

// up == down (after reducing by the gcd): resample_poly copies its input, so
// the stream passes each segment straight through. Every feed() returns its
// segment unchanged (bit-exact) and its length, flush() emits nothing, and no
// history is retained. Checked on the CUDA and host executors.
template <typename Exec>
void run_identity_case(Exec &exec, index_t up, index_t down, index_t L)
{
  using T = float;
  const index_t N = 2048;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  auto sig = make_tensor<T>({N});
  for (index_t i = 0; i < N; i++) { sig(i) = std::sin(0.11f * static_cast<float>(i)); }

  const std::vector<index_t> sched = {1, 7, 64, 3, 1000};
  auto stream_obj = make_resample_poly_stream<T>(h, {.up = up, .down = down}, exec);
  EXPECT_EQ(stream_obj.history_len(), 0);
  EXPECT_EQ(stream_obj.max_output(1000), 1000);
  auto frame = make_tensor<T>({stream_obj.max_output(1000)});

  size_t ci = 0;
  for (index_t g = 0; g < N; ) {
    const index_t nl = std::min(sched[ci++ % sched.size()], N - g);
    const index_t cnt = stream_obj.feed(slice(sig, {g}, {g + nl}), frame);
    EXPECT_EQ(cnt, nl) << "up=" << up << " down=" << down << " g=" << g;
    exec.sync();
    for (index_t i = 0; i < cnt; i++) {
      ASSERT_EQ(frame(i), sig(g + i)) << "up=" << up << " down=" << down << " i=" << g + i;
    }
    g += nl;
  }
  EXPECT_EQ(stream_obj.flush(frame), 0);
}

TEST(StreamingResample, IdentityPassesSegmentsThrough)
{
  cudaExecutor exec{};
  SingleThreadedHostExecutor host_exec{};
  // Type every element: nvcc 12.x cannot deduce the list from the first one.
  using Case = std::tuple<index_t, index_t, index_t>;
  for (auto [up, down, L] : {Case{1, 1, 41}, Case{2, 2, 5}, Case{3, 3, 1}}) {
    run_identity_case(exec, up, down, L);
    run_identity_case(host_exec, up, down, L);
  }

  // The pass-through runs the segment's lifecycle exactly once per feed, and an
  // undersized output is rejected before the lifecycle starts.
  using T = float;
  // The pass-through never reads the filter, but the constructor copies it, so
  // fill it rather than copy uninitialized memory.
  auto h = make_tensor<T>({5});
  for (index_t k = 0; k < 5; k++) { h(k) = 1.0f; }
  auto sig = make_tensor<T>({64});
  for (index_t i = 0; i < 64; i++) { sig(i) = static_cast<float>(i); }
  auto stream_obj = make_resample_poly_stream<T>(h, {.up = 2, .down = 2}, exec);
  auto frame = make_tensor<T>({32});
  {
    PreRunLifecycle seg_life;
    auto seg = make_prerun_tester(slice(sig, {0}, {32}), seg_life);
    EXPECT_EQ(stream_obj.feed(seg, frame), 32);
    ExpectLifecycleClean(seg_life, "identity feed");
    // The copy is asynchronous; wait for it before reading frame.
    exec.sync();
    for (index_t i = 0; i < 32; i++) {
      ASSERT_EQ(frame(i), sig(i)) << "i=" << i;
    }
  }
  {
    auto tiny = make_tensor<T>({1});
    PreRunLifecycle seg_life;
    auto seg = make_prerun_tester(slice(sig, {32}, {64}), seg_life);
    EXPECT_THROW(stream_obj.feed(seg, tiny), detail::matxException);
    ExpectLifecycleClean(seg_life, "rejected identity feed", /*expected_calls=*/0);
  }
  // Don't free the buffers while queued work may still use them.
  exec.sync();
}

// A flush() that throws (undersized output buffer) must not consume the
// stream: retrying with a large-enough buffer emits the full tail.
TEST(StreamingResample, FlushRetryAfterFailure)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 100, up = 3, down = 2, L = 25;
  auto h = make_tensor<T>({L});
  auto x = make_tensor<T>({N});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  for (index_t i = 0; i < N; i++) { x(i) = static_cast<float>(i + 1); }
  auto stream_obj = make_resample_poly_stream<T>(h, {.up = up, .down = down}, exec);
  auto frame = make_tensor<T>({stream_obj.max_output(N)});
  auto small = make_tensor<T>({1});
  const index_t M = (N * up + down - 1) / down; // one-shot output count
  const index_t fed = stream_obj.feed(x, frame);
  ASSERT_GT(M - fed, 1); // the tail must exceed the undersized buffer
  EXPECT_THROW(stream_obj.flush(small), detail::matxException);
  // The failed flush did not end the stream; a retry emits the full tail.
  EXPECT_EQ(stream_obj.flush(frame), M - fed);
  EXPECT_EQ(stream_obj.flush(frame), 0);
  exec.sync();
}

// flush() ends the stream: a second flush() emits nothing, feed() throws
// until reset(), and reset() restores the object for a fresh stream that
// reproduces the same counts.
TEST(StreamingResample, FlushEndsStream)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 100, up = 3, down = 2, L = 25;
  auto h = make_tensor<T>({L});
  auto x = make_tensor<T>({N});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  for (index_t i = 0; i < N; i++) { x(i) = static_cast<float>(i + 1); }
  auto stream_obj = make_resample_poly_stream<T>(h, {.up = up, .down = down}, exec);
  auto frame = make_tensor<T>({stream_obj.max_output(N)});
  const index_t M = (N * up + down - 1) / down; // one-shot output count
  const index_t fed = stream_obj.feed(x, frame);
  EXPECT_EQ(fed + stream_obj.flush(frame), M);
  EXPECT_EQ(stream_obj.flush(frame), 0);
  EXPECT_THROW(stream_obj.feed(x, frame), detail::matxException);
  stream_obj.reset();
  EXPECT_EQ(stream_obj.feed(x, frame), fed);
  EXPECT_EQ(stream_obj.flush(frame), M - fed);
  exec.sync();
}

// A transform-valued filter must be materialized once at construction, not
// indexed as an unmaterialized temporary, and the transform's arithmetic must
// land in the taps. conv1d(h, 2*ones, SAME) is a nested transform op equal to
// 2h, so the streamed result must be twice the one-shot over plain h.
TEST(StreamingResample, TransformValuedFilterMaterializes)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 512, up = 3, down = 2, L = 41, chunk = 40;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) {
    h(k) = std::cos(0.12f * static_cast<float>(k)) *
           std::exp(-0.02f * static_cast<float>(k)) / static_cast<float>(L);
  }
  auto sig = make_tensor<T>({N});
  for (index_t i = 0; i < N; i++) {
    const float t = static_cast<float>(i);
    sig(i) = std::sin(0.05f * t) + 0.4f * std::sin(0.2f * t) + 1e-4f * t;
  }
  const index_t M = (N * up + down - 1) / down;
  auto ref = make_tensor<T>({M});
  (ref = resample_poly(sig, h, up, down)).run(exec);

  auto filt_op = conv1d(h, 2.0f * ones<T>({1}), MATX_C_MODE_SAME); // nested transform == 2h
  auto stream_obj = make_resample_poly_stream<T>(filt_op, {.up = up, .down = down}, exec);
  auto frame = make_tensor<T>({stream_obj.max_output(chunk)});
  auto acc = make_tensor<T>({M});
  index_t off = 0;
  for (index_t g = 0; g < N; g += chunk) {
    const index_t nl = std::min(chunk, N - g);
    const index_t cnt = stream_obj.feed(slice(sig, {g}, {g + nl}), frame);
    if (cnt > 0) { (slice(acc, {off}, {off + cnt}) = slice(frame, {0}, {cnt})).run(exec); }
    off += cnt;
  }
  const index_t tcnt = stream_obj.flush(frame);
  if (tcnt > 0) { (slice(acc, {off}, {off + tcnt}) = slice(frame, {0}, {tcnt})).run(exec); }
  off += tcnt;
  exec.sync();
  ASSERT_EQ(off, M);
  // Expect twice the plain-h one-shot (the filter is 2h).
  float max_abs = 0.0f, max_err = 0.0f;
  for (index_t i = 0; i < M; i++) {
    const float expected = 2.0f * ref(i);
    max_abs = NanMax(max_abs, std::fabs(expected));
    max_err = NanMax(max_err, std::fabs(acc(i) - expected));
  }
  EXPECT_LT(max_err, 1e-4f * (1.0f + max_abs)) << "max_err=" << max_err;
}

// Directly verify the segment operator's PreRun/PostRun lifecycle is run
// exactly once per feed -- not skipped, not duplicated -- using the lifecycle
// probe. This is the contract feed()'s manual bracket must satisfy, and a value
// check alone cannot distinguish one lifecycle from two. The first feed uses
// the segment directly (retain empty); later feeds wrap it in the retain
// concatenation. Both paths must run the lifecycle exactly once. A final
// flush() (which has no segment) then reconstructs the full result, confirming
// the data retained from the operator segments is correct.
TEST(StreamingResample, SegmentLifecycleRunExactlyOnce)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 200, up = 3, down = 2, L = 25, chunk = 40;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  auto sig = make_tensor<T>({N});
  for (index_t i = 0; i < N; i++) { sig(i) = std::sin(0.11f * static_cast<float>(i)); }
  const index_t M = (N * up + down - 1) / down;
  auto ref = make_tensor<T>({M});
  (ref = resample_poly(sig, h, up, down)).run(exec);

  auto stream_obj = make_resample_poly_stream<T>(h, {.up = up, .down = down}, exec);
  auto frame = make_tensor<T>({stream_obj.max_output(chunk)});
  auto acc = make_tensor<T>({M});

  index_t off = 0;
  for (index_t g = 0; g < N; g += chunk) {
    const index_t nl = std::min(chunk, N - g);
    PreRunLifecycle seg_life;
    auto seg = make_prerun_tester(slice(sig, {g}, {g + nl}), seg_life);
    const index_t cnt = stream_obj.feed(seg, frame);
    if (cnt > 0) { (slice(acc, {off}, {off + cnt}) = slice(frame, {0}, {cnt})).run(exec); }
    off += cnt;
    // Counters are set host-side during feed(); assert without needing a sync.
    ExpectLifecycleClean(seg_life, "resample segment feed at " + std::to_string(g));
  }
  // flush() ends the stream; it takes no segment, so nothing to probe here.
  const index_t tcnt = stream_obj.flush(frame);
  if (tcnt > 0) { (slice(acc, {off}, {off + tcnt}) = slice(frame, {0}, {tcnt})).run(exec); }
  off += tcnt;
  exec.sync();

  ASSERT_EQ(off, M);
  float max_abs = 0.0f, max_err = 0.0f;
  for (index_t i = 0; i < M; i++) {
    max_abs = NanMax(max_abs, std::fabs(ref(i)));
    max_err = NanMax(max_err, std::fabs(acc(i) - ref(i)));
  }
  EXPECT_LT(max_err, 1e-4f * (1.0f + max_abs)) << "max_err=" << max_err;
}

// A feed rejected for an undersized output must not leave the segment's
// lifecycle unbalanced. The output count is validated before PreRun, so the
// throw happens before the segment lifecycle starts -- no PreRun without a
// matching PostRun, no leaked temporary. (With the old order, the probe would
// show prerun_count == 1 and postrun_count == 0.)
TEST(StreamingResample, RejectedFeedLeavesLifecycleBalanced)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 80, up = 3, down = 2, L = 25, chunk = 40;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  auto sig = make_tensor<T>({N});
  for (index_t i = 0; i < N; i++) { sig(i) = std::sin(0.11f * static_cast<float>(i)); }

  auto stream_obj = make_resample_poly_stream<T>(h, {.up = up, .down = down}, exec);
  auto tiny = make_tensor<T>({1}); // far smaller than the produced count -> reject
  PreRunLifecycle seg_life;
  auto seg = make_prerun_tester(slice(sig, {0}, {chunk}), seg_life);
  EXPECT_THROW(stream_obj.feed(seg, tiny), detail::matxException);
  // Validation precedes PreRun, so the lifecycle never started (0 calls).
  ExpectLifecycleClean(seg_life, "rejected resample feed", /*expected_calls=*/0);
}

// A transform-valued SEGMENT must have its lifecycle run inside feed() so its
// temporary is materialized before the internal resample reads it. Each fed
// segment is conv1d(chunk, [1], SAME) == chunk (a transform op), so the result
// must match a one-shot over the plain signal.
TEST(StreamingResample, TransformValuedSegmentMaterializes)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 512, up = 3, down = 2, L = 41, chunk = 40;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) {
    h(k) = std::cos(0.12f * static_cast<float>(k)) *
           std::exp(-0.02f * static_cast<float>(k)) / static_cast<float>(L);
  }
  auto sig = make_tensor<T>({N});
  for (index_t i = 0; i < N; i++) {
    const float t = static_cast<float>(i);
    sig(i) = std::sin(0.05f * t) + 0.4f * std::sin(0.2f * t) + 1e-4f * t;
  }
  const index_t M = (N * up + down - 1) / down;
  auto ref = make_tensor<T>({M});
  (ref = resample_poly(sig, h, up, down)).run(exec);

  auto stream_obj = make_resample_poly_stream<T>(h, {.up = up, .down = down}, exec);
  auto frame = make_tensor<T>({stream_obj.max_output(chunk)});
  auto acc = make_tensor<T>({M});
  index_t off = 0;
  for (index_t g = 0; g < N; g += chunk) {
    const index_t nl = std::min(chunk, N - g);
    // Transform-valued segment (equals the plain chunk).
    auto seg = conv1d(slice(sig, {g}, {g + nl}), ones<T>({1}), MATX_C_MODE_SAME);
    const index_t cnt = stream_obj.feed(seg, frame);
    if (cnt > 0) { (slice(acc, {off}, {off + cnt}) = slice(frame, {0}, {cnt})).run(exec); }
    off += cnt;
  }
  const index_t tcnt = stream_obj.flush(frame);
  if (tcnt > 0) { (slice(acc, {off}, {off + tcnt}) = slice(frame, {0}, {tcnt})).run(exec); }
  off += tcnt;
  exec.sync();
  ASSERT_EQ(off, M);
  float max_abs = 0.0f, max_err = 0.0f;
  for (index_t i = 0; i < M; i++) {
    max_abs = NanMax(max_abs, std::fabs(ref(i)));
    max_err = NanMax(max_err, std::fabs(acc(i) - ref(i)));
  }
  EXPECT_LT(max_err, 1e-4f * (1.0f + max_abs)) << "max_err=" << max_err;
}

// Host-executor streaming: same contract on a HostExecutor (retain buffer is
// system-allocated; the host resampler impl handles the out_offset window).
TEST(StreamingResample, HostExecutorMatchesOneShot)
{
  SingleThreadedHostExecutor exec{};
  struct Cfg { index_t up, down, L; };
  const index_t N = 1024;
  for (Cfg c : {Cfg{3, 2, 61}, Cfg{2, 4, 81}, Cfg{3, 2, 62}, Cfg{3, 1, 3}}) {
    for (index_t chunk : {index_t(7), index_t(333)}) {
      run_case(exec, N, c.up, c.down, c.L, chunk);
    }
  }
}

// ---------------------------------------------------------------------------
// Batched streams: one object resamples every row of a [batch..., n] segment.
// Each row is a different signal, and the reference is the one-shot
// resample_poly over the whole [batch..., N] signal (which batches over the
// same leading dimensions).
// ---------------------------------------------------------------------------

namespace {

template <typename T, size_t BATCH_RANK, typename Exec>
bool run_batched_case(Exec &exec, const cuda::std::array<index_t, BATCH_RANK> &batch,
                      index_t N, index_t up, index_t down, index_t L,
                      const std::vector<index_t> &chunks, SegLayout layout = SegLayout::Dense)
{
  using S = typename inner_op_type_t<T>::type;
  std::string desc = "batch=" + BatchStr(batch) + " up=" + std::to_string(up) +
                     " down=" + std::to_string(down) + " L=" + std::to_string(L) +
                     " layout=" + SegLayoutName(layout) + " chunks=";
  for (auto c : chunks) { desc += std::to_string(c) + ","; }

  auto h = make_tensor<S>({L});
  for (index_t k = 0; k < L; ++k) {
    h(k) = std::cos(S(0.12) * static_cast<S>(k)) *
           std::exp(S(-0.02) * static_cast<S>(k)) / static_cast<S>(L);
  }
  auto sig = MakeBatchedSignal<T>(batch, N, N, 1);       // reference input
  auto store = MakeSegmentStore<T>(batch, N, layout);     // what feed() reads

  const index_t M = (N * up + down - 1) / down;
  auto y_full = make_tensor<T>(BatchedShape(batch, M));
  (y_full = resample_poly(sig, h, up, down)).run(exec);

  const index_t max_chunk = *std::max_element(chunks.begin(), chunks.end());
  auto stream_obj = make_resample_poly_stream<T>(h, {.up = up, .down = down}, batch, exec);
  auto frame = make_tensor<T>(BatchedShape(batch, stream_obj.max_output(max_chunk)));
  auto acc = make_tensor<T>(BatchedShape(batch, M));

  index_t off = 0;
  auto collect = [&](index_t cnt) {
    if (cnt > 0 && off + cnt <= M) {
      (detail::SliceLastDim(acc, off, off + cnt) = detail::SliceLastDim(frame, 0, cnt)).run(exec);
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

  EXPECT_EQ(off, M) << desc;
  if (off != M) return false;

  double max_err, max_abs;
  MaxAbsErr(acc, y_full, BatchRows(batch) * M, max_err, max_abs);
  const double tol = std::is_same_v<S, double> ? 1e-10 : 1e-4;
  const bool ok = max_err < tol * (1.0 + max_abs);
  EXPECT_TRUE(ok) << desc << " max_err=" << max_err << " max_abs=" << max_abs;
  return ok;
}

using Batch1 = cuda::std::array<index_t, 1>;
using Batch2 = cuda::std::array<index_t, 2>;

} // namespace

// Rank-1 and rank-2 batches across coprime, non-coprime, zero-history (H == 0)
// and even-length configurations, with fixed and varying feed sizes.
TEST(StreamingResample, BatchedMatchesOneShot)
{
  cudaExecutor exec{};
  struct Cfg { index_t up, down, L; };
  const index_t N = 2048;
  const std::vector<std::vector<index_t>> schedules = {{1}, {7}, {333}, {1, 7, 64, 3, 1000}};
  for (Cfg c : {Cfg{3, 2, 61}, Cfg{2, 3, 61}, Cfg{4, 2, 81}, Cfg{3, 1, 3}, Cfg{3, 2, 62}}) {
    for (const auto &sched : schedules) {
      run_batched_case<float>(exec, Batch1{3}, N, c.up, c.down, c.L, sched);
      run_batched_case<float>(exec, Batch2{2, 3}, N, c.up, c.down, c.L, sched);
    }
  }
}

// Every resample_poly kernel path (see AllKernelPaths) reading a batched
// two-segment input, for real and complex signals.
TEST(StreamingResample, BatchedAllKernelPaths)
{
  cudaExecutor exec{};
  struct Cfg { index_t up, down, L; };
  const index_t N = 20000;
  const std::vector<index_t> sched = {3000, 1, 7, 2500};
  for (Cfg c : {Cfg{3, 2, 61}, Cfg{16, 15, 4001}, Cfg{16, 15, 4000}, Cfg{2, 3, 1025},
                Cfg{4, 5, 4001}}) {
    run_batched_case<float>(exec, Batch1{3}, N, c.up, c.down, c.L, sched);
    run_batched_case<cuda::std::complex<float>>(exec, Batch1{2}, N, c.up, c.down, c.L, sched);
  }
  run_batched_case<double>(exec, Batch1{2}, N, 3, 2, 61, sched);
  run_batched_case<cuda::std::complex<double>>(exec, Batch1{2}, N, 2, 3, 1025, sched);
}

// Segments whose rows sit at a stride unlike the retain buffer's (still the
// two-segment input), and stride-2 time views (the concat fallback).
TEST(StreamingResample, BatchedSegmentLayouts)
{
  cudaExecutor exec{};
  struct Cfg { index_t up, down, L; };
  for (SegLayout layout : {SegLayout::PaddedRows, SegLayout::Strided}) {
    for (Cfg c : {Cfg{3, 2, 31}, Cfg{2, 3, 30}, Cfg{3, 1, 3}, Cfg{1, 1, 5}}) {
      run_batched_case<float>(exec, Batch1{3}, 2048, c.up, c.down, c.L, {113}, layout);
      run_batched_case<float>(exec, Batch2{2, 2}, 2048, c.up, c.down, c.L, {1, 7, 500}, layout);
    }
    run_batched_case<cuda::std::complex<double>>(exec, Batch1{2}, 2048, 3, 2, 31, {1, 7, 500},
                                                 layout);
  }
}

TEST(StreamingResample, BatchedHostExecutorMatchesOneShot)
{
  SingleThreadedHostExecutor exec{};
  struct Cfg { index_t up, down, L; };
  const index_t N = 1024;
  for (Cfg c : {Cfg{3, 2, 61}, Cfg{2, 4, 81}, Cfg{3, 1, 3}}) {
    for (SegLayout layout : {SegLayout::Dense, SegLayout::Strided}) {
      run_batched_case<float>(exec, Batch1{3}, N, c.up, c.down, c.L, {7, 333}, layout);
      run_batched_case<float>(exec, Batch2{2, 2}, N, c.up, c.down, c.L, {333}, layout);
    }
  }
}

// up == down: every row of each segment passes straight through (bit-exact),
// built through the braced-list factory overload.
TEST(StreamingResample, BatchedIdentityPassesSegmentsThrough)
{
  cudaExecutor exec{};
  using T = float;
  const index_t B = 3, N = 256, n = 40;
  // The pass-through never reads the filter, but the constructor copies it, so
  // fill it rather than copy uninitialized memory.
  auto h = make_tensor<T>({5});
  for (index_t k = 0; k < 5; k++) { h(k) = 1.0f; }
  auto sig = MakeBatchedSignal<T>(Batch1{B}, N, N, 1);
  auto stream_obj = make_resample_poly_stream<T>(h, {.up = 2, .down = 2}, {B}, exec);
  EXPECT_EQ(stream_obj.history_len(), 0);
  EXPECT_EQ(stream_obj.batch_shape()[0], B);
  auto frame = make_tensor<T>({B, stream_obj.max_output(n)});
  for (index_t g = 0; g < N; g += n) {
    const index_t nl = std::min(n, N - g);
    EXPECT_EQ(stream_obj.feed(slice(sig, {0, g}, {B, g + nl}), frame), nl);
    exec.sync();
    for (index_t r = 0; r < B; r++) {
      for (index_t i = 0; i < nl; i++) {
        ASSERT_EQ(frame(r, i), sig(r, g + i)) << "r=" << r << " i=" << g + i;
      }
    }
  }
  EXPECT_EQ(stream_obj.flush(frame), 0);
}

// Batch-shape validation: a zero batch extent is rejected at construction; a
// segment or output whose batch dimensions differ from the stream's is rejected
// before the segment's lifecycle starts and without consuming the stream; and
// an accepted batched feed runs the segment's lifecycle exactly once.
TEST(StreamingResample, BatchedShapeValidation)
{
  cudaExecutor exec{};
  using T = float;
  const index_t B = 3, N = 120, up = 3, down = 2, L = 25, n = 40;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }

  // Only an unbatched object can be constructed without a batch shape.
  using Filt = decltype(h);
  static_assert(std::is_constructible_v<ResamplePolyStream<T, Filt, cudaExecutor>, const Filt &,
                                        const ResamplePolyStreamParams &, cudaExecutor>);
  static_assert(!std::is_constructible_v<ResamplePolyStream<T, Filt, cudaExecutor, 1>, const Filt &,
                                         const ResamplePolyStreamParams &, cudaExecutor>);
  // A braced executor as the third argument still selects the unbatched
  // overload: the braced batched overload requires its executor argument.
  static_assert(std::is_same_v<decltype(make_resample_poly_stream<T>(h, ResamplePolyStreamParams{}, {0})),
                               ResamplePolyStream<T, Filt, cudaExecutor>>);
  static_assert(std::is_same_v<decltype(make_resample_poly_stream<T>(h, ResamplePolyStreamParams{}, {0, true})),
                               ResamplePolyStream<T, Filt, cudaExecutor>>);

  EXPECT_THROW((make_resample_poly_stream<T>(h, {.up = up, .down = down}, {0}, exec)),
               detail::matxException);
  EXPECT_THROW((make_resample_poly_stream<T>(h, {.up = up, .down = down}, {2, 0}, exec)),
               detail::matxException);

  auto sig = MakeBatchedSignal<T>(Batch1{B}, N, N, 1);
  auto stream_obj = make_resample_poly_stream<T>(h, {.up = up, .down = down}, {B}, exec);
  auto frame = make_tensor<T>({B, stream_obj.max_output(n)});
  auto wrong_frame = make_tensor<T>({B + 1, stream_obj.max_output(n)});
  auto wrong_sig = MakeBatchedSignal<T>(Batch1{B - 1}, N, N, 1);
  {
    PreRunLifecycle seg_life;
    auto seg = make_prerun_tester(slice(wrong_sig, {0, 0}, {B - 1, n}), seg_life);
    EXPECT_THROW(stream_obj.feed(seg, frame), detail::matxException);
    ExpectLifecycleClean(seg_life, "segment with the wrong batch shape", /*expected_calls=*/0);
  }
  {
    PreRunLifecycle seg_life;
    auto seg = make_prerun_tester(slice(sig, {0, 0}, {B, n}), seg_life);
    EXPECT_THROW(stream_obj.feed(seg, wrong_frame), detail::matxException);
    ExpectLifecycleClean(seg_life, "output with the wrong batch shape", /*expected_calls=*/0);
  }

  // The rejected calls did not consume the stream: it still reproduces the
  // one-shot, and each accepted feed runs the segment's lifecycle once.
  const index_t M = (N * up + down - 1) / down;
  auto ref = make_tensor<T>({B, M});
  (ref = resample_poly(sig, h, up, down)).run(exec);
  auto acc = make_tensor<T>({B, M});
  index_t off = 0;
  for (index_t g = 0; g < N; g += n) {
    PreRunLifecycle seg_life;
    auto seg = make_prerun_tester(slice(sig, {0, g}, {B, g + n}), seg_life);
    const index_t cnt = stream_obj.feed(seg, frame);
    ExpectLifecycleClean(seg_life, "batched feed at " + std::to_string(g));
    if (cnt > 0) { (slice(acc, {0, off}, {B, off + cnt}) = slice(frame, {0, 0}, {B, cnt})).run(exec); }
    off += cnt;
  }
  EXPECT_THROW(stream_obj.flush(wrong_frame), detail::matxException);
  const index_t tcnt = stream_obj.flush(frame);
  if (tcnt > 0) { (slice(acc, {0, off}, {B, off + tcnt}) = slice(frame, {0, 0}, {B, tcnt})).run(exec); }
  off += tcnt;
  exec.sync();
  ASSERT_EQ(off, M);
  double max_err, max_abs;
  MaxAbsErr(acc, ref, B * M, max_err, max_abs);
  EXPECT_LT(max_err, 1e-4 * (1.0 + max_abs)) << "max_err=" << max_err;

  // reset() restarts every stream of the batch: the first feed again emits
  // the first outputs of the one-shot.
  stream_obj.reset();
  const index_t cnt0 = stream_obj.feed(slice(sig, {0, 0}, {B, n}), frame);
  exec.sync();
  ASSERT_GT(cnt0, 0);
  for (index_t r = 0; r < B; r++) {
    for (index_t i = 0; i < cnt0; i++) {
      EXPECT_NEAR(frame(r, i), ref(r, i), 1e-4f) << "after reset: r=" << r << " i=" << i;
    }
  }
}

// A computed batched segment: remap<0> selects a subset of a wider signal's
// rows (as when only some receiver channels are resampled). It is read through
// the concat fallback, with the kernels' 32-bit time index alongside the 64-bit
// batch index.
TEST(StreamingResample, BatchedRemappedRowsMatchOneShot)
{
  cudaExecutor exec{};
  using T = float;
  const index_t rows = 6, N = 4096, up = 3, down = 25, L = 301;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; ++k) {
    h(k) = std::cos(0.02f * static_cast<float>(k)) / static_cast<float>(L);
  }
  auto sig = MakeBatchedSignal<T>(Batch1{rows}, N, N, 1);
  auto pick = make_tensor<index_t>({3});
  pick(0) = 4; pick(1) = 0; pick(2) = 3;
  auto picked = make_tensor<T>({3, N});
  (picked = remap<0>(sig, pick)).run(exec);

  const index_t M = (N * up + down - 1) / down;
  auto ref = make_tensor<T>({3, M});
  (ref = resample_poly(picked, h, up, down)).run(exec);

  auto stream_obj = make_resample_poly_stream<T>(h, {.up = up, .down = down}, {3}, exec);
  const index_t chunk = 1000;
  auto frame = make_tensor<T>({3, stream_obj.max_output(chunk)});
  auto acc = make_tensor<T>({3, M});
  index_t off = 0;
  auto collect = [&](index_t cnt) {
    if (cnt > 0 && off + cnt <= M) {
      (slice(acc, {0, off}, {3, off + cnt}) = slice(frame, {0, 0}, {3, cnt})).run(exec);
    }
    off += cnt;
  };
  for (index_t g = 0; g < N; g += chunk) {
    const index_t nl = std::min(chunk, N - g);
    collect(stream_obj.feed(remap<0>(slice(sig, {0, g}, {rows, g + nl}), pick), frame));
  }
  collect(stream_obj.flush(frame));
  exec.sync();
  ASSERT_EQ(off, M);
  double max_err, max_abs;
  MaxAbsErr(acc, ref, 3 * M, max_err, max_abs);
  EXPECT_LT(max_err, 1e-4 * (1.0 + max_abs)) << "max_err=" << max_err;
}

// A batch whose [history | segment] buffer has more elements than index_t can
// count, though each extent fits: with a 32-bit index_t (MATX_BUILD_32_BIT_SIZES)
// 32768 rows of 65535 new samples fit, but the second feed prepends up to 511
// history samples per row (2.16e9 elements). The CUDA launcher counts batches
// from the leading extents, so every row is resampled. The segment is a
// generator, so nothing that size is allocated; with up = 1, down = 512 and a
// three-tap filter, each output reads only three samples.
TEST(StreamingResample, BatchedRowsBeyondIndexRange)
{
  cudaExecutor exec{};
  using T = float;
  const index_t B = 32768, n = 65535, up = 1, down = 512;
  auto h = make_tensor<T>({3});
  for (index_t k = 0; k < 3; k++) { h(k) = 1.0f; }
  auto stream_obj = make_resample_poly_stream<T>(h, {.up = up, .down = down}, {B}, exec);
  auto frame = make_tensor<T>({B, stream_obj.max_output(n)});
  auto seg = ones<T>({B, n});
  stream_obj.feed(seg, frame);
  const index_t cnt = stream_obj.feed(seg, frame);  // reads [history | segment]
  exec.sync();
  ASSERT_GT(cnt, 0);
  // Every row is all ones and past the stream's start, so every output is the
  // filter's sum.
  for (index_t r : {index_t(0), B / 2, B - 1}) {
    for (index_t i = 0; i < cnt; i++) {
      ASSERT_EQ(frame(r, i), 3.0f) << "r=" << r << " i=" << i;
    }
  }
}
