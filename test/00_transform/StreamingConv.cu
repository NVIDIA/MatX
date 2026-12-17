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

// Test for the Conv1DStream object (matx/streaming/conv1d_stream.h). Streaming
// a signal in chunks (feed() ... flush()) and concatenating the produced outputs
// must equal a single one-shot conv1d over the whole input in the configured
// mode (FULL / SAME / VALID). Covers odd and even filter lengths (the SAME
// start offset differs by parity), the degenerate L==1 filter, chunk > N, and
// total streams shorter than the SAME/VALID startup skip.

#include "matx.h"
#include "matx/streaming/conv1d_stream.h"

#include "gtest/gtest.h"
#include "prerun_tester.h"
#include "streaming_batch_utils.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace matx;
using namespace matx::test;

namespace {

index_t one_shot_len(index_t N, index_t L, matxConvCorrMode_t mode)
{
  switch (mode) {
    case MATX_C_MODE_FULL: return N + L - 1;
    case MATX_C_MODE_SAME: return std::max(N, L); // conv1d SAME: size of larger input
    default:               return std::max(N, L) - std::min(N, L) + 1; // VALID
  }
}

// Streams the signal using the cyclic chunk-size schedule `chunks` (a
// single-entry schedule is a fixed chunk size). With `strided`, each segment
// is a stride-2 view, which feed() reads through concat rather than the
// unit-stride two-segment path. T is the signal type; the filter is its real
// scalar type.
template <typename T = float, typename Exec>
bool run_case(Exec &exec, index_t N, index_t L, matxConvCorrMode_t mode,
              const std::vector<index_t> &chunks, bool strided = false)
{
  using S = typename inner_op_type_t<T>::type;
  std::string sched;
  for (auto c : chunks) { sched += std::to_string(c) + ","; }
  auto x = make_tensor<T>({N});
  auto h = make_tensor<S>({L});
  for (index_t i = 0; i < N; i++) {
    const S re = std::sin(S(0.11) * static_cast<S>(i)) + S(0.003) * static_cast<S>(i);
    if constexpr (is_complex_v<T>) {
      x(i) = T{re, std::cos(S(0.07) * static_cast<S>(i))};
    } else {
      x(i) = re;
    }
  }
  for (index_t k = 0; k < L; k++) {
    h(k) = std::cos(S(0.2) * static_cast<S>(k)) / static_cast<S>(L);
  }

  // Reference. For N >= L this is the one-shot conv1d in `mode` directly. For
  // N < L the streaming contract is the input-aligned result (roles fixed:
  // SAME = FULL[s, s+N)), whereas the one-shot swaps operand roles and returns
  // a different slice of the same full convolution -- so validate the streaming
  // contract against that slice of the (role-symmetric) FULL result.
  index_t M = one_shot_len(N, L, mode);
  auto ref = make_tensor<T>({std::max(M, N + L - 1)});
  index_t ref_off = 0;
  if (mode == MATX_C_MODE_SAME && N < L) {
    M = N;
    ref_off = (L % 2 == 1) ? (L - 1) / 2 : L / 2 - 1; // SAME start within FULL
    (slice(ref, {0}, {N + L - 1}) = conv1d(x, h, MATX_C_MODE_FULL)).run(exec);
  } else {
    (slice(ref, {0}, {M}) = conv1d(x, h, mode)).run(exec);
  }

  tensor_t<T, 1> sig_strided;
  if (strided) {
    make_tensor(sig_strided, {2 * N});
    (slice(sig_strided, {0}, {2 * N}, {2}) = x).run(exec);
  }

  const index_t max_chunk = *std::max_element(chunks.begin(), chunks.end());
  auto stream_obj = make_conv1d_stream<T>(h, {.mode = mode}, exec);
  auto frame = make_tensor<T>({stream_obj.max_output(max_chunk)});
  auto acc = make_tensor<T>({M});

  index_t off = 0;
  size_t ci = 0;
  for (index_t g = 0; g < N; ) {
    const index_t nl = std::min(chunks[ci++ % chunks.size()], N - g);
    const index_t cnt = strided
        ? stream_obj.feed(slice(sig_strided, {2 * g}, {2 * (g + nl)}, {2}), frame)
        : stream_obj.feed(slice(x, {g}, {g + nl}), frame);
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

  EXPECT_EQ(off, M) << "N=" << N << " L=" << L << " mode=" << mode
                    << " chunks=" << sched << " strided=" << strided;
  if (off != M) return false;

  double max_abs = 0.0, max_err = 0.0;
  for (index_t i = 0; i < M; i++) {
    max_abs = NanMax(max_abs, static_cast<double>(cuda::std::abs(ref(ref_off + i))));
    max_err = NanMax(max_err, static_cast<double>(cuda::std::abs(acc(i) - ref(ref_off + i))));
  }
  const double tol = std::is_same_v<S, double> ? 1e-10 : 1e-4;
  const bool ok = max_err < tol * (1.0 + max_abs);
  EXPECT_TRUE(ok) << "N=" << N << " L=" << L << " mode=" << mode
                  << " chunks=" << sched << " strided=" << strided << " max_err=" << max_err
                  << " max_abs=" << max_abs;
  return ok;
}

// Fixed-chunk convenience wrapper.
template <typename Exec>
bool run_case(Exec &exec, index_t N, index_t L, matxConvCorrMode_t mode,
              index_t chunk)
{
  return run_case(exec, N, L, mode, std::vector<index_t>{chunk});
}

} // namespace

TEST(StreamingConv, MatchesOneShotAllModes)
{
  cudaExecutor exec{};
  const index_t N = 4096;
  for (matxConvCorrMode_t mode : {MATX_C_MODE_FULL, MATX_C_MODE_SAME,
                                  MATX_C_MODE_VALID}) {
    for (index_t L : {index_t(33), index_t(32), index_t(1)}) { // odd, even, degenerate
      for (index_t chunk : {index_t(1), index_t(7), index_t(64), index_t(500),
                            index_t(1000), index_t(5000)}) { // incl. chunk > N
        run_case(exec, N, L, mode, chunk);
      }
    }
  }
}

// Total stream shorter than (or comparable to) the SAME startup skip: the
// leading skip must carry over into flush() so the emitted count and values
// still match the input-aligned contract. (One-shot VALID for N < L swaps the
// operand roles and emits L-N+1 outputs -- a different role-dependent slice of
// the same commutative full convolution; the streaming VALID contract emits
// max(0, N-L+1) == 0 outputs, verified separately below.)
TEST(StreamingConv, ShortStreamEdges)
{
  cudaExecutor exec{};
  for (matxConvCorrMode_t mode : {MATX_C_MODE_FULL, MATX_C_MODE_SAME}) {
    for (index_t N : {index_t(1), index_t(2), index_t(5), index_t(16)}) {
      for (index_t L : {index_t(33), index_t(32), index_t(5)}) {
        for (index_t chunk : {index_t(1), index_t(3), index_t(16)}) {
          run_case(exec, N, L, mode, chunk);
        }
      }
    }
  }
}

// Streaming VALID on a stream shorter than the filter: no output window is
// ever fully immersed, so feed() and flush() must emit exactly zero outputs.
TEST(StreamingConv, ShortStreamValidEmitsNothing)
{
  cudaExecutor exec{};
  using T = float;
  for (index_t N : {index_t(1), index_t(5), index_t(31)}) {
    const index_t L = 32; // N < L for all cases above
    auto h = make_tensor<T>({L});
    for (index_t k = 0; k < L; k++) {
      h(k) = 1.0f / static_cast<float>(k + 1);
    }
    auto x = make_tensor<T>({N});
    for (index_t i = 0; i < N; i++) {
      x(i) = static_cast<float>(i + 1);
    }
    auto stream_obj = make_conv1d_stream<T>(h, {.mode = MATX_C_MODE_VALID}, exec);
    auto frame = make_tensor<T>({stream_obj.max_output(N)});
    const index_t produced = stream_obj.feed(x, frame);
    const index_t tail = stream_obj.flush(frame);
    exec.sync();
    EXPECT_EQ(produced, 0) << "N=" << N;
    EXPECT_EQ(tail, 0) << "N=" << N;
  }
}

// Chunk sizes that vary across feeds: the retain/skip bookkeeping must be
// correct for every transition between chunk sizes, not just for a repeated
// fixed size. Schedules mix tiny/large chunks and walk through consecutive
// sizes; all must reproduce the one-shot exactly.
TEST(StreamingConv, VaryingChunkSchedule)
{
  cudaExecutor exec{};
  const index_t N = 4096;
  const std::vector<std::vector<index_t>> schedules = {
      {1, 7, 64, 3, 1000, 2, 33},
      {1, 2, 3, 4, 5, 6, 7},
      {500, 1, 500, 2},
  };
  for (matxConvCorrMode_t mode : {MATX_C_MODE_FULL, MATX_C_MODE_SAME,
                                  MATX_C_MODE_VALID}) {
    for (index_t L : {index_t(33), index_t(32)}) {
      for (const auto &sched : schedules) {
        run_case(exec, N, L, mode, sched);
      }
    }
  }
}

// Non-unit-stride tensor segments take feed()'s concat fallback instead of
// the unit-stride two-segment input.
TEST(StreamingConv, StridedSegmentsMatchOneShot)
{
  cudaExecutor exec{};
  for (auto mode : {MATX_C_MODE_FULL, MATX_C_MODE_SAME, MATX_C_MODE_VALID}) {
    for (index_t L : {index_t(2), index_t(33)}) {
      run_case(exec, 2048, L, mode, {113}, /*strided=*/true);
      run_case(exec, 2048, L, mode, {1, 7, 500}, /*strided=*/true);
    }
  }
}

// The unit-stride two-segment input and the concat fallback for the other
// element types: double, complex<float> and complex<double>, each with a real
// filter of the matching precision.
TEST(StreamingConv, OtherTypesMatchOneShot)
{
  cudaExecutor exec{};
  for (auto mode : {MATX_C_MODE_FULL, MATX_C_MODE_SAME, MATX_C_MODE_VALID}) {
    for (index_t L : {index_t(2), index_t(33), index_t(32)}) {
      for (bool strided : {false, true}) {
        run_case<double>(exec, 2048, L, mode, {1, 7, 500, 113}, strided);
        run_case<cuda::std::complex<float>>(exec, 2048, L, mode, {1, 7, 500, 113}, strided);
        run_case<cuda::std::complex<double>>(exec, 2048, L, mode, {1, 7, 500, 113}, strided);
      }
    }
  }
}

// The object always uses direct (time-domain) convolution, whose kernel
// supports at most 1024 filter taps. The constructor must reject longer
// filters in all builds (the operator-level guard is debug-only).
TEST(StreamingConv, RejectsFilterBeyondDirectLimit)
{
  cudaExecutor exec{};
  using T = float;
  const index_t Lmax = detail::CONV1D_MAX_MIN_DIMENSION_DIRECT;
  auto h_ok = make_tensor<T>({Lmax});
  auto h_long = make_tensor<T>({Lmax + 1});
  (h_ok = zeros<T>({Lmax})).run(exec);
  (h_long = zeros<T>({Lmax + 1})).run(exec);
  exec.sync();
  EXPECT_NO_THROW(make_conv1d_stream<T>(h_ok, {.mode = MATX_C_MODE_SAME}, exec));
  EXPECT_THROW(make_conv1d_stream<T>(h_long, {.mode = MATX_C_MODE_SAME}, exec),
               detail::matxException);
}

// A flush() that throws (undersized output buffer) must not consume the
// stream: retrying with a large-enough buffer emits the full tail.
TEST(StreamingConv, FlushRetryAfterFailure)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 100, L = 33;
  auto h = make_tensor<T>({L});
  auto x = make_tensor<T>({N});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  for (index_t i = 0; i < N; i++) { x(i) = static_cast<float>(i + 1); }
  auto stream_obj = make_conv1d_stream<T>(h, {.mode = MATX_C_MODE_FULL}, exec);
  auto frame = make_tensor<T>({stream_obj.max_output(N)});
  auto small = make_tensor<T>({L - 2}); // smaller than the L-1 flush outputs
  EXPECT_EQ(stream_obj.feed(x, frame), N);
  EXPECT_THROW(stream_obj.flush(small), detail::matxException);
  // The failed flush did not end the stream; a retry emits the full tail.
  EXPECT_EQ(stream_obj.flush(frame), L - 1);
  EXPECT_EQ(stream_obj.flush(frame), 0);
  exec.sync();
}

// flush() ends the stream: a second flush() emits nothing, feed() throws
// until reset(), and reset() restores the object for a fresh stream that
// reproduces the same counts.
TEST(StreamingConv, FlushEndsStream)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 100, L = 33;
  auto h = make_tensor<T>({L});
  auto x = make_tensor<T>({N});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  for (index_t i = 0; i < N; i++) { x(i) = static_cast<float>(i + 1); }
  auto stream_obj = make_conv1d_stream<T>(h, {.mode = MATX_C_MODE_FULL}, exec);
  auto frame = make_tensor<T>({stream_obj.max_output(N)});
  EXPECT_EQ(stream_obj.feed(x, frame), N);
  EXPECT_EQ(stream_obj.flush(frame), L - 1);
  EXPECT_EQ(stream_obj.flush(frame), 0);
  EXPECT_THROW(stream_obj.feed(x, frame), detail::matxException);
  stream_obj.reset();
  EXPECT_EQ(stream_obj.feed(x, frame), N);
  EXPECT_EQ(stream_obj.flush(frame), L - 1);
  exec.sync();
}

// A transform-valued filter must be materialized once at construction, not
// indexed as an unmaterialized temporary, and the transform's arithmetic must
// land in the taps. conv1d(h, 2*ones, SAME) is a nested transform op equal to
// 2h, so the streamed result must be twice the one-shot over plain h.
TEST(StreamingConv, TransformValuedFilterMaterializes)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 200, L = 17, chunk = 32;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) {
    h(k) = std::cos(0.2f * static_cast<float>(k)) / static_cast<float>(L);
  }
  auto sig = make_tensor<T>({N});
  for (index_t i = 0; i < N; i++) {
    sig(i) = std::sin(0.11f * static_cast<float>(i)) + 0.003f * static_cast<float>(i);
  }
  auto ref = make_tensor<T>({N});
  (ref = conv1d(sig, h, MATX_C_MODE_SAME)).run(exec);

  auto filt_op = conv1d(h, 2.0f * ones<T>({1}), MATX_C_MODE_SAME); // nested transform == 2h
  auto stream_obj = make_conv1d_stream<T>(filt_op, {.mode = MATX_C_MODE_SAME}, exec);
  auto frame = make_tensor<T>({stream_obj.max_output(chunk)});
  auto acc = make_tensor<T>({N});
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
  ASSERT_EQ(off, N);
  // Expect twice the plain-h one-shot (the filter is 2h).
  float max_abs = 0.0f, max_err = 0.0f;
  for (index_t i = 0; i < N; i++) {
    const float expected = 2.0f * ref(i);
    max_abs = NanMax(max_abs, std::fabs(expected));
    max_err = NanMax(max_err, std::fabs(acc(i) - expected));
  }
  EXPECT_LT(max_err, 1e-4f * (1.0f + max_abs)) << "max_err=" << max_err;
}

// Stream `sig` (length N) through a fresh SAME-mode Conv1DStream, building each
// feed's segment from build_seg(chunk_slice, nl). Returns the reassembled
// length-N output. Lets a test vary the segment's operator form (bare tensor,
// transform, or a wrapper around one) without duplicating the streaming loop.
template <typename SegBuilder>
matx::tensor_t<float, 1> stream_conv_same(cudaExecutor &exec,
    const matx::tensor_t<float, 1> &sig, const matx::tensor_t<float, 1> &h,
    index_t N, index_t chunk, SegBuilder build_seg)
{
  auto stream_obj = make_conv1d_stream<float>(h, {.mode = MATX_C_MODE_SAME}, exec);
  auto frame = make_tensor<float>({stream_obj.max_output(chunk)});
  auto acc = make_tensor<float>({N});
  index_t off = 0;
  for (index_t g = 0; g < N; g += chunk) {
    const index_t nl = std::min(chunk, N - g);
    auto seg = build_seg(slice(sig, {g}, {g + nl}), nl);
    const index_t cnt = stream_obj.feed(seg, frame);
    if (cnt > 0) { (slice(acc, {off}, {off + cnt}) = slice(frame, {0}, {cnt})).run(exec); }
    off += cnt;
  }
  const index_t tcnt = stream_obj.flush(frame);
  if (tcnt > 0) { (slice(acc, {off}, {off + tcnt}) = slice(frame, {0}, {tcnt})).run(exec); }
  off += tcnt;
  exec.sync();
  EXPECT_EQ(off, N);
  return acc;
}

// Max relative error between `a` and `scale * ref` over the first N elements.
inline float max_rel_err(const matx::tensor_t<float, 1> &a,
                         const matx::tensor_t<float, 1> &ref, float scale, index_t N)
{
  float max_abs = 0.0f, max_err = 0.0f;
  for (index_t i = 0; i < N; i++) {
    const float expected = scale * ref(i);
    max_abs = NanMax(max_abs, std::fabs(expected));
    max_err = NanMax(max_err, std::fabs(a(i) - expected));
  }
  return max_err / (1.0f + max_abs);
}

// Verify the invariant that a segment operator is materialized exactly once per
// feed -- its PreRun/PostRun lifecycle runs a single time. The probe is a
// pass-through that counts the PreRun/PostRun calls forwarded to it, so it can
// distinguish one lifecycle from two where a value check cannot. A final
// flush() reconstructs the full result.
TEST(StreamingConv, SegmentLifecycleRunExactlyOnce)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 200, L = 17, chunk = 32;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  auto sig = make_tensor<T>({N});
  for (index_t i = 0; i < N; i++) { sig(i) = std::sin(0.11f * static_cast<float>(i)); }
  auto ref = make_tensor<T>({N});
  (ref = conv1d(sig, h, MATX_C_MODE_SAME)).run(exec);

  auto stream_obj = make_conv1d_stream<T>(h, {.mode = MATX_C_MODE_SAME}, exec);
  auto frame = make_tensor<T>({stream_obj.max_output(chunk)});
  auto acc = make_tensor<T>({N});
  index_t off = 0;
  for (index_t g = 0; g < N; g += chunk) {
    const index_t nl = std::min(chunk, N - g);
    PreRunLifecycle seg_life;
    auto seg = make_prerun_tester(slice(sig, {g}, {g + nl}), seg_life);
    const index_t cnt = stream_obj.feed(seg, frame);
    if (cnt > 0) { (slice(acc, {off}, {off + cnt}) = slice(frame, {0}, {cnt})).run(exec); }
    off += cnt;
    ExpectLifecycleClean(seg_life, "conv segment feed at " + std::to_string(g));
  }
  const index_t tcnt = stream_obj.flush(frame);
  if (tcnt > 0) { (slice(acc, {off}, {off + tcnt}) = slice(frame, {0}, {tcnt})).run(exec); }
  off += tcnt;
  exec.sync();
  ASSERT_EQ(off, N);
  EXPECT_LT(max_rel_err(acc, ref, 1.0f, N), 1e-4f);
}

// Reusing the same materializing operator requires each completed PostRun to
// reopen its PreRun guard. Without that reset, the second feed skips
// materialization, reads the first feed's freed temporary, and unbalances the
// nested operand lifecycle.
TEST(StreamingConv, ReusedTransformSegmentRematerializes)
{
  cudaExecutor exec{};
  using T = float;
  const index_t chunk = 32, N = 2 * chunk, L = 17;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) {
    h(k) = 1.0f / static_cast<float>(k + 1);
  }
  auto sig = make_tensor<T>({chunk});
  auto full = make_tensor<T>({N});
  for (index_t i = 0; i < chunk; i++) {
    sig(i) = std::sin(0.11f * static_cast<float>(i));
    full(i) = sig(i);
    full(chunk + i) = sig(i);
  }
  auto ref = make_tensor<T>({N});
  (ref = conv1d(full, h, MATX_C_MODE_SAME)).run(exec);

  PreRunLifecycle segment_operand_life;
  auto segment = conv1d(make_prerun_tester(sig, segment_operand_life),
                        ones<T>({1}), MATX_C_MODE_SAME);
  auto stream_obj = make_conv1d_stream<T>(
      h, {.mode = MATX_C_MODE_SAME}, exec);
  auto frame = make_tensor<T>({stream_obj.max_output(chunk)});
  auto acc = make_tensor<T>({N});

  index_t off = 0;
  for (int feed = 0; feed < 2; feed++) {
    const index_t cnt = stream_obj.feed(segment, frame);
    if (cnt > 0) {
      (slice(acc, {off}, {off + cnt}) = slice(frame, {0}, {cnt})).run(exec);
    }
    off += cnt;
  }
  ExpectLifecycleClean(segment_operand_life, "reused conv1d segment",
                       /*expected_calls=*/2);

  const index_t tcnt = stream_obj.flush(frame);
  if (tcnt > 0) {
    (slice(acc, {off}, {off + tcnt}) = slice(frame, {0}, {tcnt})).run(exec);
  }
  off += tcnt;
  exec.sync();

  ASSERT_EQ(off, N);
  EXPECT_LT(max_rel_err(acc, ref, 1.0f, N), 1e-4f);
}

// A bare transform-valued segment must be materialized before the convolution
// reads it. Each fed segment is conv1d(chunk, 2*ones, SAME) == 2*chunk, and
// conv1d is linear in the signal, so the result must be twice the one-shot.
TEST(StreamingConv, TransformValuedSegmentMaterializes)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 200, L = 17, chunk = 32;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  auto sig = make_tensor<T>({N});
  for (index_t i = 0; i < N; i++) { sig(i) = std::sin(0.11f * static_cast<float>(i)); }
  auto ref = make_tensor<T>({N});
  (ref = conv1d(sig, h, MATX_C_MODE_SAME)).run(exec);
  exec.sync();

  auto acc = stream_conv_same(exec, sig, h, N, chunk,
      [](auto cs, index_t) { return conv1d(cs, 2.0f * ones<T>({1}), MATX_C_MODE_SAME); });
  EXPECT_LT(max_rel_err(acc, ref, 2.0f, N), 1e-4f);
}

// A segment that composes a transform (slice(conv1d(...)) or a binary-op around
// it) does not carry the matx_transform_op trait, so a shallow rejection would
// let it through unmaterialized. Both wrapper forms equal the plain chunk here,
// so the streamed result must match the plain one-shot.
TEST(StreamingConv, NestedTransformSegmentMaterializes)
{
  cudaExecutor exec{};
  using T = float;
  const index_t N = 200, L = 17, chunk = 32;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  auto sig = make_tensor<T>({N});
  for (index_t i = 0; i < N; i++) { sig(i) = std::sin(0.11f * static_cast<float>(i)); }
  auto ref = make_tensor<T>({N});
  (ref = conv1d(sig, h, MATX_C_MODE_SAME)).run(exec);
  exec.sync();

  // slice(conv1d(...)) : the exact wrapper that slips past is_matx_transform_op.
  auto acc_slice = stream_conv_same(exec, sig, h, N, chunk,
      [](auto cs, index_t nl) {
        return slice(conv1d(cs, ones<T>({1}), MATX_C_MODE_SAME), {0}, {nl});
      });
  EXPECT_LT(max_rel_err(acc_slice, ref, 1.0f, N), 1e-4f) << "slice(conv1d)";

  // Binary-op wrapper around a transform.
  auto acc_binop = stream_conv_same(exec, sig, h, N, chunk,
      [](auto cs, index_t) { return 1.0f * conv1d(cs, ones<T>({1}), MATX_C_MODE_SAME); });
  EXPECT_LT(max_rel_err(acc_binop, ref, 1.0f, N), 1e-4f) << "scale*conv1d";
}

// Host-executor streaming: same contract on a HostExecutor (retain buffer is
// system-allocated; all work runs on the host). Reduced sweep.
TEST(StreamingConv, HostExecutorMatchesOneShot)
{
  SingleThreadedHostExecutor exec{};
  const index_t N = 1024;
  for (matxConvCorrMode_t mode : {MATX_C_MODE_FULL, MATX_C_MODE_SAME,
                                  MATX_C_MODE_VALID}) {
    for (index_t L : {index_t(33), index_t(32)}) {
      for (index_t chunk : {index_t(7), index_t(500)}) {
        run_case(exec, N, L, mode, chunk);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Batched streams: one object filters every row of a [batch..., n] segment.
// Each row is a different signal, and the reference is the one-shot
// conv1d over the whole [batch..., N] signal (N >= L), which batches over the
// same leading dimensions and broadcasts the 1D filter.
// ---------------------------------------------------------------------------

namespace {

template <typename T, size_t BATCH_RANK, typename Exec>
bool run_batched_case(Exec &exec, const cuda::std::array<index_t, BATCH_RANK> &batch,
                      index_t N, index_t L, matxConvCorrMode_t mode,
                      const std::vector<index_t> &chunks, SegLayout layout = SegLayout::Dense)
{
  using S = typename inner_op_type_t<T>::type;
  std::string desc = "batch=" + BatchStr(batch) + " N=" + std::to_string(N) +
                     " L=" + std::to_string(L) + " mode=" + std::to_string(static_cast<int>(mode)) +
                     " layout=" + SegLayoutName(layout) + " chunks=";
  for (auto c : chunks) { desc += std::to_string(c) + ","; }

  auto h = make_tensor<S>({L});
  for (index_t k = 0; k < L; k++) {
    h(k) = std::cos(S(0.2) * static_cast<S>(k)) / static_cast<S>(L);
  }
  auto sig = MakeBatchedSignal<T>(batch, N, N, 1);       // reference input
  auto store = MakeSegmentStore<T>(batch, N, layout);     // what feed() reads

  const index_t M = one_shot_len(N, L, mode);
  auto ref = make_tensor<T>(BatchedShape(batch, M));
  (ref = conv1d(sig, h, mode)).run(exec);

  const index_t max_chunk = *std::max_element(chunks.begin(), chunks.end());
  auto stream_obj = make_conv1d_stream<T>(h, {.mode = mode}, batch, exec);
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
  MaxAbsErr(acc, ref, BatchRows(batch) * M, max_err, max_abs);
  const double tol = std::is_same_v<S, double> ? 1e-10 : 1e-4;
  const bool ok = max_err < tol * (1.0 + max_abs);
  EXPECT_TRUE(ok) << desc << " max_err=" << max_err << " max_abs=" << max_abs;
  return ok;
}

using Batch1 = cuda::std::array<index_t, 1>;
using Batch2 = cuda::std::array<index_t, 2>;

} // namespace

// Every mode with odd and even filters, the degenerate L == 1 filter, and
// fixed and varying feed sizes, for rank-1 and rank-2 batches.
TEST(StreamingConv, BatchedMatchesOneShotAllModes)
{
  cudaExecutor exec{};
  const index_t N = 2048;
  const std::vector<std::vector<index_t>> schedules = {{1}, {7}, {500}, {1, 7, 64, 3, 1000}};
  for (matxConvCorrMode_t mode : {MATX_C_MODE_FULL, MATX_C_MODE_SAME, MATX_C_MODE_VALID}) {
    for (index_t L : {index_t(33), index_t(32), index_t(1)}) {
      for (const auto &sched : schedules) {
        run_batched_case<float>(exec, Batch1{3}, N, L, mode, sched);
        run_batched_case<float>(exec, Batch2{2, 3}, N, L, mode, sched);
      }
    }
  }
}

// Other element types, a long filter, segments whose rows sit at a stride
// unlike the retain buffer's (still the two-segment input), and stride-2 time
// views (the concat fallback).
TEST(StreamingConv, BatchedTypesAndSegmentLayouts)
{
  cudaExecutor exec{};
  const std::vector<index_t> sched = {1, 7, 500};
  for (SegLayout layout : {SegLayout::Dense, SegLayout::PaddedRows, SegLayout::Strided}) {
    for (matxConvCorrMode_t mode : {MATX_C_MODE_FULL, MATX_C_MODE_SAME, MATX_C_MODE_VALID}) {
      run_batched_case<float>(exec, Batch1{3}, 2048, 1024, mode, sched, layout);
      run_batched_case<double>(exec, Batch1{2}, 2048, 33, mode, sched, layout);
      run_batched_case<cuda::std::complex<float>>(exec, Batch2{2, 2}, 2048, 32, mode, sched, layout);
      run_batched_case<cuda::std::complex<double>>(exec, Batch1{2}, 2048, 33, mode, sched, layout);
    }
  }
}

TEST(StreamingConv, BatchedHostExecutorMatchesOneShot)
{
  SingleThreadedHostExecutor exec{};
  const index_t N = 1024;
  for (matxConvCorrMode_t mode : {MATX_C_MODE_FULL, MATX_C_MODE_SAME, MATX_C_MODE_VALID}) {
    for (SegLayout layout : {SegLayout::Dense, SegLayout::Strided}) {
      run_batched_case<float>(exec, Batch1{3}, N, 33, mode, {7, 500}, layout);
      run_batched_case<float>(exec, Batch2{2, 2}, N, 32, mode, {500}, layout);
    }
  }
}

// Batch-shape validation: a zero batch extent is rejected at construction, and
// a segment or output whose batch dimensions differ from the stream's is
// rejected before the segment's lifecycle starts.
TEST(StreamingConv, BatchedShapeValidation)
{
  cudaExecutor exec{};
  using T = float;
  const index_t B = 3, N = 64, L = 9;
  auto h = make_tensor<T>({L});
  for (index_t k = 0; k < L; k++) { h(k) = 1.0f / static_cast<float>(k + 1); }
  // Only an unbatched object can be constructed without a batch shape.
  using Filt = decltype(h);
  static_assert(std::is_constructible_v<Conv1DStream<T, Filt, cudaExecutor>, const Filt &,
                                        const Conv1DStreamParams &, cudaExecutor>);
  static_assert(!std::is_constructible_v<Conv1DStream<T, Filt, cudaExecutor, 1>, const Filt &,
                                         const Conv1DStreamParams &, cudaExecutor>);
  // A braced executor as the third argument still selects the unbatched
  // overload: the braced batched overload requires its executor argument.
  static_assert(std::is_same_v<decltype(make_conv1d_stream<T>(h, Conv1DStreamParams{}, {0})),
                               Conv1DStream<T, Filt, cudaExecutor>>);
  static_assert(std::is_same_v<decltype(make_conv1d_stream<T>(h, Conv1DStreamParams{}, {0, true})),
                               Conv1DStream<T, Filt, cudaExecutor>>);
  EXPECT_THROW((make_conv1d_stream<T>(h, {.mode = MATX_C_MODE_FULL}, {0}, exec)),
               detail::matxException);

  auto sig = MakeBatchedSignal<T>(Batch1{B}, N, N, 1);
  auto wrong_sig = MakeBatchedSignal<T>(Batch1{B + 1}, N, N, 1);
  auto stream_obj = make_conv1d_stream<T>(h, {.mode = MATX_C_MODE_FULL}, {B}, exec);
  EXPECT_EQ(stream_obj.batch_shape()[0], B);
  auto frame = make_tensor<T>({B, stream_obj.max_output(N)});
  auto wrong_frame = make_tensor<T>({B - 1, stream_obj.max_output(N)});
  {
    PreRunLifecycle seg_life;
    auto seg = make_prerun_tester(wrong_sig, seg_life);
    EXPECT_THROW(stream_obj.feed(seg, frame), detail::matxException);
    ExpectLifecycleClean(seg_life, "segment with the wrong batch shape", /*expected_calls=*/0);
  }
  {
    PreRunLifecycle seg_life;
    auto seg = make_prerun_tester(sig, seg_life);
    EXPECT_THROW(stream_obj.feed(seg, wrong_frame), detail::matxException);
    ExpectLifecycleClean(seg_life, "output with the wrong batch shape", /*expected_calls=*/0);
  }
  {
    PreRunLifecycle seg_life;
    auto seg = make_prerun_tester(sig, seg_life);
    EXPECT_EQ(stream_obj.feed(seg, frame), N);
    ExpectLifecycleClean(seg_life, "batched feed");
  }
  EXPECT_THROW(stream_obj.flush(wrong_frame), detail::matxException);
  EXPECT_EQ(stream_obj.flush(frame), L - 1);
  exec.sync();
}

// A computed batched segment: remap<0> selects a subset of a wider signal's
// rows. With L == 1 each segment goes straight to conv1d; otherwise it is read
// through the concat fallback.
TEST(StreamingConv, BatchedRemappedRowsMatchOneShot)
{
  cudaExecutor exec{};
  using T = float;
  const index_t rows = 6, N = 4096, chunk = 1000;
  auto sig = MakeBatchedSignal<T>(Batch1{rows}, N, N, 1);
  auto pick = make_tensor<index_t>({3});
  pick(0) = 4; pick(1) = 0; pick(2) = 3;
  auto picked = make_tensor<T>({3, N});
  (picked = remap<0>(sig, pick)).run(exec);

  for (index_t L : {index_t(1), index_t(33)}) {
    auto h = make_tensor<T>({L});
    for (index_t k = 0; k < L; k++) {
      h(k) = std::cos(0.2f * static_cast<float>(k)) / static_cast<float>(L);
    }
    auto ref = make_tensor<T>({3, N});
    (ref = conv1d(picked, h, MATX_C_MODE_SAME)).run(exec);

    auto stream_obj = make_conv1d_stream<T>(h, {.mode = MATX_C_MODE_SAME}, {3}, exec);
    auto frame = make_tensor<T>({3, stream_obj.max_output(chunk)});
    auto acc = make_tensor<T>({3, N});
    index_t off = 0;
    auto collect = [&](index_t cnt) {
      if (cnt > 0 && off + cnt <= N) {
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
    ASSERT_EQ(off, N) << "L=" << L;
    double max_err, max_abs;
    MaxAbsErr(acc, ref, 3 * N, max_err, max_abs);
    EXPECT_LT(max_err, 1e-4 * (1.0 + max_abs)) << "L=" << L << " max_err=" << max_err;
  }
}
