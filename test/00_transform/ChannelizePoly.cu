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

#include "assert.h"
#include "matx.h"
#include "test_types.h"
#include "utilities.h"
#include "gtest/gtest.h"
#include <cuda/std/complex>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

using namespace matx;

TEST(ChannelizePoly, BatchedAndPartialRowsMatchHost)
{
  MATX_ENTER_HANDLER();
  cudaExecutor cuda_exec{};
  SingleThreadedHostExecutor host_exec{};
  auto check = [&](auto input_tag, auto real_tag) {
    using Input = decltype(input_tag);
    using Real = decltype(real_tag);
    using Complex = cuda::std::complex<Real>;
    struct Config { index_t m, d, p, n, b, tail = 1; };
    const index_t batches = sizeof(Input) <= 8 ? 128 : 64;
    const Config cases[] = {
      {128, 128, 13, 1027, 8},
      {40, 40, 13, 65537, batches},
      {40, 20, 13, 65537, batches},
      // Near-critical oversampling needs history across output-group reloads.
      {64, 63, 1, 2051, 2},
      {64, 63, 4, 2051, 2},
      {64, 63, 13, 2051, 2},
      {31, 31, 13, 65537, 8},
      {16, 8, 128, 4099, 8},
      {16, 16, 13, 1023, 4},
      {16, 16, 13, 1039, 4},
      // Packed power-of-two rows: short filters, partial tiles, and batching.
      {8, 8, 1, 1031, 3, 0},
      {8, 8, 4, 1031, 3},
      {8, 8, 21, 16385, 4},
      {8, 4, 21, 1031, 3},
      {16, 16, 21, 1031, 3},
      {16, 8, 21, 1031, 3},
      // Long signals with modest filters, partial rows, and batching.
      {12, 12, 13, 5000003, 1},
      {16, 16, 13, 5000003, 1},
      {24, 24, 21, 5000003, 2},
      // Long batched filters and power-of-two shared-memory fit boundaries.
      {32, 32, sizeof(Input) <= 4 ? 375 : sizeof(Input) <= 8 ? 183 : 87,
       65537, 64},
      {32, 32, 64, 65537, batches},
      {32, 16, 64, 65537, batches},
      {64, 64, 64, 65537, batches},
      {64, 32, 64, 65537, batches},
      // Short two-channel filters, partial rows, and batched output boundaries.
      {2, 2, 1, 1027, 3},
      {2, 2, 2, 1027, 3},
      {2, 2, 4, 1027, 3},
      {2, 2, 5, 1027, 3},
      {2, 2, 13, 1027, 3},
      {2, 2, 2, 1027, 3, 0},
      {2, 2, 4, 1027, 3, 0},
      {2, 1, 2, 1027, 3},
      {2, 2, 939, 1027, 2},
      {2, 2, 940, 1027, 2},
      // Long real-double filters span the cached and fallback regimes.
      {2, 2, 1280, 1027, 2},
      {2, 2, 1281, 1027, 2},
      {2, 2, 1472, 1027, 2},
      {2, 2, 1473, 1027, 2},
      {3, 3, 13, 65537, 2},
      {4, 4, 21, 16383, 1},
      {5, 5, 21, 16387, 4},
      {6, 6, 48, 16383, 1},
      // Direct small-channel FIRs: causal starts and full/partial filter tails.
      {5, 5, 1, 1027, 3},
      {5, 5, 4, 1027, 3},
      {5, 5, 13, 1027, 3},
      {5, 5, 1, 1027, 3, 0},
      {5, 5, 4, 1027, 3, 0},
      {5, 5, 13, 1027, 3, 0},
      {6, 6, 1, 1027, 3},
      {6, 6, 4, 1027, 3},
      {6, 6, 13, 1027, 3},
      {6, 6, 1, 1027, 3, 0},
      {6, 6, 4, 1027, 3, 0},
      {6, 6, 13, 1027, 3, 0},
    };
    for (const auto &tc : cases) {
      SCOPED_TRACE(::testing::Message() << "M=" << tc.m << " D=" << tc.d
          << " P=" << tc.p << " N=" << tc.n << " B=" << tc.b
          << " bytes=" << sizeof(Input) << " complex=" << is_complex_v<Input>);
      const index_t rows = (tc.n + tc.d - 1) / tc.d;
      auto input = make_tensor<Input>({tc.b, tc.n});
      auto filter = make_tensor<Real>({tc.m * tc.p - tc.tail});
      auto output = make_tensor<Complex>({tc.b, rows, tc.m});
      auto reference = make_tensor<Complex>({tc.b, 1, tc.m});
      for (index_t b = 0; b < tc.b; b++) {
        for (index_t n = 0; n < tc.n; n++) {
          const auto re = static_cast<Real>((n + 17 * b) % 97 - 48) / 64;
          if constexpr (is_complex_v<Input>) {
            const auto im = static_cast<Real>((n + 31 * b) % 89 - 44) / 64;
            input(b, n) = Input(re, im);
          } else {
            input(b, n) = re;
          }
        }
      }
      for (index_t k = 0; k < filter.Size(0); k++) {
        filter(k) = static_cast<Real>((5 * k) % 17 - 8) / 32;
      }
      (output = channelize_poly(input, filter, tc.m, tc.d)).run(cuda_exec);
      MATX_CUDA_CHECK_LAST_ERROR();
      cuda_exec.sync();
      for (index_t row : {index_t{0}, index_t{1}, index_t{3}, index_t{4},
                          index_t{7}, index_t{8}, index_t{15}, index_t{16},
                          index_t{31}, index_t{32}, index_t{63}, index_t{64},
                          index_t{127}, index_t{128}, rows / 2, rows - 1}) {
        if (row >= rows) continue;
        channelize_poly_impl<decltype(reference), decltype(input),
            decltype(filter), Real>(reference, input, filter, tc.m, tc.d,
                host_exec, row);
        for (index_t b = 0; b < tc.b; b++) {
          for (index_t c = 0; c < tc.m; c++) {
            const auto expected = reference(b, 0, c);
            const double tolerance = (sizeof(Real) == 4 ? 2e-4 : 2e-11) *
                (1.0 + cuda::std::abs(expected));
            EXPECT_NEAR(output(b, row, c).real(), expected.real(), tolerance);
            EXPECT_NEAR(output(b, row, c).imag(), expected.imag(), tolerance);
          }
        }
      }
    }
  };
  check(float{}, float{});
  check(double{}, double{});
  check(cuda::std::complex<float>{}, float{});
  check(cuda::std::complex<double>{}, double{});
  MATX_EXIT_HANDLER();
}

TEST(ChannelizePoly, LongPartialTileMatchesHost)
{
  MATX_ENTER_HANDLER();
  cudaExecutor cuda_exec{};
  SingleThreadedHostExecutor host_exec{};
  auto check = [&](auto input_tag, auto real_tag) {
    using Input = decltype(input_tag);
    using Real = decltype(real_tag);
    using Complex = cuda::std::complex<Real>;
    struct Config { index_t channels, rows; };
    const Config cases[] = {
      {24, 32769}, {30, 32769}, {31, 32769}, {32, 32769},
      // Multiple short batches still cannot amortize per-block tile setup.
      {31, 2049},
    };
    for (const auto &tc : cases) {
      const index_t channels = tc.channels;
      const index_t rows = tc.rows;
      SCOPED_TRACE(::testing::Message()
          << "M=" << channels << " rows=" << rows << " input_bytes=" << sizeof(Input)
          << " complex=" << is_complex_v<Input>);
      constexpr index_t batches = 2;
      const index_t length = channels * rows - 7;
      const index_t taps = sizeof(Input) == 4 ? 375 :
          (sizeof(Input) == 8 ? 183 : 87);
      auto input = make_tensor<Input>({batches, length});
      auto filter = make_tensor<Real>({channels * taps - 1});
      auto output = make_tensor<Complex>({batches, rows, channels});
      auto reference = make_tensor<Complex>({batches, 1, channels});
      for (index_t b = 0; b < batches; b++) {
        for (index_t n = 0; n < length; n++) {
          const auto re = static_cast<Real>(static_cast<double>(n % 97 - 48 + b) / 64.0);
          if constexpr (is_complex_v<Input>) {
            input(b, n) = Input(re, static_cast<Real>(static_cast<double>(n % 89 - 44) / 64.0));
          } else {
            input(b, n) = re;
          }
        }
      }
      for (index_t k = 0; k < filter.Size(0); k++) {
        filter(k) = static_cast<Real>(static_cast<double>(k % 13 - 6) / 64.0);
      }
      (output = channelize_poly(input, filter, channels, channels)).run(cuda_exec);
      MATX_CUDA_CHECK_LAST_ERROR();
      cuda_exec.sync();
      for (index_t row : {index_t{0}, index_t{15}, index_t{16},
                          rows / 2, rows - 2, rows - 1}) {
        channelize_poly_impl<decltype(reference), decltype(input),
            decltype(filter), Real>(reference, input, filter, channels,
                channels, host_exec, row);
        for (index_t b = 0; b < batches; b++) {
          for (index_t c = 0; c < channels; c++) {
            const auto expected = reference(b, 0, c);
            const double tolerance = (sizeof(Real) == 4 ? 2e-4 : 2e-11) *
                (1.0 + cuda::std::abs(expected));
            EXPECT_NEAR(output(b, row, c).real(), expected.real(), tolerance);
            EXPECT_NEAR(output(b, row, c).imag(), expected.imag(), tolerance);
          }
        }
      }
    }
  };
  check(float{}, float{});
  check(double{}, double{});
  check(cuda::std::complex<float>{}, float{});
  check(cuda::std::complex<double>{}, double{});
  MATX_EXIT_HANDLER();
}

// Every launchable backend plan must match the host implementation, whether or
// not the dispatcher selects it, for the full grid and for a window at a nonzero
// out_elem_offset. Plans that are not launchable must throw.
TEST(ChannelizePoly, ExplicitPlansMatchHost)
{
  MATX_ENTER_HANDLER();
  namespace cp = detail::cpoly;
  cudaExecutor cuda_exec{};
  SingleThreadedHostExecutor host_exec{};
  auto check = [&](auto input_tag, auto real_tag) {
    using Input = decltype(input_tag);
    using Real = decltype(real_tag);
    using Complex = cuda::std::complex<Real>;
    struct Config { index_t m, d, p, n, b; };
    const Config cases[] = {
      {4, 4, 13, 4099, 2},
      {5, 3, 7, 4099, 2},
      {8, 6, 9, 4099, 2},
      {10, 10, 21, 8195, 2},
      {16, 16, 21, 8195, 2},
      {20, 15, 13, 8195, 2},
      {33, 22, 6, 16387, 3},
      {40, 40, 13, 16387, 2},
      {64, 64, 8, 16387, 2},
      {96, 72, 5, 16387, 2},
      {100, 100, 17, 16387, 2},
      // The FIR tile exceeds shared memory, so the fused plan runs the direct FIR.
      {5, 5, 2048, 8195, 2},
    };
    for (const auto &tc : cases) {
      SCOPED_TRACE(::testing::Message() << "M=" << tc.m << " D=" << tc.d
          << " P=" << tc.p << " N=" << tc.n << " B=" << tc.b
          << " bytes=" << sizeof(Input) << " complex=" << is_complex_v<Input>);
      const index_t rows = (tc.n + tc.d - 1) / tc.d;
      auto input_storage = make_tensor<Input>({tc.b, tc.n});
      auto filter = make_tensor<Real>({tc.m * tc.p - 1});
      auto output_storage = make_tensor<Complex>({tc.b, rows, tc.m});
      auto reference = make_tensor<Complex>({tc.b, 1, tc.m});
      for (index_t b = 0; b < tc.b; b++) {
        for (index_t n = 0; n < tc.n; n++) {
          const auto re = static_cast<Real>((n + 17 * b) % 97 - 48) / 64;
          if constexpr (is_complex_v<Input>) {
            const auto im = static_cast<Real>((n + 31 * b) % 89 - 44) / 64;
            input_storage(b, n) = Input(re, im);
          } else {
            input_storage(b, n) = re;
          }
        }
      }
      for (index_t k = 0; k < filter.Size(0); k++) {
        filter(k) = static_cast<Real>((5 * k) % 17 - 8) / 32;
      }
      // Match the argument types passed by the channelize_poly operator.
      detail::base_type_t<decltype(input_storage)> input = input_storage;
      detail::base_type_t<decltype(output_storage)> output = output_storage;
      using OutOp = decltype(output);
      using InOp = decltype(input);
      using FilterOp = decltype(filter);

      const index_t sample_rows[] = {0, 1, 2, 15, 16, 17, rows / 2, rows - 2, rows - 1};
      // Windowed launches, as issued by the streaming channelizer, cover rows
      // [window_start, rows - 1): past the causal start and before the final row.
      const index_t window_start = 17;
      const index_t window_rows = rows - 1 - window_start;
      auto window_storage = make_tensor<Complex>({tc.b, window_rows, tc.m});
      detail::base_type_t<decltype(window_storage)> window = window_storage;
      std::vector<Complex> expected;
      for (index_t row : sample_rows) {
        channelize_poly_impl<decltype(reference), decltype(input_storage),
            decltype(filter), Real>(reference, input_storage, filter, tc.m,
                tc.d, host_exec, row);
        for (index_t b = 0; b < tc.b; b++) {
          for (index_t c = 0; c < tc.m; c++) {
            expected.push_back(reference(b, 0, c));
          }
        }
      }

      std::vector<cp::Plan> plans;
      cp::Plan plan;
      plan.backend = cp::Backend::Fused;
      plans.push_back(plan);
      plan.backend = cp::Backend::Smem;
      plans.push_back(plan);
      // The last row count is not supported and must throw.
      for (int nout : {cp::SmemTiledMaxDecNout, cp::SmemTiledNout, 2 * cp::SmemTiledNout}) {
        for (auto layout : {cp::SmemTiledFilterLayout::Full,
                            cp::SmemTiledFilterLayout::Rotated,
                            cp::SmemTiledFilterLayout::Global}) {
          plan.backend = cp::Backend::Tiled;
          plan.tiled = cp::SmemTiledPlanWithLayout(output, input, filter, tc.d, nout, layout);
          plans.push_back(plan);
        }
      }
      plans.push_back(cp::Plan{});
      const auto selected = cp::SelectPlan<OutOp, InOp, FilterOp, Real>(
          output, input, filter, tc.m, tc.d);
      ASSERT_TRUE((cp::PlanIsLaunchable<OutOp, InOp, FilterOp, Real>(
          selected, output, input, filter, tc.m, tc.d)));
      plans.push_back(selected);

      int launched = 0;
      for (const auto &p : plans) {
        SCOPED_TRACE(::testing::Message() << "backend="
            << static_cast<int>(p.backend) << " nout=" << p.tiled.nout
            << " layout=" << static_cast<int>(p.tiled.filter_layout));
        if (!cp::PlanIsLaunchable<OutOp, InOp, FilterOp, Real>(
                p, output, input, filter, tc.m, tc.d)) {
          EXPECT_THROW((cp::ExecutePlan<OutOp, InOp, FilterOp, Real>(
              p, output, input, filter, tc.m, tc.d, cuda_exec.getStream())), detail::matxException);
          continue;
        }
        launched++;
        for (const bool windowed : {false, true}) {
          SCOPED_TRACE(windowed ? "windowed" : "full grid");
          auto &storage = windowed ? window_storage : output_storage;
          const index_t first_row = windowed ? window_start : 0;
          const index_t row_count = windowed ? window_rows : rows;
          (storage = Complex{9, -9}).run(cuda_exec);
          cp::ExecutePlan<OutOp, InOp, FilterOp, Real>(
              p, windowed ? window : output, input, filter, tc.m, tc.d, cuda_exec.getStream(),
              first_row);
          MATX_CUDA_CHECK_LAST_ERROR();
          cuda_exec.sync();
          size_t i = 0;
          for (index_t row : sample_rows) {
            for (index_t b = 0; b < tc.b; b++) {
              for (index_t c = 0; c < tc.m; c++, i++) {
                if (row < first_row || row >= first_row + row_count) continue;
                const auto got = storage(b, row - first_row, c);
                const double tolerance = (sizeof(Real) == 4 ? 2e-4 : 2e-11) *
                    (1.0 + cuda::std::abs(expected[i]));
                EXPECT_NEAR(got.real(), expected[i].real(), tolerance) << "row=" << row;
                EXPECT_NEAR(got.imag(), expected[i].imag(), tolerance) << "row=" << row;
              }
            }
          }
        }
      }
      // Generic and at least one tiled layout are always launchable here.
      EXPECT_GE(launched, 2);
    }
  };
  check(float{}, float{});
  check(double{}, double{});
  check(cuda::std::complex<float>{}, float{});
  check(cuda::std::complex<double>{}, double{});
  MATX_EXIT_HANDLER();
}

// The dispatcher must always select a launchable plan.
TEST(ChannelizePoly, SelectedPlansAreLaunchable)
{
  MATX_ENTER_HANDLER();
  namespace cp = detail::cpoly;
  auto check = [&](auto input_tag, auto real_tag) {
    using Input = decltype(input_tag);
    using Real = decltype(real_tag);
    using Complex = cuda::std::complex<Real>;
    // Plan selection reads only shapes and strides; no kernel is launched,
    // so non-owning views over a small allocation suffice.
    auto storage = make_tensor<Complex>({1}, MATX_DEVICE_MEMORY);
    for (index_t m : {1, 2, 3, 6, 7, 8, 10, 16, 17, 32, 64, 65, 80, 256, 1000}) {
      for (index_t d : {m, (m + 1) / 2, index_t{1}}) {
        for (index_t p : {1, 4, 64, 400}) {
          for (index_t n : {index_t{1000}, index_t{100000}}) {
            const index_t rows = (n + d - 1) / d;
            auto input = make_tensor<Input>(reinterpret_cast<Input *>(storage.Data()), {2, n});
            auto filter = make_tensor<Real>(reinterpret_cast<Real *>(storage.Data()), {m * p});
            auto output = make_tensor<Complex>(storage.Data(), {2, rows, m});
            const auto plan = cp::SelectPlan<decltype(output), decltype(input),
                decltype(filter), Real>(output, input, filter, m, d);
            EXPECT_TRUE((cp::PlanIsLaunchable<decltype(output), decltype(input),
                decltype(filter), Real>(plan, output, input, filter, m, d)))
                << "M=" << m << " D=" << d << " P=" << p << " N=" << n;
          }
        }
      }
    }
  };
  check(float{}, float{});
  check(double{}, double{});
  check(cuda::std::complex<float>{}, float{});
  check(cuda::std::complex<double>{}, double{});
  MATX_EXIT_HANDLER();
}

// Outputs with more rows than the grid.y limit allows: Generic splits its time
// blocks into several launches and the real-input DFT unpack strides over rows.
// M=3 and M=4 give the unpack conjugate/mirror work (M=2 has none), and the
// checked rows straddle both kernels' grid.y boundaries.
TEST(ChannelizePoly, TallGridsMatchHost)
{
  MATX_ENTER_HANDLER();
  namespace cp = detail::cpoly;
  cudaExecutor cuda_exec{};
  SingleThreadedHostExecutor host_exec{};
  constexpr index_t decimation = 1;
  constexpr index_t max_grid_y = 65535;
  constexpr index_t generic_rows = 256;  // Generic time rows per CTA
  constexpr index_t unpack_rows = 128;   // UnpackDFT rows per CTA
  const index_t n = max_grid_y * generic_rows + 3 * generic_rows + 5;
  const index_t unpack_edge = max_grid_y * unpack_rows;
  const index_t generic_edge = max_grid_y * generic_rows;
  for (index_t channels : {index_t{3}, index_t{4}}) {
    SCOPED_TRACE(::testing::Message() << "M=" << channels);
    auto input = make_tensor<float>({1, n});
    auto filter = make_tensor<float>({channels * 4 - 1});
    auto output = make_tensor<cuda::std::complex<float>>({1, n, channels});
    auto reference = make_tensor<cuda::std::complex<float>>({1, 1, channels});
    for (index_t k = 0; k < n; k++) {
      input(0, k) = static_cast<float>(k % 97 - 48) / 64;
    }
    for (index_t k = 0; k < filter.Size(0); k++) {
      filter(k) = static_cast<float>((5 * k) % 17 - 8) / 32;
    }
    (output = cuda::std::complex<float>{9, -9}).run(cuda_exec);
    cp::ExecutePlan<decltype(output), decltype(input), decltype(filter), float>(
        cp::Plan{}, output, input, filter, channels, decimation, cuda_exec.getStream());
    MATX_CUDA_CHECK_LAST_ERROR();
    cuda_exec.sync();
    for (index_t row : {index_t{0}, unpack_edge - 1, unpack_edge, unpack_edge + 1,
                        generic_edge - 1, generic_edge, generic_edge + 1, n - 1}) {
      channelize_poly_impl<decltype(reference), decltype(input), decltype(filter),
          float>(reference, input, filter, channels, decimation, host_exec, row);
      for (index_t c = 0; c < channels; c++) {
        const auto expected = reference(0, 0, c);
        const double tolerance = 2e-4 * (1.0 + cuda::std::abs(expected));
        EXPECT_NEAR(output(0, row, c).real(), expected.real(), tolerance)
            << "row=" << row << " c=" << c;
        EXPECT_NEAR(output(0, row, c).imag(), expected.imag(), tolerance)
            << "row=" << row << " c=" << c;
      }
    }
  }
  MATX_EXIT_HANDLER();
}

// An empty signal, an empty batch dimension, or a zero-row output window leaves
// nothing to compute and must not launch. The configurations span the fused,
// Smem, tiled, and Generic dispatch families for real and complex input.
TEST(ChannelizePoly, EmptyOutputsAreNoOps)
{
#ifndef NDEBUG
  // Debug builds reject zero-sized tensors at construction, so empty outputs
  // can reach channelize_poly only when assertions are compiled out.
  GTEST_SKIP() << "Zero-sized tensors require NDEBUG";
#else
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};
  auto check = [&](auto input_tag) {
    using Input = decltype(input_tag);
    using Complex = cuda::std::complex<float>;
    struct Config { index_t m, d; };
    const Config cases[] = {{4, 4}, {8, 8}, {40, 20}, {12, 12}, {64, 64}, {12, 6}};
    for (const auto &tc : cases) {
      SCOPED_TRACE(::testing::Message() << "M=" << tc.m << " D=" << tc.d
          << " complex=" << is_complex_v<Input>);
      const index_t n = 4099;
      const index_t rows = (n + tc.d - 1) / tc.d;
      auto filter = make_tensor<float>({13 * tc.m - 1});

      auto empty_signal = make_tensor<Input>({0});
      auto empty_output = make_tensor<Complex>({0, tc.m});
      (empty_output = channelize_poly(empty_signal, filter, tc.m, tc.d)).run(exec);

      auto empty_batches = make_tensor<Input>({0, n});
      auto empty_batch_output = make_tensor<Complex>({0, rows, tc.m});
      (empty_batch_output = channelize_poly(empty_batches, filter, tc.m, tc.d)).run(exec);

      auto signal = make_tensor<Input>({n});
      auto window = make_tensor<Complex>({0, tc.m});
      channelize_poly_impl<decltype(window), decltype(signal), decltype(filter), float>(
          window, signal, filter, tc.m, tc.d, exec.getStream(), 3);

      exec.sync();
      ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    }
  };
  check(float{});
  check(cuda::std::complex<float>{});
  MATX_EXIT_HANDLER();
#endif
}

template <typename T>
class ChannelizePolyTest : public ::testing::Test {
  using GTestType = cuda::std::tuple_element_t<0, T>;
  using GExecType = cuda::std::tuple_element_t<1, T>;
protected:
  void SetUp() override
  {
    CheckTestTypeSupport<GTestType>();
    pb = std::make_unique<detail::MatXPybind>();

    if constexpr (is_complex_half_v<GTestType> || is_matx_half_v<GTestType>) {
      thresh = 1.0e-1;
    } else if constexpr (cuda::std::is_same_v<GTestType, double>) {
      thresh = 1.0e-12;
    } else {
      // Revisit this tolerance. We should likely use a relative tolerance
      // rather than absolute for larger values.
      thresh = 1.0e-3;
    }
  }

  void TearDown() override { pb.reset(); }
  GExecType exec{};
  std::unique_ptr<detail::MatXPybind> pb;
  double thresh;
};

template <typename TensorType>
class ChannelizePolyTestNonHalfFloatTypes
    : public ChannelizePolyTest<TensorType> {
};

template <typename TensorType>
class ChannelizePolyTestDoubleType
    : public ChannelizePolyTest<TensorType> {
};

template <typename TensorType>
class ChannelizePolyTestFloatTypes
    : public ChannelizePolyTest<TensorType> {
};

template <typename TensorType>
class ChannelizePolyTestHostTypes
    : public ChannelizePolyTest<TensorType> {
};

namespace test_types {
    template<typename T>
    struct inner_type {
      using type = T;
    };

    template<typename T>
    struct inner_type<std::complex<T>> {
        using type = typename std::complex<T>::value_type;
    };

    template<typename T>
    struct inner_type<cuda::std::complex<T>> {
        using type = typename cuda::std::complex<T>::value_type;
    };

    template<typename T>
    struct complex_type {
      using type = typename cuda::std::complex<T>;
    };

    template<typename T>
    struct complex_type<std::complex<T>> {
      using type = typename std::complex<T>;
    };

    template<typename T>
    struct complex_type<cuda::std::complex<T>> {
      using type = typename cuda::std::complex<T>;
    };
}

TYPED_TEST_SUITE(ChannelizePolyTestNonHalfFloatTypes, MatXFloatNonHalfTypesCUDAExec);
TYPED_TEST_SUITE(ChannelizePolyTestDoubleType, MatXDoubleOnlyTypeCUDAExec);
using ChannelizePolyHostExecTypes = Types<
  cuda::std::tuple<float, matx::SingleThreadedHostExecutor>,
  cuda::std::tuple<double, matx::SingleThreadedHostExecutor>,
  cuda::std::tuple<cuda::std::complex<float>, matx::SingleThreadedHostExecutor>>;
TYPED_TEST_SUITE(ChannelizePolyTestHostTypes, ChannelizePolyHostExecTypes);

TYPED_TEST(ChannelizePolyTestHostTypes, HostSimpleOversampledAndBatched)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using InnerType = typename test_types::inner_type<TestType>::type;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  const auto scale = []() {
    if constexpr (is_complex_v<TestType>) {
      return TestType{static_cast<InnerType>(2.0), static_cast<InnerType>(0.0)};
    } else {
      return static_cast<TestType>(2.0);
    }
  }();
  const auto inv_scale = []() {
    if constexpr (is_complex_v<TestType>) {
      return TestType{static_cast<InnerType>(0.5), static_cast<InnerType>(0.0)};
    } else {
      return static_cast<TestType>(0.5);
    }
  }();

  struct {
    index_t a_len;
    index_t f_len;
    index_t num_channels;
    index_t decimation_factor;
  } test_cases[] = {
    { 96, 23, 4, 4 },
    { 97, 25, 5, 3 },
  };

  for (size_t i = 0; i < sizeof(test_cases)/sizeof(test_cases[0]); i++) {
    const index_t a_len = test_cases[i].a_len;
    const index_t f_len = test_cases[i].f_len;
    const index_t num_channels = test_cases[i].num_channels;
    const index_t decimation_factor = test_cases[i].decimation_factor;
    const index_t b_len_per_channel = (a_len + decimation_factor - 1) / decimation_factor;

    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize_oversampled",
      {a_len, f_len, num_channels, decimation_factor});

    auto a = make_tensor<TestType>({a_len});
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>({b_len_per_channel, num_channels});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");

    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);
    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);

    (b = channelize_poly(scale * a, f, num_channels, decimation_factor)).run(this->exec);
    (b = b * inv_scale).run(this->exec);
    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);

    auto bp = make_tensor<ComplexType>({num_channels, b_len_per_channel});
    auto b_permuted = permute(bp, {1, 0});
    (b_permuted = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);
    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b_permuted, "b_random", this->thresh);
  }

  {
    const index_t a_len = 48;
    const index_t f_len = 11;
    const index_t num_channels = 4;
    const index_t decimation_factor = 2;
    const index_t b_len_per_channel = (a_len + decimation_factor - 1) / decimation_factor;
    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize_oversampled",
      {a_len, f_len, num_channels, decimation_factor, 2, 3});

    auto a = make_tensor<TestType>({2, 3, a_len});
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>({2, 3, b_len_per_channel, num_channels});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");
    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);
    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);
  }

  MATX_EXIT_HANDLER();
}

TEST(ChannelizePolyHostExecutor, AccumAndOutputProperties)
{
  MATX_ENTER_HANDLER();

  auto pb = std::make_unique<detail::MatXPybind>();
  matx::SingleThreadedHostExecutor exec{};

  const index_t a_len = 96;
  const index_t f_len = 21;
  const index_t num_channels = 4;
  const index_t decimation_factor = 3;
  const index_t b_len_per_channel = (a_len + decimation_factor - 1) / decimation_factor;
  pb->template InitAndRunTVGenerator<float>(
    "00_transforms", "channelize_poly_operators", "channelize_oversampled",
    {a_len, f_len, num_channels, decimation_factor});

  auto a = make_tensor<float>({a_len});
  auto f = make_tensor<float>({f_len});
  auto b = make_tensor<cuda::std::complex<double>>({b_len_per_channel, num_channels});

  pb->NumpyToTensorView(a, "a");
  pb->NumpyToTensorView(f, "filter_random");

  auto chan_poly = channelize_poly(a, f, num_channels, decimation_factor)
    .props<PropAccum<double>, PropOutput<cuda::std::complex<double>>>();
  (b = chan_poly).run(exec);
  exec.sync();

  MATX_TEST_ASSERT_COMPARE(pb, b, "b_random", 1e-5);

  MATX_EXIT_HANDLER();
}

TEST(ChannelizePolyHostExecutor, SelectThreadsMatchesSingleThreaded)
{
  MATX_ENTER_HANDLER();

  matx::SingleThreadedHostExecutor single_exec{};
  HostExecParams params{4};
  matx::SelectThreadsHostExecutor threaded_exec{params};

  const index_t a_len = 96;
  const index_t f_len = 21;
  const index_t num_channels = 4;
  const index_t decimation_factor = 3;
  const index_t b_len_per_channel = (a_len + decimation_factor - 1) / decimation_factor;

  auto a = make_tensor<float>({a_len});
  auto f = make_tensor<float>({f_len});
  auto b_single = make_tensor<cuda::std::complex<float>>({b_len_per_channel, num_channels});
  auto b_threaded = make_tensor<cuda::std::complex<float>>({b_len_per_channel, num_channels});

  for (index_t i = 0; i < a_len; i++) {
    a(i) = static_cast<float>((i % 9) - 4) * 0.25f +
        static_cast<float>(i % 5) * 0.03125f;
  }

  for (index_t i = 0; i < f_len; i++) {
    f(i) = static_cast<float>((i % 7) - 3) * 0.125f +
        static_cast<float>(i + 1) * 0.01f;
  }

  (b_single = channelize_poly(a, f, num_channels, decimation_factor)).run(single_exec);
  single_exec.sync();
  (b_threaded = channelize_poly(a, f, num_channels, decimation_factor)).run(threaded_exec);
  threaded_exec.sync();

  for (index_t t = 0; t < b_len_per_channel; t++) {
    for (index_t channel = 0; channel < num_channels; channel++) {
      ASSERT_NEAR(static_cast<double>(b_single(t, channel).real()),
                  static_cast<double>(b_threaded(t, channel).real()), 1e-5);
      ASSERT_NEAR(static_cast<double>(b_single(t, channel).imag()),
                  static_cast<double>(b_threaded(t, channel).imag()), 1e-5);
    }
  }

  MATX_EXIT_HANDLER();
}

// Simple tests use random input and filter values
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, Simple)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  struct {
    index_t a_len;
    index_t f_len;
    index_t num_channels;
  } test_cases[] = {
    { 2500, 170, 10 },
    { 2500, 187, 11 },
    { 1800, 120, 2 },
    { 1800, 120, 3 },
    { 35000, 5*180, 180 },
    { 35000, 5*181, 181 },
    { 37193, 41*8, 8 },
    { 37193, 41*9, 9 },
    { 35000, 5*180+33, 180 },
    { 35000, 5*181+17, 181 },
    { 37193, 41*8+4, 8 },
    { 37193, 41*9+8, 9 },
    { 271373, 31*13+3, 13 },
    { 271374, 31*14+4, 14 },
    { 27137, 301*13+3, 13 },
    { 27138, 301*14+4, 14 },
    { 1000000, 32*16, 32 },
    { 1000000, 40*16, 40 },
    // Fused radix/power-of-two paths with partial input and filter rows.
    { 100003, 20*17+7, 20 },
    { 100003, 40*17+7, 40 },
    { 100003, 64*17+7, 64 },
    { 100003, 80*17+7, 80 }
  };

  for (size_t i = 0; i < sizeof(test_cases)/sizeof(test_cases[0]); i++) {
    const index_t a_len = test_cases[i].a_len;
    const index_t f_len = test_cases[i].f_len;
    const index_t num_channels = test_cases[i].num_channels;
    const index_t decimation_factor = num_channels;
    [[maybe_unused]] const index_t b_len_per_channel = (a_len + num_channels - 1) / num_channels;
    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize", {a_len, f_len, num_channels, num_channels});

    auto a = make_tensor<TestType>({a_len});
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>({b_len_per_channel, num_channels});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");
    // example-begin channelize_poly-test-1
    // Channelize "a" into "num_channels" channels using filter "f" and "decimation_factor" decimation
    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);
    // example-end channelize_poly-test-1

    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);

    // Now test with a multiplicative operator on the input. The channelizer is linear,
    // so we can inverse-scale the output to compare against the golden outputs.
    (b = channelize_poly(static_cast<TestType>(4.0) * a, f, num_channels, decimation_factor)).run(this->exec);
    (b = b * static_cast<TestType>(0.25)).run(this->exec);
    this->exec.sync();

    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);
  }

  MATX_EXIT_HANDLER();
}

// num_channels == 1 is a degenerate case: no channelization and (with D==M==1)
// no decimation, so channelize_poly collapses to a plain FIR. The dispatcher
// used to throw here because the FusedChan switch started at N=2; now it
// falls through to Smem / SmemTiled / Generic. Verify numeric correctness
// against a hand-rolled FIR reference.
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, NumChannelsOne)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  const index_t a_len = 128;
  const index_t f_len = 9;
  const index_t num_channels = 1;
  const index_t decimation_factor = 1;
  const index_t b_len_per_channel = (a_len + num_channels - 1) / num_channels;

  auto a = make_tensor<TestType>({a_len});
  auto f = make_tensor<TestType>({f_len});
  auto b = make_tensor<ComplexType>({b_len_per_channel, num_channels});

  // Initialize input and filter with simple deterministic values via direct
  // host operator() writes. Handles both real and complex TestType uniformly.
  for (index_t i = 0; i < a_len; i++) {
    if constexpr (is_complex_v<TestType>) {
      using scalar_t = typename test_types::inner_type<TestType>::type;
      a(i) = TestType{static_cast<scalar_t>(i + 1), static_cast<scalar_t>(-(i % 7))};
    } else {
      a(i) = static_cast<TestType>(i + 1);
    }
  }
  for (index_t k = 0; k < f_len; k++) {
    if constexpr (is_complex_v<TestType>) {
      using scalar_t = typename test_types::inner_type<TestType>::type;
      f(k) = TestType{static_cast<scalar_t>(k + 1), static_cast<scalar_t>(0)};
    } else {
      f(k) = static_cast<TestType>(k + 1);
    }
  }

  (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);
  this->exec.sync();

  // Reference FIR in double precision: b_ref[t] = sum_{k=0..F-1} f[k] * a[t-k]
  // with zero padding for t-k < 0.
  for (index_t t = 0; t < a_len; t++) {
    cuda::std::complex<double> expect{0.0, 0.0};
    for (index_t k = 0; k < f_len; k++) {
      if (t - k >= 0) {
        if constexpr (is_complex_v<TestType>) {
          const auto ak = a(t - k);
          const auto fk = f(k);
          expect += cuda::std::complex<double>{
              static_cast<double>(fk.real()) * static_cast<double>(ak.real())
                - static_cast<double>(fk.imag()) * static_cast<double>(ak.imag()),
              static_cast<double>(fk.real()) * static_cast<double>(ak.imag())
                + static_cast<double>(fk.imag()) * static_cast<double>(ak.real())};
        } else {
          const double fk = static_cast<double>(f(k));
          const double ak = static_cast<double>(a(t - k));
          expect += cuda::std::complex<double>{fk * ak, 0.0};
        }
      }
    }
    const auto got = b(t, 0);
    const double mag = std::abs(expect.real()) + std::abs(expect.imag());
    ASSERT_NEAR(static_cast<double>(got.real()), expect.real(), this->thresh * (1.0 + mag))
        << "real-part mismatch at t=" << t;
    ASSERT_NEAR(static_cast<double>(got.imag()), expect.imag(), this->thresh * (1.0 + mag))
        << "imag-part mismatch at t=" << t;
  }

  MATX_EXIT_HANDLER();
}

// Mixed type tests verify that mixing float and double for the input and filter behaves
// as expected (e.g., that the output is the complex version of the higher precision).
TYPED_TEST(ChannelizePolyTestDoubleType, MixedPrecision)
{
  MATX_ENTER_HANDLER();

  cudaStream_t stream = 0;

  const index_t a_len = 2500;
  const index_t f_len = 170;
  const index_t num_channels = 10;
  const index_t decimation_factor = num_channels;
  const index_t b_len_per_channel = (a_len + num_channels - 1) / num_channels;
  const double mixed_thresh = 1e-5;

  this->pb->template InitAndRunTVGenerator<double>(
    "00_transforms", "channelize_poly_operators", "channelize", {a_len, f_len, num_channels, num_channels});
  auto a64 = make_tensor<double>({a_len});
  auto f64 = make_tensor<double>({f_len});
  this->pb->NumpyToTensorView(a64, "a");
  this->pb->NumpyToTensorView(f64, "filter_random");

  // Verify that we do not narrow mixed inputs to half, which can happen with direct use
  // of common_type_t
  auto taps = make_tensor<matxFp16>({4});
  auto samples = ones<cuda::std::complex<float>>({8});
  MatXUtils::CheckElementType<cuda::std::complex<float>>(channelize_poly(samples, taps, 4, 2));
  MatXUtils::CheckElementType<cuda::std::complex<double>>(channelize_poly(taps, f64, 4, 2));
  MatXUtils::CheckElementType<matxFp16Complex>(channelize_poly(taps, taps, 4, 2));

  // Double precision input, single precision filter
  {
    auto f32 = make_tensor<float>({f_len});
    (f32 = as_float(f64)).run(this->exec);
    auto b = make_tensor<cuda::std::complex<double>>({b_len_per_channel, num_channels});
    (b = channelize_poly(a64, f32, num_channels, decimation_factor)).run(this->exec);
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", mixed_thresh);
  }

  // Single precision input, double precision filter
  {
    auto a32 = make_tensor<float>({a_len});
    (a32 = as_float(a64)).run(this->exec);
    auto b = make_tensor<cuda::std::complex<double>>({b_len_per_channel, num_channels});
    (b = channelize_poly(a32, f64, num_channels, decimation_factor)).run(this->exec);
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", mixed_thresh);
  }

  this->pb->template InitAndRunTVGenerator<cuda::std::complex<double>>(
    "00_transforms", "channelize_poly_operators", "channelize", {a_len, f_len, num_channels, num_channels});
  auto ac64 = make_tensor<cuda::std::complex<double>>({a_len});
  this->pb->NumpyToTensorView(ac64, "a");
  this->pb->NumpyToTensorView(f64, "filter_random_real");

  // Double precision complex input, single precision filter
  {
    auto f32 = make_tensor<float>({f_len});
    (f32 = as_float(f64)).run(this->exec);
    auto b = make_tensor<cuda::std::complex<double>>({b_len_per_channel, num_channels});
    (b = channelize_poly(ac64, f32, num_channels, decimation_factor)).run(this->exec);
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random_hreal", mixed_thresh);
  }

  // Single precision complex input, double precision filter
  {
    auto ac32 = make_tensor<cuda::std::complex<float>>({a_len});
    (ac32 = as_complex_float(ac64)).run(this->exec);

    auto b = make_tensor<cuda::std::complex<double>>({b_len_per_channel, num_channels});
    (b = channelize_poly(ac32, f64, num_channels, decimation_factor)).run(this->exec);
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random_hreal", mixed_thresh);
  }

  MATX_EXIT_HANDLER();
}

// Tests that verify that the accumulator property is used to set the type of the accumulator.
// Also tests that the output property is used to set the type of the output.
TYPED_TEST(ChannelizePolyTestDoubleType, AccumProperty)
{
  MATX_ENTER_HANDLER();

  cudaStream_t stream = 0;

  const index_t a_len = 2500;
  const index_t f_len = 155;
  const index_t num_channels = 5;
  const index_t decimation_factor = num_channels;
  const index_t b_len_per_channel = (a_len + num_channels - 1) / num_channels;
  const double mixed_thresh = 1e-5;
  const double mixed_thresh_complex_input = 1e-4;

  this->pb->template InitAndRunTVGenerator<double>(
    "00_transforms", "channelize_poly_operators", "channelize", {a_len, f_len, num_channels, num_channels});
  auto a64 = make_tensor<double>({a_len});
  auto f64 = make_tensor<double>({f_len});
  this->pb->NumpyToTensorView(a64, "a");
  this->pb->NumpyToTensorView(f64, "filter_random");

  auto a32 = make_tensor<float>({a_len});
  (a32 = as_float(a64)).run(this->exec);
  auto f32 = make_tensor<float>({f_len});
  (f32 = as_float(f64)).run(this->exec);
  auto b32 = make_tensor<cuda::std::complex<float>>({b_len_per_channel, num_channels});
  auto b64 = make_tensor<cuda::std::complex<double>>({b_len_per_channel, num_channels});

  // Single precision input, output, and filter, double precision accumulator
  {
    auto chan_poly = channelize_poly(a32, f32, num_channels, decimation_factor).props<PropAccum<double>>();
    (b32 = chan_poly).run(this->exec);
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b32, "b_random", mixed_thresh);
  }

  // Single precision input, double precision filter and accumulator
  {
    auto chan_poly = channelize_poly(a32, f64, num_channels, decimation_factor).props<PropAccum<double>>();
    (b64 = chan_poly).run(this->exec);
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b64, "b_random", mixed_thresh);
  }

  // Double precision input and accumulator, single precision filter
  {
    auto chan_poly = channelize_poly(a64, f32, num_channels, decimation_factor).props<PropAccum<double>>();
    (b64 = chan_poly).run(this->exec);
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b64, "b_random", mixed_thresh);
  }

  // Double precision input and filter, single precision accumulator. This would be an odd
  // configuration, but technically allowed.
  {
    auto chan_poly = channelize_poly(a64, f64, num_channels, decimation_factor).props<PropAccum<float>>();
    (b32 = chan_poly).run(this->exec);
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b32, "b_random", mixed_thresh);
  }

  this->pb->template InitAndRunTVGenerator<cuda::std::complex<double>>(
    "00_transforms", "channelize_poly_operators", "channelize_accum",
    {a_len, f_len, num_channels, num_channels});
  auto ac64 = make_tensor<cuda::std::complex<double>>({a_len});
  this->pb->NumpyToTensorView(ac64, "a");
  this->pb->NumpyToTensorView(f64, "filter_random_real");

  // The following cases are all for complex inputs and real filters

  auto ac32 = make_tensor<cuda::std::complex<float>>({a_len});
  (ac32 = as_complex_float(ac64)).run(this->exec);
  (f32 = as_float(f64)).run(this->exec);

  // Python computes FP64 gold from the same rounded FP32 operands, separating
  // input quantization from accumulation error without using MatX as gold.
  auto quantized_gold = make_tensor<cuda::std::complex<double>>({b_len_per_channel, num_channels});
  this->pb->NumpyToTensorView(quantized_gold, "b_quantized_hreal");

  // Below, we test that using a double-precision accumulator by running with fp32 inputs with and
  // without a double-precision accumulator demonstrates higher accuracy when an fp64 accumulator.
  // Note that for the single-precision test, we need to write to a single-precision output or the
  // accumulator would by default use the output type (i.e,. cuda::std::complex<double> for b64).
  auto max_err = make_tensor<double>({});
  double max_err_fp32{};
  double max_err_fp32_in_fp64_accum{};
  // All single precision, using tensor filters in both accuracy cases.
  {
    auto chan_poly = channelize_poly(ac32, f32, num_channels, decimation_factor);
    (b32 = chan_poly).run(this->exec);
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b32, "b_random_hreal", mixed_thresh_complex_input);
    (max_err = matx::max(
      matx::abs(as_complex_double(b32) - quantized_gold), {0,1})).run(this->exec);
    cudaStreamSynchronize(stream);
    max_err_fp32 = max_err();
  }

  // Single precision complex input and filter, double accumulator and output.
  {
    auto chan_poly = channelize_poly(ac32, f32, num_channels, decimation_factor)
      .props<PropAccum<double>, PropOutput<cuda::std::complex<double>>>();
    // Add a dummy complex value to force a PreRun call on chan_poly, which
    // without the PropOutput would create a single-precision complex output type for
    // the intermediate result.
    (b64 = chan_poly + cuda::std::complex<double>(0.0, 0.0)).run(this->exec);
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b64, "b_random_hreal", mixed_thresh_complex_input);
    (max_err = matx::max(matx::abs(b64 - quantized_gold), {0,1})).run(this->exec);
    cudaStreamSynchronize(stream);
    max_err_fp32_in_fp64_accum = max_err();
  }

  // We expect a bit better than 8x improvement with the fp64 accumulator for this case
  ASSERT_GT(max_err_fp32, 8.0 * max_err_fp32_in_fp64_accum) << "expect > 8x improvement with fp64 accumulator";

  // Single precision complex input, double precision filter and accumulator
  {
    // example-begin channelize_poly-test-2
    // Single precision complex input (ac32) and double-precision filter (f64).
    // Properties force double-precision accumulator and output.
    auto chan_poly = channelize_poly(ac32, f64, num_channels, decimation_factor)
      .props<PropAccum<double>, PropOutput<cuda::std::complex<double>>>();
    (b64 = chan_poly).run(this->exec);
    // example-end channelize_poly-test-2
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b64, "b_random_hreal", mixed_thresh_complex_input);
  }

  // Double precision complex input and accumulator, single precision filter
  {
    auto chan_poly = channelize_poly(ac64, f32, num_channels, decimation_factor).props<PropAccum<double>>();
    (b64 = chan_poly).run(this->exec);
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b64, "b_random_hreal", mixed_thresh_complex_input);
  }

  // Double precision complex input and filter, single precision accumulator. This would be an odd
  // configuration, but technically allowed.
  {
    auto chan_poly = channelize_poly(ac64, f64, num_channels, decimation_factor).props<PropAccum<float>>();
    (b64 = chan_poly).run(this->exec);
    cudaStreamSynchronize(stream);
    MATX_TEST_ASSERT_COMPARE(this->pb, b64, "b_random_hreal", mixed_thresh_complex_input);
  }

  MATX_EXIT_HANDLER();
}

// Batched tests use random input and filter values with two batch dimensions.
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, Batched)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  constexpr int BATCH_DIMS = 2;
  (void)BATCH_DIMS;
  struct {
    index_t a_len;
    index_t f_len;
    index_t num_channels;
    cuda::std::array<index_t, BATCH_DIMS> batch_dims;
  } test_cases[] = {
    { 2500, 170, 10, { 2, 3 } },
    { 2500, 187, 11, { 11, 14 } },
    { 37193, 41*8+4, 8, { 3, 1 } },
    { 37205, 41*9+8, 9, { 4, 5 } },
  };

  for (size_t i = 0; i < sizeof(test_cases)/sizeof(test_cases[0]); i++) {
    const index_t a_len = test_cases[i].a_len;
    const index_t f_len = test_cases[i].f_len;
    const index_t num_channels = test_cases[i].num_channels;
    const index_t decimation_factor = num_channels;
    const index_t b_len_per_channel = (a_len + num_channels - 1) / num_channels;
    std::vector<index_t> sizes = { a_len, f_len, num_channels, decimation_factor };
    sizes.insert(sizes.end(), test_cases[i].batch_dims.begin(), test_cases[i].batch_dims.end());
    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize", sizes);
    const cuda::std::array<index_t, BATCH_DIMS+1> a_dims = {
      test_cases[i].batch_dims[0], test_cases[i].batch_dims[1], a_len
    };
    const cuda::std::array<index_t, BATCH_DIMS+2> b_dims = {
      test_cases[i].batch_dims[0], test_cases[i].batch_dims[1], b_len_per_channel, num_channels
    };
    auto a = make_tensor<TestType>(a_dims);
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>(b_dims);

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");
    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);

    this->exec.sync();

    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);

    // Now test with a multiplicative operator on the input. The channelizer is linear,
    // so we can inverse-scale the output to compare against the golden outputs.
    (b = channelize_poly(static_cast<TestType>(4.0) * a, f, num_channels, decimation_factor)).run(this->exec);
    (b = b * static_cast<TestType>(0.25)).run(this->exec);
    this->exec.sync();

    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);
  }

  MATX_EXIT_HANDLER();
}

// The identity filter has a single tap of value 1.0 for each channel. Thus, the filtered
// values will be single values selected from the input signal and the output will be the
// DFT thereof in the channel dimension (up to the sign on the complex exponential in the
// DFT).
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, IdentityFilter)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using InnerType = typename test_types::inner_type<TestType>::type;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  const index_t a_len = 4;
  [[maybe_unused]] const index_t f_len = 2;
  // It would be simpler to test with 1 channel, but we currently do not support single channel
  // cases (a single channel channelizer is just a convolution).
  const index_t num_channels = 2;
  this->pb->template InitAndRunTVGenerator<TestType>(
    "00_transforms", "channelize_poly_operators", "channelize", { a_len, f_len, num_channels, num_channels });

  auto a = make_tensor<TestType>({a_len});
  auto f = make_tensor<TestType>({f_len});
  const index_t b_elem_per_channel = a_len / num_channels;
  auto b = make_tensor<ComplexType>({ b_elem_per_channel, num_channels });

  this->pb->NumpyToTensorView(a, "a");
  for (auto i = 0; i < num_channels; i++) { f(i) = 1; }

  this->exec.sync();

  const index_t decimation_factor = num_channels;
  (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);

  this->exec.sync();

  for (auto k = 0; k < b_elem_per_channel; k++) {
    // Explicit DFT in the channel dimension. The complex exponential sign here is opposite
    // that typically used for the DFT. See the Harris 2003 paper where the factors applied
    // in the filter bank are exp(j...) instead of exp(-j...).
    for (auto i = 0; i < num_channels; i++) {
      ComplexType accum { 0 };
      for (auto j = 0; j < num_channels; j++) {
        const double arg = 2.0 * M_PI * j * i / num_channels;
        double sinx, cosx;
        sincos(arg, &sinx, &cosx);
        ComplexType rhs { static_cast<InnerType>(cosx), static_cast<InnerType>(sinx) };
        accum += a(k*num_channels+num_channels-1-j) * rhs;
      }
      ComplexType bk { b(k, i) };
      ASSERT_NEAR(accum.real(), bk.real(), this->thresh);
      ASSERT_NEAR(accum.imag(), bk.imag(), this->thresh);
    }
  }

  MATX_EXIT_HANDLER();
}

TEST(ChannelizePoly, LongCriticalFilterMatchesHost)
{
  MATX_ENTER_HANDLER();

  constexpr index_t M = 32;
  constexpr index_t P = 184;
  constexpr index_t input_len = 6400;
  constexpr index_t output_len = (input_len + M - 1) / M;
  using complex_t = cuda::std::complex<float>;
  cudaExecutor cuda_exec{};
  SingleThreadedHostExecutor host_exec{};
  auto input = make_tensor<complex_t>({input_len});
  auto filter = make_tensor<float>({M * P});
  auto cuda_output = make_tensor<complex_t>({output_len, M});
  auto host_output = make_tensor<complex_t>({output_len, M});

  for (index_t n = 0; n < input_len; n++) {
    const double x = static_cast<double>(n);
    input(n) = complex_t{static_cast<float>(std::sin(0.037 * x)),
                         static_cast<float>(std::cos(0.053 * x))};
  }
  for (index_t k = 0; k < M * P; k++) {
    const double x = static_cast<double>(k);
    filter(k) = static_cast<float>(std::cos(0.071 * x) * std::exp(-0.0013 * x));
  }

  (cuda_output = channelize_poly(input, filter, M, M)).run(cuda_exec);
  cuda_exec.sync();
  (host_output = channelize_poly(input, filter, M, M)).run(host_exec);

  for (index_t t = 0; t < output_len; t++) {
    for (index_t c = 0; c < M; c++) {
      const auto expected = host_output(t, c);
      const auto got = cuda_output(t, c);
      const double scale = 1.0 + cuda::std::abs(expected);
      EXPECT_NEAR(got.real(), expected.real(), 2e-3 * scale);
      EXPECT_NEAR(got.imag(), expected.imag(), 2e-3 * scale);
    }
  }

  MATX_EXIT_HANDLER();
}

TEST(ChannelizePoly, OperatorInput)
{
  MATX_ENTER_HANDLER();

  using complex_t = cuda::std::complex<float>;
  constexpr index_t batches = 2;
  constexpr index_t input_len = 1027;
  constexpr index_t taps_per_channel = 13;
  struct TestCase {
    index_t num_channels;
    index_t decimation_factor;
  };
  const TestCase test_cases[] = {{4, 4}, {5, 3}};
  cudaExecutor exec{};

  for (const auto &tc : test_cases) {
    const index_t filter_len = taps_per_channel * tc.num_channels - 3;
    const index_t output_len = (input_len + tc.decimation_factor - 1) / tc.decimation_factor;
    auto input_iq = make_tensor<int16_t>({batches, 2 * input_len});
    auto phase_ramp = make_tensor<complex_t>({batches, input_len});
    auto filter = make_tensor<float>({filter_len});
    auto materialized = make_tensor<complex_t>({batches, input_len});
    auto output = make_tensor<complex_t>({batches, output_len, tc.num_channels});
    auto reference = make_tensor<complex_t>({batches, output_len, tc.num_channels});

    for (index_t b = 0; b < batches; b++) {
      for (index_t n = 0; n < input_len; n++) {
        input_iq(b, 2 * n) = static_cast<int16_t>((n + 3 * b) % 31 - 15);
        input_iq(b, 2 * n + 1) = static_cast<int16_t>((2 * n + 5 * b) % 29 - 14);
        const float angle = 0.013f * static_cast<float>(n + 7 * b);
        phase_ramp(b, n) = complex_t{std::cos(angle), std::sin(angle)};
      }
    }
    for (index_t k = 0; k < filter_len; k++) {
      const float x = static_cast<float>(k);
      filter(k) = std::cos(0.071f * x) * std::exp(-0.013f * x);
    }

    auto i_values = slice(input_iq, {0, 0}, {batches, 2 * input_len}, {1, 2});
    auto q_values = slice(input_iq, {0, 1}, {batches, 2 * input_len}, {1, 2});
    auto input_op = phase_ramp * as_complex_float(i_values, q_values);

    (materialized = input_op).run(exec);
    (output = channelize_poly(input_op, filter, tc.num_channels, tc.decimation_factor)).run(exec);
    // Compare with materialized input and an equivalent filter expression.
    (reference = channelize_poly(
        materialized, filter * 1.0f, tc.num_channels, tc.decimation_factor)).run(exec);
    exec.sync();

    for (index_t b = 0; b < batches; b++) {
      for (index_t t = 0; t < output_len; t++) {
        for (index_t c = 0; c < tc.num_channels; c++) {
          const complex_t expected = reference(b, t, c);
          const complex_t got = output(b, t, c);
          const float scale = 1.0f + cuda::std::abs(expected);
          EXPECT_NEAR(got.real(), expected.real(), 5e-4f * scale);
          EXPECT_NEAR(got.imag(), expected.imag(), 5e-4f * scale);
        }
      }
    }
  }

  MATX_EXIT_HANDLER();
}

// Compare explicit fused launches with the public channelizer using an equivalent filter
// expression. For critical M<=6, the reference can also use the fused family. Cover both
// precisions, complex input with a matched real filter, critical sampling, and arbitrary
// integer/rational decimation. Exercise M=2 through the public dispatcher; launch the remaining
// family directly so every leaf remains covered even on GPUs where the working-set or FP64
// performance heuristic prefers the fallback.
TEST(ChannelizePoly, FusedRadixPow2MatchedRealFilter)
{
  MATX_ENTER_HANDLER();

  struct TestCase {
    index_t num_channels;
    index_t decimation_factor;
    index_t taps_per_channel;
  };
  std::vector<TestCase> test_cases = {
    { 2, 2, 64 },
    { 2, 1, 64 },
    // Short critical filters exercise the direct small-M leaf.
    { 3, 3, 4 },
    { 4, 4, 4 },
    { 5, 5, 4 },
    { 6, 6, 4 },
    // Longer critical filters exercise its shared-memory-cached leaf.
    { 3, 3, 17 },
    { 3, 2, 17 },
    { 4, 4, 17 },
    { 4, 3, 17 },
    { 5, 5, 17 },
    { 5, 2, 17 },
    { 6, 6, 17 },
    { 6, 5, 17 },
    { 8, 8, 17 },
    { 8, 3, 17 },
    { 10, 10, 17 },
    { 10, 4, 17 },
    { 16, 16, 17 },
    { 16, 7, 17 },
    { 20, 20, 17 },
    { 20, 8, 17 },
    { 32, 32, 17 },
    { 32, 13, 17 },
    { 40, 40, 17 },
    { 40, 17, 17 },
    { 64, 64, 17 },
    { 64, 27, 17 },
    { 80, 80, 17 },
    { 80, 33, 17 },
  };
  // Single-tap branches cover circular-buffer wrap without a filter halo.
  for (index_t channels : {8, 10, 16, 20, 32, 40, 64, 80}) {
    test_cases.push_back({channels, channels, 1});
    test_cases.push_back({channels, channels / 2, 1});
  }
  // Cover every small-channel oversampling factor with modest filter lengths.
  for (index_t channels : {3, 4, 5, 6}) {
    for (index_t decimation = 1; decimation < channels; decimation++) {
      for (index_t taps : {4, 13, 21}) {
        test_cases.push_back({channels, decimation, taps});
      }
    }
  }

  auto run = [&]<typename Scalar>() {
    using Complex = cuda::std::complex<Scalar>;
    constexpr index_t batches = 2;
    constexpr index_t input_len = 2051;
    const double tolerance = cuda::std::is_same_v<Scalar, double>
        ? 3e-10 : 4e-4;
    cudaExecutor exec{};

    for (const auto &tc : test_cases) {
      const index_t filter_len = tc.taps_per_channel * tc.num_channels - 3;
      const index_t output_len = (input_len + tc.decimation_factor - 1) / tc.decimation_factor;
      auto input = make_tensor<Complex>({batches, input_len});
      auto filter = make_tensor<Scalar>({filter_len});
      auto fused = make_tensor<Complex>({batches, output_len, tc.num_channels});
      auto reference = make_tensor<Complex>({batches, output_len, tc.num_channels});

      for (index_t b = 0; b < batches; b++) {
        for (index_t n = 0; n < input_len; n++) {
          const double x = static_cast<double>(n + 11 * b);
          input(b, n) = Complex{
              static_cast<Scalar>(std::sin(0.037 * x)), static_cast<Scalar>(std::cos(0.053 * x))};
        }
      }
      for (index_t k = 0; k < filter_len; k++) {
        const double x = static_cast<double>(k);
        filter(k) = static_cast<Scalar>(std::cos(0.071 * x) * std::exp(-0.013 * x));
      }

      if (tc.num_channels == 2) {
        (fused = channelize_poly(input, filter, tc.num_channels, tc.decimation_factor)).run(exec);
      } else {
        // Bypass performance heuristics, but retain the launchability checks.
        using FusedOp = decltype(fused);
        using InputOp = decltype(input);
        using FilterOp = decltype(filter);
        ASSERT_TRUE((detail::cpoly::FusedRadixFeasible<FusedOp, InputOp, FilterOp, Scalar>(
            fused, input, filter, tc.num_channels, tc.decimation_factor)));
        detail::cpoly::RunFusedRadix<FusedOp, InputOp, FilterOp, Scalar>(
            fused, input, filter, tc.num_channels, tc.decimation_factor, exec.getStream(), 0);
      }
      ASSERT_EQ(cudaGetLastError(), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(exec.getStream()), cudaSuccess);
      if (tc.num_channels <= 6 && tc.decimation_factor == tc.num_channels) {
        // Expression filters also fuse for small critical channelizers.
        (reference = channelize_poly(
            input, filter, tc.num_channels, tc.decimation_factor))
            .run(SingleThreadedHostExecutor{});
      } else {
        (reference = channelize_poly(
            input, filter * static_cast<Scalar>(1), tc.num_channels,
            tc.decimation_factor)).run(exec);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(exec.getStream()), cudaSuccess);
      }

      for (index_t b = 0; b < batches; b++) {
        for (index_t t = 0; t < output_len; t++) {
          for (index_t c = 0; c < tc.num_channels; c++) {
            const auto expected = reference(b, t, c);
            const auto got = fused(b, t, c);
            const double scale = 1.0 + cuda::std::abs(expected);
            EXPECT_NEAR(static_cast<double>(got.real()),
                        static_cast<double>(expected.real()),
                        tolerance * scale)
                << "real mismatch: M=" << tc.num_channels
                << " D=" << tc.decimation_factor << " t=" << t
                << " c=" << c;
            EXPECT_NEAR(static_cast<double>(got.imag()),
                        static_cast<double>(expected.imag()),
                        tolerance * scale)
                << "imag mismatch: M=" << tc.num_channels
                << " D=" << tc.decimation_factor << " t=" << t
                << " c=" << c;
          }
        }
      }
    }
  };

  run.template operator()<float>();
  run.template operator()<double>();

  MATX_EXIT_HANDLER();
}

TEST(ChannelizePoly, FusedRadixPow2Strided)
{
  MATX_ENTER_HANDLER();
  constexpr index_t batches = 2;
  constexpr index_t input_len = 1231;
  constexpr index_t offset = 3;
  constexpr index_t output_len = 73;
  cudaExecutor cuda_exec{};
  SingleThreadedHostExecutor host_exec{};

  auto run = [&]<typename Scalar, int Channels, int Decimation>() {
    static_assert(offset + output_len <= (input_len + Decimation - 1) / Decimation);
    using Complex = cuda::std::complex<Scalar>;
    using Reference = cuda::std::complex<double>;
    using config = detail::cpoly::FusedRadixConfig<Channels, Scalar>;
    constexpr index_t filter_len = 13 * Channels - 1;
    constexpr index_t rows_per_cta = 2 * config::NRows;
    const double tolerance = sizeof(Scalar) == sizeof(float) ? 1e-4 : 1e-10;
    // Type every element: nvcc 12.x cannot deduce the list from the first one.
    using Strides = std::array<index_t, 3>;
    for (const auto strides : {Strides{1, 1, 1}, Strides{2, 1, 1}, Strides{1, 2, 1},
                              Strides{1, 1, 2}, Strides{2, 2, 2}}) {
      const auto [input_stride, filter_stride, output_stride] = strides;
      SCOPED_TRACE(::testing::Message()
          << "M=" << Channels << " D=" << Decimation
          << " strides=" << input_stride << ',' << filter_stride << ','
          << output_stride << " scalar bytes=" << sizeof(Scalar));
      auto input_storage = make_tensor<Complex>({batches, input_stride * input_len});
      auto filter_storage = make_tensor<Scalar>({filter_stride * filter_len});
      auto output_storage = make_tensor<Complex>({batches, output_len, output_stride * Channels});
      auto input = slice(input_storage, {0, 0},
          {batches, input_stride * input_len}, {1, input_stride});
      auto filter = slice(filter_storage, {0}, {filter_stride * filter_len}, {filter_stride});
      auto output = slice(output_storage, {0, 0, 0},
          {batches, output_len, output_stride * Channels},
          {1, 1, output_stride});
      auto reference = make_tensor<Reference>({batches, output_len, index_t{Channels}});
      (input_storage = Complex{9, -9}).run(host_exec);
      (filter_storage = Scalar{9}).run(host_exec);
      for (index_t b = 0; b < batches; b++) {
        for (index_t n = 0; n < input_len; n++) {
          input(b, n) = {Scalar(((n + b) % 17) - 8) / Scalar{32},
                         Scalar(((n + b) % 13) - 6) / Scalar{32}};
        }
      }
      for (index_t k = 0; k < filter_len; k++) {
        filter(k) = Scalar((k % 11) - 5) / Scalar{64};
      }
      channelize_poly_impl<decltype(reference), decltype(input),
          decltype(filter), double>(reference, input, filter, Channels,
              Decimation, host_exec, offset);

      using OutOp = decltype(output);
      using InOp = decltype(input);
      using FilterOp = decltype(filter);
      if (strides != std::array<index_t, 3>{1, 1, 1}) {
        EXPECT_THROW((detail::cpoly::FusedRadixImpl<
            Channels, Decimation == Channels, OutOp, InOp, FilterOp, Scalar>(
                output, input, filter, Decimation, cuda_exec.getStream(),
                offset)), detail::matxException);
      }
      for (bool direct : {true, false}) {
        (output_storage = Complex{9, -9}).run(host_exec);
        if (direct) {
          // Explicit strided kernels must honor their accessor flag even
          // though the public grouped dispatcher retains its FIR/FFT fallback.
          ASSERT_TRUE((detail::cpoly::FusedRadixFits<
              Channels, OutOp, InOp, FilterOp, Scalar>(
                  output, input, filter, Decimation)));
          const size_t smem = detail::cpoly::FusedRadixSizeBytes<
              Channels, OutOp, InOp, FilterOp, Scalar>(
                  output, input, filter, Decimation);
          const dim3 grid(static_cast<unsigned>(
              (output_len + rows_per_cta - 1) / rows_per_cta), 1, batches);
          ChannelizePoly1D_FusedRadixPow2<config::Threads, Channels,
              config::NRows, Decimation == Channels, false,
              OutOp, InOp, FilterOp, Scalar>
              <<<grid, config::Threads, smem, cuda_exec.getStream()>>>(
                  output, input, filter, rows_per_cta, Decimation, offset, index_t{0});
        } else {
          channelize_poly_impl<OutOp, InOp, FilterOp, Scalar>(
              output, input, filter, Channels, Decimation, cuda_exec.getStream(), offset);
        }
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(cuda_exec.getStream()), cudaSuccess);
        for (index_t b = 0; b < batches; b++) {
          for (index_t t = 0; t < output_len; t++) {
            for (index_t c = 0; c < Channels; c++) {
              const auto expected = reference(b, t, c);
              const auto got = output(b, t, c);
              const double scale = 1.0 + cuda::std::abs(expected);
              EXPECT_NEAR(static_cast<double>(got.real()), expected.real(), tolerance * scale);
              EXPECT_NEAR(static_cast<double>(got.imag()), expected.imag(), tolerance * scale);
              if (output_stride == 2) {
                EXPECT_EQ(output_storage(b, t, 2 * c + 1), (Complex{9, -9}));
              }
            }
          }
        }
      }
    }
  };
  run.template operator()<float, 6, 4>();
  run.template operator()<double, 6, 4>();
  run.template operator()<float, 8, 8>();
  run.template operator()<float, 8, 4>();
  run.template operator()<double, 8, 8>();
  run.template operator()<double, 8, 4>();
  run.template operator()<float, 16, 16>();
  run.template operator()<float, 16, 8>();
  run.template operator()<double, 16, 16>();
  run.template operator()<double, 16, 8>();
  run.template operator()<float, 10, 10>();
  run.template operator()<double, 10, 10>();
  MATX_EXIT_HANDLER();
}

TEST(ChannelizePoly, CriticalSmallChannelsStrided)
{
  MATX_ENTER_HANDLER();

  cudaExecutor cuda_exec{};
  SingleThreadedHostExecutor host_exec{};

  auto run = [&]<typename Scalar, bool ComplexInput = true,
                bool DoubleAccum = false>(index_t batches = 2,
      index_t input_len = 1027, index_t offset = 0, index_t count = 0) {
    using Complex = typename detail::scalar_to_complex<Scalar>::ctype;
    using Input = cuda::std::conditional_t<ComplexInput, Complex, Scalar>;
    using Reference = cuda::std::complex<double>;
    const double tolerance = is_matx_half_v<Scalar> ? 2e-2 :
        (cuda::std::is_same_v<Scalar, double> ? 1e-10 : 1e-4);
    for (index_t num_channels : {2, 3, 4, 5, 6}) {
      if (count != 0 && num_channels != 2) continue;
      for (index_t taps_per_channel : {3, 13, 4096}) {
        // Also cover half transforms that cannot fall back to cuFFT when
        // their filter is too large to cache in shared memory.
        if (taps_per_channel == 4096 &&
            (!is_matx_half_v<Scalar> || num_channels == 2 ||
             num_channels == 4)) continue;
        for (index_t stride : {1, 2}) {
          SCOPED_TRACE(::testing::Message()
              << "M=" << num_channels << " P=" << taps_per_channel
              << " stride=" << stride << " scalar bytes=" << sizeof(Scalar)
              << " B=" << batches << " offset=" << offset << " count=" << count);
          // Odd M=2 taps-per-channel counts exercise input-alignment padding.
          const index_t filter_len = taps_per_channel * num_channels - 1;
          const index_t output_len = (input_len + num_channels - 1) / num_channels;
          const index_t window_len = count == 0 ? output_len : count;
          ASSERT_LE(offset + window_len, output_len);
          auto input_storage = make_tensor<Input>({batches, stride * input_len});
          auto filter_storage = make_tensor<Scalar>({stride * filter_len});
          auto output_storage = make_tensor<Complex>({batches, output_len, stride * num_channels});
          auto input = slice(input_storage, {0, 0},
              {batches, stride * input_len}, {1, stride});
          auto filter = slice(filter_storage, {0}, {stride * filter_len}, {stride});
          auto output = slice(output_storage, {0, offset, 0},
              {batches, offset + window_len, stride * num_channels},
              {1, 1, stride});
          auto input_ref = make_tensor<Reference>({batches, input_len});
          auto filter_ref = make_tensor<double>({filter_len});
          auto reference = make_tensor<Reference>({batches, output_len, num_channels});

          (input_storage = Input{9.0f}).run(host_exec);
          (filter_storage = Scalar{9.0f}).run(host_exec);
          (output_storage = Complex{9.0f, -9.0f}).run(host_exec);
          for (index_t b = 0; b < batches; b++) {
            for (index_t n = 0; n < input_len; n++) {
              const float real = static_cast<float>(((n + b) % 17) - 8) / 32.0f;
              const float imag = static_cast<float>(((n + b) % 13) - 6) / 32.0f;
              if constexpr (ComplexInput) {
                input(b, n) = Complex{real, imag};
                input_ref(b, n) = {real, imag};
              } else {
                input(b, n) = real;
                input_ref(b, n) = {real, 0.0};
              }
            }
          }
          for (index_t k = 0; k < filter_len; k++) {
            const float value = static_cast<float>((k % 11) - 5) / 64.0f;
            filter(k) = Scalar{value};
            filter_ref(k) = value;
          }

          if (count == 0) {
            auto op = channelize_poly(input, filter, num_channels, num_channels);
            if constexpr (DoubleAccum) {
              (output = op.template props<PropAccum<double>>()).run(cuda_exec);
            } else {
              (output = op).run(cuda_exec);
            }
          } else if constexpr (cuda::std::is_same_v<Scalar, float> &&
                               ComplexInput && !DoubleAccum) {
            // Reuse the existing complex-float window specialization only.
            channelize_poly_impl<decltype(output), decltype(input),
                decltype(filter), float>(output, input, filter, 2, 2,
                    cuda_exec.getStream(), offset);
          }
          MATX_CUDA_CHECK_LAST_ERROR();
          cuda_exec.sync();
          (reference = channelize_poly(
              input_ref, filter_ref, num_channels, num_channels)).run(host_exec);

          for (index_t b = 0; b < batches; b++) {
            for (index_t t = 0; t < output_len; t++) {
              for (index_t c = 0; c < stride * num_channels; c++) {
                const auto got = output_storage(b, t, c);
                if (t < offset || t >= offset + window_len || c % stride != 0) {
                  EXPECT_EQ(static_cast<double>(got.real()), 9.0);
                  EXPECT_EQ(static_cast<double>(got.imag()), -9.0);
                } else {
                  const auto expected = reference(b, t, c / stride);
                  const double scale = 1.0 + cuda::std::abs(expected);
                  EXPECT_NEAR(static_cast<double>(got.real()), expected.real(), tolerance * scale);
                  EXPECT_NEAR(static_cast<double>(got.imag()), expected.imag(), tolerance * scale);
                }
              }
            }
          }
        }
      }
    }
  };
  run.template operator()<float>();
  // M=2 windows: a partial trailing row and batched windows of adjacent sizes.
  run.template operator()<float>(1, 1031, 3, 513);
  run.template operator()<float>(64, 8195, 3, 3584);
  run.template operator()<float>(64, 8195, 3, 3585);
  run.template operator()<double>();
  run.template operator()<matxFp16>();
  run.template operator()<matxBf16>();
  run.template operator()<float, false>();
  run.template operator()<double, false>();
  run.template operator()<matxFp16, false>();
  run.template operator()<matxBf16, false>();
  run.template operator()<float, false, true>();
  run.template operator()<float, true, true>();

  MATX_EXIT_HANDLER();
}

// cuFFT has no half-precision transforms of non-power-of-two size. Critical
// channelizers with 3, 5, or 6 channels always use the fused kernel (see
// CriticalSmallChannelsStrided); other such configurations are rejected before any
// kernel runs.
TEST(ChannelizePoly, HalfNonPowerOfTwoWithoutFusedKernelThrows)
{
  MATX_ENTER_HANDLER();
  using Complex = matxFp16Complex;
  cudaExecutor exec{};
  struct Config { index_t m, d; };
  const Config cases[] = {{3, 2}, {5, 4}, {6, 3}, {7, 7}, {12, 12}};
  for (const auto &tc : cases) {
    SCOPED_TRACE(::testing::Message() << "M=" << tc.m << " D=" << tc.d);
    constexpr index_t batches = 2;
    constexpr index_t input_len = 1027;
    const index_t filter_len = 13 * tc.m - 1;
    const index_t rows = (input_len + tc.d - 1) / tc.d;
    // Strided views of the same types as CriticalSmallChannelsStrided.
    auto input_storage = make_tensor<Complex>({batches, input_len});
    auto filter_storage = make_tensor<matxFp16>({filter_len});
    auto output_storage = make_tensor<Complex>({batches, rows, tc.m});
    auto input = slice(input_storage, {0, 0}, {batches, input_len}, {1, 1});
    auto filter = slice(filter_storage, {0}, {filter_len}, {1});
    auto output = slice(output_storage, {0, 0, 0}, {batches, rows, tc.m}, {1, 1, 1});
    try {
      (output = channelize_poly(input, filter, tc.m, tc.d)).run(exec);
      ADD_FAILURE() << "expected matxInvalidParameter";
    } catch (const detail::matxException &e) {
      EXPECT_EQ(e.e, matxInvalidParameter);
    }
  }
  MATX_EXIT_HANDLER();
}

// Tests that involve non-trivial input and output operators.
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, Operators)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  const index_t a_len = 2500;
  [[maybe_unused]] const index_t f_len = 90;
  const index_t num_channels = 10;
  this->pb->template InitAndRunTVGenerator<TestType>(
    "00_transforms", "channelize_poly_operators", "channelize", { a_len, f_len, num_channels, num_channels });

  auto a = make_tensor<TestType>({a_len});
  auto f = make_tensor<TestType>({f_len});
  [[maybe_unused]] const index_t b_elem_per_channel = a_len / num_channels;
  auto bp = make_tensor<ComplexType>({ num_channels, b_elem_per_channel });

  this->pb->NumpyToTensorView(a, "a");
  this->pb->NumpyToTensorView(f, "filter_random");

  this->exec.sync();

  const index_t decimation_factor = num_channels;
  auto b = permute(bp, {1, 0});
  (b = channelize_poly(shift<0>(shift<0>(a, 8), -8), f, num_channels, decimation_factor)).run(this->exec);

  this->exec.sync();

  MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);

  MATX_EXIT_HANDLER();
}

// Test case inspired by the 10 channel polyphase channelizer example in
// "Digital Receivers and Transmitters Using Polyphase Filter Banks for Wireless Communications",
// F. J. Harris, C. Dick, M. Rice, IEEE Transactions on Microwave Theory and Techniques,
// Vol. 51, No. 4, Apr. 2003.
TYPED_TEST(ChannelizePolyTestDoubleType, Harris2003)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  cudaStream_t stream = 0;

  const std::vector<double> filter = {
    -7.108172299812534e-05, -5.383190907453450e-05, -6.459797687779421e-05, -6.733363514333483e-05,
    -5.745336885182142e-05, -3.031106538335635e-05, 1.815599994873786e-05, 9.100030655126845e-05,
    1.889522626479438e-04, 3.104111057628484e-04, 4.506822359023572e-04, 6.016135746338058e-04,
    7.522206292194672e-04, 8.886408885505310e-04, 9.954660202586407e-04, 1.056790595419086e-03,
    1.058003578493307e-03, 9.873459132155706e-04, 8.379774454391282e-04, 6.092222109556477e-04,
    3.080197822202455e-04, -5.066307344633294e-05, -4.439099570669816e-04, -8.419055679231051e-04,
    -1.209786822776072e-03, -1.510414142280465e-03, -1.707653315939468e-03, -1.770125458485520e-03,
    -1.674998512691401e-03, -1.411346013002809e-03, -9.829186262971859e-04, -4.096733898534489e-04,
    2.720201919377083e-04, 1.010854494593115e-03, 1.743672815412935e-03, 2.400218565611791e-03,
    2.909046961309308e-03, 3.204385264814235e-03, 3.233169385867668e-03, 2.961687936811111e-03,
    2.381113534757274e-03, 1.511217740103499e-03, 4.017303217288107e-04, -8.690672824987330e-04,
    -2.198658200146505e-03, -3.467469072349120e-03, -4.548395876629596e-03, -5.318172235731722e-03,
    -5.669499219624308e-03, -5.523008346973195e-03, -4.837780903924761e-03, -3.619381955857180e-03,
    -1.924297157446905e-03, 1.398783531465044e-04, 2.419052852305444e-03, 4.721994421234152e-03,
    6.834078000511559e-03, 8.534575588665213e-03, 9.616239260189539e-03, 9.905652888254391e-03,
    9.282593063412357e-03, 7.696634771619944e-03, 5.179276629755422e-03, 1.850239376782610e-03,
    -2.083158126677665e-03, -6.333940841377637e-03, -1.055070295418721e-02, -1.433932169672528e-02,
    -1.728987333832456e-02, -1.900686037800291e-02, -1.914055875238895e-02, -1.741700339554898e-02,
    -1.366417081085800e-02, -7.832090674357747e-03, -4.979664675274029e-06, 9.595882106110693e-03,
    2.061921064939119e-02, 3.260052595387335e-02, 4.498784768298310e-02, 5.717457743613726e-02,
    6.853738242014783e-02, 7.847631484703010e-02, 8.645430840298432e-02, 9.203306090698263e-02,
    9.490265763728883e-02, 9.490265763728883e-02, 9.203306090698263e-02, 8.645430840298432e-02,
    7.847631484703010e-02, 6.853738242014783e-02, 5.717457743613726e-02, 4.498784768298310e-02,
    3.260052595387335e-02, 2.061921064939119e-02, 9.595882106110693e-03, -4.979664675274029e-06,
    -7.832090674357747e-03, -1.366417081085800e-02, -1.741700339554898e-02, -1.914055875238895e-02,
    -1.900686037800291e-02, -1.728987333832456e-02, -1.433932169672528e-02, -1.055070295418721e-02,
    -6.333940841377637e-03, -2.083158126677665e-03, 1.850239376782610e-03, 5.179276629755422e-03,
    7.696634771619944e-03, 9.282593063412357e-03, 9.905652888254391e-03, 9.616239260189539e-03,
    8.534575588665213e-03, 6.834078000511559e-03, 4.721994421234152e-03, 2.419052852305444e-03,
    1.398783531465044e-04, -1.924297157446905e-03, -3.619381955857180e-03, -4.837780903924761e-03,
    -5.523008346973195e-03, -5.669499219624308e-03, -5.318172235731722e-03, -4.548395876629596e-03,
    -3.467469072349120e-03, -2.198658200146505e-03, -8.690672824987330e-04, 4.017303217288107e-04,
    1.511217740103499e-03, 2.381113534757274e-03, 2.961687936811111e-03, 3.233169385867668e-03,
    3.204385264814235e-03, 2.909046961309308e-03, 2.400218565611791e-03, 1.743672815412935e-03,
    1.010854494593115e-03, 2.720201919377083e-04, -4.096733898534489e-04, -9.829186262971859e-04,
    -1.411346013002809e-03, -1.674998512691401e-03, -1.770125458485520e-03, -1.707653315939468e-03,
    -1.510414142280465e-03, -1.209786822776072e-03, -8.419055679231051e-04, -4.439099570669816e-04,
    -5.066307344633294e-05, 3.080197822202455e-04, 6.092222109556477e-04, 8.379774454391282e-04,
    9.873459132155706e-04, 1.058003578493307e-03, 1.056790595419086e-03, 9.954660202586407e-04,
    8.886408885505310e-04, 7.522206292194672e-04, 6.016135746338058e-04, 4.506822359023572e-04,
    3.104111057628484e-04, 1.889522626479438e-04, 9.100030655126845e-05, 1.815599994873786e-05,
    -3.031106538335635e-05, -5.745336885182142e-05, -6.733363514333483e-05, -6.459797687779421e-05,
    -5.383190907453450e-05, -7.108172299812534e-05
  };

  const std::vector<double> input = {
    4.000000000000000e+00, 6.426669113781712e+00, -4.084816027431160e-03, -1.878066190437050e+0,
    1.740740863288972e+00, -1.939950007893213e+00, -4.364642989989242e+00, 1.809512656756737e+00,
    3.383246793255789e+00, 4.990169346243767e-01, 3.396802246667419e+00, 4.859659902057119e+00,
    3.488375603944824e-01, -1.026057667011152e+00, 1.961627751131261e-01, -1.568649212747752e+00,
    -2.124605653163686e+00, 3.916029309655906e-01, 1.449734266612877e+00, 1.170207935117502e+00,
    1.999999999999999e+00, 2.156747621959968e+00, 2.435011657637338e-01, -7.976669132726794e-01,
    -1.096619217338606e-01, -1.292893218813455e+00, -2.441028736296861e+00, 5.485887012742823e-01,
    1.401905293567055e+00, -1.750314406301575e+00, 7.399264893298718e-01, 3.654054875767838e+00,
    -2.357659114423275e+00, -3.309474073038505e+00, 3.175748725344075e+00, -1.600096911697340e+00,
    -6.863268868947208e+00, 2.571860039963515e+00, 3.427491433550636e+00, -6.371017300250693e+00,
    3.819660112500841e-01, 7.249788564229927e+00, -4.974604116583646e+00, -5.931504405874891e+00,
    5.418271906706704e+00, -2.497066016555552e+00, -9.825832024212318e+00, 3.088884871152418e+00,
    4.078891045202960e+00, -6.548167854569027e+00, 1.000000000000024e+00, 7.215251022648846e+00,
    -4.124416704660189e+00, -5.249335442385497e+00, 2.449606536466953e+00, -3.405047016034698e+00,
    -7.381083429884773e+00, 7.048601163530683e-01, 2.065637678554792e+00, -1.547580050992995e+00,
    1.999999999999952e+00, 3.532080897449351e+00, -7.904685398100374e-01, -2.301911644415701e+00,
    -2.261593084236767e+00, -3.575473592887607e+00, -3.127771280864830e+00, -1.451086929951344e+00,
    3.418488247601111e-01, 2.428078861959174e+00, 2.642039521920205e+00, 1.604609970820529e+00,
    1.007031384700326e+00, -7.285856994916259e-01, -2.644418816303922e+00, -2.707106781186549e+00,
    -2.025895768300423e+00, -5.790690406818835e-01, 1.167374324365524e+00, 1.629557737713738e+00,
    2.618033988749890e+00, 3.150203830664179e+00, 3.479997734225964e-01, -9.933202305971012e-01,
    4.970035481532882e-01, -1.255780282667328e+00, -2.523252273262954e+00, 1.278357953181082e+00,
    2.323745840555447e+00, 2.304802973320752e-01, 2.221231742082451e+00, 3.424946517026821e+00,
    4.689618322348209e-01, -1.117822937779668e-01, 7.304123987528524e-01, -1.579369595164835e-01,
    1.128085012493401e-01, 3.873268672159759e-01, 7.451255485834216e-01, 3.211569693249676e+00,
    1.999999999999986e+00, -6.280924248438042e-01, 3.141793793734803e+00, 2.822727063110964e+00,
    -3.913316748476432e+00, -1.579369595164648e-01, 4.987331237372172e+00, -2.828876301122972e+00,
    -2.341359820234657e+00, 8.130486106028723e+00, 2.221231742082481e+00, -4.797274789422697e+00,
    5.526856006212210e+00, 4.571012539001067e+00, -7.981211931904134e+00, -1.255780282667118e+00,
    6.155009917053808e+00, -4.528423680717493e+00, -3.206823018258715e+00, 8.901040762624355e+00,
    2.618033988750149e+00, -4.011707414232134e+00, 4.584903132807465e+00, 2.745493774474633e+00,
    -7.215973194162897e+00, -2.707106781186609e+00, 2.054581945510653e+00, -3.448214287464014e+00,
    -1.508236660692670e+00, 5.314729349274677e+00, 2.642039521920255e+00, -4.904580134230607e-01,
    1.883839503956619e+00, -1.785361103113239e-01, -4.743235794083558e+00, -3.575473592887645e+00,
    -1.536393682238169e+00, -2.480077021189885e+00, -7.058789867569382e-01, 2.986276763839585e+00,
    1.999999999999995e+00, -2.485650379067263e-01, 1.054319727415723e+00, -4.964138253532142e-01,
    -5.162147263877177e+00, -3.405047016034772e+00, -2.179087434381874e-01, -3.494314149885158e+00,
    -2.284287660610369e+00, 4.133610003255131e+00, 1.000000000000017e+00, -3.351394278346055e+00,
    2.093434612846140e+00, 1.108396937972686e+00, -6.649607991913975e+00, -2.497066016555512e+00,
    2.343461531117823e+00, -4.071145490668556e+00, -3.156383729417471e+00, 4.375144869068620e+00,
    3.819660112501549e-01, -3.611385393578468e+00, 1.746534415244799e+00, 9.052471223515746e-01,
    -4.170190988945443e+00, -1.600096911697442e+00, 4.209733552143748e-01, -1.564395278065375e+00,
    -5.535405195386885e-01, 6.124253608540616e-01, 7.399264893299152e-01, 1.615170839239435e+00,
    -8.009178464435953e-01, -1.790566464955358e+00, 1.583495509857728e+00, -1.292893218813281e+00,
    -4.657541607921194e+00, 2.183641551584177e+00, 3.397768839233679e+00, -3.226166531096051e+00,
    1.999999999999853e+00, 7.090923840754289e+00, -2.363528383780275e+00, -3.563895782227414e+00,
    4.482265006604223e+00, -1.568649212747739e+00, -6.738488476499024e+00, 3.330446774341062e+00,
    4.753305035019968e+00, -2.305746259718722e+00, 3.396802246667529e+00, 7.620533159738044e+00,
    -9.663436806906458e-01, -2.463124713360423e+00, 2.384450027212436e+00, -1.939950007892968e+00,
    -4.568550209897076e+00, 1.854173659571886e+00, 3.542919535258467e+00, 1.012706279149933e+00,
    4.000000000000032e+00, 5.478874234573386e+00, 7.134598796339027e-01, -1.088944180658253e+00,
    4.452512685799015e-01, -1.939950007893178e+00, -3.312537346014979e+00, 1.315008216616188e+00,
    3.092198059324607e+00, 5.727479313111625e-01, 3.396802246667435e+00, 5.740733750048110e+00,
    -5.251775283684854e-01, -2.241593627155657e+00, 2.721156698556834e+00, -1.568649212747639e+00,
    -5.726900800780424e+00, 2.921779381855082e+00, 4.253597404311220e+00, -3.748569312253248e+00,
    1.999999999999989e+00, 7.614924634102610e+00, -3.216220271036124e+00, -4.284653530565588e+00,
    5.476317258676247e+00, -1.292893218813215e+00, -7.605618864035197e+00, 3.515079893688291e+00,
    4.081808290128408e+00, -5.528918272274283e+00, 7.399264893301899e-01, 6.065408788896503e+00,
    -3.359151772041982e+00, -3.787143675590877e+00, 3.057008243991181e+00, -1.600096911697161e+00,
    -4.883631898251418e+00, 7.670003376424446e-01, 1.049022344242364e+00, -1.621412578723446e+00,
    3.819660112500098e-01, 8.337979086815931e-01, -5.521335599396140e-01, -1.099759331439174e+00,
    -2.974685651875986e+00, -2.497066016555599e+00, -5.751317162216540e-01, -2.796327443826913e+00,
    -1.907001829208586e+00, 3.190598945535347e+00,
  };

  const std::vector<cuda::std::complex<double>> output = {
    { 2.439599962045054e-03, 0.000000000000000e+00 }, { 7.509041464899204e-03, 0.000000000000000e+00 },
    { -5.480443291605107e-03, 0.000000000000000e+00 } , { 1.437485007113491e-02, 0.000000000000000e+00 },
    { -2.954253938780135e-02, 0.000000000000000e+00 } , { 4.277371937522201e-02, 0.000000000000000e+00 },
    { -9.984572922629760e-02, 0.000000000000000e+00 } , { 3.419510764006435e-01, 0.000000000000000e+00 },
    { 9.537451532434031e-01, 0.000000000000000e+00 } , { 5.957454154386652e-01, 0.000000000000000e+00 },
    { 4.865900798589554e-02, 0.000000000000000e+00 } , { -5.644927000424507e-01, 0.000000000000000e+00 },
    { -9.363002338829249e-01, 0.000000000000000e+00 } , { -9.614168328817083e-01, 0.000000000000000e+00 },
    { -6.164089858173174e-01, 0.000000000000000e+00 } , { -3.204625806200846e-02, 0.000000000000000e+00 },
    { 5.614904757255147e-01, 0.000000000000000e+00 } , { 9.401098311428477e-01, 0.000000000000000e+00 },
    { 9.595548226427686e-01, 0.000000000000000e+00 } , { 6.123990223938300e-01, 0.000000000000000e+00 },
    { 3.145178930109266e-02, 0.000000000000000e+00 } , { -5.612978663977781e-01, 0.000000000000000e+00 },
    { -9.396032513763450e-01, 0.000000000000000e+00 } , { -9.591082228776076e-01, 0.000000000000000e+00 },
    { -6.122623164616379e-01, 0.000000000000000e+00 } , { 1.060303471800111e-03, -1.737529469084180e-03 },
    { 9.334655591286822e-03, -9.108589136042917e-03 } , { -3.889538623759440e-03, 8.331082732569132e-03 },
    { 1.437284545440374e-02, -2.173127992303941e-02 } , { -1.543149543774123e-02, 3.257539117881839e-02 },
    { 3.010436130735872e-02, -5.988861712209756e-02 } , { -4.129536991888487e-02, 1.018984593941769e-01 },
    { 1.726910580040970e-01, -3.218113356492108e-01 } , { 1.082501692805713e+00, -1.002349453380232e+00 },
    { 9.233217607826631e-01, -5.969645247821571e-01 } , { 5.200854412965737e-01, -4.156823096384311e-01 },
    { 4.226170467843104e-01, -2.868650052342631e-01 } , { 6.026808328786841e-01, -4.485444261063845e-01 },
    { 9.876010570861596e-01, -7.128127891923534e-01 } , { 1.206807695195495e+00, -8.786772534206233e-01 },
    { 1.117496704298497e+00, -8.131386978426469e-01 } , { 7.719301436452801e-01, -5.607814245165342e-01 },
    { 4.627978450362391e-01, -3.361343414637152e-01 } , { 4.453889175672469e-01, -3.235498090483362e-01 },
    { 7.340651163551428e-01, -5.334097141035692e-01 } , { 1.090956666723801e+00, -7.927351876615877e-01 },
    { 1.221873843180764e+00, -8.877486582343111e-01 } , { 1.018766764144304e+00, -7.400892128919138e-01 },
    { 6.489750990261092e-01, -4.714509959465011e-01 } , { 4.174162674844585e-01, -3.033010359740317e-01 },
    { -8.622295636628049e-04, -2.447952857675941e-03 } , { -7.103740436157156e-04, -2.323405954326742e-03 },
    { 2.227673172483384e-03, 7.038817005040069e-03 } , { -5.381167527340844e-03, -1.706165329214641e-02 },
    { 1.124961135356509e-02, 3.402157184644701e-02 } , { -2.170840538433798e-02, -6.538046703975291e-02 },
    { 4.519168953530556e-02, 1.325349206994987e-01 } , { -1.385675867544351e-01, -4.073383347698371e-01 },
    { -9.699005511352607e-02, -2.852956589213041e-01 } , { 3.670133044800432e-02, 1.207911700870566e-01 },
    { -2.050484014823475e-02, -6.775480600842432e-02 } , { 1.171244961300200e-02, 3.958022016942286e-02 },
    { -6.795477688989621e-03, -2.238886412032819e-02 } , { 3.311965500699374e-03, 1.134652982182957e-02 },
    { -1.560884617661773e-03, -5.245034771913713e-03 } , { -4.687867674189119e-04, -8.786247636941261e-04 },
    { -7.063324800907350e-05, 3.186464693219508e-05 } , { -4.650123868501471e-05, -4.309064195272798e-07 },
    { 1.928057685417320e-05, -7.330854794236236e-05 } , { -9.311681429907155e-05, -1.445490422533053e-04 },
    { -2.804880093807091e-04, -1.423229211768234e-04 } , { -2.530971875744359e-04, -5.056353023142963e-05 },
    { -5.832220355828718e-06, 5.439778553226764e-05 } , { 1.436929006195354e-04, 8.582086471619614e-05 },
    { 3.284533033508494e-05, 4.562066551766120e-05 } , { -9.366019980262632e-04, -6.061428238030706e-04 },
    { -1.374453353610268e-02, 3.829670490751983e-03 } , { 1.226639943315146e-02, -2.082433404303908e-03 },
    { -2.546473637189456e-02, 3.749139793805725e-03 } , { 1.444320370622049e-02, 4.721129917812395e-03 },
    { -5.855230444689256e-02, 1.015447453202461e-03 } , { 5.766246093742598e-02, 1.833706050271663e-02 },
    { -1.941988227493371e-01, -6.640384962703830e-02 } , { -1.483383337500230e+00, 3.772827867949836e-01 },
    { -6.824332060880891e-01, 2.581500254851655e-01 } , { -4.808899148805546e-01, 1.368846729393098e-01 },
    { -2.380842770584604e+00, 7.842260033902112e-01 } , { -3.745797707549044e+00, 1.211122525467176e+00 },
    { -2.557027149031421e+00, 8.335749997483055e-01 } , { -2.945880375599020e-01, 9.440512089039005e-02 },
    { 1.398341051956118e-01, -4.603200098275473e-02 } , { -7.928016177959440e-01, 2.577503692467635e-01 },
    { -2.829777127067957e-01, 9.209960375093362e-02 } , { 2.116702631024239e+00, -6.877001544094173e-01 },
    { 3.581339957643589e+00, -1.163709988431214e+00 } , { 2.453886738394625e+00, -7.973952926172340e-01 },
    { 8.366814673172082e-01, -2.718287449847542e-01 } , { 1.136726574119233e+00, -3.692143817048440e-01 },
    { 2.184787225979785e+00, -7.097507519157020e-01 } , { 1.231364622076437e+00, -4.000380718018301e-01 },
    { -5.781571514621614e-04, 6.235000847244333e-04 } , { 1.894279166762804e-03, 1.472132586836201e-04 },
    { -3.520197257634733e-03, -1.122068105102792e-03 } , { 6.202999800979268e-03, 3.710197867123933e-03 },
    { -9.264873638183234e-03, -7.749817155768746e-03 } , { 1.387290291006138e-02, 1.625881149276709e-02 },
    { -1.888097525779512e-02, -3.523728780575475e-02 } , { -1.223494319744209e-03, 1.062061047945037e-01 },
    { 8.072768042829212e-02, 3.003596811840945e-02 } , { -2.787025881273571e-02, -2.389732410549679e-02 },
    { 1.254973366262388e-02, 1.571038421468319e-02 } , { -6.400467079767326e-03, -1.049042049372811e-02 },
    { 2.428847836698539e-03, 6.333034580707378e-03 } , { -9.955592069385870e-04, -3.698384861249887e-03 },
    { -1.515668734410834e-04, 1.775667234980907e-03 } , { 3.161995064893119e-04, -2.906898357939427e-04 },
    { 5.481889297179326e-05, 1.933511216802439e-04 } , { 6.283851262491841e-05, 2.121780567405611e-04 },
    { 4.610677867423915e-05, 9.476321469001585e-05 } , { -1.241181374659392e-04, 4.350865397271386e-05 },
    { -2.904588063025229e-04, 1.337991418111028e-04 } , { -2.118425626524423e-04, 2.066359762571723e-04 },
    { 4.199688556960687e-05, 1.292444537694401e-04 } , { 1.528870426327377e-04, 7.779088768934540e-07 },
    { 1.264289238004937e-05, -1.961272699014919e-05 } , { -1.609393145262531e-04, 0.000000000000000e+00 },
    { 3.600808939925731e-04, 0.000000000000000e+00 } , { -6.330863570261479e-04, 0.000000000000000e+00 },
    { 1.505081518928419e-03, 0.000000000000000e+00 } , { -1.520191874645071e-03, 0.000000000000000e+00 },
    { 2.684595381941345e-03, 0.000000000000000e+00 } , { -3.725564560997527e-03, 0.000000000000000e+00 },
    { -3.886241628185837e-03, 0.000000000000000e+00 } , { 1.826439028281668e-02, 0.000000000000000e+00 },
    { -4.374018028448376e-03, 0.000000000000000e+00 } , { 1.134227847935036e-03, 0.000000000000000e+00 },
    { -9.527562053699423e-04, 0.000000000000000e+00 } , { -1.703056838806560e-04, 0.000000000000000e+00 },
    { -5.392913932456000e-05, 0.000000000000000e+00 } , { -3.744618784539133e-04, 0.000000000000000e+00 },
    { -5.624482371402451e-05, 0.000000000000000e+00 } , { 9.670618636988676e-05, 0.000000000000000e+00 },
    { 2.495930728138029e-04, 0.000000000000000e+00 } , { 1.729833742249998e-04, 0.000000000000000e+00 },
    { -9.840289067475361e-05, 0.000000000000000e+00 } , { -1.969844270626186e-04, 0.000000000000000e+00 },
    { 3.024573785437301e-05, 0.000000000000000e+00 } , { 2.677267110881010e-04, 0.000000000000000e+00 },
    { 1.917145514644947e-04, 0.000000000000000e+00 } , { -6.056370011897627e-05, 0.000000000000000e+00 },
    { -5.781571514621614e-04, -6.235000847244333e-04 } , { 1.894279166762804e-03, -1.472132586836201e-04 },
    { -3.520197257634733e-03, 1.122068105102792e-03 } , { 6.202999800979268e-03, -3.710197867123933e-03 },
    { -9.264873638183234e-03, 7.749817155768746e-03 } , { 1.387290291006138e-02, -1.625881149276709e-02 },
    { -1.888097525779512e-02, 3.523728780575475e-02 } , { -1.223494319744209e-03, -1.062061047945037e-01 },
    { 8.072768042829212e-02, -3.003596811840945e-02 } , { -2.787025881273571e-02, 2.389732410549679e-02 },
    { 1.254973366262388e-02, -1.571038421468319e-02 } , { -6.400467079767326e-03, 1.049042049372811e-02 },
    { 2.428847836698539e-03, -6.333034580707378e-03 } , { -9.955592069385870e-04, 3.698384861249887e-03 },
    { -1.515668734410834e-04, -1.775667234980907e-03 } , { 3.161995064893119e-04, 2.906898357939427e-04 },
    { 5.481889297179326e-05, -1.933511216802439e-04 } , { 6.283851262491841e-05, -2.121780567405611e-04 },
    { 4.610677867423915e-05, -9.476321469001585e-05 } , { -1.241181374659392e-04, -4.350865397271386e-05 },
    { -2.904588063025229e-04, -1.337991418111028e-04 } , { -2.118425626524423e-04, -2.066359762571723e-04 },
    { 4.199688556960687e-05, -1.292444537694401e-04 } , { 1.528870426327377e-04, -7.779088768934540e-07 },
    { 1.264289238004937e-05, 1.961272699014919e-05 } , { -9.366019980262632e-04, 6.061428238030706e-04 },
    { -1.374453353610268e-02, -3.829670490751983e-03 } , { 1.226639943315146e-02, 2.082433404303908e-03 },
    { -2.546473637189456e-02, -3.749139793805725e-03 } , { 1.444320370622049e-02, -4.721129917812395e-03 },
    { -5.855230444689256e-02, -1.015447453202461e-03 } , { 5.766246093742598e-02, -1.833706050271663e-02 },
    { -1.941988227493371e-01, 6.640384962703830e-02 } , { -1.483383337500230e+00, -3.772827867949836e-01 },
    { -6.824332060880891e-01, -2.581500254851655e-01 } , { -4.808899148805546e-01, -1.368846729393098e-01 },
    { -2.380842770584604e+00, -7.842260033902112e-01 } , { -3.745797707549044e+00, -1.211122525467176e+00 },
    { -2.557027149031421e+00, -8.335749997483055e-01 } , { -2.945880375599020e-01, -9.440512089039005e-02 },
    { 1.398341051956118e-01, 4.603200098275473e-02 } , { -7.928016177959440e-01, -2.577503692467635e-01 },
    { -2.829777127067957e-01, -9.209960375093362e-02 } , { 2.116702631024239e+00, 6.877001544094173e-01 },
    { 3.581339957643589e+00, 1.163709988431214e+00 } , { 2.453886738394625e+00, 7.973952926172340e-01 },
    { 8.366814673172082e-01, 2.718287449847542e-01 } , { 1.136726574119233e+00, 3.692143817048440e-01 },
    { 2.184787225979785e+00, 7.097507519157020e-01 } , { 1.231364622076437e+00, 4.000380718018301e-01 },
    { -8.622295636628049e-04, 2.447952857675941e-03 } , { -7.103740436157156e-04, 2.323405954326742e-03 },
    { 2.227673172483384e-03, -7.038817005040069e-03 } , { -5.381167527340844e-03, 1.706165329214641e-02 },
    { 1.124961135356509e-02, -3.402157184644701e-02 } , { -2.170840538433798e-02, 6.538046703975291e-02 },
    { 4.519168953530556e-02, -1.325349206994987e-01 } , { -1.385675867544351e-01, 4.073383347698371e-01 },
    { -9.699005511352607e-02, 2.852956589213041e-01 } , { 3.670133044800432e-02, -1.207911700870566e-01 },
    { -2.050484014823475e-02, 6.775480600842432e-02 } , { 1.171244961300200e-02, -3.958022016942286e-02 },
    { -6.795477688989621e-03, 2.238886412032819e-02 } , { 3.311965500699374e-03, -1.134652982182957e-02 },
    { -1.560884617661773e-03, 5.245034771913713e-03 } , { -4.687867674189119e-04, 8.786247636941261e-04 },
    { -7.063324800907350e-05, -3.186464693219508e-05 } , { -4.650123868501471e-05, 4.309064195272798e-07 },
    { 1.928057685417320e-05, 7.330854794236236e-05 } , { -9.311681429907155e-05, 1.445490422533053e-04 },
    { -2.804880093807091e-04, 1.423229211768234e-04 } , { -2.530971875744359e-04, 5.056353023142963e-05 },
    { -5.832220355828718e-06, -5.439778553226764e-05 } , { 1.436929006195354e-04, -8.582086471619614e-05 },
    { 3.284533033508494e-05, -4.562066551766120e-05 } , { 1.060303471800111e-03, 1.737529469084180e-03 },
    { 9.334655591286822e-03, 9.108589136042917e-03 } , { -3.889538623759440e-03, -8.331082732569132e-03 },
    { 1.437284545440374e-02, 2.173127992303941e-02 } , { -1.543149543774123e-02, -3.257539117881839e-02 },
    { 3.010436130735872e-02, 5.988861712209756e-02 } , { -4.129536991888487e-02, -1.018984593941769e-01 },
    { 1.726910580040970e-01, 3.218113356492108e-01 } , { 1.082501692805713e+00, 1.002349453380232e+00 },
    { 9.233217607826631e-01, 5.969645247821571e-01 } , { 5.200854412965737e-01, 4.156823096384311e-01 },
    { 4.226170467843104e-01, 2.868650052342631e-01 } , { 6.026808328786841e-01, 4.485444261063845e-01 },
    { 9.876010570861596e-01, 7.128127891923534e-01 } , { 1.206807695195495e+00, 8.786772534206233e-01 },
    { 1.117496704298497e+00, 8.131386978426469e-01 } , { 7.719301436452801e-01, 5.607814245165342e-01 },
    { 4.627978450362391e-01, 3.361343414637152e-01 } , { 4.453889175672469e-01, 3.235498090483362e-01 },
    { 7.340651163551428e-01, 5.334097141035692e-01 } , { 1.090956666723801e+00, 7.927351876615877e-01 },
    { 1.221873843180764e+00, 8.877486582343111e-01 } , { 1.018766764144304e+00, 7.400892128919138e-01 },
    { 6.489750990261092e-01, 4.714509959465011e-01 } , { 4.174162674844585e-01, 3.033010359740317e-01 },
  };

  const index_t filter_len = static_cast<index_t>(filter.size());
  const index_t signal_len = static_cast<index_t>(input.size());
  const index_t num_channels = 10;

  auto a = make_tensor<TestType>({signal_len});
  auto f = make_tensor<TestType>({filter_len});
  const index_t b_elem_per_channel = signal_len / num_channels;
  auto b = make_tensor<ComplexType>({ b_elem_per_channel, num_channels });

  cudaMemcpyAsync(a.Data(), input.data(), signal_len * sizeof(TestType), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(f.Data(), filter.data(), filter_len * sizeof(TestType), cudaMemcpyHostToDevice, stream);

  this->exec.sync();

  const index_t decimation_factor = num_channels;
  (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);

  this->exec.sync();

  for (auto chan = 0; chan < num_channels; chan++) {
    for (auto k = 0; k < b_elem_per_channel; k++) {
      ComplexType gold { output[chan*b_elem_per_channel+k] };
      ComplexType test { b(k,chan) };
      ASSERT_NEAR(test.real(), gold.real(), this->thresh);
      ASSERT_NEAR(test.imag(), gold.imag(), this->thresh);
    }
  }

  MATX_EXIT_HANDLER();
}

// Oversampled channelizer test based on Harris 2003 receiver_40z.m.
// M=40, D=28, 600-tap filter designed with remez. Golden input and output
// are from the reference implementation. This test validates the oversampled
// phase rotation convention.
TYPED_TEST(ChannelizePolyTestDoubleType, Harris2003Oversampled)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = cuda::std::complex<TestType>;

  const index_t input_len = 5600;
  const index_t M = 40;
  const index_t D = 28;
  const index_t num_output = (input_len + D - 1) / D;

  this->pb->template InitAndRunTVGenerator<ComplexType>(
    "00_transforms", "harris2003_oversampled_operators", "channelize",
    {input_len});

  auto a = make_tensor<ComplexType>({input_len});
  auto f = make_tensor<TestType>({600});
  auto b = make_tensor<ComplexType>({num_output, M});

  this->pb->NumpyToTensorView(a, "a");
  this->pb->NumpyToTensorView(f, "filter");
  (b = channelize_poly(a, f, M, D)).run(this->exec);

  this->exec.sync();
  MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_golden", this->thresh);

  MATX_EXIT_HANDLER();
}

// Oversampled identity filter test: validates the causal commutator behavior.
// With a single-tap identity filter (E[r,0] = 1 for all r), the filtering step
// simply selects one input sample per branch. The causal commutator determines
// which sample each branch sees at each output time:
//   - Sample k goes to branch (M-1 - k%M)
//   - At output time n, only samples x[0..n*D+D-1] have arrived
//   - Branch r's newest sample: largest k <= n*D+D-1 where k%M == M-1-r
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, OversampledIdentityFilter)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using InnerType = typename test_types::inner_type<TestType>::type;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  struct {
    index_t a_len;
    index_t num_channels;
    index_t decimation_factor;
  } test_cases[] = {
    { 20, 4, 2 },   // 2x oversampled, M=4
    { 20, 4, 1 },   // 4x oversampled, M=4
    { 30, 10, 3 },  // rational oversample, M=10 D=3
    { 20, 4, 3 },   // rational oversample, M=4 D=3
    { 20, 2, 1 },   // 2x oversampled, M=2
    {  2, 4, 4 },   // maximally decimated, a_len < M
    {  3, 4, 4 },   // maximally decimated, a_len < M
    {  1, 4, 2 },   // oversampled, a_len < M
    {  3, 4, 2 },   // oversampled, a_len < M
    {  2, 6, 3 },   // oversampled rational, a_len < M
  };

  for (size_t tc = 0; tc < sizeof(test_cases)/sizeof(test_cases[0]); tc++) {
    const index_t a_len = test_cases[tc].a_len;
    const index_t M = test_cases[tc].num_channels;
    const index_t D = test_cases[tc].decimation_factor;
    const index_t f_len = M;  // identity filter: one tap per phase
    const index_t num_output = (a_len + D - 1) / D;

    // Use the pybind generator only for random input data and not for the expected output
    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize_oversampled",
      {a_len, f_len, M, D});

    auto a = make_tensor<TestType>({a_len});
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>({num_output, M});

    this->pb->NumpyToTensorView(a, "a");

    // Identity filter: h = [1, 1, ..., 1] of length M
    // Polyphase decomposition gives E[r, 0] = 1 for all r (single tap per phase)
    for (index_t i = 0; i < M; i++) { f(i) = static_cast<TestType>(1.0); }

    this->exec.sync();

    (b = channelize_poly(a, f, M, D)).run(this->exec);

    this->exec.sync();

    // Compute expected output using the causal commutator model.
    // With identity filter, g_r[n] = x[newest_r] if branch r has a sample, else 0.
    // Then Y[n, :] = M * IFFT(g[n, :])
    for (index_t n = 0; n < num_output; n++) {
      const index_t last_arrived = n * D + D - 1;

      // Compute the IDFT (with positive exponential) of the
      // causal filtered values. This is M * IFFT.
      for (index_t chan = 0; chan < M; chan++) {
        ComplexType accum { 0 };
        for (index_t r = 0; r < M; r++) {
          // Branch remap for Harris convention input mapping (D < M only)
          const index_t r_remapped = (D < M) ? ((r + M - D) % M) : r;
          const index_t s = M - 1 - r_remapped;  // remapped for input access

          // Causal commutator: find newest sample for branch r
          TestType sample_val = static_cast<TestType>(0.0);
          if (last_arrived >= s) {
            const index_t newest = last_arrived - ((last_arrived - s) % M);
            if (newest < a_len) {
              sample_val = a(newest);
            }
          }

          // IDFT with positive exponential (Harris convention)
          const double arg = 2.0 * M_PI * static_cast<double>(r) * static_cast<double>(chan) / static_cast<double>(M);
          double sinx, cosx;
          sincos(arg, &sinx, &cosx);
          ComplexType twiddle { static_cast<InnerType>(cosx), static_cast<InnerType>(sinx) };
          accum += sample_val * twiddle;
        }

        ComplexType bval { b(n, chan) };
        ASSERT_NEAR(accum.real(), bval.real(), this->thresh)
          << "mismatch at n=" << n << " chan=" << chan
          << " M=" << M << " D=" << D << " a_len=" << a_len;
        ASSERT_NEAR(accum.imag(), bval.imag(), this->thresh)
          << "mismatch at n=" << n << " chan=" << chan
          << " M=" << M << " D=" << D << " a_len=" << a_len;
      }
    }
  }

  MATX_EXIT_HANDLER();
}

// Oversampled channelizer tests: integer oversampling (D divides M evenly)
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, OversampledInteger)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  struct {
    index_t a_len;
    index_t f_len;
    index_t num_channels;
    index_t decimation_factor;
  } test_cases[] = {
    // 2x oversampling (D = M/2)
    { 2500, 170, 10, 5 },
    { 2500, 187, 10, 5 },
    { 1800, 120, 8, 4 },
    { 37193, 41*8+4, 8, 4 },
    // Fused radix/power-of-two paths with partial filter rows.
    { 10003, 17*20+7, 20, 10 },
    { 10003, 17*40+7, 40, 20 },
    { 10003, 17*64+7, 64, 32 },
    { 10003, 17*80+7, 80, 40 },
    // 5x oversampling (D = M/5)
    { 2500, 170, 10, 2 },
    // Large channel count
    { 35000, 5*180, 180, 90 },
  };

  for (size_t i = 0; i < sizeof(test_cases)/sizeof(test_cases[0]); i++) {
    const index_t a_len = test_cases[i].a_len;
    const index_t f_len = test_cases[i].f_len;
    const index_t num_channels = test_cases[i].num_channels;
    const index_t decimation_factor = test_cases[i].decimation_factor;
    const index_t b_len_per_channel = (a_len + decimation_factor - 1) / decimation_factor;
    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize_oversampled",
      {a_len, f_len, num_channels, decimation_factor});

    auto a = make_tensor<TestType>({a_len});
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>({b_len_per_channel, num_channels});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");
    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);

    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);
  }

  MATX_EXIT_HANDLER();
}

// Oversampled channelizer tests: rational oversampling (D does not divide M evenly)
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, OversampledRational)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  struct {
    index_t a_len;
    index_t f_len;
    index_t num_channels;
    index_t decimation_factor;
  } test_cases[] = {
    // M=10, D=3 (rational 10/3 oversampling)
    { 2500, 170, 10, 3 },
    { 2500, 187, 10, 3 },
    // M=10, D=7
    { 2500, 170, 10, 7 },
    // M=9, D=4
    { 1800, 120, 9, 4 },
    // M=8, D=3
    { 37193, 41*8+4, 8, 3 },
    // M=11, D=4
    { 2500, 187, 11, 4 },
    // Large channel count, rational
    { 35000, 5*181+17, 181, 60 },
    // Fused radix/power-of-two rational-oversampling paths.
    { 10003, 17*20+7, 20, 7 },
    { 10003, 17*40+7, 40, 32 },
    { 10003, 17*64+7, 64, 27 },
    { 10003, 17*80+7, 80, 33 },
  };

  for (size_t i = 0; i < sizeof(test_cases)/sizeof(test_cases[0]); i++) {
    const index_t a_len = test_cases[i].a_len;
    const index_t f_len = test_cases[i].f_len;
    const index_t num_channels = test_cases[i].num_channels;
    const index_t decimation_factor = test_cases[i].decimation_factor;
    const index_t b_len_per_channel = (a_len + decimation_factor - 1) / decimation_factor;
    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize_oversampled",
      {a_len, f_len, num_channels, decimation_factor});

    auto a = make_tensor<TestType>({a_len});
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>({b_len_per_channel, num_channels});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");
    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);

    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);
  }

  MATX_EXIT_HANDLER();
}

// Oversampled channelizer with batched inputs
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, OversampledBatched)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  constexpr int BATCH_DIMS = 2;
  (void)BATCH_DIMS;
  struct {
    index_t a_len;
    index_t f_len;
    index_t num_channels;
    index_t decimation_factor;
    cuda::std::array<index_t, BATCH_DIMS> batch_dims;
  } test_cases[] = {
    // Integer oversampling, batched
    { 2500, 170, 10, 5, { 2, 3 } },
    // Rational oversampling, batched
    { 2500, 170, 10, 3, { 2, 3 } },
    { 37193, 41*8+4, 8, 3, { 3, 1 } },
  };

  for (size_t i = 0; i < sizeof(test_cases)/sizeof(test_cases[0]); i++) {
    const index_t a_len = test_cases[i].a_len;
    const index_t f_len = test_cases[i].f_len;
    const index_t num_channels = test_cases[i].num_channels;
    const index_t decimation_factor = test_cases[i].decimation_factor;
    const index_t b_len_per_channel = (a_len + decimation_factor - 1) / decimation_factor;
    std::vector<index_t> sizes = { a_len, f_len, num_channels, decimation_factor };
    sizes.insert(sizes.end(), test_cases[i].batch_dims.begin(), test_cases[i].batch_dims.end());
    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize_oversampled", sizes);
    const cuda::std::array<index_t, BATCH_DIMS+1> a_dims = {
      test_cases[i].batch_dims[0], test_cases[i].batch_dims[1], a_len
    };
    const cuda::std::array<index_t, BATCH_DIMS+2> b_dims = {
      test_cases[i].batch_dims[0], test_cases[i].batch_dims[1], b_len_per_channel, num_channels
    };
    auto a = make_tensor<TestType>(a_dims);
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>(b_dims);

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");
    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);

    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);
  }

  MATX_EXIT_HANDLER();
}

// SmemTiled kernel tests: maximally decimated with M > 256 (forces SmemTiled
// because the existing _Smem kernel requires M <= 256)
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, SmemTiledMaximallyDecimated)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  struct {
    index_t a_len;
    index_t f_len;
    index_t num_channels;
  } test_cases[] = {
    // M=512, P=10 — exercises MaximallyDecimated SmemTiled with multiple channel tiles
    { 256000, 10*512, 512 },
    // M=512, unaligned filter (not a multiple of M)
    { 256000, 10*512+37, 512 },
    // M=1024, P=4 — large channel count, small P
    { 102400, 4*1024, 1024 },
    // M=512, P=64 — exercises the grouped long-filter path and CTILE=32
    { 128000, 64*512, 512 },
    // M=512, P=192 — exercises the CTILE=32 path when it fits and the
    // established generic fallback for wider element types
    { 131072, 192*512, 512 },
  };

  for (size_t i = 0; i < sizeof(test_cases)/sizeof(test_cases[0]); i++) {
    const index_t a_len = test_cases[i].a_len;
    const index_t f_len = test_cases[i].f_len;
    const index_t num_channels = test_cases[i].num_channels;
    const index_t decimation_factor = num_channels;
    const index_t b_len_per_channel = (a_len + num_channels - 1) / num_channels;
    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize", {a_len, f_len, num_channels, num_channels});

    auto a = make_tensor<TestType>({a_len});
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>({b_len_per_channel, num_channels});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");
    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);

    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);
  }

  MATX_EXIT_HANDLER();
}

// SmemTiled kernel tests: large-M oversampled cases that exercise multi-tile
// channel tiling in the oversampled path
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, SmemTiledOversampledLargeM)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  struct {
    index_t a_len;
    index_t f_len;
    index_t num_channels;
    index_t decimation_factor;
  } test_cases[] = {
    // M=1024, D=512, 2x integer oversampling, K=2
    { 256000, 8*1024, 1024, 512 },
    // M=512, D=256, 2x integer oversampling, K=2
    { 128000, 10*512, 512, 256 },
    // M=512, D=256, unaligned filter
    { 128000, 10*512+19, 512, 256 },
  };

  for (size_t i = 0; i < sizeof(test_cases)/sizeof(test_cases[0]); i++) {
    const index_t a_len = test_cases[i].a_len;
    const index_t f_len = test_cases[i].f_len;
    const index_t num_channels = test_cases[i].num_channels;
    const index_t decimation_factor = test_cases[i].decimation_factor;
    const index_t b_len_per_channel = (a_len + decimation_factor - 1) / decimation_factor;
    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize_oversampled",
      {a_len, f_len, num_channels, decimation_factor});

    auto a = make_tensor<TestType>({a_len});
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>({b_len_per_channel, num_channels});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");
    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);

    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);
  }

  MATX_EXIT_HANDLER();
}

// SmemTiled kernel tests: rational oversampling with large K (many distinct
// filter phases) to stress the K-phase filter storage
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, SmemTiledOversampledLargeK)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  struct {
    index_t a_len;
    index_t f_len;
    index_t num_channels;
    index_t decimation_factor;
  } test_cases[] = {
    // M=128, D=97, K=128 (gcd=1, all phases distinct)
    { 25600, 5*128, 128, 97 },
    // M=64, D=37, K=64 (gcd=1)
    { 12800, 8*64, 64, 37 },
    // M=100, D=30, K=10 (gcd=10), moderate K
    { 20000, 7*100, 100, 30 },
  };

  for (size_t i = 0; i < sizeof(test_cases)/sizeof(test_cases[0]); i++) {
    const index_t a_len = test_cases[i].a_len;
    const index_t f_len = test_cases[i].f_len;
    const index_t num_channels = test_cases[i].num_channels;
    const index_t decimation_factor = test_cases[i].decimation_factor;
    const index_t b_len_per_channel = (a_len + decimation_factor - 1) / decimation_factor;
    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize_oversampled",
      {a_len, f_len, num_channels, decimation_factor});

    auto a = make_tensor<TestType>({a_len});
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>({b_len_per_channel, num_channels});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");
    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);

    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);
  }

  MATX_EXIT_HANDLER();
}

// SmemTiled oversampled with FilterInSmem=true. Oversampled tiles cache only the
// Full filter layout, and only when its M * P taps fit in
// SmemTiledOversampledFilterBytes (4 KiB), so these cases keep M * P <= 256.
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, SmemTiledOversampledFilterInSmem)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  struct {
    index_t a_len;
    index_t f_len;
    index_t num_channels;
    index_t decimation_factor;
  } test_cases[] = {
    // M=24, D=12, K=2, P=4 with a partial final polyphase row
    { 10007, 4*24-5, 24, 12 },
    // M=36, D=18, K=2, P=3
    { 10007, 3*36, 36, 18 },
    // M=48, D=36, K=4, P=2 (rational oversampling)
    { 10007, 2*48, 48, 36 },
    // M=48, D=24, K=2, P=4: a 3 KiB complex<double> filter, above the former 2 KiB limit
    { 10007, 4*48, 48, 24 },
  };

  for (size_t i = 0; i < sizeof(test_cases)/sizeof(test_cases[0]); i++) {
    const index_t a_len = test_cases[i].a_len;
    const index_t f_len = test_cases[i].f_len;
    const index_t num_channels = test_cases[i].num_channels;
    const index_t decimation_factor = test_cases[i].decimation_factor;
    const index_t b_len_per_channel = (a_len + decimation_factor - 1) / decimation_factor;
    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize_oversampled",
      {a_len, f_len, num_channels, decimation_factor});

    auto a = make_tensor<TestType>({a_len});
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>({b_len_per_channel, num_channels});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");
    // Fail if dispatch changes stop these cases from caching the filter.
    using Accum = typename inner_op_type_t<ComplexType>::type;
    const auto plan = detail::cpoly::SelectPlan<decltype(b), decltype(a), decltype(f), Accum>(
        b, a, f, num_channels, decimation_factor);
    ASSERT_EQ(plan.backend, detail::cpoly::Backend::Tiled);
    ASSERT_EQ(plan.tiled.filter_layout, detail::cpoly::SmemTiledFilterLayout::Full);
    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);

    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);
  }

  MATX_EXIT_HANDLER();
}

// Complex filter tests to exercise the complex×complex channelize_cmac path.
// Previous tests all use real filters.
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, ComplexFilter)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  struct {
    index_t a_len;
    index_t f_len;
    index_t num_channels;
    index_t decimation_factor;
  } test_cases[] = {
    // Complex filter, D==M, specialized two-point DFT
    { 1800, 120, 2, 2 },
    // Complex filter, D==M, small M (fused FIR and DFT)
    { 1800, 120, 4, 4 },
    // Complex filter, D==M, medium M (_Smem path)
    { 2500, 170, 10, 10 },
    // Complex filter, D==M, large M (SmemTiled path)
    { 128000, 10*512, 512, 512 },
    // Complex filter, oversampled (SmemTiled oversampled path)
    { 2500, 170, 10, 5 },
    // Complex filter, oversampled, large M
    { 128000, 10*512, 512, 256 },
  };

  for (size_t i = 0; i < sizeof(test_cases)/sizeof(test_cases[0]); i++) {
    const index_t a_len = test_cases[i].a_len;
    const index_t f_len = test_cases[i].f_len;
    const index_t num_channels = test_cases[i].num_channels;
    const index_t decimation_factor = test_cases[i].decimation_factor;
    const index_t b_len_per_channel = (a_len + decimation_factor - 1) / decimation_factor;

    // Use complex input AND complex filter
    this->pb->template InitAndRunTVGenerator<ComplexType>(
      "00_transforms", "channelize_poly_operators", "channelize_oversampled",
      {a_len, f_len, num_channels, decimation_factor});

    auto a = make_tensor<ComplexType>({a_len});
    auto f = make_tensor<ComplexType>({f_len});
    auto b = make_tensor<ComplexType>({b_len_per_channel, num_channels});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");
    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);

    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);
  }

  MATX_EXIT_HANDLER();
}

// Oversampled with very large P so SmemTiled input buffer exceeds 48KB,
// falling back to the generic ChannelizePoly1D (MaximallyDecimated=false) path.
// For complex<float> input: (P+3) * 64 * 8 > 49152 → P > 93.
TYPED_TEST(ChannelizePolyTestNonHalfFloatTypes, GenericOversampledFallback)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ComplexType = typename test_types::complex_type<TestType>::type;

  struct {
    index_t a_len;
    index_t f_len;
    index_t num_channels;
    index_t decimation_factor;
  } test_cases[] = {
    // M=8, D=4, P=100: input_smem = 103*64*8 = 52736 > 49152 for complex<float>
    { 8000, 100*8, 8, 4 },
    // M=10, D=5, P=200: clearly exceeds 48KB for any type
    { 20000, 200*10, 10, 5 },
  };

  for (size_t i = 0; i < sizeof(test_cases)/sizeof(test_cases[0]); i++) {
    const index_t a_len = test_cases[i].a_len;
    const index_t f_len = test_cases[i].f_len;
    const index_t num_channels = test_cases[i].num_channels;
    const index_t decimation_factor = test_cases[i].decimation_factor;
    const index_t b_len_per_channel = (a_len + decimation_factor - 1) / decimation_factor;
    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "channelize_poly_operators", "channelize_oversampled",
      {a_len, f_len, num_channels, decimation_factor});

    auto a = make_tensor<TestType>({a_len});
    auto f = make_tensor<TestType>({f_len});
    auto b = make_tensor<ComplexType>({b_len_per_channel, num_channels});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(f, "filter_random");
    (b = channelize_poly(a, f, num_channels, decimation_factor)).run(this->exec);

    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, b, "b_random", this->thresh);
  }

  MATX_EXIT_HANDLER();
}


// ===========================================================================
// Output-element window (out_elem_offset): computing rows
// [offset, offset+count) of the per-channel output-element (time) dimension
// must match the corresponding rows of a full one-shot channelize_poly. This
// windowed path underpins the streaming channelizer (StreamingChannelize.cu).
// ===========================================================================

namespace cpoly_window_test {

// Run one windowed-vs-full comparison. InT is the input sample type (real ->
// R2C path, complex -> C2C path); the filter is real. ExplicitFused launches
// the fused window regardless of the device's performance heuristics.
template <typename InT, bool ExplicitFused = false>
void run_case(cudaExecutor &exec, index_t N, index_t M, index_t D, index_t L,
              index_t offset, index_t count)
{
  using OutT = cuda::std::complex<float>;
  using FiltT = float;

  const index_t T = (N + D - 1) / D; // full number of output elements per channel
  if (offset < 0 || count <= 0 || offset + count > T) {
    return; // skip degenerate windows
  }

  auto h = make_tensor<FiltT>({L});
  for (index_t k = 0; k < L; ++k) {
    h(k) = std::cos(0.11f * static_cast<float>(k)) *
           std::exp(-0.004f * static_cast<float>(k));
  }

  auto in = make_tensor<InT>({N});
  for (index_t n = 0; n < N; ++n) {
    const float t = static_cast<float>(n);
    if constexpr (is_complex_v<InT>) {
      in(n) = InT{std::sin(0.05f * t) + 0.3f * std::sin(0.17f * t),
                  std::cos(0.03f * t) - 0.2f * std::sin(0.23f * t)};
    } else {
      in(n) = std::sin(0.05f * t) + 0.3f * std::sin(0.17f * t) + 1e-4f * t;
    }
  }

  // Full one-shot reference (uses whichever kernel the heuristics pick).
  auto out_full = make_tensor<OutT>({T, M});
  (out_full = channelize_poly(in, h, M, D)).run(exec);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  // Windowed compute of only rows [offset, offset+count).
  auto out_win = make_tensor<OutT>({count, M});
  if constexpr (ExplicitFused) {
    using OutOp = decltype(out_win);
    ASSERT_TRUE((detail::cpoly::FusedRadixFeasible<OutOp, decltype(in), decltype(h), float>(
        out_win, in, h, M, D)));
    detail::cpoly::RunFusedRadix<OutOp, decltype(in), decltype(h), float>(
        out_win, in, h, M, D, exec.getStream(), offset);
  } else {
    channelize_poly_impl<decltype(out_win), decltype(in), decltype(h), float>(
        out_win, in, h, M, D, exec.getStream(), offset);
  }
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(exec.getStream()), cudaSuccess);

  float max_abs = 0.0f, max_err = 0.0f;
  for (index_t t = 0; t < count; ++t) {
    for (index_t c = 0; c < M; ++c) {
      const OutT ref = out_full(offset + t, c);
      const OutT got = out_win(t, c);
      max_abs = std::max(max_abs, cuda::std::abs(ref));
      max_err = std::max(max_err, cuda::std::abs(got - ref));
    }
  }
  const bool ok = max_err < 1e-3f * (1.0f + max_abs);
  EXPECT_TRUE(ok) << "M=" << M << " D=" << D << " L=" << L << " offset=" << offset
                  << " count=" << count << " max_err=" << max_err
                  << " max_abs=" << max_abs;
}

template <typename InT>
void sweep(cudaExecutor &exec)
{
  struct Cfg { index_t M, D; };
  const index_t N = 4096;
  for (Cfg c : {Cfg{4, 4}, Cfg{5, 5}, Cfg{6, 6}, Cfg{8, 8},
                                                    // maximally decimated
                Cfg{8, 4}, Cfg{8, 2},           // integer oversampled
                Cfg{6, 4}, Cfg{8, 6}, Cfg{9, 6}}) { // rational oversampled
    const index_t L = 4 * c.M;                  // P = 4 taps/branch
    const index_t T = (N + c.D - 1) / c.D;
    // Windows: interior starts, an lcm-aligned start, a middle window, and the
    // trailing edge (last element, which includes the N%D right-edge padding).
    const index_t g = std::gcd(c.M, c.D);
    const index_t lcm = c.M / g * c.D;
    for (index_t offset : {index_t(1), index_t(7), c.D, c.M, lcm, T / 3, T / 2, T - 1}) {
      const index_t count = T - offset;         // emit everything from offset on
      run_case<InT>(exec, N, c.M, c.D, L, offset, count);
    }
    // A bounded middle window as well.
    run_case<InT>(exec, N, c.M, c.D, L, T / 3, T / 4);
  }

  // Small oversampled channelizers must preserve phase at arbitrary window
  // offsets, including partial filter rows and partially populated end rows.
  for (index_t channels : {3, 4, 5, 6}) {
    constexpr index_t input_len = 1031;
    const index_t filter_len = 13 * channels - 1;
    for (index_t decimation = 1; decimation < channels; decimation++) {
      const index_t rows = (input_len + decimation - 1) / decimation;
      run_case<InT>(exec, input_len, channels, decimation, filter_len, 3, 67);
      run_case<InT>(exec, input_len, channels, decimation, filter_len, rows - 17, 17);
    }
    // A longer bounded window also exercises repeated work within a CTA.
    run_case<InT>(exec, 131075, channels, 1, filter_len, 3, 65539);
  }

  // Critical direct FIRs must preserve causal and trailing bounds in windows.
  for (index_t channels : {5, 6}) {
    constexpr index_t input_len = 1031;
    const index_t rows = (input_len + channels - 1) / channels;
    for (index_t tail : {0, 1}) {
      const index_t filter_len = 13 * channels - tail;
      for (index_t offset : {index_t{1}, index_t{7}, rows - 1}) {
        run_case<InT>(exec, input_len, channels, channels, filter_len,
                      offset, std::min(index_t{67}, rows - offset));
      }
    }
  }
}

// Target CUDA dispatch paths with out_elem_offset > 0. P is the number of
// prototype-filter taps per channel. With the float filter used here, the
// dispatcher in transforms/channelize_poly.h selects (real / complex input):
//   M=2,   D=1,     P=64:  fused two-channel oversampled leaf
//   M=40,  D=20/32, P=17:  fused
//   M=12,  D=12,    P=8:   Smem
//   M=64,  D=32,    P=8:   fused / SmemTiled 32x4, Full filter layout
//   M=256, D=128,   P=8:   SmemTiled 32x4, Global filter layout
//   M=64,  D=32,    P=20:  fused / SmemTiled 32x4, Global filter layout
//   M=64,  D=64,    P=192: SmemTiled 32x16, Global filter layout / Generic
//   M=64,  D=48,    P=192: SmemTiled 32x4, Global filter layout / Generic
// ExplicitPlansMatchHost covers every backend and filter layout at a nonzero
// offset regardless of these heuristics.
template <typename InT>
void large_dispatch_sweep(cudaExecutor &exec)
{
  struct Cfg { index_t M, D, P; };
  const index_t N = 2051; // partial trailing block for every D below
  for (Cfg c : {Cfg{2, 1, 64}, Cfg{40, 20, 17}, Cfg{40, 32, 17},
                Cfg{12, 12, 8},
                Cfg{64, 32, 8}, Cfg{256, 128, 8},
                Cfg{64, 32, 20}, Cfg{64, 64, 192}, Cfg{64, 48, 192}}) {
    const index_t L = c.P * c.M - 1; // partial final polyphase row
    const index_t T = (N + c.D - 1) / c.D;
    const index_t offset = 3;
    run_case<InT>(exec, N, c.M, c.D, L, offset,
                  std::min(index_t(19), T - offset));
    run_case<InT>(exec, N, c.M, c.D, L, T - 1, 1);
  }

  // A long Smem window has enough rows for the launch to use 16-row groups.
  run_case<InT>(exec, 12 * 8192 + 5, 12, 12, 8 * 12 - 1, 3, 4099);

  // Explicit fused M=40 windows cover critical sampling, oversampling, and a
  // partial trailing row.
  for (index_t D : {20, 32, 40}) {
    const index_t T = (N + D - 1) / D;
    run_case<InT, true>(exec, N, 40, D, 17 * 40 - 1, 3, 19);
    run_case<InT, true>(exec, N, 40, D, 17 * 40 - 1, T - 1, 1);
  }

  // Long, offset windows cover repeated ring reloads and a partial final tile.
  // P=1 has no halo; P=13 also wraps within the filtered sample history.
  for (index_t P : {1, 13}) {
    run_case<InT, true>(exec, 600003, 32, 32, P * 32 - 1, 7, 17003);
    run_case<InT, true>(exec, 600003, 40, 40, P * 40 - 1, 7, 14003);
  }

  // Nonconstant input, nonzero offsets, and enough rows for grouped
  // CTILE=32/NOUT=16 reloads. Both windows end with a partial output group;
  // the second also includes the input's partially populated final row.
  constexpr index_t grouped_N = 1056 * 512 + 3;
  constexpr index_t grouped_count = 1051;
  constexpr index_t grouped_T = (grouped_N + 511) / 512;
  for (index_t offset : {index_t{3}, grouped_T - grouped_count}) {
    run_case<InT>(exec, grouped_N, 512, 512, 64 * 512 - 1, offset, grouped_count);
  }
}

} // namespace cpoly_window_test

TEST(ChannelizePoly, OutputElemWindowRealInput)
{
  cudaExecutor exec{};
  cpoly_window_test::sweep<float>(exec);
  cpoly_window_test::large_dispatch_sweep<float>(exec);
}

TEST(ChannelizePoly, OutputElemWindowComplexInput)
{
  cudaExecutor exec{};
  cpoly_window_test::sweep<cuda::std::complex<float>>(exec);
  cpoly_window_test::large_dispatch_sweep<cuda::std::complex<float>>(exec);
}

TEST(ChannelizePoly, OutputElemWindowLongSignalsAndFilters)
{
  MATX_ENTER_HANDLER();
  using Complex = cuda::std::complex<double>;
  cudaExecutor cuda_exec{};
  SingleThreadedHostExecutor host_exec{};
  struct Config { index_t channels, taps, input_len, count; };
  const Config cases[] = {
    // Practical filters with long windows and incomplete final groups.
    {512, 13, 553987, 1079},
    {256, 21, 553987, 2103},
    // Input tiles fit in 48 KiB, but caching the filter would exceed it.
    {32, 80, 131075, 4097},
    {64, 80, 262147, 4097},
    // A trailing window close to the signed 32-bit sample-index limit.
    {512, 64, std::numeric_limits<int32_t>::max() - 512, 1079},
    // Fused staging includes padded rows beyond the valid sample range.
    {2, 13, std::numeric_limits<int32_t>::max() - 10, 67},
    {3, 13, std::numeric_limits<int32_t>::max() - 10, 67},
    {4, 13, std::numeric_limits<int32_t>::max() - 10, 67},
    {5, 13, std::numeric_limits<int32_t>::max() - 10, 67},
    {6, 13, std::numeric_limits<int32_t>::max() - 10, 67},
  };
  for (const auto &tc : cases) {
    SCOPED_TRACE(::testing::Message()
        << "M=" << tc.channels << " P=" << tc.taps << " N=" << tc.input_len);
    const index_t total_rows = (tc.input_len + tc.channels - 1) / tc.channels;
    const index_t offset = total_rows - tc.count;
    // Coprime periods expose sample/row shifts without a huge allocation.
    auto indices = range<0>({tc.input_len}, index_t{0}, index_t{1});
    auto input = as_complex_double(
        (as_double(indices % 1009) - 504.0) / 512.0, (as_double(indices % 1013) - 506.0) / 512.0);
    auto filter = make_tensor<float>({tc.taps * tc.channels - 1});
    for (index_t k = 0; k < filter.Size(0); k++) {
      filter(k) = static_cast<float>((k % 13) - 6) / 64.0f;
    }
    auto output = make_tensor<Complex>({tc.count, tc.channels});
    channelize_poly_impl<decltype(output), decltype(input), decltype(filter),
        double>(output, input, filter, tc.channels, tc.channels,
                cuda_exec.getStream(), offset);
    MATX_CUDA_CHECK_LAST_ERROR();
    cuda_exec.sync();

    // Check beginning, interior, and trailing rows against the host FIR/DFT.
    auto reference = make_tensor<Complex>({1, tc.channels});
    for (index_t row : {index_t{0}, tc.count / 2, tc.count - 17, tc.count - 1}) {
      channelize_poly_impl<decltype(reference), decltype(input),
          decltype(filter), double>(reference, input, filter,
              tc.channels, tc.channels, host_exec, offset + row);
      for (index_t c = 0; c < tc.channels; c++) {
        const auto expected = reference(0, c);
        const double tolerance = 1e-10 * (1.0 + cuda::std::abs(expected));
        EXPECT_NEAR(output(row, c).real(), expected.real(), tolerance);
        EXPECT_NEAR(output(row, c).imag(), expected.imag(), tolerance);
      }
    }
  }
  MATX_EXIT_HANDLER();
}

// The tiled kernel uses 32-bit indices only when every input index it forms fits.
// An oversampled ring loads through the end of the input row holding the
// window's newest sample, which can pass INT32_MAX even when input_len + M does
// not.
TEST(ChannelizePoly, TiledIndexWidthNearInt32Limit)
{
  MATX_ENTER_HANDLER();
  namespace cp = detail::cpoly;
  using Complex = cuda::std::complex<double>;
  constexpr index_t max_index = std::numeric_limits<int32_t>::max();
  constexpr index_t channels = 1022;
  constexpr index_t decimation = 1016;
  // The newest input row ends 1006 samples past INT32_MAX.
  constexpr index_t input_len = 2147482625;
  constexpr index_t total_rows = (input_len + decimation - 1) / decimation;
  static_assert(input_len + channels <= max_index);
  EXPECT_FALSE(cp::SmemTiledFitsInt32(input_len, channels, decimation, total_rows));
  // Critical sampling at the limit keeps 32-bit indices.
  constexpr index_t critical_len = max_index - 512;
  EXPECT_TRUE(cp::SmemTiledFitsInt32(critical_len, 512, 512, (critical_len + 511) / 512));

  // A trailing window through the tiled kernel matches the host FIR/DFT.
  cudaExecutor cuda_exec{};
  SingleThreadedHostExecutor host_exec{};
  auto indices = range<0>({input_len}, index_t{0}, index_t{1});
  auto input = as_complex_double(
      (as_double(indices % 1009) - 504.0) / 512.0, (as_double(indices % 1013) - 506.0) / 512.0);
  auto filter = make_tensor<float>({4 * channels - 1});
  for (index_t k = 0; k < filter.Size(0); k++) {
    filter(k) = static_cast<float>((k % 13) - 6) / 64.0f;
  }
  constexpr index_t count = 67;
  constexpr index_t offset = total_rows - count;
  auto output = make_tensor<Complex>({count, channels});
  const auto plan = cp::SelectPlan<decltype(output), decltype(input), decltype(filter), double>(
      output, input, filter, channels, decimation);
  ASSERT_EQ(plan.backend, cp::Backend::Tiled);
  channelize_poly_impl<decltype(output), decltype(input), decltype(filter), double>(
      output, input, filter, channels, decimation, cuda_exec.getStream(), offset);
  MATX_CUDA_CHECK_LAST_ERROR();
  cuda_exec.sync();

  auto reference = make_tensor<Complex>({1, channels});
  for (index_t row : {index_t{0}, count / 2, count - 1}) {
    channelize_poly_impl<decltype(reference), decltype(input), decltype(filter), double>(
        reference, input, filter, channels, decimation, host_exec, offset + row);
    for (index_t c = 0; c < channels; c++) {
      const auto expected = reference(0, c);
      const double tolerance = 1e-10 * (1.0 + cuda::std::abs(expected));
      EXPECT_NEAR(output(row, c).real(), expected.real(), tolerance) << "row=" << row;
      EXPECT_NEAR(output(row, c).imag(), expected.imag(), tolerance) << "row=" << row;
    }
  }
  MATX_EXIT_HANDLER();
}

// The CUDA filter kernels put the batch in grid.z, which allows at most 65535
// blocks, so a larger batch runs as several launches, each adding its first
// batch to blockIdx.z. Every backend must cover every batch: rows on both sides
// of the chunk boundary are compared against single-row results. The public
// operator also runs inside a larger expression, where an error could not be
// caught (PreRun is noexcept); with chunked launches there is none to raise.
TEST(ChannelizePoly, CudaBatchesBeyondOneLaunch)
{
  MATX_ENTER_HANDLER();
  namespace cp = detail::cpoly;
  cudaExecutor exec{};
  using CT = cuda::std::complex<float>;
  const index_t rows = cp::MaxCudaBatches + 7, n = 32;  // two launches
  const index_t check_rows[] = {0, cp::MaxCudaBatches - 1, cp::MaxCudaBatches, rows - 1};

  auto x_storage = make_tensor<float>({rows, n});
  for (index_t r = 0; r < rows; r++) {
    for (index_t i = 0; i < n; i++) {
      x_storage(r, i) = std::sin(0.01f * static_cast<float>((r % 97 + 1) * i)) +
                        0.001f * static_cast<float>(r % 13);
    }
  }
  detail::base_type_t<decltype(x_storage)> x = x_storage;

  struct Cfg { index_t M, D, L; };
  // Covers the fused small, M = 2 and radix bodies, the shared-memory and tiled
  // kernels, and the generic kernel.
  for (Cfg cfg : {Cfg{8, 8, 32}, Cfg{8, 4, 32}, Cfg{64, 32, 511}, Cfg{6, 6, 24},
                  Cfg{2, 1, 16}, Cfg{2, 2, 16}}) {
    SCOPED_TRACE(::testing::Message() << "M=" << cfg.M << " D=" << cfg.D << " L=" << cfg.L);
    const index_t M = cfg.M, D = cfg.D, T = (n + D - 1) / D;
    auto h = make_tensor<float>({cfg.L});
    for (index_t k = 0; k < cfg.L; k++) {
      h(k) = std::cos(0.1f * static_cast<float>(k)) / static_cast<float>(cfg.L);
    }

    // Single-row references.
    auto ref = make_tensor<CT>({4, T, M});
    for (int c = 0; c < 4; c++) {
      auto row = slice<1>(x_storage, {check_rows[c], 0}, {matxDropDim, matxEnd});
      auto ref_row = slice<2>(ref, {c, 0, 0}, {matxDropDim, matxEnd, matxEnd});
      (ref_row = channelize_poly(row, h, M, D)).run(exec);
    }
    exec.sync();
    auto expect_rows = [&](auto &&value_at, const char *what) {
      for (int c = 0; c < 4; c++) {
        for (index_t t = 0; t < T; t++) {
          for (index_t ch = 0; ch < M; ch++) {
            const CT expected = ref(c, t, ch);
            EXPECT_LT(cuda::std::abs(value_at(check_rows[c], t, ch) - expected),
                      2e-4f * (1.0f + cuda::std::abs(expected)))
                << what << ": row=" << check_rows[c] << " t=" << t << " c=" << ch;
          }
        }
      }
    };

    auto y_storage = make_tensor<CT>({rows, T, M});
    detail::base_type_t<decltype(y_storage)> y = y_storage;
    using OutOp = decltype(y);
    using InOp = decltype(x);
    using FilterOp = decltype(h);

    // Each backend that can run this configuration.
    std::vector<cp::Plan> plans(3);
    plans[0].backend = cp::Backend::Fused;
    plans[1].backend = cp::Backend::Smem;
    plans[2].backend = cp::Backend::Tiled;
    plans[2].tiled = cp::SmemTiledPlanWithLayout(y, x, h, D, cp::SmemTiledNout,
                                                 cp::SmemTiledFilterLayout::Full);
    plans.push_back(cp::Plan{});  // Generic
    int launched = 0;
    for (const auto &p : plans) {
      if (!cp::PlanIsLaunchable<OutOp, InOp, FilterOp, float>(p, y, x, h, M, D)) {
        continue;
      }
      SCOPED_TRACE(::testing::Message() << "backend=" << static_cast<int>(p.backend));
      launched++;
      (y_storage = CT{9, -9}).run(exec);
      cp::ExecutePlan<OutOp, InOp, FilterOp, float>(p, y, x, h, M, D, exec.getStream());
      MATX_CUDA_CHECK_LAST_ERROR();
      exec.sync();
      expect_rows([&](index_t r, index_t t, index_t ch) { return y_storage(r, t, ch); }, "plan");
    }
    EXPECT_GE(launched, 2);

    // Public operator, assigned directly and inside a larger expression.
    (y_storage = channelize_poly(x_storage, h, M, D)).run(exec);
    exec.sync();
    expect_rows([&](index_t r, index_t t, index_t ch) { return y_storage(r, t, ch); }, "direct");
    auto y_neg = make_tensor<CT>({rows, T, M});
    (y_neg = -channelize_poly(x_storage, h, M, D)).run(exec);
    exec.sync();
    expect_rows([&](index_t r, index_t t, index_t ch) { return -y_neg(r, t, ch); }, "nested");
  }
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  MATX_EXIT_HANDLER();
}

// The real-input path stages filtered data in the complex output viewed as
// twice as many reals with doubled strides, which doubles every offset. It does
// so only when every row starts at or after the first element and the doubled
// offsets fit offset_t; otherwise the channelizer allocates a temporary. With a
// 32-bit offset_t (MATX_BUILD_32_BIT_STRIDES), a 1.2e9-element batch stride
// does not fit once doubled. The views are never read, so their strides can
// exceed their allocation.
TEST(ChannelizePoly, RealScratchViewFitsOffsetRange)
{
  MATX_ENTER_HANDLER();
  using CT = cuda::std::complex<float>;
  auto store = make_tensor<CT>({64});
  const index_t shape[3] = {2, 4, 8};
  const offset_t dense[3] = {32, 8, 1};
  auto out_dense = make_tensor<CT>(store.Data(), shape, dense);
  EXPECT_TRUE(detail::cpoly::RealScratchViewFits(out_dense));

  const offset_t wide = 1200000000;  // fits int32; doubled, it does not
  const offset_t strided[3] = {wide, 8, 1};
  auto out_wide = make_tensor<CT>(store.Data(), shape, strided);
  EXPECT_EQ(detail::cpoly::RealScratchViewFits(out_wide),
            std::in_range<offset_t>(2LL * wide));

  // 64-bit strides in every build, so these views are the same everywhere.
  using WideStrides = tensor_desc_cr_ds_t<index_t, long long, 3>;
  // Reversed batches: the last batch starts before the first element. With a
  // 32-bit offset_t its doubled start (-2147483652) is below INT32_MIN even
  // though the end of its row is in range.
  auto out_reversed = make_tensor<CT>(
      store.Data(), WideStrides{cuda::std::array<index_t, 3>{3, 1, 7},
                                cuda::std::array<long long, 3>{-536870913LL, 7, 1}});
  EXPECT_FALSE(detail::cpoly::RealScratchViewFits(out_reversed));
  // A singleton batch dimension with a huge stride: doubling it would overflow
  // even a 64-bit offset, so the check must not compute it.
  auto out_huge = make_tensor<CT>(
      store.Data(), WideStrides{cuda::std::array<index_t, 3>{1, 4, 8},
                                cuda::std::array<long long, 3>{1LL << 62, 8, 1}});
  EXPECT_FALSE(detail::cpoly::RealScratchViewFits(out_huge));
  MATX_EXIT_HANDLER();
}
