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
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

using namespace matx;

template <typename TensorType>
class BasicGeneratorTestsComplex : public ::testing::Test {
};
template <typename TensorType>
class BasicGeneratorTestsFloat : public ::testing::Test {
};
template <typename TensorType>
class BasicGeneratorTestsNumeric : public ::testing::Test {
};
template <typename TensorType>
class BasicGeneratorTestsNumericNonComplex : public ::testing::Test {
};
template <typename TensorType>
class BasicGeneratorTestsFloatNonComplex : public ::testing::Test {
};
template <typename TensorType>
class BasicGeneratorTestsFloatNonComplexNonHalf : public ::testing::Test {
};
template <typename TensorType>
class BasicGeneratorTestsIntegral : public ::testing::Test {
};
template <typename TensorType>
class BasicGeneratorTestsBoolean : public ::testing::Test {
};
template <typename TensorType>
class BasicGeneratorTestsFloatHalf : public ::testing::Test {
};
template <typename TensorType>
class BasicGeneratorTestsNumericNoHalf : public ::testing::Test {
};
template <typename TensorType>
class BasicGeneratorTestsAll : public ::testing::Test {
};

TYPED_TEST_SUITE(BasicGeneratorTestsAll, MatXAllTypesCUDAExec);
TYPED_TEST_SUITE(BasicGeneratorTestsComplex, MatXComplexTypesCUDAExec);
TYPED_TEST_SUITE(BasicGeneratorTestsFloat, MatXFloatTypesCUDAExec);
TYPED_TEST_SUITE(BasicGeneratorTestsNumeric, MatXNumericTypesCUDAExec);
TYPED_TEST_SUITE(BasicGeneratorTestsIntegral, MatXAllIntegralTypesCUDAExec);
TYPED_TEST_SUITE(BasicGeneratorTestsNumericNonComplex,
                 MatXNumericNonComplexTypesCUDAExec);
TYPED_TEST_SUITE(BasicGeneratorTestsFloatNonComplex, MatXFloatNonComplexTypesCUDAExec);
TYPED_TEST_SUITE(BasicGeneratorTestsFloatNonComplexNonHalf,
                 MatXFloatNonComplexNonHalfTypesCUDAExec);
TYPED_TEST_SUITE(BasicGeneratorTestsBoolean, MatXBoolTypesCUDAExec);
TYPED_TEST_SUITE(BasicGeneratorTestsFloatHalf, MatXFloatHalfTypesCUDAExec);
TYPED_TEST_SUITE(BasicGeneratorTestsNumericNoHalf, MatXNumericNonHalfTypesCUDAExec);

TYPED_TEST(BasicGeneratorTestsFloatNonComplex, Windows)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  auto pb = std::make_unique<detail::MatXPybind>();
  const index_t win_size = 100;
  pb->InitAndRunTVGenerator<TestType>("00_operators", "window", "run",
                                       {win_size});
  cuda::std::array<index_t, 1> shape({win_size});
  auto ov = make_tensor<TestType>(shape);

  // example-begin hanning-gen-test-1
  // Assign a Hanning window of size `win_size` to `ov`
  (ov = hanning<0>({win_size})).run(exec);
  // example-end hanning-gen-test-1
  MATX_TEST_ASSERT_COMPARE(pb, ov, "hanning", 0.01);

  // example-begin hamming-gen-test-1
  // Assign a Hamming window of size `win_size` to `ov`
  (ov = hamming<0>({win_size})).run(exec);
  // example-end hamming-gen-test-1
  MATX_TEST_ASSERT_COMPARE(pb, ov, "hamming", 0.01);

  // example-begin bartlett-gen-test-1
  // Assign a bartlett window of size `win_size` to `ov`
  (ov = bartlett<0>({win_size})).run(exec);
  // example-end bartlett-gen-test-1
  MATX_TEST_ASSERT_COMPARE(pb, ov, "bartlett", 0.01);

  // example-begin blackman-gen-test-1
  // Assign a blackman window of size `win_size` to `ov`
  (ov = blackman<0>({win_size})).run(exec);
  // example-end blackman-gen-test-1
  MATX_TEST_ASSERT_COMPARE(pb, ov, "blackman", 0.01);

  // example-begin flattop-gen-test-1
  // Assign a flattop window of size `win_size` to `ov`
  (ov = flattop<0>({win_size})).run(exec);
  // example-end flattop-gen-test-1
  MATX_TEST_ASSERT_COMPARE(pb, ov, "flattop", 0.01);

  // example-begin taylor-gen-test-1
  // Assign a Taylor window of size `win_size` with the default parameters (nbar = 4, sll = 30 dB) to `ov`
  (ov = taylor<0>({win_size})).run(exec);
  // example-end taylor-gen-test-1
  MATX_TEST_ASSERT_COMPARE(pb, ov, "taylor", 0.01);

  // example-begin kaiser-gen-test-1
  // Assign a Kaiser window of size `win_size` with beta = 8 to `ov`
  (ov = kaiser<0>({win_size}, 8.0)).run(exec);
  // example-end kaiser-gen-test-1
  MATX_TEST_ASSERT_COMPARE(pb, ov, "kaiser", 0.01);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsFloatNonComplex, SingleElementWindows)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  auto ov = make_tensor<TestType>({1});
  using Shape = cuda::std::array<index_t, 1>;
  // These windows cannot currently be instantiated with half or bfloat16 output types.
  using WindowType = cuda::std::conditional_t<is_matx_half_v<TestType>, float, TestType>;

  // A one-point window is 1, matching numpy and scipy.
  (ov = hanning<0, Shape, WindowType>({1})).run(exec);
  exec.sync();
  EXPECT_EQ(static_cast<float>(ov(0)), 1.0f);

  (ov = hamming<0, Shape, WindowType>({1})).run(exec);
  exec.sync();
  EXPECT_EQ(static_cast<float>(ov(0)), 1.0f);

  (ov = bartlett<0, Shape, TestType>({1})).run(exec);
  exec.sync();
  EXPECT_EQ(static_cast<float>(ov(0)), 1.0f);

  (ov = blackman<0, Shape, WindowType>({1})).run(exec);
  exec.sync();
  EXPECT_EQ(static_cast<float>(ov(0)), 1.0f);

  (ov = flattop<0, Shape, WindowType>({1})).run(exec);
  exec.sync();
  EXPECT_EQ(static_cast<float>(ov(0)), 1.0f);

  (ov = taylor<0, WindowType>({1})).run(exec);
  exec.sync();
  EXPECT_EQ(static_cast<float>(ov(0)), 1.0f);

  (ov = taylor<0, WindowType>({1}, {.sym = false})).run(exec);
  exec.sync();
  EXPECT_EQ(static_cast<float>(ov(0)), 1.0f);

  (ov = kaiser<0, WindowType>({1}, 8.0)).run(exec);
  exec.sync();
  EXPECT_EQ(static_cast<float>(ov(0)), 1.0f);

  (ov = kaiser<0, WindowType>({1}, 8.0, false)).run(exec);
  exec.sync();
  EXPECT_EQ(static_cast<float>(ov(0)), 1.0f);

  MATX_EXIT_HANDLER();
}

template <typename TensorType>
class TaylorWindowTests : public ::testing::Test {
};
using TaylorWindowTypes =
    TupleToTypes<TypedCartesianProduct<MatXFloatNonComplexNonHalfTuple, ExecutorTypesAllWithJIT>::type>::type;
TYPED_TEST_SUITE(TaylorWindowTests, TaylorWindowTypes);

TYPED_TEST(TaylorWindowTests, MatchesScipy)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  const double thresh = cuda::std::is_same_v<TestType, double> ? 1e-10 : 1e-5;

  // Even and odd lengths place the window center between samples and on a sample
  for (const index_t win_size : {index_t{100}, index_t{101}}) {
    auto pb = std::make_unique<detail::MatXPybind>();
    pb->InitAndRunTVGenerator<TestType>("00_operators", "taylor_window", "run", {win_size});
    auto ov = make_tensor<TestType>({win_size});

    (ov = taylor<0, TestType>({win_size})).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, ov, "default", thresh);

    // example-begin taylor-gen-test-2
    // Members of TaylorWindowParams that are not named keep their defaults (norm = true, sym = true)
    (ov = taylor<0, TestType>({win_size}, {.nbar = 6, .sll = 40})).run(exec);
    // example-end taylor-gen-test-2
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, ov, "nbar6_sll40", thresh);

    // A coefficient array sized exactly to nbar gives the same window
    (ov = taylor<0, TestType, 6>({win_size}, {.nbar = 6, .sll = 40})).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, ov, "nbar6_sll40", thresh);

    (ov = taylor<0, TestType>({win_size}, {.nbar = 5, .sll = 35, .norm = false})).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, ov, "no_norm", thresh);

    (ov = taylor<0, TestType>({win_size}, {.sym = false})).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, ov, "periodic", thresh);

    (ov = taylor<0, TestType>({win_size}, {.nbar = 1})).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, ov, "nbar1", thresh);

    // example-begin taylor-gen-test-4
    // A 100 dB taper needs nbar = 31, which is above the default MaxNbar of 24, so raise MaxNbar
    // (the third template argument) to make room for the larger coefficient array
    (ov = taylor<0, TestType, 32>({win_size}, {.nbar = 31, .sll = 100})).run(exec);
    // example-end taylor-gen-test-4
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, ov, "nbar31_sll100", thresh);
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(TaylorWindowTests, Separable2D)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  const TestType thresh = cuda::std::is_same_v<TestType, double> ? TestType(1e-12) : TestType(1e-6);

  const index_t rows = 33;
  const index_t cols = 64;
  auto img = make_tensor<TestType>({rows, cols});
  auto row_win = make_tensor<TestType>({rows});
  auto col_win = make_tensor<TestType>({cols});
  (img = ones<TestType>({rows, cols})).run(exec);
  (row_win = taylor<0, TestType>({rows}, {.nbar = 5, .sll = 35})).run(exec);
  (col_win = taylor<0, TestType>({cols}, {.nbar = 4, .sll = 30})).run(exec);

  // example-begin taylor-gen-test-3
  // Separable 2D Taylor weighting of a `rows` x `cols` image, with different parameters along each dimension
  (img = img * taylor<0, TestType>({rows, cols}, {.nbar = 5, .sll = 35})
             * taylor<1, TestType>({rows, cols}, {.nbar = 4, .sll = 30})).run(exec);
  // example-end taylor-gen-test-3
  exec.sync();

  for (index_t r = 0; r < rows; r++) {
    for (index_t c = 0; c < cols; c++) {
      EXPECT_NEAR(img(r, c), row_win(r) * col_win(c), thresh) << "at (" << r << ", " << c << ")";
    }
  }

  MATX_EXIT_HANDLER();
}

#ifndef MATX_DISABLE_EXCEPTIONS
TEST(OperatorTests, TaylorWindowNbarLimit)
{
  MATX_ENTER_HANDLER();

  // nbar can be at most the MaxNbar template argument (24 by default), which can be raised
  EXPECT_NO_THROW(taylor<0>({16}, {.nbar = 24}));
  EXPECT_THROW(taylor<0>({16}, {.nbar = 25}), detail::matxException);
  EXPECT_NO_THROW((taylor<0, float, 32>({16}, {.nbar = 25})));

  MATX_EXIT_HANDLER();
}
#endif

template <typename TensorType>
class KaiserWindowTests : public ::testing::Test {
};
using KaiserWindowTypes =
    TupleToTypes<TypedCartesianProduct<MatXFloatNonComplexNonHalfTuple, ExecutorTypesAllWithJIT>::type>::type;
TYPED_TEST_SUITE(KaiserWindowTests, KaiserWindowTypes);

TYPED_TEST(KaiserWindowTests, MatchesScipy)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  // I0 comes from its power series below 12 (float) or 24 (double) and from its asymptotic expansion above, so
  // these betas cover both parts in both precisions. I0(120) overflows a float.
  const std::pair<double, const char *> cases[] = {
      {0.0, "beta0"}, {5.0, "beta5"}, {8.0, "beta8"}, {14.0, "beta14"}, {30.0, "beta30"}, {120.0, "beta120"}};

  // Even and odd lengths place the window center between samples and on a sample
  for (const index_t win_size : {index_t{100}, index_t{101}}) {
    auto pb = std::make_unique<detail::MatXPybind>();
    pb->InitAndRunTVGenerator<TestType>("00_operators", "kaiser_window", "run", {win_size});
    auto ov = make_tensor<TestType>({win_size});

    for (const auto &[beta, name] : cases) {
      // Near the center the window changes by about beta times a change in sqrt(1 - r^2), so the rounding of
      // that term in float gives errors of about beta float epsilons
      const double thresh = cuda::std::is_same_v<TestType, double> ? 1e-12 : 2e-7 * std::max(beta, 2.0);
      (ov = kaiser<0, TestType>({win_size}, beta)).run(exec);
      exec.sync();
      MATX_TEST_ASSERT_COMPARE(pb, ov, name, thresh);

      // The window is exactly symmetric, and the center sample of an odd-length window is exactly 1
      for (index_t i = 0; i < win_size / 2; i++) {
        EXPECT_EQ(ov(i), ov(win_size - 1 - i)) << "beta " << beta << ", sample " << i;
      }
      if (win_size % 2 == 1) {
        EXPECT_EQ(ov(win_size / 2), TestType(1)) << "beta " << beta;
      }
    }

    // example-begin kaiser-gen-test-2
    // A periodic Kaiser window for spectral analysis: the first `win_size` samples of a symmetric window of
    // `win_size + 1` samples
    (ov = kaiser<0, TestType>({win_size}, 8.0, false)).run(exec);
    // example-end kaiser-gen-test-2
    exec.sync();
    const double periodic_thresh = cuda::std::is_same_v<TestType, double> ? 1e-12 : 2e-7 * 8.0;
    MATX_TEST_ASSERT_COMPARE(pb, ov, "periodic", periodic_thresh);
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(KaiserWindowTests, Separable2D)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  const TestType thresh = cuda::std::is_same_v<TestType, double> ? TestType(1e-12) : TestType(1e-6);

  const index_t rows = 33;
  const index_t cols = 64;
  auto img = make_tensor<TestType>({rows, cols});
  auto row_win = make_tensor<TestType>({rows});
  auto col_win = make_tensor<TestType>({cols});
  (img = ones<TestType>({rows, cols})).run(exec);
  (row_win = kaiser<0, TestType>({rows}, 5.0)).run(exec);
  (col_win = kaiser<0, TestType>({cols}, 8.0)).run(exec);

  // example-begin kaiser-gen-test-3
  // Separable 2D Kaiser weighting of a `rows` x `cols` image, with a different beta along each dimension
  (img = img * kaiser<0, TestType>({rows, cols}, 5.0) * kaiser<1, TestType>({rows, cols}, 8.0)).run(exec);
  // example-end kaiser-gen-test-3
  exec.sync();

  for (index_t r = 0; r < rows; r++) {
    for (index_t c = 0; c < cols; c++) {
      EXPECT_NEAR(img(r, c), row_win(r) * col_win(c), thresh) << "at (" << r << ", " << c << ")";
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(KaiserWindowTests, ExtremeBeta)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  constexpr bool is_double = cuda::std::is_same_v<TestType, double>;

  // Very large betas, up to the largest the window type accepts: the center sample is exactly 1, and every other
  // sample is far below the smallest subnormal number, so it is exactly 0. In the longer window, sqrt(1 - r^2) rounds
  // to 1 next to the center (in float, 8191 * 8193 rounds to 8192^2), but those samples must still be 0.
  for (const index_t win_size : {index_t{101}, index_t{16385}}) {
    auto ov = make_tensor<TestType>({win_size});
    for (const double beta : {is_double ? 1e308 : 1e38, static_cast<double>(std::numeric_limits<TestType>::max())}) {
      (ov = kaiser<0, TestType>({win_size}, beta)).run(exec);
      exec.sync();
      for (index_t i = 0; i < win_size; i++) {
        EXPECT_EQ(ov(i), i == win_size / 2 ? TestType(1) : TestType(0))
            << "size " << win_size << ", beta " << beta << ", sample " << i;
      }
    }
  }

  // Next to the center of a long window, sqrt(1 - r^2) is within a few epsilons of 1, while beta (1 - sqrt(1 - r^2))
  // is near 1, so these samples are far from both 0 and 1. The references are high-precision values of
  // I0(beta sqrt(1 - r^2)) / I0(beta).
  {
    const index_t win_size = 16385;
    const double beta = 1e8;
    const index_t idx[] = {8190, 8191};
    const double refs[] = {5.07810376708717930007e-2, 4.74706738263470930391e-1};
    const double eps = static_cast<double>(std::numeric_limits<TestType>::epsilon());
    auto ov = make_tensor<TestType>({win_size});
    (ov = kaiser<0, TestType>({win_size}, beta)).run(exec);
    exec.sync();
    EXPECT_EQ(ov(win_size / 2), TestType(1));
    for (int i = 0; i < 2; i++) {
      EXPECT_NEAR(static_cast<double>(ov(idx[i])), refs[i], 16.0 * eps * refs[i]) << "sample " << idx[i];
      EXPECT_EQ(ov(idx[i]), ov(win_size - 1 - idx[i])) << "sample " << idx[i];
    }
  }

  // Edge samples that are subnormal, or just above the smallest normal number, keep their precision rather than
  // flushing to zero. The references are high-precision values of I0(beta sqrt(1 - r^2)) / I0(beta).
  {
    const index_t win_size = is_double ? 4001 : 401;
    const double beta = is_double ? 740.0 : 104.0;
    constexpr double float_refs[] = {1.73962628982637635e-44, 7.07363157080379403e-41, 4.30040386851308867e-39};
    constexpr double double_refs[] = {2.85572100158279698e-320, 3.43558625481361980e-311, 4.64875863251196051e-307};
    const double *refs = is_double ? double_refs : float_refs;
    auto ov = make_tensor<TestType>({win_size});
    (ov = kaiser<0, TestType>({win_size}, beta)).run(exec);
    exec.sync();
    // Relative error of a few beta epsilons, as elsewhere in the window, plus the spacing of the subnormal numbers
    const double eps = static_cast<double>(std::numeric_limits<TestType>::epsilon());
    const double spacing = static_cast<double>(std::numeric_limits<TestType>::denorm_min());
    for (index_t i = 0; i < 3; i++) {
      const double tol = 4.0 * beta * eps * refs[i] + spacing;
      EXPECT_NEAR(static_cast<double>(ov(i)), refs[i], tol) << "sample " << i;
      EXPECT_EQ(ov(i), ov(win_size - 1 - i)) << "sample " << i;
    }
  }

  MATX_EXIT_HANDLER();
}

#ifndef MATX_DISABLE_EXCEPTIONS
TEST(OperatorTests, KaiserWindowInvalidBeta)
{
  MATX_ENTER_HANDLER();

  // beta must be non-negative and no larger than the largest finite value of the window type; 0 is a rectangular
  // window
  EXPECT_NO_THROW(kaiser<0>({16}, 0.0));
  EXPECT_THROW(kaiser<0>({16}, -1.0), detail::matxException);
  EXPECT_THROW(kaiser<0>({16}, std::numeric_limits<double>::quiet_NaN()), detail::matxException);
  EXPECT_THROW(kaiser<0>({16}, std::numeric_limits<double>::infinity()), detail::matxException);
  EXPECT_NO_THROW((kaiser<0, float>({16}, static_cast<double>(std::numeric_limits<float>::max()))));
  EXPECT_THROW((kaiser<0, float>({16}, 1e39)), detail::matxException);
  EXPECT_NO_THROW((kaiser<0, double>({16}, 1e39)));

  MATX_EXIT_HANDLER();
}
#endif

TEST(OperatorTests, SingleElementLinspaceLogspace)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};

  auto ov = make_tensor<float>({1});

  // A single point is the start value, matching numpy.
  (ov = linspace(2.0f, 5.0f, 1)).run(exec);
  exec.sync();
  EXPECT_EQ(ov(0), 2.0f);

  (ov = logspace<0>({1}, 1.0f, 3.0f)).run(exec);
  exec.sync();
  EXPECT_NEAR(ov(0), 10.0f, 1e-4f);

  // The endpoint must not matter for a single point, even when last - first overflows.
  (ov = logspace<0>({1}, -1e38f, 3e38f)).run(exec);
  exec.sync();
  EXPECT_FALSE(std::isnan(ov(0)));
  EXPECT_EQ(ov(0), 0.0f);

  const float firsts[] = {2.0f, 3.0f};
  const float lasts[] = {5.0f, 9.0f};
  auto ov2 = make_tensor<float>({1, 2});
  (ov2 = linspace(firsts, lasts, 1, 0)).run(exec);
  exec.sync();
  EXPECT_EQ(ov2(0, 0), 2.0f);
  EXPECT_EQ(ov2(0, 1), 3.0f);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsAll, Diag)
{
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  MATX_ENTER_HANDLER();
  {
    // example-begin diag-op-test-1
    // The generator form of `diag()` with a >= 2D input takes an operator input and returns only
    // the diagonal elements as output
    auto tc = make_tensor<TestType>({10, 10});
    auto td = make_tensor<TestType>({10});
    auto tdk = make_tensor<TestType>({4});

    // Initialize the diagonal elements of `tc`
    for (int i = 0; i < 10; i++) {
      for (int j = 0; j < 10; j++) {
        TestType val(static_cast<detail::value_promote_t<TestType>>(i * 10 + j));
        tc(i, j) = val;
      }
    }

    // Assign the diagonal elements of `tc` to `td`.
    (td = diag(tc)).run(exec);
    // example-end diag-op-test-1
    exec.sync();

    for (int i = 0; i < 10; i++) {
      for (int j = 0; j < 10; j++) {
        if (i == j) {
          MATX_ASSERT_EQ(td(i), tc(i, j));
        }
      }
    }

    {
      // example-begin diag-op-test-2
      // Assign the diagonal elements of `tc` to `td` with the 6th diagonal.
      auto op = diag(tc, 6);
      (tdk = op).run(exec);
      // example-end diag-op-test-2

      exec.sync();

      ASSERT_EQ(op.Size(0), 4);
      ASSERT_EQ(op.Rank(), 1);
      for (int i = 0; i < tdk.Size(0); i++) {
        MATX_ASSERT_EQ(tdk(i), tc(i, i + 6));
      }
    }

    {
      // example-begin diag-op-test-3
      // Assign the diagonal elements of `tc` to `td` with the 6th diagonal.
      auto op = diag(tc, -6);
      (tdk = op).run(exec);
      // example-end diag-op-test-3

      exec.sync();

      ASSERT_EQ(op.Size(0), 4);
      ASSERT_EQ(op.Rank(),  1);
      for (int i = 0; i < tdk.Size(0); i++) {
        MATX_ASSERT_EQ(tdk(i), tc(i + 6, i));
      }
    }

    {
      auto wide = make_tensor<TestType>({3, 5});
      auto tall = make_tensor<TestType>({5, 3});

      auto wide_upper = diag(wide, 1);
      auto wide_lower = diag(wide, -2);
      auto tall_upper = diag(tall, 1);
      auto tall_lower = diag(tall, -1);

      ASSERT_EQ(wide_upper.Size(0), 3);
      ASSERT_EQ(wide_lower.Size(0), 1);
      ASSERT_EQ(tall_upper.Size(0), 2);
      ASSERT_EQ(tall_lower.Size(0), 3);

      ASSERT_EQ(diag(wide, 5).Size(0), 0);
      ASSERT_EQ(diag(wide, -3).Size(0), 0);
      ASSERT_EQ(diag(tall, 3).Size(0), 0);
      ASSERT_EQ(diag(tall, -5).Size(0), 0);
    }

    {
      auto batched = make_tensor<TestType>({2, 3, 5});
      auto op = diag(batched, 1);

      ASSERT_EQ(op.Rank(), 2);
      ASSERT_EQ(op.Size(0), 2);
      ASSERT_EQ(op.Size(1), 3);
    }

    // Test with a nested transform. Restrict to floating point types for
    // the convolution
    if constexpr (cuda::std::is_same_v<TestType,float> || cuda::std::is_same_v<TestType,double>)
    {
      auto delta = make_tensor<TestType>({1});
      delta(0) = static_cast<TestType>(1.0);
      exec.sync();

      (td = TestType{0}).run(exec);
      (td = diag(conv1d(tc, delta, MATX_C_MODE_SAME))).run(exec);
      exec.sync();

      for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
          if (i == j) {
            MATX_ASSERT_EQ(td(i), tc(i, j));
          }
        }
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsFloat, Alternate)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  // example-begin alternate-gen-test-1
  auto td = make_tensor<TestType>({10});

  // td contains the sequence 1, -1, 1, -1, 1, -1, 1, -1, 1, -1
  (td = alternate(10)).run(exec);
  // example-end alternate-gen-test-1

  exec.sync();

  for (int i = 0; i < 10; i++) {
    MATX_ASSERT_EQ(td(i), static_cast<TestType>(-2.0f) * static_cast<TestType>(static_cast<float>(i & 1)) + static_cast<TestType>(1.0f))
  }

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, Kron)
{
  MATX_ENTER_HANDLER();

  cudaExecutor exec{};
  using dtype = int;
  auto pb = std::make_unique<detail::MatXPybind>();
  pb->InitTVGenerator<dtype>("00_operators", "kron_operator", {});
  pb->RunTVGenerator("run");

  // example-begin kron-gen-test-1
  auto bv = make_tensor<dtype>({2, 2});
  auto ov = make_tensor<dtype>({8, 8});
  bv.SetVals({{1, -1}, {-1, 1}});

  (ov = kron(eye({4, 4}), bv)).run(exec);
  // example-end kron-gen-test-1
  exec.sync();
  MATX_TEST_ASSERT_COMPARE(pb, ov, "square", 0);

  tensor_t<dtype, 2> av({2, 3});
  tensor_t<dtype, 2> ov2({4, 6});
  av.SetVals({{1, 2, 3}, {4, 5, 6}});

  // example-begin ones-gen-test-2
  // Explicit shape specified in ones()
  (ov2 = kron(av, ones({2, 2}))).run(exec);
  // example-end ones-gen-test-2
  exec.sync();
  MATX_TEST_ASSERT_COMPARE(pb, ov2, "rect", 0);

  auto mixed = kron(ones({2, 1}), bv * 0.5);
  MatXUtils::CheckElementType<double>(mixed);
  MatXUtils::CheckElementType<cuda::std::complex<float>>(kron(bv, ones<cuda::std::complex<float>>({1, 2})));

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, MeshGrid)
{
  MATX_ENTER_HANDLER();

  cudaExecutor exec{};
  using dtype = int;
  auto pb = std::make_unique<detail::MatXPybind>();
  constexpr dtype xd = 3;
  constexpr dtype yd = 5;
  pb->InitAndRunTVGenerator<dtype>("00_operators", "meshgrid_operator", "run", {xd, yd});

  // example-begin meshgrid-gen-test-1
  auto xv = make_tensor<dtype>({yd, xd});
  auto yv = make_tensor<dtype>({yd, xd});

  auto x = linspace(1, xd, xd);
  auto y = linspace(1, yd, yd);

  // Create a mesh grid with "x" as x extents and "y" as y extents and assign it to "xv"/"yv"
  auto [xx, yy] = meshgrid(x, y);

  (xv = xx).run(exec);
  (yv = yy).run(exec);
  // example-end meshgrid-gen-test-1

  exec.sync();
  MATX_TEST_ASSERT_COMPARE(pb, xv, "X", 0);
  MATX_TEST_ASSERT_COMPARE(pb, yv, "Y", 0);

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, MeshGridTensorInputs)
{
  MATX_ENTER_HANDLER();

  cudaExecutor exec{};
  using dtype = int;
  auto pb = std::make_unique<detail::MatXPybind>();
  constexpr dtype xd = 3;
  constexpr dtype yd = 5;
  pb->InitAndRunTVGenerator<dtype>("00_operators", "meshgrid_operator", "run", {xd, yd});

  auto xv = make_tensor<dtype>({yd, xd});
  auto yv = make_tensor<dtype>({yd, xd});
  auto x = make_tensor<dtype>({xd});
  auto y = make_tensor<dtype>({yd});
  (x = linspace(1, xd, xd)).run(exec);
  (y = linspace(1, yd, yd)).run(exec);

  // Tensor inputs
  auto [xx, yy] = meshgrid(x, y);
  (xv = xx).run(exec);
  (yv = yy).run(exec);
  exec.sync();
  MATX_TEST_ASSERT_COMPARE(pb, xv, "X", 0);
  MATX_TEST_ASSERT_COMPARE(pb, yv, "Y", 0);

  // Mixed tensor and generator inputs
  auto [xx2, yy2] = meshgrid(x, linspace(1, yd, yd));
  (xv = xx2).run(exec);
  (yv = yy2).run(exec);
  exec.sync();
  MATX_TEST_ASSERT_COMPARE(pb, xv, "X", 0);
  MATX_TEST_ASSERT_COMPARE(pb, yv, "Y", 0);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsFloatNonComplex, FFTFreq)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  auto pb = std::make_unique<detail::MatXPybind>();
  pb->template InitAndRunTVGenerator<TestType>(
      "01_signal", "fftfreq", "run", {100});


  auto t1 = make_tensor<TestType>({100});
  auto t2 = make_tensor<TestType>({101});

  // example-begin fftfreq-gen-test-1
  // Generate FFT frequencies using the length of the "t1" tensor and assign to t1
  (t1 = fftfreq(t1.Size(0))).run(exec);
  // example-end fftfreq-gen-test-1
  exec.sync();
  MATX_TEST_ASSERT_COMPARE(pb, t1, "F1", 0.1);

  (t2 = fftfreq(t2.Size(0))).run(exec);
  exec.sync();
  MATX_TEST_ASSERT_COMPARE(pb, t2, "F2", 0.1);

  // example-begin fftfreq-gen-test-2
  // Generate FFT frequencies using the length of the "t1" tensor and a sample spacing of 0.5 and assign to t1
  (t1 = fftfreq(t1.Size(0), 0.5)).run(exec);
  // example-end fftfreq-gen-test-2
  exec.sync();
  MATX_TEST_ASSERT_COMPARE(pb, t1, "F3", 0.1);

  MATX_EXIT_HANDLER();
}


TYPED_TEST(BasicGeneratorTestsAll, Zeros)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  // example-begin zeros-gen-test-1
  index_t count = 100;

  cuda::std::array<index_t, 1> s({count});
  auto t1 = make_tensor<TestType>(s);

  (t1 = zeros<TestType>()).run(exec);
  // example-end zeros-gen-test-1

  exec.sync();

  for (index_t i = 0; i < count; i++) {
    if constexpr (IsHalfType<TestType>()) {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), (float)0));
    }
    else {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), (TestType)0));
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsAll, Ones)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  // example-begin ones-gen-test-1
  index_t count = 100;
  cuda::std::array<index_t, 1> s({count});
  auto t1 = make_tensor<TestType>(s);

  (t1 = ones<TestType>()).run(exec);
  // example-end ones-gen-test-1
  exec.sync();

  for (index_t i = 0; i < count; i++) {
    if constexpr (IsHalfType<TestType>()) {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), (float)1));
    }
    else {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), (TestType)1));
    }
  }

  MATX_EXIT_HANDLER();
}

// fill(shape, value) for a rank-1 tensor; verify every element matches the
// supplied value. Mirrors the Ones/Zeros tests but with a non-trivial value.
TYPED_TEST(BasicGeneratorTestsAll, Fill)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  // example-begin fill-gen-test-1
  // Note: for trivial "set every element to value", a bare scalar works too:
  //   (t1 = value).run(exec);
  // fill() is shown here for the shape-taking API surface; its real value is
  // in slots that require an actual MatX operator (see fill-gen-test-2).
  const index_t count = 100;
  auto t1 = make_tensor<TestType>({count});

  const TestType value = static_cast<TestType>(7);
  (t1 = fill<TestType>({count}, value)).run(exec);
  // example-end fill-gen-test-1
  exec.sync();

  for (index_t i = 0; i < count; i++) {
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), value));
  }

  MATX_EXIT_HANDLER();
}

// fill with the no-shape (NoShape) overload, used as a broadcastable scalar
// inside an operator expression. The shape is deduced from the surrounding
// expression, so no shape argument is required.
TYPED_TEST(BasicGeneratorTestsAll, FillNoShape)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  const index_t count = 100;
  auto t1 = make_tensor<TestType>({count});
  auto src = make_tensor<TestType>({count});
  (src = zeros<TestType>({count})).run(exec);

  const TestType value = static_cast<TestType>(11);
  // Shapeless fill() broadcasts as a scalar across `src`. The result's
  // shape comes from `src`, so fill needs no shape of its own.
  if constexpr (cuda::std::is_same_v<TestType, bool>) {
    (t1 = src || fill<TestType>(value)).run(exec);
  }
  else {
    (t1 = src + fill<TestType>(value)).run(exec);
  }
  exec.sync();

  for (index_t i = 0; i < count; i++) {
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), value));
  }

  MATX_EXIT_HANDLER();
}

// fill on a rank-0 tensor (empty shape array); fills the single element.
TYPED_TEST(BasicGeneratorTestsAll, FillRank0)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  cuda::std::array<index_t, 0> s{};
  auto t = make_tensor<TestType>(s);

  const TestType value = static_cast<TestType>(13);
  (t = fill<TestType>(s, value)).run(exec);
  exec.sync();

  EXPECT_TRUE(MatXUtils::MatXTypeCompare(t(), value));

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsAll, FillRank0EmptyBrace)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  // example-begin fill-gen-test-3
  // Rank-0 fill via the empty-brace shape. Note: for plain assignment a
  // scalar `(t = value).run(exec)` works too; the rank-0 fill form is for
  // APIs that specifically expect a 0D MatX operator (e.g. sar_bp's
  // range_to_mcp parameter).
  auto t = make_tensor<TestType>({});
  const TestType value = static_cast<TestType>(17);
  (t = fill<TestType>({}, value)).run(exec);
  // example-end fill-gen-test-3
  exec.sync();

  EXPECT_TRUE(MatXUtils::MatXTypeCompare(t(), value));

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsFloatNonComplexNonHalf, RandomDirectUniformSeeded)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  constexpr index_t count = 257;
  constexpr uint64_t seed = 1234;
  auto a = make_tensor<TestType>({count});
  auto b = make_tensor<TestType>({count});

  (a = random<TestType>({count}, UNIFORM, seed, static_cast<TestType>(2), static_cast<TestType>(-1))).run(exec);
  (b = random<TestType>({count}, UNIFORM, seed, static_cast<TestType>(2), static_cast<TestType>(-1))).run(exec);
  exec.sync();

  for (index_t i = 0; i < count; i++) {
    ASSERT_LE(a(i), static_cast<TestType>(1));
    ASSERT_LE(static_cast<TestType>(-1), a(i));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(a(i), b(i)));
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsFloatNonComplexNonHalf, RandomDirectNormalOddSize)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  constexpr index_t count = 4097;
  constexpr uint64_t seed = 5678;
  auto a = make_tensor<TestType>({count});
  auto b = make_tensor<TestType>({count});

  (a = random<TestType>({count}, NORMAL, seed, static_cast<TestType>(2), static_cast<TestType>(3))).run(exec);
  (b = random<TestType>({count}, NORMAL, seed, static_cast<TestType>(2), static_cast<TestType>(3))).run(exec);
  exec.sync();

  TestType sum = 0;
  for (index_t i = 0; i < count; i++) {
    sum += a(i);
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(a(i), b(i)));
  }

  ASSERT_LT(fabs(static_cast<double>(sum / static_cast<TestType>(count) - static_cast<TestType>(3))), 0.2);

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, RandomDirectComplexUniform)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};

  auto check_complex = [&]<typename TestType>() {
    using InnerType = typename inner_op_type_t<TestType>::type;
    constexpr index_t count = 257;
    constexpr uint64_t seed = 9012;
    auto a = make_tensor<TestType>({count});
    auto b = make_tensor<TestType>({count});

    (a = random<TestType>({count}, UNIFORM, seed, static_cast<InnerType>(2), static_cast<InnerType>(-1))).run(exec);
    (b = random<TestType>({count}, UNIFORM, seed, static_cast<InnerType>(2), static_cast<InnerType>(-1))).run(exec);
    exec.sync();

    for (index_t i = 0; i < count; i++) {
      ASSERT_LE(a(i).real(), static_cast<InnerType>(1));
      ASSERT_LE(static_cast<InnerType>(-1), a(i).real());
      ASSERT_LE(a(i).imag(), static_cast<InnerType>(2));
      ASSERT_LE(static_cast<InnerType>(0), a(i).imag());
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(a(i), b(i)));
    }
  };

  check_complex.template operator()<cuda::std::complex<float>>();
  check_complex.template operator()<cuda::std::complex<double>>();

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, RandomDirectScalarToComplex)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};

  constexpr index_t count = 257;
  constexpr uint64_t seed = 9014;
  auto a = make_tensor<cuda::std::complex<float>>({count});
  auto b = make_tensor<cuda::std::complex<float>>({count});

  (a = random<float>({count}, UNIFORM, seed, 2.0f, -1.0f)).run(exec);
  (b = random<float>({count}, UNIFORM, seed, 2.0f, -1.0f)).run(exec);
  exec.sync();

  for (index_t i = 0; i < count; i++) {
    ASSERT_LE(a(i).real(), 1.0f);
    ASSERT_LE(-1.0f, a(i).real());
    EXPECT_EQ(a(i).imag(), 0.0f);
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(a(i), b(i)));
  }

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, RandomDirectComplexNormalBetaRealOnly)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};

  auto check_complex = [&]<typename TestType>() {
    using InnerType = typename inner_op_type_t<TestType>::type;
    constexpr index_t count = 4096;
    constexpr uint64_t seed = 9013;
    constexpr InnerType beta = static_cast<InnerType>(5);
    auto a = make_tensor<TestType>({count});
    auto b = make_tensor<TestType>({count});

    (a = random<TestType>({count}, NORMAL, seed, static_cast<InnerType>(1), beta)).run(exec);
    (b = random<TestType>({count}, NORMAL, seed, static_cast<InnerType>(1), beta)).run(exec);
    exec.sync();

    double real_sum = 0;
    double imag_sum = 0;
    for (index_t i = 0; i < count; i++) {
      real_sum += static_cast<double>(a(i).real());
      imag_sum += static_cast<double>(a(i).imag());
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(a(i), b(i)));
    }

    EXPECT_NEAR(real_sum / static_cast<double>(count), static_cast<double>(beta), 0.2);
    EXPECT_NEAR(imag_sum / static_cast<double>(count), 0.0, 0.2);
  };

  check_complex.template operator()<cuda::std::complex<float>>();
  check_complex.template operator()<cuda::std::complex<double>>();

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsIntegral, RandomiDirectSeeded)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  constexpr index_t count = 257;
  constexpr uint64_t seed = 3456;
  const TestType min_bound = static_cast<TestType>(3);
  const TestType max_bound = static_cast<TestType>(17);
  auto a = make_tensor<TestType>({count});
  auto b = make_tensor<TestType>({count});

  (a = randomi<TestType>({count}, seed, min_bound, max_bound)).run(exec);
  (b = randomi<TestType>({count}, seed, min_bound, max_bound)).run(exec);
  exec.sync();

  for (index_t i = 0; i < count; i++) {
    ASSERT_LE(a(i), max_bound);
    ASSERT_LE(min_bound, a(i));
    EXPECT_EQ(a(i), b(i));
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsFloatNonComplexNonHalf, RandomDirectRank0)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  auto a = make_tensor<TestType>({});
  auto b = make_tensor<TestType>({});
  cuda::std::array<index_t, 0> shape{};

  (a = random<TestType>(shape, UNIFORM, 7890)).run(exec);
  (b = random<TestType>(shape, UNIFORM, 7890)).run(exec);
  exec.sync();

  ASSERT_LE(a(), static_cast<TestType>(1));
  ASSERT_LE(static_cast<TestType>(0), a());
  EXPECT_TRUE(MatXUtils::MatXTypeCompare(a(), b()));

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsFloatNonComplexNonHalf, RandomDirectShapeMismatchThrows)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  auto out = make_tensor<TestType>({10});
  auto rand_op = random<TestType>({5}, UNIFORM, 1357);

  EXPECT_THROW({ (out = rand_op).run(exec); }, matx::detail::matxException);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsFloatNonComplexNonHalf, RandomExpressionStillWorks)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  constexpr index_t count = 100;
  constexpr uint64_t seed = 2468;
  auto out = make_tensor<TestType>({count});
  auto materialized = make_tensor<TestType>({count});
  auto rand_op = random<TestType>({count}, UNIFORM, seed);

  (materialized = random<TestType>({count}, UNIFORM, seed)).run(exec);
  (out = rand_op + rand_op).run(exec);
  exec.sync();

  for (index_t i = 0; i < count; i++) {
    ASSERT_LE(out(i), static_cast<TestType>(2));
    ASSERT_LE(static_cast<TestType>(0), out(i));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(out(i), static_cast<TestType>(2) * materialized(i)));
  }

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, RandomHostNormalScalesOnce)
{
  MATX_ENTER_HANDLER();
  SingleThreadedHostExecutor exec{};

  constexpr index_t count = 8192;
  constexpr uint64_t seed = 13579;
  constexpr float alpha = 2.0f;
  constexpr float beta = 3.0f;
  auto out = make_tensor<float>({count});

  (out = random<float>({count}, NORMAL, seed, alpha, beta)).run(exec);
  exec.sync();

  double sum = 0.0;
  double sum_sq = 0.0;
  for (index_t i = 0; i < count; i++) {
    const double v = static_cast<double>(out(i));
    sum += v;
    sum_sq += v * v;
  }

  const double mean = sum / static_cast<double>(count);
  const double variance = (sum_sq / static_cast<double>(count)) - (mean * mean);

  EXPECT_NEAR(mean, beta, 0.2);
  EXPECT_NEAR(std::sqrt(variance), alpha, 0.2);

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, RandomJITCapabilityLimits)
{
  MATX_ENTER_HANDLER();

  auto small = random<float>({1024}, UNIFORM, 1111);
  auto large = random<float>({1025}, UNIFORM, 1111);
  auto ints = randomi<int32_t>({128}, 2222);

#if defined(MATX_EN_MATHDX) && defined(MATX_EN_JIT)
  EXPECT_TRUE(detail::get_operator_capability<detail::OperatorCapability::SUPPORTS_JIT>(small));
#else
  EXPECT_FALSE(detail::get_operator_capability<detail::OperatorCapability::SUPPORTS_JIT>(small));
#endif
  EXPECT_FALSE(detail::get_operator_capability<detail::OperatorCapability::SUPPORTS_JIT>(large));
  EXPECT_FALSE(detail::get_operator_capability<detail::OperatorCapability::SUPPORTS_JIT>(ints));

  MATX_EXIT_HANDLER();
}

#ifdef MATX_EN_JIT
// Runs op on the JIT and CUDA executors and counts the elements that differ by more than tol
template <typename Op>
index_t CountJITMismatches(const Op &op, double tol)
{
  using T = typename Op::value_type;
  EXPECT_TRUE(detail::get_operator_capability<detail::OperatorCapability::SUPPORTS_JIT>(op));
  CUDAJITExecutor jit_exec{};
  cudaExecutor cuda_exec{};
  auto jit_out = make_tensor<T>(op.Shape());
  auto ref_out = make_tensor<T>(op.Shape());
  (jit_out = op).run(jit_exec);
  (ref_out = op).run(cuda_exec);
  jit_exec.sync();
  cuda_exec.sync();

  auto jit_flat = flatten(jit_out);
  auto ref_flat = flatten(ref_out);
  index_t mismatches = 0;
  for (index_t i = 0; i < jit_flat.Size(0); i++) {
    // Written so that a NaN on either side counts as a mismatch
    const double error = static_cast<double>(cuda::std::abs(jit_flat(i) - ref_flat(i)));
    if (!(error <= tol)) {
      mismatches++;
    }
  }
  return mismatches;
}

TEST(OperatorTests, SingleElementWindowsJIT)
{
  MATX_ENTER_HANDLER();
  CUDAJITExecutor exec{};

  auto ov = make_tensor<float>({1});

  (ov = hanning<0>({1})).run(exec);
  exec.sync();
  EXPECT_EQ(ov(0), 1.0f);

  (ov = hamming<0>({1})).run(exec);
  exec.sync();
  EXPECT_EQ(ov(0), 1.0f);

  (ov = bartlett<0>({1})).run(exec);
  exec.sync();
  EXPECT_EQ(ov(0), 1.0f);

  (ov = blackman<0>({1})).run(exec);
  exec.sync();
  EXPECT_EQ(ov(0), 1.0f);

  (ov = flattop<0>({1})).run(exec);
  exec.sync();
  EXPECT_EQ(ov(0), 1.0f);

  (ov = taylor<0>({1})).run(exec);
  exec.sync();
  EXPECT_EQ(ov(0), 1.0f);

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, Generator1DJITAlongEachDim)
{
  MATX_ENTER_HANDLER();

  // A 1D generator on an N-D shape varies only along Dim under JIT, as it does on the CUDA executor
  const index_t rows = 33;
  const index_t cols = 64;
  EXPECT_EQ(CountJITMismatches(hamming<0>({rows, cols}), 1e-6), 0) << "hamming<0>";
  EXPECT_EQ(CountJITMismatches(hamming<1>({rows, cols}), 1e-6), 0) << "hamming<1>";
  EXPECT_EQ(CountJITMismatches(taylor<0>({rows, cols}, {.nbar = 5, .sll = 35}), 1e-6), 0) << "taylor<0>";
  EXPECT_EQ(CountJITMismatches(taylor<1>({rows, cols}, {.nbar = 5, .sll = 35}), 1e-6), 0) << "taylor<1>";
  EXPECT_EQ(CountJITMismatches(range<0>({rows, cols}, 1.0f, 0.5f), 1e-6), 0) << "range<0>";
  EXPECT_EQ(CountJITMismatches(hamming<1>({4, rows, 8}), 1e-6), 0) << "hamming<1> on a 3D shape";
  EXPECT_EQ(CountJITMismatches(hamming<0>({rows, cols}) * taylor<1>({rows, cols}), 1e-6), 0) << "hamming<0> * taylor<1>";
  // Long 1D windows can be evaluated several elements per thread
  EXPECT_EQ(CountJITMismatches(hamming<0>({1 << 20}), 1e-6), 0) << "hamming<0> on a long 1D shape";
  EXPECT_EQ(CountJITMismatches(taylor<0>({1 << 20}), 1e-6), 0) << "taylor<0> on a long 1D shape";

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, JITExpressionsInsideIndexRemappingOperators)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};

  // Operators such as kron, repmat, and concat pass their children indices that differ from the output's.
  // Expression children must still give the same values as on the CUDA executor.
  auto m2 = make_tensor<float>({2, 2});
  auto m4 = make_tensor<float>({4, 4});
  auto m28 = make_tensor<float>({2, 8});
  auto a = make_tensor<float>({8});
  auto b = make_tensor<float>({16});
  auto ai = make_tensor<int>({8});
  auto p34 = make_tensor<float>({3, 4});
  auto p54 = make_tensor<float>({5, 4});
  auto c35 = make_tensor<cuda::std::complex<float>>({3, 5});
  auto c25 = make_tensor<cuda::std::complex<float>>({2, 5});
  (m2 = reshape(range<0>({4}, -1.0f, 1.0f), {2, 2})).run(exec);
  (m4 = reshape(range<0>({16}, -3.0f, 1.0f), {4, 4})).run(exec);
  (m28 = reshape(range<0>({16}, 100.0f, 1.0f), {2, 8})).run(exec);
  (a = range<0>({8}, -4.0f, 1.0f)).run(exec);
  (b = range<0>({16}, -8.0f, 1.0f)).run(exec);
  (ai = range<0>({8}, -4, 1)).run(exec);
  (p34 = reshape(range<0>({12}, -6.0f, 1.0f), {3, 4})).run(exec);
  (p54 = reshape(range<0>({20}, 100.0f, 1.0f), {5, 4})).run(exec);
  (c35 = reshape(range<0>({15}, -7.0f, 1.0f), {3, 5}) * cuda::std::complex<float>{1.0f, 0.5f}).run(exec);
  (c25 = reshape(range<0>({10}, 100.0f, 1.0f), {2, 5}) * cuda::std::complex<float>{1.0f, -0.5f}).run(exec);
  exec.sync();

  EXPECT_EQ(CountJITMismatches(flatten(kron(ones({2, 1}), m2 * 0.5)), 0.0), 0);
  EXPECT_EQ(CountJITMismatches(kron(abs(m2), m4), 0.0), 0) << "kron(abs(m2), m4)";
  EXPECT_EQ(CountJITMismatches(kron(m2, abs(m4)), 0.0), 0) << "kron(m2, abs(m4))";
  EXPECT_EQ(CountJITMismatches(kron(abs(m2), abs(m4)), 0.0), 0) << "kron(abs(m2), abs(m4))";
  EXPECT_EQ(CountJITMismatches(repmat(abs(a), 2), 0.0), 0) << "repmat(abs(a), 2)";
  EXPECT_EQ(CountJITMismatches(concat(0, abs(a), abs(b)), 0.0), 0) << "concat(0, abs(a), abs(b))";
  EXPECT_EQ(CountJITMismatches(repmat(as_float(ai), 2), 0.0), 0) << "repmat(as_float(ai), 2)";
  EXPECT_EQ(CountJITMismatches(diag(abs(m4), -1), 0.0), 0) << "diag(abs(m4), -1)";

  // Operators of the same type that differ in their offsets or input shapes must each keep their own values
  EXPECT_EQ(CountJITMismatches(concat(0, slice(abs(b), {0}, {8}), slice(abs(b), {8}, {16})), 0.0), 0)
      << "concat of two slices of abs(b)";
  EXPECT_EQ(CountJITMismatches(concat(0, reshape(m28, {16}), reshape(m4, {16})), 0.0), 0)
      << "concat of reshapes of m28 and m4";
  EXPECT_EQ(CountJITMismatches(concat(0, lcollapse<2>(m28), lcollapse<2>(m4)), 0.0), 0)
      << "concat of lcollapse of m28 and m4";
  EXPECT_EQ(CountJITMismatches(concat(0, rcollapse<2>(m28), rcollapse<2>(m4)), 0.0), 0)
      << "concat of rcollapse of m28 and m4";
  EXPECT_EQ(CountJITMismatches(kron(r2c(c35, 8), r2c(c25, 8)), 0.0), 0) << "kron of r2c of c35 and c25";
  EXPECT_EQ(CountJITMismatches(kron(permute(abs(p34), {1, 0}), permute(abs(p54), {1, 0})), 0.0), 0)
      << "kron of permutes of p34 and p54";

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, GeneratorJITParameterValues)
{
  MATX_ENTER_HANDLER();
  const index_t n = 64;

  // Generators that differ only in their parameters must each compute their own values under JIT, even when
  // the parameters agree to 6 significant digits, and negative parameters must work too
  EXPECT_EQ(CountJITMismatches(taylor<0>({n}, {.sll = 30.0}) - taylor<0>({n}, {.sll = 30.5}) +
                               taylor<0>({n}, {.norm = false}), 1e-6), 0)
      << "Taylor windows with different sll and norm";
  EXPECT_EQ(CountJITMismatches(range<0>({n}, 0.0f, 1e-7f) - range<0>({n}, 0.0f, 2e-7f), 1e-9), 0)
      << "range steps 1e-7 and 2e-7";
  EXPECT_EQ(CountJITMismatches(range<0>({n}, -1.5f, 0.25f), 1e-6), 0) << "range with a negative start";
  EXPECT_EQ(CountJITMismatches(fill({n}, 1.0000001f) - fill({n}, 1.0000002f), 1e-9), 0)
      << "constants 1.0000001 and 1.0000002";
  EXPECT_EQ(CountJITMismatches(chirp(n, 0.5f, -2.5f, 0.5f, 3.25f), 1e-5), 0) << "chirp";
  EXPECT_EQ(CountJITMismatches(cchirp(n, 0.5f, -2.5f, 0.5f, 3.25f), 1e-5), 0) << "complex chirp";
  EXPECT_EQ(CountJITMismatches(linspace(0.0f, 1.0f, n) - linspace(0.0f, 2.0f, n), 1e-6), 0)
      << "linspaces with different ranges";
  EXPECT_EQ(CountJITMismatches(fftfreq<float>(n, 0.5f), 1e-6), 0) << "fftfreq with a sample spacing of 0.5";

  MATX_EXIT_HANDLER();
}
#endif

#if defined(MATX_EN_MATHDX) && defined(MATX_EN_JIT)
TEST(OperatorTests, RandomJITFusedUniform)
{
  MATX_ENTER_HANDLER();
  CUDAJITExecutor exec{};

  constexpr index_t count = 128;
  constexpr uint64_t seed = 1122;
  auto out = make_tensor<float>({count});

  (out = random<float>({count}, UNIFORM, seed, 2.0f, -1.0f) + 3.0f).run(exec);
  exec.sync();

  int different_count = 0;
  const float first = out(0);
  for (index_t i = 0; i < count; i++) {
    ASSERT_LE(2.0f, out(i));
    ASSERT_LE(out(i), 4.0f);
    different_count += MatXUtils::MatXTypeCompare(out(i), first) ? 0 : 1;
  }
  EXPECT_GT(different_count, 0);

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, RandomJITRepeatedLeafUsesSameValue)
{
  MATX_ENTER_HANDLER();
  CUDAJITExecutor exec{};

  constexpr index_t count = 64;
  constexpr uint64_t seed = 3344;
  auto single = make_tensor<double>({count});
  auto doubled = make_tensor<double>({count});
  auto rand_op = random<double>({count}, UNIFORM, seed);

  (single = rand_op + 0.0).run(exec);
  (doubled = rand_op + rand_op).run(exec);
  exec.sync();

  for (index_t i = 0; i < count; i++) {
    EXPECT_NEAR(doubled(i), 2.0 * single(i), 1e-12);
  }

  MATX_EXIT_HANDLER();
}

TEST(OperatorTests, RandomJITComplexUniformBetaRealOnly)
{
  MATX_ENTER_HANDLER();
  CUDAJITExecutor exec{};

  using TestType = cuda::std::complex<float>;
  constexpr index_t count = 64;
  constexpr uint64_t seed = 5566;
  auto out = make_tensor<TestType>({count});

  (out = random<TestType>({count}, UNIFORM, seed, 2.0f, -1.0f)).run(exec);
  exec.sync();

  for (index_t i = 0; i < count; i++) {
    ASSERT_LE(-1.0f, out(i).real());
    ASSERT_LE(out(i).real(), 1.0f);
    ASSERT_LE(0.0f, out(i).imag());
    ASSERT_LE(out(i).imag(), 2.0f);
  }

  MATX_EXIT_HANDLER();
}
#endif

// fill() in a slot that requires an actual MatX operator (not a scalar).
// zipvec is templated on operator types; passing a bare scalar here fails
// to compile because float has no Rank() / value_type / operator(). fill()
// is the zero-storage adapter that lets a constant slot into a typed-op
// position without allocating a tensor of constants.
TEST(OperatorTests, FillInZipvec)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};

  // example-begin fill-gen-test-2
  const index_t H = 8, W = 8;
  auto x = clone<2>(linspace<float>(-1.0f, 1.0f, W), {H, matxKeepDim});
  auto y = clone<2>(linspace<float>(-1.0f, 1.0f, H), {matxKeepDim, W});

  // matx::zipvec(x, y, 5.0f) does not compile: zipvec expects MatX ops on
  // every slot, and 5.0f has no Rank() / value_type. fill<float>({H, W}, 5.0f)
  // is a zero-storage rank-2 op that satisfies the slot without allocating
  // an H*W tensor of constants.
  auto voxels = zipvec(x, y, fill<float>({H, W}, 5.0f));

  auto out = make_tensor<float3>({H, W});
  (out = voxels).run(exec);
  // example-end fill-gen-test-2

  exec.sync();
  EXPECT_FLOAT_EQ(out(0, 0).z, 5.0f);
  EXPECT_FLOAT_EQ(out(H/2, W/2).z, 5.0f);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsNumericNonComplex, Range)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  // example-begin range-gen-test-1
  index_t count = 100;
  tensor_t<TestType, 1> t1{{count}};

  // Generate a sequence of 100 numbers starting at 1 and spaced by 1
  (t1 = range<0>(t1.Shape(), static_cast<TestType>(1), static_cast<TestType>(1))).run(exec);
  // example-end range-gen-test-1
  exec.sync();

  TestType one = 1;
  TestType two = 1;
  TestType three = 1;

  for (index_t i = 0; i < count; i++) {
    TestType it = static_cast<detail::value_promote_t<TestType>>(i);
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), it + one));
  }

  {
    (t1 = t1 * t1).run(exec);
    exec.sync();

    for (index_t i = 0; i < count; i++) {
      TestType it = static_cast<detail::value_promote_t<TestType>>(i);
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), (it + one) * (it + one)));
    }
  }

  {
    (t1 = t1 * two).run(exec);
    exec.sync();

    for (index_t i = 0; i < count; i++) {
      TestType it = static_cast<detail::value_promote_t<TestType>>(i);
      EXPECT_TRUE(
          MatXUtils::MatXTypeCompare(t1(i), ((it + one) * (it + one)) * two));
    }
  }

  {
    (t1 = three * t1).run(exec);
    exec.sync();

    for (index_t i = 0; i < count; i++) {
      TestType it = static_cast<detail::value_promote_t<TestType>>(i);
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), ((it + one) * (it + one)) *
                                                        two * three));
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsNumericNonComplex, Linspace)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  // Small integer arithmetic promotes to int before the final conversion, but
  // we retain the specified short as the final output type.
  MatXUtils::CheckElementType<short>(linspace<short>(0, 4, 5));

  {
    // example-begin linspace-gen-test-1
    index_t count = 100;
    auto t1 = make_tensor<TestType>({count});

    // Create a set of linearly-spaced numbers starting at 1, ending at 100, and
    // with `count` points in between
    (t1 = linspace((TestType)1, (TestType)100, count)).run(exec);
    // example-end linspace-gen-test-1
    exec.sync();

    for (index_t i = 0; i < count; i++) {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), i + 1));
    }
  }

  {
    // example-begin linspace-gen-test-2
    const TestType starts[] = {(TestType)0, (TestType)1};
    const TestType stops[] = {(TestType)1, (TestType)3};
    const index_t count = 10;

    // Create a 2D operator with 10 rows and 2 columns with linearly-spaced columns
    auto ls = linspace(starts, stops, count);
    // example-end linspace-gen-test-2
    MatXUtils::CheckElementType<TestType>(ls);

    for (int row = 0; row < ls.Size(0); row++) {
      for (int col = 0; col < ls.Size(1); col++) {
        const TestType step =
            static_cast<TestType>((stops[col] - starts[col]) / static_cast<TestType>(count - 1));
        const TestType expected = static_cast<TestType>(starts[col] + step * static_cast<TestType>(row));
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(ls(row, col), expected));
      }
    }
  }

  {
    // example-begin linspace-gen-test-3
    const TestType starts[] = {(TestType)0, (TestType)1};
    const TestType stops[] = {(TestType)1, (TestType)3};
    const index_t count = 10;

    // Create a 2D operator with 2 rows and 10 columns with linearly-spaced rows
    auto ls = linspace(starts, stops, count, 1);
    // example-end linspace-gen-test-3

    for (int row = 0; row < ls.Size(0); row++) {
      for (int col = 0; col < ls.Size(1); col++) {
        const TestType step =
            static_cast<TestType>((stops[row] - starts[row]) / static_cast<TestType>(count - 1));
        const TestType expected = static_cast<TestType>(starts[row] + step * static_cast<TestType>(col));
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(ls(row, col), expected));
      }
    }
  }

  {
    index_t count = 100;
    auto t1 = make_tensor<TestType>({count});
    (t1 = linspace((TestType)1, (TestType)100, count)).run(exec);
    (t1 = t1 + t1).run(exec);
    exec.sync();

    for (index_t i = 0; i < count; i++) {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), (i + 1) + (i + 1)));
    }
  }

  {
    index_t count = 100;
    auto t1 = make_tensor<TestType>({count});
    (t1 = linspace((TestType)1, (TestType)100, count)).run(exec);
    (t1 = (TestType)1 + t1).run(exec);
    exec.sync();

    for (index_t i = 0; i < count; i++) {
      EXPECT_TRUE(
          MatXUtils::MatXTypeCompare(t1(i), (i + 1) + 1));
    }
  }

  {
    index_t count = 100;
    auto t1 = make_tensor<TestType>({count});
    (t1 = linspace((TestType)1, (TestType)100, count)).run(exec);
    (t1 = t1 + (TestType)2).run(exec);
    exec.sync();

    for (index_t i = 0; i < count; i++) {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), (i + 1) + 2));
    }
  }

  // Test with NUM_RC > 2 (3 columns, axis=0)
  {
    // example-begin linspace-gen-test-4
    const TestType starts[] = {(TestType)0, (TestType)1, (TestType)2};
    const TestType stops[] = {(TestType)1, (TestType)3, (TestType)5};
    const index_t count = 10;

    // Create a 2D operator with 10 rows and 3 columns with linearly-spaced columns
    auto ls = linspace(starts, stops, count);
    // example-end linspace-gen-test-4

    EXPECT_EQ(ls.Size(0), count);
    EXPECT_EQ(ls.Size(1), 3);

    for (int row = 0; row < ls.Size(0); row++) {
      for (int col = 0; col < ls.Size(1); col++) {
        const TestType step =
            static_cast<TestType>((stops[col] - starts[col]) / static_cast<TestType>(count - 1));
        const TestType expected = static_cast<TestType>(starts[col] + step * static_cast<TestType>(row));
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(ls(row, col), expected));
      }
    }
  }

  // Test with NUM_RC > 2 (3 rows, axis=1)
  {
    const TestType starts[] = {(TestType)0, (TestType)1, (TestType)2};
    const TestType stops[] = {(TestType)1, (TestType)3, (TestType)5};
    const index_t count = 10;

    auto ls = linspace(starts, stops, count, 1);

    EXPECT_EQ(ls.Size(0), 3);
    EXPECT_EQ(ls.Size(1), count);

    for (int row = 0; row < ls.Size(0); row++) {
      for (int col = 0; col < ls.Size(1); col++) {
        const TestType step =
            static_cast<TestType>((stops[row] - starts[row]) / static_cast<TestType>(count - 1));
        const TestType expected = static_cast<TestType>(starts[row] + step * static_cast<TestType>(col));
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(ls(row, col), expected));
      }
    }
  }

  // Test with NUM_RC = 4
  {
    const TestType starts[] = {(TestType)0, (TestType)1, (TestType)2, (TestType)3};
    const TestType stops[] = {(TestType)1, (TestType)3, (TestType)5, (TestType)7};
    const index_t count = 20;

    auto ls = linspace(starts, stops, count);

    EXPECT_EQ(ls.Size(0), count);
    EXPECT_EQ(ls.Size(1), 4);

    for (int row = 0; row < ls.Size(0); row++) {
      for (int col = 0; col < ls.Size(1); col++) {
        const TestType step =
            static_cast<TestType>((stops[col] - starts[col]) / static_cast<TestType>(count - 1));
        const TestType expected = static_cast<TestType>(starts[col] + step * static_cast<TestType>(row));
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(ls(row, col), expected));
      }
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsFloatNonComplex, Logspace)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  // example-begin logspace-gen-test-1
  index_t count = 20;
  tensor_t<TestType, 1> t1{{count}};
  TestType start = static_cast<TestType>(1.0f);
  TestType stop = static_cast<TestType>(2.0f);
  auto s = t1.Shape();

  // Create a logarithmically-spaced sequence of numbers and assign to tensor "t1"
  (t1 = logspace<0>(s, start, stop)).run(exec);
  // example-end logspace-gen-test-1

  exec.sync();

  // Use doubles for verification since half operators have no equivalent host
  // types
  double step = (static_cast<double>(stop) - static_cast<double>(start)) /
                static_cast<double>(s[s.size() - 1] - 1);

  for (index_t i = 0; i < count; i++) {
    const double expected = cuda::std::pow(
        10.0, static_cast<double>(start) + step * static_cast<double>(i));

    if constexpr (IsHalfType<TestType>()) {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), expected, 2));
    }
    else {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), expected, 0.01));
    }
  }

  MATX_EXIT_HANDLER();
}

#ifdef MATX_EN_JIT
template <typename TestType>
void TestLogspaceJITType(CUDAJITExecutor &exec)
{
  constexpr index_t count = 8;
  auto direct = make_tensor<TestType>({count});
  auto composed = make_tensor<TestType>({count});
  auto op = logspace<0>(direct.Shape(), TestType{0.0f}, TestType{2.0f});

  (direct = op).run(exec);
  (composed = op * TestType{2.0f}).run(exec);
  exec.sync();

  for (index_t i = 0; i < count; i++) {
    const auto exponent = 2.0 * static_cast<double>(i) /
                          static_cast<double>(count - 1);
    const auto expected = cuda::std::pow(10.0, exponent);

    if constexpr (IsHalfType<TestType>()) {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(direct(i), expected, 2));
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(composed(i), expected * 2.0, 2));
    }
    else {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(direct(i), expected, 0.01));
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(composed(i), expected * 2.0, 0.01));
    }
  }
}

TEST(OperatorTests, LogspaceJIT)
{
  MATX_ENTER_HANDLER();
  CUDAJITExecutor exec{};

  TestLogspaceJITType<matxFp16>(exec);
  TestLogspaceJITType<matxBf16>(exec);
  TestLogspaceJITType<float>(exec);
  TestLogspaceJITType<double>(exec);

  MATX_EXIT_HANDLER();
}
#endif


TYPED_TEST(BasicGeneratorTestsNumeric, Eye)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  // example-begin eye-gen-test-1
  index_t count = 10;

  auto t2 = make_tensor<TestType>({count, count});
  auto t3 = make_tensor<TestType>({count, count, count});
  auto t4 = make_tensor<TestType>({count, count, count, count});

  auto eye_op = eye<TestType>();


  // For each of t2, t3, and t4 the values on the diagonal where each index is the same
  // is 1, and 0 everywhere else
  (t2 = eye_op).run(exec);
  (t3 = eye_op).run(exec);
  (t4 = eye_op).run(exec);
  // example-end eye-gen-test-1

  TestType one = static_cast<TestType>(1.0f);
  TestType zero = static_cast<TestType>(0.0f);

  exec.sync();

  for (index_t i = 0; i < count; i++) {
    for (index_t j = 0; j < count; j++) {
      if (i == j)
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), one));
      else
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), zero));
    }
  }

  for (index_t i = 0; i < count; i++) {
    for (index_t j = 0; j < count; j++) {
      for (index_t k = 0; k < count; k++) {
        if (i == j && j == k)
          EXPECT_TRUE(MatXUtils::MatXTypeCompare(t3(i, j, k), one));
        else
          EXPECT_TRUE(MatXUtils::MatXTypeCompare(t3(i, j, k), zero));
      }
    }
  }

  for (index_t i = 0; i < count; i++) {
    for (index_t j = 0; j < count; j++) {
      for (index_t k = 0; k < count; k++) {
        for (index_t l = 0; l < count; l++) {
          if (i == j && j == k && k == l)
            EXPECT_TRUE(MatXUtils::MatXTypeCompare(t4(i, j, k, l), one));
          else
            EXPECT_TRUE(MatXUtils::MatXTypeCompare(t4(i, j, k, l), zero));
        }
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsNumeric, Diag)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  index_t count = 10;
  TestType c = GenerateData<TestType>();

  // example-begin diag-gen-test-1
  // Create a 2D, 3D, and 4D tensor and make only their diagonal elements set to `c`
  auto t2 = make_tensor<TestType>({count, count});
  auto t3 = make_tensor<TestType>({count, count, count});
  auto t4 = make_tensor<TestType>({count, count, count, count});

  auto diag2 = diag<TestType>({count, count}, c);
  auto diag3 = diag<TestType>({count, count, count}, c);
  auto diag4 = diag<TestType>({count, count, count, count}, c);

  (t2 = diag2).run(exec);
  (t3 = diag3).run(exec);
  (t4 = diag4).run(exec);
  // example-end diag-gen-test-1

  TestType zero = static_cast<TestType>(0.0f);

  exec.sync();

  for (index_t i = 0; i < count; i++) {
    for (index_t j = 0; j < count; j++) {
      if (i == j)
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), c));
      else
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), zero));
    }
  }

  for (index_t i = 0; i < count; i++) {
    for (index_t j = 0; j < count; j++) {
      for (index_t k = 0; k < count; k++) {
        if (i == j && j == k)
          EXPECT_TRUE(MatXUtils::MatXTypeCompare(t3(i, j, k), c));
        else
          EXPECT_TRUE(MatXUtils::MatXTypeCompare(t3(i, j, k), zero));
      }
    }
  }

  for (index_t i = 0; i < count; i++) {
    for (index_t j = 0; j < count; j++) {
      for (index_t k = 0; k < count; k++) {
        for (index_t l = 0; l < count; l++) {
          if (i == j && j == k && k == l)
            EXPECT_TRUE(MatXUtils::MatXTypeCompare(t4(i, j, k, l), c));
          else
            EXPECT_TRUE(MatXUtils::MatXTypeCompare(t4(i, j, k, l), zero));
        }
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsFloatNonComplexNonHalf, Chirp)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  index_t count = 1500;
  TestType end = 10;
  TestType f0 = -200;
  TestType f1 = 300;

  auto pb = std::make_unique<detail::MatXPybind>();
  pb->template InitAndRunTVGenerator<TestType>(
      "01_signal", "chirp", "run", {count, static_cast<index_t>(end), static_cast<index_t>(f0), static_cast<index_t>(f1)});

  // example-begin chirp-gen-test-1
  auto t1 = make_tensor<TestType>({count});
  // Create a chirp of length "count" and assign it to tensor "t1"
  (t1 = chirp(count, end, f0, end, f1)).run(exec);
  // example-end chirp-gen-test-1

  MATX_TEST_ASSERT_COMPARE(pb, t1, "Y", 0.01);

  // A tensor of sample times gives the same chirps as the generated time base
  auto t = make_tensor<TestType>({count});
  auto t2 = make_tensor<TestType>({count});
  auto t1c = make_tensor<cuda::std::complex<TestType>>({count});
  auto t2c = make_tensor<cuda::std::complex<TestType>>({count});
  (t = linspace(static_cast<TestType>(0), end, count)).run(exec);
  (t2 = chirp(t, f0, end, f1)).run(exec);
  (t1c = cchirp(count, end, f0, end, f1)).run(exec);
  (t2c = cchirp(t, f0, end, f1)).run(exec);
  exec.sync();
  for (index_t i = 0; i < count; i++) {
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2(i), t1(i)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2c(i), t1c(i)));
  }

  pb.reset();
  MATX_EXIT_HANDLER();
}

TYPED_TEST(BasicGeneratorTestsFloatNonComplexNonHalf, CChirp)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  index_t count = 1500;
  TestType end = 10;
  TestType f0 = -200;
  TestType f1 = 300;

  auto pb = std::make_unique<detail::MatXPybind>();
  pb->template InitAndRunTVGenerator<cuda::std::complex<TestType>>(
      "01_signal", "cchirp", "run", {count, static_cast<index_t>(end), static_cast<index_t>(f0), static_cast<index_t>(f1)});

  // example-begin cchirp-gen-test-1
  auto t1c = make_tensor<cuda::std::complex<TestType>>({count});
  // Create a complex chirp of length "count" and assign it to tensor "t1c"
  (t1c = cchirp(count, end, f0, end, f1, ChirpMethod::CHIRP_METHOD_LINEAR)).run(exec);
  // example-end cchirp-gen-test-1

  MATX_TEST_ASSERT_COMPARE(pb, t1c, "Y", 0.01);

  pb.reset();
  MATX_EXIT_HANDLER();
}
