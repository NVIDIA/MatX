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
#include <cfenv>
#include <type_traits>
#include <random>

using namespace matx;

template <typename TensorType>
class ReductionTestsComplex : public ::testing::Test {
};
template <typename TensorType>
class ReductionTestsFloat : public ::testing::Test {
};
template <typename TensorType>
class ReductionTestsNumeric : public ::testing::Test {
};
template <typename TensorType>
class ReductionTestsNumericNonComplex : public ::testing::Test {
};

template <typename TensorType>
class ReductionTestsFloatNonComplex : public ::testing::Test {
};
template <typename TensorType>
class ReductionTestsFloatNonComplexNonHalf : public ::testing::Test {
};
template <typename TensorType>
class ReductionTestsIntegral : public ::testing::Test {
};
template <typename TensorType>
class ReductionTestsBoolean : public ::testing::Test {
};
template <typename TensorType>
class ReductionTestsFloatHalf : public ::testing::Test {
};
template <typename TensorType>
class ReductionTestsNumericNoHalf : public ::testing::Test {
};
template <typename TensorType>
class ReductionTestsAll : public ::testing::Test {
};
template <typename TensorType>
class ReductionTestsComplexNonHalfTypes : public ::testing::Test {
};

template <typename TensorType>
class ReductionTestsFloatNonComplexNonHalfAllExecs : public ::testing::Test {
};

template <typename TensorType>
class ReductionTestsNumericNoHalfAllExecs : public ::testing::Test {
};

template <typename TensorType>
class ReductionTestsComplexNonHalfTypesAllExecs : public ::testing::Test {
};

template <typename TensorType>
class ReductionTestsNumericNonComplexAllExecs : public ::testing::Test {
};

TYPED_TEST_SUITE(ReductionTestsAll, MatXAllTypesCUDAExec);
TYPED_TEST_SUITE(ReductionTestsComplex, MatXComplexTypesCUDAExec);
TYPED_TEST_SUITE(ReductionTestsFloat, MatXFloatTypesCUDAExec);
TYPED_TEST_SUITE(ReductionTestsNumeric, MatXNumericTypesCUDAExec);
TYPED_TEST_SUITE(ReductionTestsIntegral, MatXAllIntegralTypesCUDAExec);
TYPED_TEST_SUITE(ReductionTestsNumericNonComplex,
                 MatXNumericNonComplexTypesCUDAExec);
TYPED_TEST_SUITE(ReductionTestsFloatNonComplex, MatXFloatNonComplexTypesCUDAExec);
TYPED_TEST_SUITE(ReductionTestsFloatNonComplexNonHalf,
                 MatXFloatNonComplexNonHalfTypesCUDAExec);
TYPED_TEST_SUITE(ReductionTestsBoolean, MatXBoolTypesCUDAExec);
TYPED_TEST_SUITE(ReductionTestsFloatHalf, MatXFloatHalfTypesCUDAExec);
TYPED_TEST_SUITE(ReductionTestsNumericNoHalf, MatXNumericNonHalfTypesCUDAExec);
TYPED_TEST_SUITE(ReductionTestsComplexNonHalfTypes, MatXComplexNonHalfTypesCUDAExec);


TYPED_TEST_SUITE(ReductionTestsNumericNonComplexAllExecs,
                 MatXNumericNonComplexTypesAllExecs);
TYPED_TEST_SUITE(ReductionTestsFloatNonComplexNonHalfAllExecs,
                 MatXFloatNonComplexNonHalfTypesAllExecs);
TYPED_TEST_SUITE(ReductionTestsNumericNoHalfAllExecs, MatXNumericNoHalfTypesAllExecs);
TYPED_TEST_SUITE(ReductionTestsComplexNonHalfTypesAllExecs, MatXComplexNonHalfTypesAllExecs);


TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, VarianceStd)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto pb = std::make_unique<detail::MatXPybind>();
  constexpr index_t size = 100;
  pb->InitAndRunTVGenerator<TestType>("00_operators", "stats", "run", {size});

  auto t0 = make_tensor<TestType>({});
  tensor_t<TestType, 1> t1({size});
  pb->NumpyToTensorView(t1, "x");

  // example-begin var-test-1
  (t0 = var(t1)).run(exec);
  // example-end var-test-1
  MATX_TEST_ASSERT_COMPARE(pb, t0, "var_ub", 0.01);

  (t0 = var(t1, 0)).run(exec);
  MATX_TEST_ASSERT_COMPARE(pb, t0, "var_ml", 0.01);

  // example-begin stdd-test-1
  (t0 = stdd(t1)).run(exec);
  // example-end stdd-test-1
  MATX_TEST_ASSERT_COMPARE(pb, t0, "std_ub", 0.01);

  (t0 = stdd(t1, 0)).run(exec);
  MATX_TEST_ASSERT_COMPARE(pb, t0, "std_ml", 0.01);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsComplexNonHalfTypesAllExecs, VarianceStdComplex)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto pb = std::make_unique<detail::MatXPybind>();
  constexpr index_t size = 100;
  pb->InitAndRunTVGenerator<TestType>("00_operators", "stats", "run", {size});

  auto t0 = make_tensor<typename TestType::value_type>({});
  tensor_t<TestType, 1> t1({size});
  pb->NumpyToTensorView(t1, "x");

  (t0 = var(t1)).run(exec);
  MATX_TEST_ASSERT_COMPARE(pb, t0, "var_ub", 0.01);

  auto var_ml = var(t1, 0);
  MatXUtils::CheckElementType<typename TestType::value_type>(var_ml);
  (t0 = var_ml * 1.0f).run(exec);
  MATX_TEST_ASSERT_COMPARE(pb, t0, "var_ml", 0.01);

  (t0 = stdd(t1)).run(exec);
  MATX_TEST_ASSERT_COMPARE(pb, t0, "std_ub", 0.01);

  auto stdd_ml = stdd(t1, 0);
  MatXUtils::CheckElementType<typename TestType::value_type>(stdd_ml);
  (t0 = stdd_ml * 1.0f).run(exec);
  MATX_TEST_ASSERT_COMPARE(pb, t0, "std_ml", 0.01);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsNumericNoHalfAllExecs, Sum)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  {
    int x = 273;
    int y = 2;
    int z = 4;
    auto a = matx::make_tensor<TestType, 3>(
        {x, y, z});
    auto b = matx::make_tensor<TestType, 2>(
        {x, y});

    (a = TestType(1)).run(exec);

    // example-begin sum-test-2
    // Reduce a 3D tensor into a 2D by taking the sum of the last dimension
    (b = sum(a, {2})).run(exec);
    // example-end sum-test-2
    exec.sync();
    for(int i = 0 ; i < x ; i++) {
      for(int j = 0; j < y ; j++) {
        ASSERT_TRUE( MatXUtils::MatXTypeCompare(b(i,j), static_cast<TestType>(z)));
      }
    }
  }

  {
    auto t0 = make_tensor<TestType>({});

    auto t4 = ones<TestType>({3, 4, 5, 6});
    auto t3 = ones<TestType>({3, 4, 5});
    auto t2 = ones<TestType>({3, 4});
    auto t1 = ones<TestType>({3});

    // example-begin sum-test-1
    // Reduce a 4D tensor into a 0D by taking the sum of all elements
    (t0 = sum(t4)).run(exec);
    // example-end sum-test-1
    exec.sync();
    ASSERT_TRUE(MatXUtils::MatXTypeCompare(
        t0(), (TestType)(t4.Size(0) * t4.Size(1) * t4.Size(2) * t4.Size(3))));

     (t0 = sum(t3)).run(exec);
     exec.sync();
     ASSERT_TRUE(MatXUtils::MatXTypeCompare(
         t0(), (TestType)(t3.Size(0) * t3.Size(1) * t3.Size(2))));

     (t0 = sum(t2)).run(exec);
     exec.sync();
     ASSERT_TRUE(
         MatXUtils::MatXTypeCompare(t0(), (TestType)(t2.Size(0) * t2.Size(1))));

     (t0 = sum(t1)).run(exec);
     exec.sync();
     ASSERT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(t1.Size(0))));
  }
  {
    tensor_t<TestType, 1> t1({3});

    auto t4 = ones<TestType>({3, 4, 5, 6});
    auto t3 = ones<TestType>({3, 4, 5});
    auto t2 = ones<TestType>({3, 4});

    (t1 = sum(t4, {1, 2, 3})).run(exec);

    exec.sync();
    for (index_t i = 0; i < t1.Size(0); i++) {
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(
          t1(i), (TestType)(t4.Size(1) * t4.Size(2) * t4.Size(3))));
    }

    (t1 = sum(t3, {1, 2})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t1.Size(0); i++) {
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(
          t1(i), (TestType)(t3.Size(1) * t3.Size(2))));
    }

    (t1 = sum(t2, {1})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t1.Size(0); i++) {
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(t1(i), (TestType)(t2.Size(1))));
    }

    // Test tensor input too
    auto t2t = make_tensor<TestType>({3, 4});
    (t2t = ones<TestType>({3, 4})).run(exec);
    (t1 = sum(t2t, {1})).run(exec);
    exec.sync();

    for (index_t i = 0; i < t1.Size(0); i++) {
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(t1(i), (TestType)(t2t.Size(1))));
    }
  }
  {
    tensor_t<TestType, 2> t2({3, 4});

    auto t4 = ones<TestType>({3, 4, 5, 6});
    auto t3 = ones<TestType>({3, 4, 5});

    (t2 = sum(t4, {2, 3})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2(i, j), static_cast<TestType>(t4.Size(2) * t4.Size(3))));
      }
    }

    (t2 = sum(t3, {2})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        ASSERT_TRUE(
            MatXUtils::MatXTypeCompare(t2(i, j), static_cast<TestType>(t3.Size(2))));
      }
    }
  }

  MATX_EXIT_HANDLER();
}


// This works with half precision, but we need the proper test infrastructure to prevent compiling
// half types for CCs that don't support it. Disable half on this test for now
TYPED_TEST(ReductionTestsFloatNonComplex, Softmax)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto pb = std::make_unique<detail::MatXPybind>();
  constexpr index_t size = 300;
  pb->InitAndRunTVGenerator<TestType>("00_reductions", "softmax", "run", {80, size, size});

  tensor_t<TestType, 1> t1({size});
  tensor_t<TestType, 1> t1_out({size});
  pb->NumpyToTensorView(t1, "t1");

  // example-begin softmax-test-1
  (t1_out = softmax(t1)).run(exec);
  // example-end softmax-test-1

  MATX_TEST_ASSERT_COMPARE(pb, t1_out, "t1_sm", 0.01);

  auto t3    = make_tensor<TestType>({80,size,size});
  auto t3_out = make_tensor<TestType>({80,size,size});
  pb->NumpyToTensorView(t3, "t3");
  // example-begin softmax-test-2
  (t3_out = softmax(t3, {2})).run(exec);
  // example-end softmax-test-2

  MATX_TEST_ASSERT_COMPARE(pb, t3_out, "t3_sm_axis2", 0.01);

  MATX_EXIT_HANDLER();
}

// softmax over a leading dimension. The input is not square, so the per-column
// maximum cannot line up with the wrong axis by accident.
TEST(ReductionTests, SoftmaxDim0)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};

  auto in = make_tensor<float>({3, 2});
  in.SetVals({{0, 1}, {3, 0}, {1, 5}});
  auto out = make_tensor<float>({3, 2});
  (out = softmax(in, {0})).run(exec);
  exec.sync();

  // scipy.special.softmax(in, axis=0)
  const float expected[3][2] = {{0.042010f, 0.017868f}, {0.843795f, 0.006573f}, {0.114195f, 0.975559f}};
  for (index_t r = 0; r < 3; r++) {
    for (index_t c = 0; c < 2; c++) {
      ASSERT_NEAR(out(r, c), expected[r][c], 1e-5) << "at " << r << ", " << c;
    }
  }

  MATX_EXIT_HANDLER();
}

// softmax over two axes of a rank-3 tensor. The axes must give the same result in either order.
TEST(ReductionTests, SoftmaxMultiAxis)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};

  auto in = make_tensor<float>({2, 3, 4});
  for (index_t i = 0; i < 2; i++) {
    for (index_t j = 0; j < 3; j++) {
      for (index_t k = 0; k < 4; k++) {
        in(i, j, k) = static_cast<float>((i * 7 + j * 5 + k * 3) % 11) * 0.25f;
      }
    }
  }

  // Reference: for each j, softmax over the 2 x 4 values in(:, j, :)
  float expected[2][3][4];
  for (index_t j = 0; j < 3; j++) {
    float mx = in(0, j, 0);
    for (index_t i = 0; i < 2; i++) {
      for (index_t k = 0; k < 4; k++) {
        mx = std::max(mx, in(i, j, k));
      }
    }
    float sum = 0;
    for (index_t i = 0; i < 2; i++) {
      for (index_t k = 0; k < 4; k++) {
        sum += std::exp(in(i, j, k) - mx);
      }
    }
    for (index_t i = 0; i < 2; i++) {
      for (index_t k = 0; k < 4; k++) {
        expected[i][j][k] = std::exp(in(i, j, k) - mx) / sum;
      }
    }
  }

  auto out02 = make_tensor<float>({2, 3, 4});
  auto out20 = make_tensor<float>({2, 3, 4});
  (out02 = softmax(in, {0, 2})).run(exec);
  (out20 = softmax(in, {2, 0})).run(exec);
  exec.sync();

  for (index_t i = 0; i < 2; i++) {
    for (index_t j = 0; j < 3; j++) {
      for (index_t k = 0; k < 4; k++) {
        ASSERT_NEAR(out02(i, j, k), expected[i][j][k], 1e-5) << "{0, 2} at " << i << ", " << j << ", " << k;
        ASSERT_NEAR(out20(i, j, k), expected[i][j][k], 1e-5) << "{2, 0} at " << i << ", " << j << ", " << k;
      }
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, PermutedReduce)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  tensor_t<TestType, 2> t2a({50, 60});
  tensor_t<TestType, 2> t2b({50, 60});
  tensor_t<index_t, 2> t2ai({50, 60});
  tensor_t<index_t, 2> t2bi({50, 60});
  tensor_t<TestType, 4> t4({30, 40, 50, 60});

  auto t4r = make_tensor<float>({30, 40, 50, 60});
  auto t4rv = t4r.View({TotalSize(t4)});
  std::random_device r;
  std::default_random_engine e1(r());
  std::uniform_real_distribution<float> ud{0,1};
  for (index_t i = 0; i < t4rv.Size(0); i++) {
    t4rv(i) = ud(e1);
  }

  (t4 = as_type<TestType>(t4r)).run(exec);
  {
    (t2a = sum(permute(t4,{2,3,0,1}))).run(exec);
    (t2b = sum(t4, {0,1})).run(exec);

    exec.sync();
    for (index_t i = 0; i < t2a.Size(0); i++) {
      for (index_t j = 0; j < t2a.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2a(i, j), t2b(i,j),.1));
      }
    }
  }

  {
    (t2a = mean(permute(t4,{2,3,0,1}))).run(exec);
    (t2b = mean(t4, {0,1})).run(exec);

    exec.sync();
    for (index_t i = 0; i < t2a.Size(0); i++) {
      for (index_t j = 0; j < t2a.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2a(i, j), t2b(i,j)));
      }
    }
  }

#if 0  // not currently supported
  {
    median(t2a, permute(t4,{2,3,0,1}), exec);
    median(t2b, t4, {0,1}, exec);

    exec.sync();
    for (index_t i = 0; i < t2a.Size(0); i++) {
      for (index_t j = 0; j < t2a.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2a(i, j), t2b(i,j)));
      }
    }
  }
#endif

  if constexpr (!is_complex_v<TestType>)
  {
    (t2a = prod(permute(t4,{2,3,0,1}))).run(exec);
    (t2b = prod(t4, {0,1})).run(exec);

    exec.sync();
    for (index_t i = 0; i < t2a.Size(0); i++) {
      for (index_t j = 0; j < t2a.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2a(i, j), t2b(i,j)));
      }
    }
  }

  if constexpr (!is_complex_v<TestType>)
  {
    // example-begin max-test-2
    // Reduce a 4D tensor into a 2D tensor by collapsing the inner two dimensions. Both
    // examples permute the dimensions before the reduction
    (t2a = max(permute(t4,{2,3,0,1}))).run(exec);
    (t2b = max(t4, {0,1})).run(exec);
    // example-end max-test-2

    exec.sync();
    for (index_t i = 0; i < t2a.Size(0); i++) {
      for (index_t j = 0; j < t2a.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2a(i, j), t2b(i,j)));
      }
    }
  }

  if constexpr (!is_complex_v<TestType>)
  {
    // example-begin min-test-2
    // Reduce a 4D tensor into a 2D tensor by collapsing the inner two dimensions. Both
    // examples permute the dimensions before the reduction
    (t2a = min(permute(t4,{2,3,0,1}))).run(exec);
    (t2b = min(t4, {0,1})).run(exec);
    // example-end min-test-2

    exec.sync();
    for (index_t i = 0; i < t2a.Size(0); i++) {
      for (index_t j = 0; j < t2a.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2a(i, j), t2b(i,j)));
      }
    }
  }

  if constexpr (!is_complex_v<TestType>)
  {
    // example-begin argmax-test-2
    // Reduce a 4D tensor into a 2D tensor by collapsing the inner two dimensions. Both
    // examples permute the dimensions before the reduction
    (mtie(t2a, t2ai) = argmax(permute(t4,{2,3,0,1}))).run(exec);
    (mtie(t2b, t2bi) = argmax(t4, {0,1})).run(exec);
    // example-end argmax-test-2

    exec.sync();
    for (index_t i = 0; i < t2a.Size(0); i++) {
      for (index_t j = 0; j < t2a.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2a(i, j), t2b(i,j)));
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2ai(i, j), t2bi(i,j)));
      }
    }
  }

  if constexpr (!is_complex_v<TestType>)
  {
    // example-begin argmin-test-2
    // Reduce a 4D tensor into a 2D tensor by collapsing the inner two dimensions. Both
    // examples permute the dimensions before the reduction
    (mtie(t2a, t2ai) = argmin(permute(t4,{2,3,0,1}))).run(exec);
    (mtie(t2b, t2bi) = argmin(t4, {0,1})).run(exec);
    // example-end argmin-test-2

    exec.sync();
    for (index_t i = 0; i < t2a.Size(0); i++) {
      for (index_t j = 0; j < t2a.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2a(i, j), t2b(i,j)));
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2ai(i, j), t2bi(i,j)));
      }
    }
  }

  if constexpr (cuda::std::is_same_v<TestType, bool>)
  {
    // example-begin any-test-2
    // Reduce a 4D tensor into a 2D tensor by collapsing the inner two dimensions. Both
    // examples permute the dimensions before the reduction
    (t2a = any(permute(t4,{2,3,0,1}))).run(exec);
    (t2b = any(t4, {0,1})).run(exec);
    // example-end any-test-2

    exec.sync();
    for (index_t i = 0; i < t2a.Size(0); i++) {
      for (index_t j = 0; j < t2a.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2a(i, j), t2b(i,j)));
      }
    }
  }

  if constexpr (cuda::std::is_same_v<TestType, bool>)
  {
    // example-begin all-test-2
    // Reduce a 4D tensor into a 2D tensor by collapsing the inner two dimensions. Both
    // examples permute the dimensions before the reduction
    (t2a = all(permute(t4,{2,3,0,1}))).run(exec);
    (t2b = all(t4, {0,1})).run(exec);
    // example-end all-test-2

    exec.sync();
    for (index_t i = 0; i < t2a.Size(0); i++) {
      for (index_t j = 0; j < t2a.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2a(i, j), t2b(i,j)));
      }
    }
  }

  if constexpr (!is_complex_v<TestType>)
  {
    (t2a = var(permute(t4,{2,3,0,1}))).run(exec);
    (t2b = var(t4, {0,1})).run(exec);

    exec.sync();
    for (index_t i = 0; i < t2a.Size(0); i++) {
      for (index_t j = 0; j < t2a.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2a(i, j), t2b(i,j)));
      }
    }
  }

  if constexpr (!is_complex_v<TestType>)
  {
    (t2a = stdd(permute(t4,{2,3,0,1}))).run(exec);
    (t2b = stdd(t4, {0,1})).run(exec);

    exec.sync();
    for (index_t i = 0; i < t2a.Size(0); i++) {
      for (index_t j = 0; j < t2a.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(
            t2a(i, j), t2b(i,j)));
      }
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsNumericNonComplex, TransposedMatrixReduce)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  // Odd dimensions exercise partial tiles in both the output and reduction
  // directions. Rank three also verifies that batches retain their offsets.
  constexpr index_t batches = 3;
  constexpr index_t rows = 19;
  constexpr index_t columns = 37;
  tensor_t<TestType, 3> input({batches, rows, columns});
  tensor_t<TestType, 2> sum_out({batches, columns});
  tensor_t<TestType, 2> prod_out({batches, columns});
  tensor_t<TestType, 2> min_out({batches, columns});
  tensor_t<TestType, 2> max_out({batches, columns});

  for (index_t batch = 0; batch < batches; ++batch) {
    for (index_t row = 0; row < rows; ++row) {
      for (index_t column = 0; column < columns; ++column) {
        input(batch, row, column) =
            static_cast<TestType>(row == 0 ? 2 : 1);
      }
    }
  }

  const auto transposed = input.Permute({0, 2, 1});
  (sum_out = sum(transposed)).run(exec);
  (prod_out = prod(transposed)).run(exec);
  (min_out = min(transposed)).run(exec);
  (max_out = max(transposed)).run(exec);
  exec.sync();

  for (index_t batch = 0; batch < batches; ++batch) {
    for (index_t column = 0; column < columns; ++column) {
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(sum_out(batch, column),
                                             static_cast<TestType>(rows + 1)));
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(prod_out(batch, column),
                                             static_cast<TestType>(2)));
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(min_out(batch, column),
                                             static_cast<TestType>(1)));
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(max_out(batch, column),
                                             static_cast<TestType>(2)));
    }
  }

  // A plain non-contiguous slice is intentionally not treated as a transpose;
  // it must continue through the general reduction fallback.
  const cuda::std::array<index_t, 3> slice_firsts{0, 0, 0};
  const cuda::std::array<index_t, 3> slice_ends{batches, rows, columns};
  const cuda::std::array<index_t, 3> slice_strides{1, 1, 2};
  auto sliced = input.Slice(slice_firsts, slice_ends, slice_strides);
  tensor_t<TestType, 2> sliced_sum({batches, rows});
  (sliced_sum = sum(sliced)).run(exec);
  exec.sync();

  for (index_t batch = 0; batch < batches; ++batch) {
    for (index_t row = 0; row < rows; ++row) {
      TestType expected{};
      for (index_t column = 0; column < sliced.Size(2); ++column) {
        expected += input(batch, row, column * 2);
      }
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(sliced_sum(batch, row), expected));
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsComplex, TransposedMatrixSum)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  using InnerType = typename inner_op_type_t<TestType>::type;

  ExecType exec{};
  constexpr index_t rows = 11;
  constexpr index_t columns = 35;
  tensor_t<TestType, 2> input({rows, columns});
  tensor_t<TestType, 1> output({columns});

  for (index_t row = 0; row < rows; ++row) {
    for (index_t column = 0; column < columns; ++column) {
      input(row, column) = TestType{static_cast<InnerType>(1)};
    }
  }

  (output = sum(input.Permute({1, 0}))).run(exec);
  exec.sync();

  for (index_t column = 0; column < columns; ++column) {
    const TestType expected{static_cast<InnerType>(rows)};
    ASSERT_TRUE(MatXUtils::MatXTypeCompare(output(column), expected));
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatHalf, TransposedMatrixReduce)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};
  constexpr index_t rows = 13;
  constexpr index_t columns = 33;
  tensor_t<TestType, 2> input({rows, columns});
  tensor_t<TestType, 1> sum_out({columns});
  tensor_t<TestType, 1> min_out({columns});
  tensor_t<TestType, 1> max_out({columns});

  for (index_t row = 0; row < rows; ++row) {
    for (index_t column = 0; column < columns; ++column) {
      input(row, column) = static_cast<TestType>(row == 0 ? 2 : 1);
    }
  }

  const auto transposed = input.Permute({1, 0});
  (sum_out = sum(transposed)).run(exec);
  (min_out = min(transposed)).run(exec);
  (max_out = max(transposed)).run(exec);
  exec.sync();

  for (index_t column = 0; column < columns; ++column) {
    ASSERT_TRUE(MatXUtils::MatXTypeCompare(
        sum_out(column), static_cast<TestType>(rows + 1)));
    ASSERT_TRUE(MatXUtils::MatXTypeCompare(
        min_out(column), static_cast<TestType>(1)));
    ASSERT_TRUE(MatXUtils::MatXTypeCompare(
        max_out(column), static_cast<TestType>(2)));
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsNumericNonComplexAllExecs, Any)
{
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  MATX_ENTER_HANDLER();
  {
    auto t0 = make_tensor<TestType>({});

    tensor_t<TestType, 1> t1({30});
    tensor_t<TestType, 2> t2({30, 40});
    tensor_t<TestType, 3> t3({30, 40, 50});
    tensor_t<TestType, 4> t4({30, 40, 50, 60});

    (t1 = zeros<TestType>(t1.Shape())).run(exec);
    (t2 = zeros<TestType>(t2.Shape())).run(exec);
    (t3 = zeros<TestType>(t3.Shape())).run(exec);
    (t4 = zeros<TestType>(t4.Shape())).run(exec);
    exec.sync();

    t1(5) = 5;
    t3(1, 1, 1) = 6;

    // example-begin any-test-1
    // Reduce a 4D tensor into a single output (0D) tensor indicating whether any values were
    // convertible to "true"
    (t0 = any(t4)).run(exec);
    // example-end any-test-1
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(0)));

    (t0 = any(t3)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(1)));

    (t0 = any(t2)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(0)));

    (t0 = any(t1)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(1)));

    // any() holds its own view of the input, so pointing the input tensor object at other
    // data after building the operator does not change the result
    {
      auto in = t1;
      auto any_op = any(in);
      tensor_t<TestType, 1> zero({30});
      (zero = zeros<TestType>(zero.Shape())).run(exec);
      in.Shallow(zero);
      (t0 = any_op).run(exec);
      exec.sync();
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(1)));
    }

    // test partial reduction
    (t2 = any(t4, {2, 3})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), (TestType)(0)));
      }
    }

    (t2 = any(t3, {2})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), (TestType)(i == 1 && j == 1)));
      }
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, AllClose)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  // example-begin allclose-test-1
  auto A = make_tensor<TestType>({5, 5, 5});
  auto B = make_tensor<TestType>({5, 5, 5});
  auto C = make_tensor<int>({});

  (A = ones<TestType>(A.Shape())).run(exec);
  (B = ones<TestType>(B.Shape())).run(exec);
  allclose(C, A, B, 1e-5, 1e-8, exec);
  // example-end allclose-test-1
  exec.sync();

  ASSERT_EQ(C(), 1);

  B(1,1,1) = 2;
  allclose(C, A, B, 1e-5, 1e-8, exec);
  exec.sync();

  ASSERT_EQ(C(), 0);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsNumericNonComplexAllExecs, All)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  {
    auto t0 = make_tensor<TestType>({});

    tensor_t<TestType, 1> t1({30});
    tensor_t<TestType, 2> t2({30, 40});
    tensor_t<TestType, 3> t3({30, 40, 50});
    tensor_t<TestType, 4> t4({30, 40, 50, 60});

    (t1 = ones<TestType>(t1.Shape())).run(exec);
    (t2 = ones<TestType>(t2.Shape())).run(exec);
    (t3 = ones<TestType>(t3.Shape())).run(exec);
    (t4 = ones<TestType>(t4.Shape())).run(exec);
    exec.sync();

    t1(5) = 0;
    t3(1, 1, 1) = 0;

    // example-begin all-test-1
    // Reduce a 4D tensor into a 0D tensor where the 0D is "true" if all values in "t4"
    // convert to "true", or "false" otherwise
    (t0 = all(t4)).run(exec);
    // example-end all-test-1
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(1)));

    (t0 = all(t3)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(0)));

    (t0 = all(t2)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(1)));

    (t0 = all(t1)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(0)));

    // test partial reduction
    (t2 = all(t4, {2, 3})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), (TestType)(1)));
      }
    }

    (t2 = all(t3, {2})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), (TestType)(i != 1 || j != 1)));
      }
    }
  }

  MATX_EXIT_HANDLER();
}


TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, Percentile)
{
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  auto pb = std::make_unique<detail::MatXPybind>();
  const index_t dsize = 6;
  pb->InitAndRunTVGenerator<TestType>("00_reductions", "percentile", "run", {dsize});

  ExecType exec{};

  MATX_ENTER_HANDLER();
  {
    auto t1e = make_tensor<TestType>({dsize});
    auto t1o = make_tensor<TestType>({dsize+1});
    auto t0 = make_tensor<TestType>({});
    pb->NumpyToTensorView(t1e, "t1e");
    pb->NumpyToTensorView(t1o, "t1o");

    // example-begin percentile-test-1
    // Find the 50th percentile value in `t1e` using linear interpolation between midpoints
    (t0 = percentile(t1e, 50, PercentileMethod::LINEAR)).run(exec);
    // example-end percentile-test-1
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, t0, "t1e_linear50", 0.01);

    (t0 = percentile(t1e, 80, PercentileMethod::LINEAR)).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, t0, "t1e_linear80", 0.01);

    (t0 = percentile(t1e, 50, PercentileMethod::LOWER)).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, t0, "t1e_lower50", 0.01);

    (t0 = percentile(t1e, 80, PercentileMethod::LOWER)).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, t0, "t1e_lower80", 0.01);

    (t0 = percentile(t1e, 50, PercentileMethod::HIGHER)).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, t0, "t1e_higher50", 0.01);

    (t0 = percentile(t1e, 80, PercentileMethod::HIGHER)).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, t0, "t1e_higher80", 0.01);

    (t0 = percentile(t1o, 50, PercentileMethod::LINEAR)).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, t0, "t1o_linear50", 0.01);

    (t0 = percentile(t1o, 80, PercentileMethod::LINEAR)).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, t0, "t1o_linear80", 0.01);

    (t0 = percentile(t1o, 50, PercentileMethod::LOWER)).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, t0, "t1o_lower50", 0.01);

    (t0 = percentile(t1o, 80, PercentileMethod::LOWER)).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, t0, "t1o_lower80", 0.01);

    (t0 = percentile(t1o, 50, PercentileMethod::HIGHER)).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, t0, "t1o_higher50", 0.01);

    (t0 = percentile(t1o, 80, PercentileMethod::HIGHER)).run(exec);
    exec.sync();
    MATX_TEST_ASSERT_COMPARE(pb, t0, "t1o_higher80", 0.01);
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, PercentileMethodsAndBounds)
{
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  MATX_ENTER_HANDLER();
  {
    auto t1 = make_tensor<TestType>({5});
    auto t0 = make_tensor<TestType>({});
    t1.SetVals({0, 10, 20, 30, 40});

    auto expect_percentile = [&](uint8_t q, PercentileMethod method, double expected) {
      (t0 = percentile(t1, q, method)).run(exec);
      exec.sync();
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), static_cast<TestType>(expected), 0.01));
    };

    expect_percentile(0, PercentileMethod::LINEAR, 0.0);
    expect_percentile(100, PercentileMethod::LINEAR, 40.0);
    expect_percentile(25, PercentileMethod::HAZEN, 7.5);
    expect_percentile(25, PercentileMethod::WEIBULL, 5.0);
    expect_percentile(25, PercentileMethod::MEDIAN_UNBIASED, 6.6666666667);
    expect_percentile(25, PercentileMethod::NORMAL_UNBIASED, 6.875);
    expect_percentile(25, PercentileMethod::MIDPOINT, 10.0);
    expect_percentile(25, PercentileMethod::NEAREST, 10.0);

    // Expected values from numpy.percentile. Upper percentiles of the HAZEN, WEIBULL,
    // MEDIAN_UNBIASED, NORMAL_UNBIASED and MIDPOINT methods have an index at or past
    // the last element and must clamp to it.
    expect_percentile(10, PercentileMethod::MIDPOINT, 5.0);
    expect_percentile(80, PercentileMethod::MIDPOINT, 35.0);
    expect_percentile(10, PercentileMethod::WEIBULL, 0.0);
    expect_percentile(90, PercentileMethod::WEIBULL, 40.0);
    expect_percentile(95, PercentileMethod::HAZEN, 40.0);
    expect_percentile(90, PercentileMethod::MEDIAN_UNBIASED, 40.0);
    expect_percentile(90, PercentileMethod::NORMAL_UNBIASED, 40.0);

    auto t1_4 = make_tensor<TestType>({4});
    t1_4.SetVals({1, 2, 3, 4});
    (t0 = percentile(t1_4, 50, PercentileMethod::MIDPOINT)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), static_cast<TestType>(2.5), 0.01));

    // Ties in NEAREST round to the even index
    auto t1_6 = make_tensor<TestType>({6});
    t1_6.SetVals({0, 10, 20, 30, 40, 50});
    (t0 = percentile(t1_6, 50, PercentileMethod::NEAREST)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), static_cast<TestType>(20.0), 0.01));

    auto t1_1 = make_tensor<TestType>({1});
    t1_1.SetVals({7});
    for (auto method : {PercentileMethod::LINEAR, PercentileMethod::WEIBULL, PercentileMethod::MIDPOINT}) {
      (t0 = percentile(t1_1, 50, method)).run(exec);
      exec.sync();
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), static_cast<TestType>(7.0), 0.01));
    }

#ifndef NDEBUG
    EXPECT_THROW({ detail::percentile_impl(t0, t1, 50, static_cast<PercentileMethod>(99), exec); },
                 detail::matxException);
#endif
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, PercentileNearestRoundingModes)
{
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};

  MATX_ENTER_HANDLER();
  {
    auto input = make_tensor<TestType>({6});
    auto output = make_tensor<TestType>({});
    input.SetVals({0, 10, 20, 30, 40, 50});

    struct RestoreRoundingMode {
      int original = std::fegetround();
      ~RestoreRoundingMode() { std::fesetround(original); }
    } restore;
    ASSERT_NE(restore.original, -1);

    for (int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
      ASSERT_EQ(std::fesetround(mode), 0);
      for (auto [q, expected] : {cuda::std::pair{10, 0}, cuda::std::pair{25, 10},
                                 cuda::std::pair{30, 20}, cuda::std::pair{35, 20},
                                 cuda::std::pair{50, 20}, cuda::std::pair{70, 40}}) {
        (output = percentile(input, static_cast<unsigned char>(q), PercentileMethod::NEAREST)).run(exec);
        exec.sync();
        EXPECT_EQ(output(), static_cast<TestType>(expected));
        EXPECT_EQ(std::fegetround(), mode);
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, Median)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  {
    tensor_t<TestType, 0> t0{{}};
    tensor_t<TestType, 1> t1e{{10}};
    tensor_t<TestType, 1> t1o{{11}};
    tensor_t<TestType, 2> t2e{{2, 4}};
    tensor_t<TestType, 2> t2o{{2, 5}};
    tensor_t<TestType, 1> t1out{{2}};
    tensor_t<TestType, 1> t4out{{4}};
    tensor_t<TestType, 1> t5out{{5}};

    t1e.SetVals({1, 3, 8, 2, 9, 6, 7, 4, 5, 0});
    t1o.SetVals({1, 3, 8, 2, 9, 6, 7, 4, 5, 0, 10});
    t2e.SetVals({{2, 4, 1, 3}, {3, 1, 2, 4}});
    t2o.SetVals({{2, 4, 1, 3, 5}, {3, 1, 5, 2, 4}});

    // example-begin median-test-1
    // Compute media over all elements in "t1e" and store result in "t0"
    (t0 = median(t1e)).run(exec);
    // example-end median-test-1
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(4.5f)));

    (t0 = median(t1o)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(5)));

    (t1out = median(t2e, {1})).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1out(0), (TestType)(2.5f)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1out(1), (TestType)(2.5f)));

    (t4out = median(t2e, {0})).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t4out(0), (TestType)(2.5f)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t4out(1), (TestType)(2.5f)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t4out(2), (TestType)(1.5f)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t4out(3), (TestType)(3.5f)));

    (t1out = median(t2o, {1})).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1out(0), (TestType)(3.0f)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1out(1), (TestType)(3.0f)));

    (t5out = median(t2o, {0})).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t5out(0), (TestType)(2.5f)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t5out(1), (TestType)(2.5f)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t5out(2), (TestType)(3.0f)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t5out(3), (TestType)(2.5f)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t5out(4), (TestType)(4.5f)));
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, MinMaxNegative)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  {
    auto t = matx::make_tensor<TestType, 1>({3});
    t.SetVals({-3, -1, -7});

    ExecType exec{};

    matx::tensor_t<TestType, 0> max_val{{}};
    matx::tensor_t<matx::index_t, 0> max_idx{{}};
    (mtie(max_val, max_idx) = matx::argmax(t)).run(exec);
    exec.sync();
    ASSERT_EQ(max_val(), -1);
    ASSERT_EQ(max_idx(), 1);
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, Max)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  {
    ExecType exec{};
    using T = TestType;
    // example-begin max-test-1
    auto t0 = make_tensor<TestType>({});
    auto t1o = make_tensor<TestType>({11});

    t1o.SetVals({(T)1, (T)3, (T)8, (T)2, (T)9, (T)10, (T)6, (T)7, (T)4, (T)5, (T)11});

    // Reduce all inputs in "t1o" into "t0" by the maximum of all elements
    (t0 = max(t1o)).run(exec);
    // example-end max-test-1
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(11)));
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, Min)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  {
    ExecType exec{};
    using T = TestType;
    // example-begin min-test-1
    auto t0 = make_tensor<TestType>({});
    auto t1o = make_tensor<TestType>({11});

    t1o.SetVals({(T)1, (T)3, (T)8, (T)2, (T)9, (T)10, (T)6, (T)7, (T)4, (T)5, (T)11});

    // Reduce all inputs in "t1o" into "t0" by the minimum of all elements
    (t0 = min(t1o)).run(exec);
    // example-end min-test-1
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(1)));
  }

  MATX_EXIT_HANDLER();
}

// Tests for segmented (partial) reductions on contiguous tensors.
// These exercise the fast path added for CUB 3.2+ where contiguous tensor_views
// bypass iterator creation and use DeviceSegmentedReduce with fixed segment sizes.
// This is the pattern described in issue #940: sum(b, {1}) on a contiguous 2D tensor
// should dispatch directly to segmented reduction without creating an input iterator.
TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, SegmentedSum)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  // 2D -> 1D: sum(b, {1}) on a contiguous tensor_view — the exact pattern from issue #940
  {
    auto b = make_tensor<TestType>({4, 5});
    auto out = make_tensor<TestType>({4});

    for (index_t i = 0; i < b.Size(0); i++) {
      for (index_t j = 0; j < b.Size(1); j++) {
        b(i, j) = static_cast<TestType>(j + 1);  // each row: {1,2,3,4,5}
      }
    }

    (out = sum(b, {1})).run(exec);
    exec.sync();
    for (index_t i = 0; i < out.Size(0); i++) {
      // Sum of each row: 1+2+3+4+5 = 15
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(out(i), static_cast<TestType>(15)));
    }
  }

  // 3D -> 2D: reduce last dim on contiguous tensor
  {
    auto t3 = make_tensor<TestType>({3, 4, 5});
    auto t2 = make_tensor<TestType>({3, 4});

    for (index_t i = 0; i < t3.Size(0); i++) {
      for (index_t j = 0; j < t3.Size(1); j++) {
        for (index_t k = 0; k < t3.Size(2); k++) {
          t3(i, j, k) = static_cast<TestType>(1);
        }
      }
    }

    (t2 = sum(t3, {2})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), static_cast<TestType>(5)));
      }
    }
  }

  // 3D -> 1D: reduce last 2 dims on contiguous tensor
  {
    auto t3 = make_tensor<TestType>({3, 4, 5});
    auto t1 = make_tensor<TestType>({3});

    for (index_t i = 0; i < t3.Size(0); i++) {
      for (index_t j = 0; j < t3.Size(1); j++) {
        for (index_t k = 0; k < t3.Size(2); k++) {
          t3(i, j, k) = static_cast<TestType>(1);
        }
      }
    }

    (t1 = sum(t3, {1, 2})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t1.Size(0); i++) {
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(t1(i), static_cast<TestType>(20)));
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsComplexNonHalfTypes, FixedSizeExpressionSum)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  using ValueType = typename inner_op_type_t<TestType>::type;

  ExecType exec{};
  auto input = make_tensor<TestType>({4, 3, 5});
  auto inner_output = make_tensor<ValueType>({4, 3});
  auto outer_output = make_tensor<ValueType>({3, 5});

  for (index_t batch = 0; batch < input.Size(0); ++batch) {
    for (index_t row = 0; row < input.Size(1); ++row) {
      for (index_t col = 0; col < input.Size(2); ++col) {
        input(batch, row, col) = TestType(static_cast<ValueType>(batch + 1),
                                          static_cast<ValueType>(row + col + 1));
      }
    }
  }
  (inner_output = sum(abs2(input), {2})).run(exec);
  (outer_output = sum(abs2(input), {0})).run(exec);
  exec.sync();

  for (index_t batch = 0; batch < inner_output.Size(0); ++batch) {
    for (index_t row = 0; row < inner_output.Size(1); ++row) {
      ValueType expected{};
      for (index_t col = 0; col < input.Size(2); ++col) {
        expected += static_cast<ValueType>((batch + 1) * (batch + 1) +
                                           (row + col + 1) * (row + col + 1));
      }
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(inner_output(batch, row), expected));
    }
  }

  for (index_t row = 0; row < outer_output.Size(0); ++row) {
    for (index_t col = 0; col < outer_output.Size(1); ++col) {
      ValueType expected{};
      for (index_t batch = 0; batch < input.Size(0); ++batch) {
        expected += static_cast<ValueType>((batch + 1) * (batch + 1) +
                                           (row + col + 1) * (row + col + 1));
      }
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(outer_output(row, col), expected));
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalf, FixedSizeExpressionReductions)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};
  auto input = make_tensor<TestType>({4, 3, 5});
  auto minimum = make_tensor<TestType>({4, 3});
  auto maximum = make_tensor<TestType>({4, 3});
  auto product = make_tensor<TestType>({4, 3});

  for (index_t batch = 0; batch < input.Size(0); ++batch) {
    for (index_t row = 0; row < input.Size(1); ++row) {
      for (index_t col = 0; col < input.Size(2); ++col) {
        input(batch, row, col) = static_cast<TestType>(batch + row + col + 1);
      }
    }
  }

  auto expression = input + static_cast<TestType>(1);
  (minimum = min(expression, {2})).run(exec);
  (maximum = max(expression, {2})).run(exec);
  (product = prod(expression, {2})).run(exec);
  exec.sync();

  for (index_t batch = 0; batch < input.Size(0); ++batch) {
    for (index_t row = 0; row < input.Size(1); ++row) {
      const auto first = static_cast<TestType>(batch + row + 2);
      const auto last = static_cast<TestType>(batch + row + 6);
      TestType expected_product = static_cast<TestType>(1);
      for (index_t col = 0; col < input.Size(2); ++col) {
        expected_product *= static_cast<TestType>(batch + row + col + 2);
      }

      ASSERT_TRUE(MatXUtils::MatXTypeCompare(minimum(batch, row), first));
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(maximum(batch, row), last));
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(product(batch, row), expected_product));
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, SegmentedMin)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  // 2D -> 1D: reduce last dim (contiguous fast path for tensor_view input)
  {
    auto t2 = make_tensor<TestType>({4, 5});
    auto t1 = make_tensor<TestType>({4});

    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        t2(i, j) = static_cast<TestType>((i + 1) * 10 + j);
      }
    }

    // Each row is {10,11,12,13,14}, {20,21,...}, etc. Min of each row is first element.
    (t1 = min(t2, {1})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t1.Size(0); i++) {
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(t1(i), static_cast<TestType>((i + 1) * 10)));
    }
  }

  // 3D -> 2D: reduce last dim
  {
    auto t3 = make_tensor<TestType>({3, 4, 5});
    auto t2 = make_tensor<TestType>({3, 4});

    for (index_t i = 0; i < t3.Size(0); i++) {
      for (index_t j = 0; j < t3.Size(1); j++) {
        for (index_t k = 0; k < t3.Size(2); k++) {
          t3(i, j, k) = static_cast<TestType>(i * 100 + j * 10 + k + 1);
        }
      }
    }

    (t2 = min(t3, {2})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), static_cast<TestType>(i * 100 + j * 10 + 1)));
      }
    }
  }

  // 3D -> 1D: reduce last 2 dims
  {
    auto t3 = make_tensor<TestType>({3, 4, 5});
    auto t1 = make_tensor<TestType>({3});

    for (index_t i = 0; i < t3.Size(0); i++) {
      for (index_t j = 0; j < t3.Size(1); j++) {
        for (index_t k = 0; k < t3.Size(2); k++) {
          t3(i, j, k) = static_cast<TestType>(i * 100 + j * 10 + k + 1);
        }
      }
    }

    (t1 = min(t3, {1, 2})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t1.Size(0); i++) {
      // Min of each outer slice is (i*100 + 0*10 + 0 + 1) = i*100 + 1
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(t1(i), static_cast<TestType>(i * 100 + 1)));
    }
  }

  // Full reduction to scalar (should still work)
  {
    auto t2 = make_tensor<TestType>({4, 5});
    auto t0 = make_tensor<TestType>({});

    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        t2(i, j) = static_cast<TestType>(i * 10 + j + 1);
      }
    }

    (t0 = min(t2)).run(exec);
    exec.sync();
    ASSERT_TRUE(MatXUtils::MatXTypeCompare(t0(), static_cast<TestType>(1)));
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, SegmentedMax)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  // 2D -> 1D: reduce last dim (contiguous fast path for tensor_view input)
  {
    auto t2 = make_tensor<TestType>({4, 5});
    auto t1 = make_tensor<TestType>({4});

    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        t2(i, j) = static_cast<TestType>((i + 1) * 10 + j);
      }
    }

    // Each row is {10,11,12,13,14}, {20,21,...}, etc. Max of each row is last element.
    (t1 = max(t2, {1})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t1.Size(0); i++) {
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(t1(i), static_cast<TestType>((i + 1) * 10 + 4)));
    }
  }

  // 3D -> 2D: reduce last dim
  {
    auto t3 = make_tensor<TestType>({3, 4, 5});
    auto t2 = make_tensor<TestType>({3, 4});

    for (index_t i = 0; i < t3.Size(0); i++) {
      for (index_t j = 0; j < t3.Size(1); j++) {
        for (index_t k = 0; k < t3.Size(2); k++) {
          t3(i, j, k) = static_cast<TestType>(i * 100 + j * 10 + k + 1);
        }
      }
    }

    (t2 = max(t3, {2})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        // Max is last element in inner dim: i*100 + j*10 + 5
        ASSERT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), static_cast<TestType>(i * 100 + j * 10 + 5)));
      }
    }
  }

  // 3D -> 1D: reduce last 2 dims
  {
    auto t3 = make_tensor<TestType>({3, 4, 5});
    auto t1 = make_tensor<TestType>({3});

    for (index_t i = 0; i < t3.Size(0); i++) {
      for (index_t j = 0; j < t3.Size(1); j++) {
        for (index_t k = 0; k < t3.Size(2); k++) {
          t3(i, j, k) = static_cast<TestType>(i * 100 + j * 10 + k + 1);
        }
      }
    }

    (t1 = max(t3, {1, 2})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t1.Size(0); i++) {
      // Max of each outer slice is i*100 + 3*10 + 5 = i*100 + 35
      ASSERT_TRUE(MatXUtils::MatXTypeCompare(t1(i), static_cast<TestType>(i * 100 + 35)));
    }
  }

  // Full reduction to scalar (should still work)
  {
    auto t2 = make_tensor<TestType>({4, 5});
    auto t0 = make_tensor<TestType>({});

    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        t2(i, j) = static_cast<TestType>(i * 10 + j + 1);
      }
    }

    (t0 = max(t2)).run(exec);
    exec.sync();
    ASSERT_TRUE(MatXUtils::MatXTypeCompare(t0(), static_cast<TestType>(35)));
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, ArgMax)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  {
    ExecType exec{};
    using T = TestType;
    // example-begin argmax-test-1
    auto t0 = make_tensor<TestType>({});
    auto t0i = make_tensor<index_t>({});
    auto t1o = make_tensor<TestType>({11});

    t1o.SetVals({(T)1, (T)3, (T)8, (T)2, (T)9, (T)10, (T)6, (T)7, (T)4, (T)5, (T)11});

    (mtie(t0, t0i) = argmax(t1o)).run(exec);
    // example-end argmax-test-1
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(11)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0i(), (TestType)(10)));

    // Test with a non-tensor input
    (mtie(t0, t0i) = argmax(t1o+static_cast<TestType>(0))).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(11)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0i(), (TestType)(10)));

    tensor_t<TestType, 2> t2o{{2, 5}};
    tensor_t<TestType, 1> t1o_small{{2}};
    tensor_t<index_t, 1> t1i_small{{2}};
    t2o.SetVals({{(T)2, (T)4, (T)1, (T)3, (T)5}, {(T)3, (T)1, (T)5, (T)2, (T)4}});

    (mtie(t1o_small, t1i_small) = argmax(t2o, {1})).run(exec);
    exec.sync();

    auto rel = GetIdxFromAbs(t2o, t1i_small(0));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2o(rel), (TestType)(5)));
    rel = GetIdxFromAbs(t2o, t1i_small(1));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2o(rel), (TestType)(5)));
  }

  {
    ExecType exec{};
    const int BATCHES = 6;
    const int ROWS = 33;
    const int COLUMNS = 33;
    const int BATCH_STRIDE = ROWS*COLUMNS;
    auto t_a = matx::make_tensor<TestType>({BATCHES,ROWS,COLUMNS});
    auto t_bi = matx::make_tensor<matx::index_t>({BATCHES});
    auto t_b = matx::make_tensor<TestType>({BATCHES});

    (t_a = static_cast<TestType>(0)).run(exec);
    exec.sync();

    matx::index_t expected_abs[6] {31*33+22, 32*33+24, 19*33+12, 21*33+17, 17*33+7, 1*33+24};
    for (int n=0; n<BATCHES; n++)
    {
      matx::index_t max_row = expected_abs[n] / COLUMNS;
      matx::index_t max_col = expected_abs[n] - max_row*COLUMNS;
      t_a(n,max_row,max_col) = static_cast<TestType>(1);

      expected_abs[n] += n*BATCH_STRIDE;
    }

    (matx::mtie(t_b, t_bi) = matx::argmax(t_a, {1,2})).run(exec);
    exec.sync();

    for (int n=0; n<BATCHES; n++)
    {
      EXPECT_TRUE(t_bi(n) == expected_abs[n]);
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, ArgMin)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  {
    ExecType exec{};
    using T = TestType;
    // example-begin argmin-test-1
    auto t0 = make_tensor<TestType>({});
    auto t0i = make_tensor<index_t>({});
    auto t1o = make_tensor<TestType>({11});

    t1o.SetVals({(T)1, (T)3, (T)8, (T)2, (T)9, (T)10, (T)6, (T)7, (T)4, (T)5, (T)11});

    (mtie(t0, t0i) = argmin(t1o)).run(exec);
    // example-end argmin-test-1
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(1)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0i(), (TestType)(0)));

    tensor_t<TestType, 2> t2o{{2, 5}};
    tensor_t<TestType, 1> t1o_small{{2}};
    tensor_t<index_t, 1> t1i_small{{2}};
    t2o.SetVals({{(T)2, (T)4, (T)1, (T)3, (T)5}, {(T)3, (T)1, (T)5, (T)2, (T)4}});

    (mtie(t1o_small, t1i_small) = argmin(t2o, {1})).run(exec);
    exec.sync();

    auto rel = GetIdxFromAbs(t2o, t1i_small(0));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2o(rel), (TestType)(1)));
    rel = GetIdxFromAbs(t2o, t1i_small(1));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2o(rel), (TestType)(1)));
  }

  {
    ExecType exec{};
    const int BATCHES = 6;
    const int ROWS = 33;
    const int COLUMNS = 33;
    const int BATCH_STRIDE = ROWS*COLUMNS;
    auto t_a = matx::make_tensor<TestType>({BATCHES,ROWS,COLUMNS});
    auto t_bi = matx::make_tensor<matx::index_t>({BATCHES});
    auto t_b = matx::make_tensor<TestType>({BATCHES});

    (t_a = static_cast<TestType>(0)).run(exec);
    exec.sync();

    matx::index_t expected_abs[6] {31*33+22, 32*33+24, 19*33+12, 21*33+17, 17*33+7, 1*33+24};
    for (int n=0; n<BATCHES; n++)
    {
      matx::index_t max_row = expected_abs[n] / COLUMNS;
      matx::index_t max_col = expected_abs[n] - max_row*COLUMNS;
      t_a(n,max_row,max_col) = static_cast<TestType>(-1);

      expected_abs[n] += n*BATCH_STRIDE;
    }

    (matx::mtie(t_b, t_bi) = matx::argmin(t_a, {1,2})).run(exec);
    exec.sync();

    for (int n=0; n<BATCHES; n++)
    {
      EXPECT_TRUE(t_bi(n) == expected_abs[n]);
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, ArgMinMax)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  {
    ExecType exec{};
    using T = TestType;
    // example-begin argminmax-test-1
    auto t0min = make_tensor<TestType>({});
    auto t0mini = make_tensor<index_t>({});
    auto t0max = make_tensor<TestType>({});
    auto t0maxi = make_tensor<index_t>({});
    auto t1o = make_tensor<TestType>({11});

    t1o.SetVals({(T)1, (T)3, (T)8, (T)2, (T)9, (T)10, (T)6, (T)7, (T)4, (T)5, (T)11});

    (mtie(t0min, t0mini, t0max, t0maxi) = argminmax(t1o)).run(exec);
    // example-end argminmax-test-1
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0min(), (TestType)(1)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0mini(), (TestType)(0)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0max(), (TestType)(11)));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0maxi(), (TestType)(10)));

    tensor_t<TestType, 2> t2o{{2, 5}};
    tensor_t<TestType, 1> t1o_min_small{{2}};
    tensor_t<index_t, 1> t1i_min_small{{2}};
    tensor_t<TestType, 1> t1o_max_small{{2}};
    tensor_t<index_t, 1> t1i_max_small{{2}};
    t2o.SetVals({{(T)2, (T)4, (T)1, (T)3, (T)5}, {(T)3, (T)1, (T)5, (T)2, (T)4}});

    (mtie(t1o_min_small, t1i_min_small, t1o_max_small, t1i_max_small) = argminmax(t2o, {1})).run(exec);
    exec.sync();

    auto rel = GetIdxFromAbs(t2o, t1i_min_small(0));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2o(rel), (TestType)(1)));
    rel = GetIdxFromAbs(t2o, t1i_min_small(1));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2o(rel), (TestType)(1)));
    rel = GetIdxFromAbs(t2o, t1i_max_small(0));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2o(rel), (TestType)(5)));
    rel = GetIdxFromAbs(t2o, t1i_max_small(1));
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2o(rel), (TestType)(5)));
  }

  {
    ExecType exec{};
    const int BATCHES = 6;
    const int ROWS = 33;
    const int COLUMNS = 33;
    const int BATCH_STRIDE = ROWS*COLUMNS;
    auto t_a = matx::make_tensor<TestType>({BATCHES,ROWS,COLUMNS});
    auto t_bi = matx::make_tensor<matx::index_t>({BATCHES});
    auto t_b = matx::make_tensor<TestType>({BATCHES});
    auto t_ci = matx::make_tensor<matx::index_t>({BATCHES});
    auto t_c = matx::make_tensor<TestType>({BATCHES});

    (t_a = static_cast<TestType>(0)).run(exec);
    exec.sync();

    matx::index_t expected_max_abs[6] {31*33+22, 32*33+24, 19*33+12, 21*33+17, 17*33+7, 1*33+24};
    matx::index_t expected_min_abs[6] {1*33+2, 2*33+4, 4*33+6, 9*33+12, 11*33+7, 13*33+24};
    for (int n=0; n<BATCHES; n++)
    {
      matx::index_t min_row = expected_min_abs[n] / COLUMNS;
      matx::index_t min_col = expected_min_abs[n] - min_row*COLUMNS;
      t_a(n,min_row,min_col) = static_cast<TestType>(-1);

      matx::index_t max_row = expected_max_abs[n] / COLUMNS;
      matx::index_t max_col = expected_max_abs[n] - max_row*COLUMNS;
      t_a(n,max_row,max_col) = static_cast<TestType>(1);

      expected_min_abs[n] += n*BATCH_STRIDE;
      expected_max_abs[n] += n*BATCH_STRIDE;
    }

    // example-begin argminmax-test-2
    (matx::mtie(t_c, t_ci, t_b, t_bi) = matx::argminmax(t_a, {1,2})).run(exec);
    // example-end argminmax-test-2
    exec.sync();

    for (int n=0; n<BATCHES; n++)
    {
      EXPECT_TRUE(t_ci(n) == expected_min_abs[n]);
      EXPECT_TRUE(t_bi(n) == expected_max_abs[n]);
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, Mean)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  {
    auto t3 = ones<TestType>({30, 40, 50});
    auto t2 = ones<TestType>({30, 40});
    auto t1 = ones<TestType>({30});

    // example-begin mean-test-1
    auto t0 = make_tensor<TestType>({});
    auto t4 = ones<TestType>({30, 40, 50, 60});
    // Compute the mean over all dimensions in "t4" and store the result in "t0"
    (t0 = mean(t4)).run(exec);
    // example-end mean-test-1
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(1)));

    (t0 = mean(t3)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(1)));

    (t0 = mean(t2)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(1)));

    (t0 = mean(t1)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), (TestType)(1)));
  }
  {
    tensor_t<TestType, 1> t1({30});

    auto t4 = ones<TestType>({30, 40, 50, 60});
    auto t3 = ones<TestType>({30, 40, 50});
    auto t2 = ones<TestType>({30, 40});

    (t1 = mean(t4, {1, 2, 3})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t1.Size(0); i++) {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), (TestType)(1)));
    }

    (t1 = mean(t3, {1, 2})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t1.Size(0); i++) {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), (TestType)(1)));
    }

    (t1 = mean(t2, {1})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t1.Size(0); i++) {
      EXPECT_TRUE(MatXUtils::MatXTypeCompare(t1(i), (TestType)(1)));
    }
  }

  {
    tensor_t<TestType, 2> t2({30, 40});

    auto t4 = ones<TestType>({30, 40, 50, 60});
    auto t3 = ones<TestType>({30, 40, 50});

    (t2 = mean(t4, {2, 3})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), (TestType)(1)));
      }
    }

    (t2 = mean(t3, {2})).run(exec);
    exec.sync();
    for (index_t i = 0; i < t2.Size(0); i++) {
      for (index_t j = 0; j < t2.Size(1); j++) {
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(t2(i, j), (TestType)(1)));
      }
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsNumericNonComplexAllExecs, Prod)
{
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec;

  MATX_ENTER_HANDLER();
  {
    auto t0 = make_tensor<TestType>({});

    cuda::std::array<index_t, 2> s2{3, 4};
    cuda::std::array<index_t, 1> s1{3};
    auto t1 = make_tensor<TestType>(s1);
    auto t2 = make_tensor<TestType>(s2);

    TestType t1p = (TestType)1;
    for (int i = 0; i < t1.Size(0); i++) {
      t1(i) = static_cast<detail::value_promote_t<TestType>>((float)rand() /
                                                      (float)INT_MAX * 2.0f);
      t1p *= t1(i);
    }

    TestType t2p = (TestType)1;
    for (int i = 0; i < t2.Size(0); i++) {
      for (int j = 0; j < t2.Size(1); j++) {
        t2(i, j) = static_cast<detail::value_promote_t<TestType>>(
            (float)rand() / (float)INT_MAX * 2.0f);
        t2p *= t2(i, j);
      }
    }

    // example-begin prod-test-1
    // Compute the product of all elements in "t2" and store into "t0"
    (t0 = prod(t2)).run(exec);
    // example-end prod-test-1
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), t2p));

    (t0 = prod(t1)).run(exec);
    exec.sync();
    EXPECT_TRUE(MatXUtils::MatXTypeCompare(t0(), t1p));
  }

  MATX_EXIT_HANDLER();
}


TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, Find)
{
  MATX_ENTER_HANDLER();
  {
    using TestType = cuda::std::tuple_element_t<0, TypeParam>;
    using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

    ExecType exec{};

    tensor_t<int, 0> num_found{{}};
    tensor_t<TestType, 1> t1{{100}};
    tensor_t<TestType, 1> t1o{{100}};

    for (int i = 0; i < t1.Size(0); i++) {
      t1(i) = static_cast<detail::value_promote_t<TestType>>((float)rand() /
                                                      (float)INT_MAX * 2.0f);
    }

    // example-begin find-test-1
    // Find values greater than 0.5
    TestType thresh = (TestType)0.5;
    (mtie(t1o, num_found) = find(t1, GT{thresh})).run(exec);
    // example-end find-test-1
    exec.sync();

    int output_found = 0;
    for (int i = 0; i < t1.Size(0); i++) {
      if (t1(i) > thresh) {
        ASSERT_NEAR(t1o(output_found), t1(i), 0.01);
        output_found++;
      }
    }
    ASSERT_EQ(output_found, num_found());

  }

  MATX_EXIT_HANDLER();
}



TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, FindIdx)
{
  MATX_ENTER_HANDLER();
  {
    using TestType = cuda::std::tuple_element_t<0, TypeParam>;
    using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

    ExecType exec{};

    tensor_t<int, 0> num_found{{}};
    tensor_t<TestType, 1> t1{{100}};
    tensor_t<int, 1> t1o{{100}};

    for (int i = 0; i < t1.Size(0); i++) {
      t1(i) = static_cast<detail::value_promote_t<TestType>>((float)rand() /
                                                      (float)INT_MAX * 2.0f);
    }

    // example-begin find_idx-test-1
    // Find indices with values greater than 0.5
    TestType thresh = (TestType)0.5;
    (mtie(t1o, num_found) = find_idx(t1, GT{thresh})).run(exec);
    // example-end find_idx-test-1
    exec.sync();

    int output_found = 0;
    for (int i = 0; i < t1.Size(0); i++) {
      if (t1(i) > thresh) {
        ASSERT_EQ(t1o(output_found), i);
        output_found++;
      }
    }
    ASSERT_EQ(output_found, num_found());

  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, FindIdxAndSelect)
{
  MATX_ENTER_HANDLER();
  {
    using TestType = cuda::std::tuple_element_t<0, TypeParam>;
    using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

    tensor_t<int, 0> num_found{{}}, num_found2{{}};
    tensor_t<TestType, 1> t1{{100}};
    tensor_t<int, 1> t1o_idx{{100}};
    tensor_t<TestType, 1> t1o{{100}};
    tensor_t<TestType, 1> t1o_2{{100}};
    TestType thresh = (TestType)0.5;

    ExecType exec{};

    for (int i = 0; i < t1.Size(0); i++) {
      t1(i) = static_cast<detail::value_promote_t<TestType>>((float)rand() /
                                                      (float)INT_MAX * 2.0f);
    }

    // Find indices with values greater than 0.5
    // example-begin select-test-1
    (mtie(t1o_idx, num_found) = find_idx(t1, GT{thresh})).run(exec);

    // Since we use the output on the host in select() we need to synchronize first
    exec.sync();

    auto t1o_slice = slice(t1o, {0}, {num_found()});
    auto t1o_idx_slice = slice(t1o_idx, {0}, {num_found()});
    (t1o_slice = select(t1o_slice, t1o_idx_slice)).run(exec);

    // Compare to simply finding the values
    (mtie(t1o_2, num_found2) = find(t1, GT{thresh})).run(exec);
    // example-end select-test-1
    exec.sync();

    ASSERT_EQ(num_found(), num_found2());

    for (int i = 0; i < t1o_slice.Size(0); i++) {
      ASSERT_EQ(t1o(i), t1o_slice(i));
    }
  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, Unique)
{
  MATX_ENTER_HANDLER();
  {
    using TestType = cuda::std::tuple_element_t<0, TypeParam>;
    using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

    ExecType exec{};

    tensor_t<int, 0> num_found{{}};
    tensor_t<TestType, 1> t1{{100}};
    tensor_t<TestType, 1> t1o{{100}};

    for (int i = 0; i < t1.Size(0); i++) {
      t1(i) = (TestType)(i % 10);
    }

    // example-begin unique-test-1
    (mtie(t1o, num_found) = unique(t1)).run(exec);
    // example-end unique-test-1
    exec.sync();

    for (int i = 0; i < 10; i++) {
      ASSERT_NEAR(t1o(i), i, 0.01);
    }

    ASSERT_EQ(10, num_found());

  }

  MATX_EXIT_HANDLER();
}

TYPED_TEST(ReductionTestsFloatNonComplexNonHalfAllExecs, Trace)
{
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec;

  MATX_ENTER_HANDLER();
  index_t count = 10;

  // example-begin trace-test-1
  auto t2 = make_tensor<TestType>({count, count});
  auto t0 = make_tensor<TestType>({});

  (t2 = ones<TestType>(t2.Shape())).run(exec);
  (t0 = trace(t2)).run(exec);
  // example-end trace-test-1

  exec.sync();

  ASSERT_EQ(t0(), count);
  MATX_EXIT_HANDLER();
}
