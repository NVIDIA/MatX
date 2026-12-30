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

using namespace matx;

constexpr index_t a_len = 16;

template <typename T>
class NormTest : public ::testing::Test {
  using GTestType = std::tuple_element_t<0, T>;
  using GExecType = std::tuple_element_t<1, T>;
protected:
  void SetUp() override
  {
    CheckTestTypeSupport<GTestType>();
    pb = std::make_unique<detail::MatXPybind>();

    // Half precision needs a bit more tolerance when compared to fp32
    if constexpr (is_complex_half_v<GTestType> || is_matx_half_v<GTestType>) {
      thresh = 0.5f;
    }
  }

  void TearDown() override { pb.reset(); }
  GExecType exec{};   
  std::unique_ptr<detail::MatXPybind> pb;
  tensor_t<GTestType, 1> in_v{{a_len}};
  tensor_t<GTestType, 2> in_m{{a_len, a_len}};
  tensor_t<GTestType, 0> out_v{{}};
  tensor_t<GTestType, 0> out_m{{}};
  float thresh = 0.01f;
};


template <typename TensorType>
class NormTestFloatTypes
    : public NormTest<TensorType> {
};

template <typename TensorType>
class NormalizeTestFloatNonComplexNonHalfAllExecs: public NormTestFloatTypes<TensorType> {
  using GTestType = cuda::std::tuple_element_t<0, TensorType>;
  using GExecType = cuda::std::tuple_element_t<1, TensorType>;
  protected:
    tensor_t<GTestType, 2> out_m{{a_len, a_len}};
};



TYPED_TEST_SUITE(NormTestFloatTypes, MatXTypesFloatNonComplexAllExecs);
TYPED_TEST_SUITE(NormalizeTestFloatNonComplexNonHalfAllExecs, MatXFloatNonComplexNonHalfTypesAllExecs);

TEST(NormPybindTest, CopiesNumpyIntoUninitializedTensors)
{
  detail::MatXPybind pb;

  pybind11::array_t<float> scalar(pybind11::array::ShapeContainer{});
  *scalar.mutable_data() = 7.5f;
  tensor_t<float, 0> scalar_tensor;
  ASSERT_FALSE(scalar_tensor.IsInitialized());
  pb.NumpyToTensorView(scalar_tensor, scalar);
  ASSERT_TRUE(scalar_tensor.IsInitialized());
  EXPECT_FLOAT_EQ(scalar_tensor(), 7.5f);

  pybind11::array_t<float> matrix({2, 3});
  for (int i = 0; i < 6; ++i) {
    matrix.mutable_data()[i] = static_cast<float>(i + 1);
  }
  tensor_t<float, 2> matrix_tensor;
  ASSERT_FALSE(matrix_tensor.IsInitialized());
  pb.NumpyToTensorView(matrix_tensor, matrix);
  ASSERT_TRUE(matrix_tensor.IsInitialized());
  ASSERT_EQ(matrix_tensor.Size(0), 2);
  ASSERT_EQ(matrix_tensor.Size(1), 3);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_FLOAT_EQ(matrix_tensor(i, j), static_cast<float>(i * 3 + j + 1));
    }
  }
}


TYPED_TEST(NormTestFloatTypes, VectorL1)
{
  MATX_ENTER_HANDLER();
  using TestType = std::tuple_element_t<0, TypeParam>;
  this->pb->template InitTVGenerator<TestType>("00_transforms", "norm_operators", {a_len});
  this->pb->RunTVGenerator("vector_l1");
  this->pb->NumpyToTensorView(this->in_v, "in_v");
  this->pb->NumpyToTensorView(this->out_v, "out_v");

  auto redOp = vector_norm(this->in_v, NormOrder::L1);

  EXPECT_TRUE(redOp.Rank() == this->out_v.Rank());
  for(int i = 0; i < redOp.Rank(); i++) {
    EXPECT_TRUE(redOp.Size(i) == this->out_v.Size(i));
  }
  (this->out_v = redOp).run(this->exec);
  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_v, "out_v", this->thresh);

  (this->out_v = TestType(0)).run(this->exec);

  // example-begin vector-norm-test-1
  (this->out_v = vector_norm(this->in_v, NormOrder::L1)).run(this->exec);
  // example-end vector-norm-test-1
  
  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_v, "out_v", this->thresh);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(NormTestFloatTypes, VectorL2)
{
  MATX_ENTER_HANDLER();
  using TestType = std::tuple_element_t<0, TypeParam>;
  this->pb->template InitTVGenerator<TestType>("00_transforms", "norm_operators", {a_len});
  this->pb->RunTVGenerator("vector_l2");
  this->pb->NumpyToTensorView(this->in_v, "in_v");
  this->pb->NumpyToTensorView(this->out_v, "out_v");
  
  auto redOp = vector_norm(this->in_v, NormOrder::L2);
  if constexpr (std::is_same_v<TestType, float>) {
    auto input = make_tensor<cuda::std::complex<float>>({2});
    input(0) = cuda::std::complex<float>{1, 1};
    input(1) = cuda::std::complex<float>{3, 3};
    auto norm = vector_norm(input);
    MatXUtils::CheckElementType<float>(norm);
    (this->out_v = norm * 1.0f).run(this->exec);
    this->exec.sync();
    EXPECT_NEAR(this->out_v(), cuda::std::sqrt(20.0f), 1e-5f);

    auto cast_norm = vector_norm(as_float(ones<int>({2})));
    MatXUtils::CheckElementType<float>(cast_norm);
    (this->out_v = cast_norm * 1.0f).run(this->exec);
    this->exec.sync();
    EXPECT_NEAR(this->out_v(), cuda::std::sqrt(2.0f), 1e-6f);
  }
  
  EXPECT_TRUE(redOp.Rank() == this->out_v.Rank());
  for(int i = 0; i < redOp.Rank(); i++) {
    EXPECT_TRUE(redOp.Size(i) == this->out_v.Size(i));
  }
  (this->out_v = redOp).run(this->exec);

  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_v, "out_v", this->thresh);
  
  (this->out_v = TestType(0)).run(this->exec);

  // example-begin vector-norm-test-2
  (this->out_v = vector_norm(this->in_v, NormOrder::L2)).run(this->exec);
  // example-end vector-norm-test-2

  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_v, "out_v", this->thresh);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(NormTestFloatTypes, MatrixL1)
{
  MATX_ENTER_HANDLER();
  using TestType = std::tuple_element_t<0, TypeParam>;
  this->pb->template InitTVGenerator<TestType>("00_transforms", "norm_operators", {a_len, a_len});
  this->pb->RunTVGenerator("matrix_l1");
  this->pb->NumpyToTensorView(this->in_m, "in_m");
  this->pb->NumpyToTensorView(this->out_m, "out_m");
  
  auto redOp = matrix_norm(this->in_m, NormOrder::L1);
  
  EXPECT_TRUE(redOp.Rank() == this->out_v.Rank());
  for(int i = 0; i < redOp.Rank(); i++) {
    EXPECT_TRUE(redOp.Size(i) == this->out_v.Size(i));
  }
  
  (this->out_m = redOp).run(this->exec);
  
  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_m, "out_m", this->thresh);
  
  (this->out_v = TestType(0)).run(this->exec);
  
  // example-begin matrix-norm-test-1
  (this->out_m = matrix_norm(this->in_m, NormOrder::L1)).run(this->exec);
  // example-end matrix-norm-test-1

  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_m, "out_m", this->thresh);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(NormTestFloatTypes, MatrixL2)
{
  MATX_ENTER_HANDLER();
  using TestType = std::tuple_element_t<0, TypeParam>;
  this->pb->template InitTVGenerator<TestType>("00_transforms", "norm_operators", {a_len, a_len});
  this->pb->RunTVGenerator("matrix_frob");
  this->pb->NumpyToTensorView(this->in_m, "in_m");
  this->pb->NumpyToTensorView(this->out_m, "out_m");
  
  auto redOp = matrix_norm(this->in_m, NormOrder::FROB);
  MatXUtils::CheckElementType<float>(matrix_norm(ones<cuda::std::complex<float>>({2, 2})));
  if constexpr (std::is_same_v<TestType, double>) {
    auto input = make_tensor<int>({2, 2});
    input.SetVals({{1, 1}, {1, 2}});
    auto norm = matrix_norm(as_double(input), {1, 0});
    MatXUtils::CheckElementType<double>(norm);
    (this->out_m = norm * 1.0).run(this->exec);
    this->exec.sync();
    EXPECT_NEAR(this->out_m(), cuda::std::sqrt(7.0), 1e-12);
  }
  
  EXPECT_TRUE(redOp.Rank() == this->out_v.Rank());
  for(int i = 0; i < redOp.Rank(); i++) {
    EXPECT_TRUE(redOp.Size(i) == this->out_v.Size(i));
  }
  (this->out_m = redOp).run(this->exec);
  
  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_m, "out_m", this->thresh);
  
  (this->out_v = TestType(0)).run(this->exec);
  
  // example-begin matrix-norm-test-2
  (this->out_m = matrix_norm(this->in_m, NormOrder::FROB)).run(this->exec);
  // example-end matrix-norm-test-2

  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_m, "out_m", this->thresh);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(NormalizeTestFloatNonComplexNonHalfAllExecs, NormalizeMaxnorm)
{
  MATX_ENTER_HANDLER();
  using TestType = std::tuple_element_t<0, TypeParam>;
  this->pb->template InitTVGenerator<TestType>("00_transforms", "norm_operators", {a_len, a_len});
  this->pb->RunTVGenerator("normalize_maxnorm");
  this->pb->NumpyToTensorView(this->in_m, "in_m");
  this->pb->NumpyToTensorView(this->out_m, "out_m");

  // example-begin normalize-test-maxnorm
  (this->out_m = normalize(this->in_m, NORMALIZE_RANGE::NORM)).run(this->exec);
  // example-end normalize-test-maxnorm
  
  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_m, "out_m", this->thresh);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(NormalizeTestFloatNonComplexNonHalfAllExecs, NormalizeLpnorm)
{
  MATX_ENTER_HANDLER();
  using TestType = std::tuple_element_t<0, TypeParam>;
  this->pb->template InitTVGenerator<TestType>("00_transforms", "norm_operators", {a_len, a_len});
  this->pb->RunTVGenerator("normalize_lpnorm");
  this->pb->NumpyToTensorView(this->in_m, "in_m");
  this->pb->NumpyToTensorView(this->out_m, "out_m");

  // example-begin normalize-test-lpnorm
  (this->out_m = normalize(this->in_m, NORMALIZE_RANGE::NORM, 2.0)).run(this->exec);
  // example-end normalize-test-lpnorm
  
  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_m, "out_m", this->thresh);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(NormalizeTestFloatNonComplexNonHalfAllExecs, NormalizeZscore)
{
  MATX_ENTER_HANDLER();
  using TestType = std::tuple_element_t<0, TypeParam>;
  this->pb->template InitTVGenerator<TestType>("00_transforms", "norm_operators", {a_len, a_len});
  this->pb->RunTVGenerator("normalize_zscore");
  this->pb->NumpyToTensorView(this->in_m, "in_m");
  this->pb->NumpyToTensorView(this->out_m, "out_m");

  // example-begin normalize-test-zscore
  (this->out_m = normalize(this->in_m, NORMALIZE_RANGE::ZSCORE)).run(this->exec);
  // example-end normalize-test-zscore
  
  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_m, "out_m", this->thresh);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(NormalizeTestFloatNonComplexNonHalfAllExecs, NormalizeRange)
{
  MATX_ENTER_HANDLER();
  using TestType = std::tuple_element_t<0, TypeParam>;
  this->pb->template InitTVGenerator<TestType>("00_transforms", "norm_operators", {a_len, a_len});
  this->pb->RunTVGenerator("normalize_range");
  this->pb->NumpyToTensorView(this->in_m, "in_m");
  this->pb->NumpyToTensorView(this->out_m, "out_m");

  // example-begin normalize-test-range
  (this->out_m = normalize(this->in_m, NORMALIZE_RANGE::RANGE, 0.0f, 1.0f)).run(this->exec);
  // example-end normalize-test-range
  
  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_m, "out_m", this->thresh);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(NormalizeTestFloatNonComplexNonHalfAllExecs, NormalizeScale)
{
  MATX_ENTER_HANDLER();
  using TestType = std::tuple_element_t<0, TypeParam>;
  this->pb->template InitTVGenerator<TestType>("00_transforms", "norm_operators", {a_len, a_len});
  this->pb->RunTVGenerator("normalize_scale");
  this->pb->NumpyToTensorView(this->in_m, "in_m");

  // example-begin normalize-test-scale
  (this->out_m = normalize(this->in_m, NORMALIZE_RANGE::SCALE)).run(this->exec);
  // example-end normalize-test-scale

  auto out_m_std = make_tensor<double>({a_len});
  (out_m_std = stdd(this->out_m, {0}, 1)).run(this->exec); 
  
  MATX_TEST_ASSERT_COMPARE(this->pb, out_m_std, "scaled_std", this->thresh);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(NormalizeTestFloatNonComplexNonHalfAllExecs, NormalizeCenter)
{
  MATX_ENTER_HANDLER();
  using TestType = std::tuple_element_t<0, TypeParam>;
  this->pb->template InitTVGenerator<TestType>("00_transforms", "norm_operators", {a_len, a_len});
  this->pb->RunTVGenerator("normalize_center");
  this->pb->NumpyToTensorView(this->in_m, "in_m");
  this->pb->NumpyToTensorView(this->out_m, "out_m");

  // example-begin normalize-test-center
  (this->out_m = normalize(this->in_m, NORMALIZE_RANGE::CENTER)).run(this->exec);
  // example-end normalize-test-center
  
  MATX_TEST_ASSERT_COMPARE(this->pb, this->out_m, "out_m", this->thresh);

  MATX_EXIT_HANDLER();
}

// Normalizing along dimension 1 must use the statistics of each row. The input is
// not square, so the row statistics cannot line up with the wrong axis by accident.
TEST(NormalizeTests, NormalizeDim1)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};

  auto in = make_tensor<float>({2, 3});
  in.SetVals({{1, 2, 3}, {10, 20, 40}});
  auto out = make_tensor<float>({2, 3});

  const auto check = [&out](const float (&expected)[2][3], const char *what) {
    for (index_t r = 0; r < 2; r++) {
      for (index_t c = 0; c < 3; c++) {
        ASSERT_NEAR(out(r, c), expected[r][c], 1e-4) << what << " at " << r << ", " << c;
      }
    }
  };

  (out = normalize<1>(in, NORMALIZE_RANGE::CENTER)).run(exec);
  exec.sync();
  const float center[2][3] = {{-1.0f, 0.0f, 1.0f}, {-40.0f / 3, -10.0f / 3, 50.0f / 3}};
  check(center, "center");

  (out = normalize<1>(in, NORMALIZE_RANGE::RANGE, 0.0f, 1.0f)).run(exec);
  exec.sync();
  const float range[2][3] = {{0.0f, 0.5f, 1.0f}, {0.0f, 1.0f / 3, 1.0f}};
  check(range, "range");

  // Row means are 2 and 70/3, sample standard deviations 1 and sqrt(700/3)
  (out = normalize<1>(in, NORMALIZE_RANGE::ZSCORE)).run(exec);
  exec.sync();
  const float zscore[2][3] = {{-1.0f, 0.0f, 1.0f}, {-0.872872f, -0.218218f, 1.091089f}};
  check(zscore, "zscore");

  (out = normalize<1>(in, NORMALIZE_RANGE::SCALE)).run(exec);
  exec.sync();
  const float scale[2][3] = {{1.0f, 2.0f, 3.0f}, {0.654654f, 1.309307f, 2.618615f}};
  check(scale, "scale");

  // max norm: row maxima are 3 and 40
  (out = normalize<1>(in, NORMALIZE_RANGE::NORM)).run(exec);
  exec.sync();
  const float maxnorm[2][3] = {{1.0f / 3, 2.0f / 3, 1.0f}, {0.25f, 0.5f, 1.0f}};
  check(maxnorm, "max norm");

  // L2 norm: row norms are sqrt(14) and sqrt(2100)
  (out = normalize<1>(in, NORMALIZE_RANGE::NORM, 2.0f)).run(exec);
  exec.sync();
  const float l2norm[2][3] = {{0.267261f, 0.534522f, 0.801784f}, {0.218218f, 0.436436f, 0.872872f}};
  check(l2norm, "l2 norm");

  MATX_EXIT_HANDLER();
}
