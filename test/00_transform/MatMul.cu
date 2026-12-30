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
#include <vector>

using namespace matx;

/* NOTE: CUTLASS tests are disabled for now. The compile times are too long at
 * the moment */
template <typename T> class MatMulTest : public ::testing::Test {
protected:
  using GTestType = cuda::std::tuple_element_t<0, T>;
  using GExecType = cuda::std::tuple_element_t<1, T>;
  void SetUp() override
  {
    CheckTestTensorCoreTypeSupport<GTestType>();

    if constexpr (!detail::CheckMatMulSupport<GExecType, GTestType>()) {
      GTEST_SKIP();
    }

    // Use an arbitrary number of threads for the select threads host exec.
    if constexpr (is_select_threads_host_executor_v<GExecType>) {
      HostExecParams params{4};
      exec = SelectThreadsHostExecutor{params};
    }

    pb = std::make_unique<detail::MatXPybind>(); // Half precision needs a bit more
                                         // tolerance when compared to fp32
    if constexpr (is_complex_half_v<GTestType> || is_matx_half_v<GTestType>) {
      thresh = 0.5f;
    }
  }

  void TearDown() override { pb.reset(); }
  GExecType exec{};
  std::unique_ptr<detail::MatXPybind> pb;
  float thresh = 0.01f;
};

template <typename TensorType>
class MatMulTestFloatTypes : public MatMulTest<TensorType> {
};
template <typename TensorType>
class MatMulTestFloatNonHalfTypes : public MatMulTest<TensorType> {
};

template <typename TensorType>
class MatMulTestFloatNonComplexTypes : public MatMulTest<TensorType> {
};
template <typename TensorType>
class MatMulTestComplexHalfPlanarTypes : public MatMulTest<TensorType> {
};
template <typename TensorType>
class MatMulTestComplexNonHalfCUDA : public MatMulTest<TensorType> {
};
template <typename TensorType>
class MatMulTestFloatNonComplexNonHalfCUDA : public MatMulTest<TensorType> {
};

TYPED_TEST_SUITE(MatMulTestFloatTypes, MatXTypesFloatAllExecs);
TYPED_TEST_SUITE(MatMulTestFloatNonHalfTypes, MatXFloatNonHalfTypesAllExecs);
TYPED_TEST_SUITE(MatMulTestFloatNonComplexTypes, MatXTypesFloatNonComplexAllExecs);
TYPED_TEST_SUITE(MatMulTestComplexHalfPlanarTypes, MatXComplexHalfPlanarTypesAllExecs);
TYPED_TEST_SUITE(MatMulTestComplexNonHalfCUDA, MatXComplexNonHalfTypesCUDAExec);
TYPED_TEST_SUITE(MatMulTestFloatNonComplexNonHalfCUDA, MatXFloatNonComplexNonHalfTypesCUDAExec);

template <typename T>
T MatMulHermitianTestValue(index_t i, index_t j, index_t batch = 0)
{
  const float r = static_cast<float>((batch + 1) * 13 + i * 3 - j * 2);
  const float im = static_cast<float>((batch + 1) * 5 - i + j * 4);
  if constexpr (is_cuda_complex_v<T>) {
    return T{r / 17.0f, im / 19.0f};
  }
  else {
    return static_cast<T>(r / 17.0f);
  }
}

template <typename T>
struct float_to_complex
{
  using type = cuda::std::complex<T>;
};

template <>
struct float_to_complex<matxFp16>
{
  using type = matxFp16Complex;
};

template <>
struct float_to_complex<matxBf16>
{
  using type = matxBf16Complex;
};

template <typename T>
using float_to_complex_t = typename float_to_complex<T>::type;

template <typename T>
struct planar_to_interleaved;

template <>
struct planar_to_interleaved<matxFp16ComplexPlanar> {
  using type = matxFp16Complex;
};

template <>
struct planar_to_interleaved<matxBf16ComplexPlanar> {
  using type = matxBf16Complex;
};

template <typename T>
using planar_to_interleaved_t = typename planar_to_interleaved<T>::type;

TYPED_TEST(MatMulTestFloatTypes, SmallRect)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 4;
    constexpr index_t k = 8;
    constexpr index_t n = 16;
    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{k, n}};
    tensor_t<TestType, 2> c{{m, n}};

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    // example-begin matmul-test-1
    // Perform the GEMM C = A*B
    (c = matmul(a, b)).run(this->exec);
    // example-end matmul-test-1
    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, SmallRectATranspose)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 4;
    constexpr index_t k = 8;
    constexpr index_t n = 16;
    tensor_t<TestType, 2> a{{k, m}};
    tensor_t<TestType, 2> b{{k, n}};
    tensor_t<TestType, 2> c{{m, n}};

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run_a_transpose", {m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    // example-begin matmul-test-2
    // Perform the GEMM C = A^T * B
    auto at = a.PermuteMatrix();
    (c = matmul(at, b)).run(this->exec);
    // example-end matmul-test-2
    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, SmallRectBTranspose)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 4;
    constexpr index_t k = 8;
    constexpr index_t n = 16;
    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{n, k}};
    tensor_t<TestType, 2> c{{m, n}};

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run_b_transpose", {m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    // example-begin matmul-test-3
    // Perform the GEMM C = A * B^T
    auto bt = b.PermuteMatrix();
    (c = matmul(a, bt)).run(this->exec);
    // example-end matmul-test-3
    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);\
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestComplexNonHalfCUDA, SmallRectAHermitian)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 5;
    constexpr index_t k = 3;
    constexpr index_t n = 4;
    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{m, n}};
    tensor_t<TestType, 2> c_hermitian{{k, n}};
    tensor_t<TestType, 2> c_conj_transpose{{k, n}};
    tensor_t<TestType, 2> c_conj_hermitian{{k, n}};

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < k; j++) {
        a(i, j) = MatMulHermitianTestValue<TestType>(i, j);
      }
    }

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < n; j++) {
        b(i, j) = MatMulHermitianTestValue<TestType>(i, j + k);
      }
    }

    (c_hermitian = matmul(hermitianT(a), b)).run(this->exec);
    (c_conj_transpose = matmul(conj(transpose_matrix(a)), b)).run(this->exec);
    (c_conj_hermitian = matmul(conj(hermitianT(a)), b)).run(this->exec);
    this->exec.sync();

    for (index_t i = 0; i < k; i++) {
      for (index_t j = 0; j < n; j++) {
        TestType expected{};
        TestType expected_conj_hermitian{};
        for (index_t p = 0; p < m; p++) {
          expected += detail::scalar_internal_conj(a(p, i)) * b(p, j);
          expected_conj_hermitian += a(p, i) * b(p, j);
        }
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c_hermitian(i, j), expected, this->thresh));
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c_conj_transpose(i, j), expected, this->thresh));
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c_conj_hermitian(i, j),
                                               expected_conj_hermitian,
                                               this->thresh));
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestComplexNonHalfCUDA, SmallRectBHermitian)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 4;
    constexpr index_t k = 5;
    constexpr index_t n = 3;
    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{n, k}};
    tensor_t<TestType, 2> c_hermitian{{m, n}};
    tensor_t<TestType, 2> c_conj_transpose{{m, n}};

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < k; j++) {
        a(i, j) = MatMulHermitianTestValue<TestType>(i, j);
      }
    }

    for (index_t i = 0; i < n; i++) {
      for (index_t j = 0; j < k; j++) {
        b(i, j) = MatMulHermitianTestValue<TestType>(i + m, j);
      }
    }

    (c_hermitian = matmul(a, hermitianT(b))).run(this->exec);
    (c_conj_transpose = matmul(a, conj(transpose_matrix(b)))).run(this->exec);
    this->exec.sync();

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < n; j++) {
        TestType expected{};
        for (index_t p = 0; p < k; p++) {
          expected += a(i, p) * detail::scalar_internal_conj(b(j, p));
        }
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c_hermitian(i, j), expected, this->thresh));
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c_conj_transpose(i, j), expected, this->thresh));
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestComplexNonHalfCUDA, SmallRectConjOperands)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 5;
    constexpr index_t k = 3;
    constexpr index_t n = 4;
    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{k, n}};
    tensor_t<TestType, 2> c_conj_a{{m, n}};
    tensor_t<TestType, 2> c_conj_b{{m, n}};
    tensor_t<TestType, 2> c_conj_both{{m, n}};

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < k; j++) {
        a(i, j) = MatMulHermitianTestValue<TestType>(i, j);
      }
    }

    for (index_t i = 0; i < k; i++) {
      for (index_t j = 0; j < n; j++) {
        b(i, j) = MatMulHermitianTestValue<TestType>(i + m, j);
      }
    }

    // conj() of a row-major tensor view. matmul lowers conj(A) as (A^T)^H, so
    // the operand handed to cuBLASLt is a transposed view, which for a
    // row-major input is column major. cuBLASLt rejects CUBLAS_OP_C on an
    // operand whose layout order differs from C's, and matmul always describes
    // C as row major, so these exercise the fallback to an evaluated copy.
    (c_conj_a = matmul(conj(a), b)).run(this->exec);
    (c_conj_b = matmul(a, conj(b))).run(this->exec);
    (c_conj_both = matmul(conj(a), conj(b))).run(this->exec);
    this->exec.sync();

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < n; j++) {
        TestType expected_conj_a{};
        TestType expected_conj_b{};
        TestType expected_conj_both{};
        for (index_t p = 0; p < k; p++) {
          expected_conj_a += detail::scalar_internal_conj(a(i, p)) * b(p, j);
          expected_conj_b += a(i, p) * detail::scalar_internal_conj(b(p, j));
          expected_conj_both += detail::scalar_internal_conj(a(i, p)) *
                                detail::scalar_internal_conj(b(p, j));
        }
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c_conj_a(i, j), expected_conj_a, this->thresh));
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c_conj_b(i, j), expected_conj_b, this->thresh));
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c_conj_both(i, j), expected_conj_both, this->thresh));
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestComplexNonHalfCUDA, SmallRectConjTimesTranspose)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 5;
    constexpr index_t k = 3;
    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> c{{m, m}};

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < k; j++) {
        a(i, j) = MatMulHermitianTestValue<TestType>(i, j);
      }
    }

    // conj(A) * A^T with both operands aliasing the same row-major tensor.
    (c = matmul(conj(a), transpose_matrix(a))).run(this->exec);
    this->exec.sync();

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < m; j++) {
        TestType expected{};
        for (index_t p = 0; p < k; p++) {
          expected += detail::scalar_internal_conj(a(i, p)) * a(j, p);
        }
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c(i, j), expected, this->thresh));
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestComplexNonHalfCUDA, SmallRectHermitianOfTransposedView)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 5;
    constexpr index_t k = 3;
    constexpr index_t n = 4;
    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{k, n}};
    tensor_t<TestType, 2> c_a_hermitian{{m, n}};
    tensor_t<TestType, 2> c_b_hermitian{{m, n}};

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < k; j++) {
        a(i, j) = MatMulHermitianTestValue<TestType>(i, j);
      }
    }

    for (index_t i = 0; i < k; i++) {
      for (index_t j = 0; j < n; j++) {
        b(i, j) = MatMulHermitianTestValue<TestType>(i + m, j);
      }
    }

    // hermitianT() of a column-major (permuted) view. hermitianT needs no
    // transpose of its own -- the operand is passed through as-is -- but it is
    // already column major, so it mismatches the row-major C for the same
    // reason and must also fall back to an evaluated copy. Contrast with
    // hermitianT() of a row-major tensor, which does use CUBLAS_OP_C.
    (c_a_hermitian = matmul(hermitianT(transpose_matrix(a)), b)).run(this->exec);
    (c_b_hermitian = matmul(a, hermitianT(transpose_matrix(b)))).run(this->exec);
    this->exec.sync();

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < n; j++) {
        TestType expected_a{};
        TestType expected_b{};
        for (index_t p = 0; p < k; p++) {
          expected_a += detail::scalar_internal_conj(a(i, p)) * b(p, j);
          expected_b += a(i, p) * detail::scalar_internal_conj(b(p, j));
        }
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c_a_hermitian(i, j), expected_a, this->thresh));
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c_b_hermitian(i, j), expected_b, this->thresh));
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestComplexNonHalfCUDA, BatchedAHermitian)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t batches = 2;
    constexpr index_t m = 4;
    constexpr index_t k = 3;
    constexpr index_t n = 5;
    tensor_t<TestType, 3> a{{batches, m, k}};
    tensor_t<TestType, 3> b{{batches, m, n}};
    tensor_t<TestType, 3> c{{batches, k, n}};

    for (index_t batch = 0; batch < batches; batch++) {
      for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < k; j++) {
          a(batch, i, j) = MatMulHermitianTestValue<TestType>(i, j, batch);
        }
      }

      for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < n; j++) {
          b(batch, i, j) = MatMulHermitianTestValue<TestType>(i, j + k, batch);
        }
      }
    }

    (c = matmul(hermitianT(a), b)).run(this->exec);
    this->exec.sync();

    for (index_t batch = 0; batch < batches; batch++) {
      for (index_t i = 0; i < k; i++) {
        for (index_t j = 0; j < n; j++) {
          TestType expected{};
          for (index_t p = 0; p < m; p++) {
            expected += detail::scalar_internal_conj(a(batch, p, i)) * b(batch, p, j);
          }
          EXPECT_TRUE(MatXUtils::MatXTypeCompare(c(batch, i, j), expected, this->thresh));
        }
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatNonComplexNonHalfCUDA, SmallRectRealHermitian)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 5;
    constexpr index_t k = 3;
    constexpr index_t n = 4;
    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{m, n}};
    tensor_t<TestType, 2> c{{k, n}};

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < k; j++) {
        a(i, j) = MatMulHermitianTestValue<TestType>(i, j);
      }
    }

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < n; j++) {
        b(i, j) = MatMulHermitianTestValue<TestType>(i, j + k);
      }
    }

    (c = matmul(hermitianT(a), b)).run(this->exec);
    this->exec.sync();

    for (index_t i = 0; i < k; i++) {
      for (index_t j = 0; j < n; j++) {
        TestType expected{};
        for (index_t p = 0; p < m; p++) {
          expected += a(p, i) * b(p, j);
        }
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c(i, j), expected, this->thresh));
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatNonHalfTypes, SmallRectCTranspose)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 4;
    constexpr index_t k = 8;
    constexpr index_t n = 16;
    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{k, n}};
    tensor_t<TestType, 2> c{{n, m}};

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    auto ct = transpose_matrix(c);

    (ct = matmul(a, b)).run(this->exec);
    MATX_TEST_ASSERT_COMPARE(this->pb, ct, "c", this->thresh);
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, SmallRectUserPointer)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 4;
    constexpr index_t k = 8;
    constexpr index_t n = 16;
    TestType *ap, *bp, *cp;
    cudaMallocManaged(&ap, m*k*sizeof(TestType));
    cudaMallocManaged(&bp, k*n*sizeof(TestType));
    cudaMallocManaged(&cp, m*n*sizeof(TestType));

    auto a = make_tensor<TestType, 2>(ap, {m, k},false);
    auto b = make_tensor<TestType, 2>(bp, {k, n},false);
    auto c = make_tensor<TestType, 2>(cp, {m, n},false);

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    (c = matmul(a, b)).run(this->exec);
    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);

    cudaFree(ap);
    cudaFree(bp);
    cudaFree(cp);
  }
  MATX_EXIT_HANDLER();
}


// Covers the column-major C path: a permuted output view makes matmul_impl
// rewrite the problem as C' = B'A' rather than describing C to cuBLASLt as
// column major.
TYPED_TEST(MatMulTestFloatTypes, SmallRectTranspose)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 4;
    constexpr index_t k = 8;
    constexpr index_t n = 16;
    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{k, n}};
    tensor_t<TestType, 2> c{{m, n}};

    auto at = a.Permute({1,0});
    auto bt = b.Permute({1,0});
    auto ct = c.Permute({1,0});

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run_transpose", {m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    (ct = matmul(bt, at)).run(this->exec);

    MATX_TEST_ASSERT_COMPARE(this->pb, ct, "c", this->thresh);
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, SmallSquare)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 4;
    constexpr index_t k = 4;
    constexpr index_t n = 4;
    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{k, n}};
    tensor_t<TestType, 2> c{{m, n}};

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    (c = matmul(a, b)).run(this->exec);
    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);

    // matmul<TestType, TestType, TestType, 2, PROVIDER_TYPE_CUTLASS>(c, a,
    //                                                                    b);
    // MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, MediumRect)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 128;
    constexpr index_t k = 256;
    constexpr index_t n = 512;
    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{k, n}};
    tensor_t<TestType, 2> c{{m, n}};

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    (c = matmul(a, b)).run(this->exec);
    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);

    // matmul<TestType, TestType, TestType, 2, PROVIDER_TYPE_CUTLASS>(c, a,
    //                                                                    b);
    // MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, MediumRectBatched)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
  // example-begin matmul-test-4
  constexpr index_t batches = 5;
  constexpr index_t m = 128;
  constexpr index_t k = 256;
  constexpr index_t n = 512;

  tensor_t<TestType, 3> a{{batches, m, k}};
  tensor_t<TestType, 3> b{{batches, k, n}};
  tensor_t<TestType, 3> c{{batches, m, n}};

  this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "matmul_operators", "run", {batches, m, k, n});

  this->pb->NumpyToTensorView(a, "a");
  this->pb->NumpyToTensorView(b, "b");

  // Perform a batched gemm with "batches" GEMMs
  (c = matmul(a, b)).run(this->exec);

  // example-end matmul-test-4
  MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);

  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, MediumRectBatched0StrideA)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t batches = 2;
    constexpr index_t m = 3;
    constexpr index_t k = 4;
    constexpr index_t n = 5;

    tensor_t<TestType, 2> a0{{m, k}};
    tensor_t<TestType, 3> b{{batches, k, n}};
    tensor_t<TestType, 2> b0{{k, n}};
    tensor_t<TestType, 3> c{{batches, m, n}};
    tensor_t<TestType, 2> c0{{m, n}};

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {m, k, n});

    this->pb->NumpyToTensorView(a0, "a");
    this->pb->NumpyToTensorView(b0, "b");
    this->pb->NumpyToTensorView(c0, "c");
    (b = b0).run(this->exec);

    // Perform a batched gemm with "batches" GEMMs
    (c = matmul(a0, b)).run(this->exec);

    this->exec.sync();

    for (int i = 0; i < c.Size(0); i++) {
      for (int j = 0; j < c.Size(1); j++) {
        for (int p = 0; p < c.Size(2); p++) {
          EXPECT_TRUE(MatXUtils::MatXTypeCompare(c0(j, p), c(i, j, p), this->thresh));
        }
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, MediumRectBatched0StrideB)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t batches = 2;
    constexpr index_t m = 3;
    constexpr index_t k = 4;
    constexpr index_t n = 5;

    tensor_t<TestType, 3> a{{batches, m, k}};
    tensor_t<TestType, 2> a0{{m, k}};
    tensor_t<TestType, 2> b0{{k, n}};
    tensor_t<TestType, 3> c{{batches, m, n}};
    tensor_t<TestType, 2> c0{{m, n}};

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {m, k, n});

    this->pb->NumpyToTensorView(a0, "a");
    this->pb->NumpyToTensorView(b0, "b");
    this->pb->NumpyToTensorView(c0, "c");
    (a = a0).run(this->exec);

    // Perform a batched gemm with "batches" GEMMs
    (c = matmul(a, b0)).run(this->exec);

    this->exec.sync();

    for (int i = 0; i < c.Size(0); i++) {
      for (int j = 0; j < c.Size(1); j++) {
        for (int p = 0; p < c.Size(2); p++) {
          EXPECT_TRUE(MatXUtils::MatXTypeCompare(c0(j, p), c(i, j, p), this->thresh));
        }
      }
    }
  }
  MATX_EXIT_HANDLER();
}


TYPED_TEST(MatMulTestFloatTypes, MediumRectBatched3DStridedBatch)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    // example-begin matmul-test-5
    constexpr index_t batches = 16;
    constexpr index_t m = 128;
    constexpr index_t k = 256;
    constexpr index_t n = 512;

    tensor_t<TestType, 3> a{{batches, m, k}};
    tensor_t<TestType, 3> b{{batches, k, n}};
    tensor_t<TestType, 3> c{{batches, m, n}};

    auto as = slice(a, {0, 0, 0}, {matxEnd, matxEnd, matxEnd}, {2, 1, 1});
    auto bs = slice(b, {0, 0, 0}, {matxEnd, matxEnd, matxEnd}, {2, 1, 1});
    tensor_t<TestType, 3> cs{{batches/2, m, n}};


    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {batches, m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    // Perform a strided and batched GEMM where "as" and "bs" have a stride of 2 in their inner-most dimension
    (cs = matmul(as, bs)).run(this->exec);
    // example-end matmul-test-5

    MATX_TEST_ASSERT_COMPARE(this->pb, cs, "cs", this->thresh);
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatNonComplexTypes, MixedTypes)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 4;
    constexpr index_t k = 8;
    constexpr index_t n = 16;

    using ComplexTestType = float_to_complex_t<TestType>;

    tensor_t<ComplexTestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{k, n}};
    tensor_t<ComplexTestType, 2> c{{m, n}};

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run_mixed", {m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    (c = matmul(a, b)).run(this->exec);
    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);

    // With the complex operand on the right, the temporary must retain its imaginary part.
    if constexpr (std::is_same_v<TestType, float> && is_cuda_executor_v<ExecType>) {
      using RealBatches = experimental::distributed_tensor_t<float, 3>;
      using ComplexBatches = experimental::distributed_tensor_t<ComplexTestType, 3>;
      using Product = decltype(matmul(std::declval<RealBatches>(), std::declval<ComplexBatches>()));
      static_assert(std::is_same_v<typename Product::value_type, ComplexTestType>);

      auto left = ones<float>({2, 2});
      auto right = make_tensor<ComplexTestType>({2, 2});
      auto result = make_tensor<ComplexTestType>({2, 2});
      auto vec = make_tensor<ComplexTestType>({2});
      auto product = make_tensor<ComplexTestType>({2});
      (right = ComplexTestType{1, 1}).run(this->exec);
      (vec = ComplexTestType{1, 1}).run(this->exec);
      (result = matmul(left, right) * 1.0f).run(this->exec);
      (product = matvec(left, vec) * 1.0f).run(this->exec);
      this->exec.sync();
      EXPECT_EQ(result(0, 0), ComplexTestType(2, 2));
      EXPECT_EQ(product(0), ComplexTestType(2, 2));

      (result = outer(ones<float>({2}), vec) * 1.0f).run(this->exec);
      this->exec.sync();
      EXPECT_EQ(result(1, 1), ComplexTestType(1, 1));
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestComplexHalfPlanarTypes, ComplexHalfPlanarLayoutAnnotation)
{
  MATX_ENTER_HANDLER();
  using PlanarTestType = cuda::std::tuple_element_t<0, TypeParam>;
  using TestType = planar_to_interleaved_t<PlanarTestType>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  }
  else {
    constexpr index_t m = 4;
    constexpr index_t k = 8;
    constexpr index_t n = 16;

    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{k, n}};
    tensor_t<TestType, 2> c_ref{{m, n}};
    tensor_t<TestType, 2> c_from_planar{{m, n}};

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {m, k, n});
    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    // Interleaved reference path.
    (c_ref = matmul(a, b)).run(this->exec);

    // Materialize planar typed inputs/outputs into temporary tensors before GEMM.
    tensor_t<PlanarTestType, 2> a_planar_tmp{{m, k}};
    tensor_t<PlanarTestType, 2> b_planar_tmp{{k, n}};
    tensor_t<PlanarTestType, 2> c_planar_tmp{{m, n}};

    EXPECT_TRUE(is_planar_complex_v<typename decltype(a_planar_tmp)::value_type>);
    EXPECT_TRUE(is_planar_complex_v<typename decltype(b_planar_tmp)::value_type>);
    EXPECT_TRUE(is_planar_complex_v<typename decltype(c_planar_tmp)::value_type>);

    // Write interleaved tensors into planar-typed temporaries.
    (a_planar_tmp = a).run(this->exec);
    (b_planar_tmp = b).run(this->exec);

    // Planar path (using planar-typed temporary tensors as matmul inputs/outputs).
    (c_planar_tmp = matmul(a_planar_tmp, b_planar_tmp)).run(this->exec);
    (c_from_planar = c_planar_tmp).run(this->exec);

    this->exec.sync();
    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < n; j++) {
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c_ref(i, j), c_from_planar(i, j), this->thresh));
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestComplexHalfPlanarTypes, ComplexHalfPlanarRawStorageMatchesInterleavedReference)
{
  MATX_ENTER_HANDLER();
  using PlanarTestType = cuda::std::tuple_element_t<0, TypeParam>;
  using TestType = planar_to_interleaved_t<PlanarTestType>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  }
  else {
    constexpr index_t m = 7;
    constexpr index_t k = 9;
    constexpr index_t n = 5;
    constexpr index_t a_elems = m * k;
    constexpr index_t b_elems = k * n;

    using ScalarType = typename PlanarTestType::value_type;

    tensor_t<PlanarTestType, 2> a_planar{{m, k}};
    tensor_t<PlanarTestType, 2> b_planar{{k, n}};
    tensor_t<PlanarTestType, 2> c_planar{{m, n}};

    tensor_t<TestType, 2> a_interleaved{{m, k}};
    tensor_t<TestType, 2> b_interleaved{{k, n}};
    tensor_t<TestType, 2> c_interleaved{{m, n}};
    tensor_t<TestType, 2> c_from_planar{{m, n}};

    std::vector<ScalarType> a_raw(static_cast<size_t>(a_elems * 2));
    std::vector<ScalarType> b_raw(static_cast<size_t>(b_elems * 2));

    for (index_t i = 0; i < a_elems; i++) {
      a_raw[static_cast<size_t>(i)] = ScalarType{static_cast<float>((i % 13) - 6)};
      a_raw[static_cast<size_t>(i + a_elems)] =
          ScalarType{static_cast<float>((i % 9) - 4)};
    }

    for (index_t i = 0; i < b_elems; i++) {
      b_raw[static_cast<size_t>(i)] = ScalarType{static_cast<float>((i % 11) - 5)};
      b_raw[static_cast<size_t>(i + b_elems)] =
          ScalarType{static_cast<float>(3 - (i % 7))};
    }

    ASSERT_EQ(cudaMemcpy(a_planar.Data(), a_raw.data(),
                         a_raw.size() * sizeof(ScalarType), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(b_planar.Data(), b_raw.data(),
                         b_raw.size() * sizeof(ScalarType), cudaMemcpyHostToDevice),
              cudaSuccess);

    EXPECT_TRUE(is_planar_complex_v<typename decltype(a_planar)::value_type>);
    EXPECT_TRUE(is_planar_complex_v<typename decltype(b_planar)::value_type>);
    EXPECT_TRUE(is_planar_complex_v<typename decltype(c_planar)::value_type>);

    // Build interleaved references from the same logical planar tensors.
    (a_interleaved = a_planar).run(this->exec);
    (b_interleaved = b_planar).run(this->exec);

    // Interleaved path should still perform the required conversion.
    (c_interleaved = matmul(a_interleaved, b_interleaved)).run(this->exec);

    // Planar typed tensors should be consumed directly by matmul.
    (c_planar = matmul(a_planar, b_planar)).run(this->exec);
    (c_from_planar = c_planar).run(this->exec);

    this->exec.sync();

    for (index_t i = 0; i < m; i++) {
      for (index_t j = 0; j < n; j++) {
        EXPECT_TRUE(MatXUtils::MatXTypeCompare(c_interleaved(i, j),
                                               c_from_planar(i, j),
                                               this->thresh))
            << "Mismatch at (" << i << ", " << j << ")";
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, MediumRectBatched4D)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    // constexpr index_t batches = 5;
    // constexpr index_t m = 128;
    // constexpr index_t k = 256;
    // constexpr index_t n = 512;

    auto a = make_tensor<TestType>({5, 5, 128, 256});
    auto b = make_tensor<TestType>({5, 5, 256, 512});
    auto c = make_tensor<TestType>({5, 5, 128, 512});

    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {5, 5, 128, 256, 512});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    (c = matmul(a, b)).run(this->exec);

    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, MediumRectBatched5D)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    // Create 5D tensors with batch dimensions of 3x4x5
    auto a = make_tensor<TestType>({3, 4, 5, 128, 256});
    auto b = make_tensor<TestType>({3, 4, 5, 256, 512});
    auto c = make_tensor<TestType>({3, 4, 5, 128, 512});

    // Create 4D tensors for Python comparison
    auto a_4d = make_tensor<TestType>({4, 5, 128, 256});
    auto b_4d = make_tensor<TestType>({4, 5, 256, 512});
    auto c_4d = make_tensor<TestType>({4, 5, 128, 512});


    // Get rank 4 test vectors from Python
    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {3, 4, 5, 128, 256, 512});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    // Perform batched matrix multiplication across all 3 batch dimensions
    (c = matmul(a, b)).run(this->exec);
    this->exec.sync();

    this->pb->NumpyToTensorView(c, "c");

    // Compare each slice of the 5D result with the Python-generated 4D result
    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatNonHalfTypes,  MatMulAxis)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 16;
    constexpr index_t k = 32;
    constexpr index_t n = 64;
    constexpr index_t b = 8;

    tensor_t<TestType, 3> a3{{b, m, k}};
    tensor_t<TestType, 3> b3{{b, k, n}};
    tensor_t<TestType, 3> c3{{b, m, n}};

    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "matmul_operators", "run", {b, m, k, n});

    this->pb->NumpyToTensorView(a3, "a");
    this->pb->NumpyToTensorView(b3, "b");

    { // identity permute
      const int axis[2] = {1, 2};
      cuda::std::array<int, 3> perm({0, 1, 2});

      auto ai = make_tensor<TestType>({b, m, k});
      auto bi = make_tensor<TestType>({b, k, n});
      auto ci = make_tensor<TestType>({b, m, n});

      auto ap = permute(ai, perm);
      auto bp = permute(bi, perm);
      auto cp = permute(ci, perm);

      (ap = a3).run(this->exec);
      (bp = b3).run(this->exec);

      (ci = matmul(ai, bi, axis)).run(this->exec);

      (c3 = cp).run(this->exec);

      this->exec.sync();

      MATX_TEST_ASSERT_COMPARE(this->pb, c3, "c", this->thresh);
    }

    { // transposing inner dims
      // example-begin matmul-test-6
      const int axis[2] = {2, 1};
      cuda::std::array<int, 3> perm({0, 2, 1});

      auto ai = make_tensor<TestType>({b, k, m});
      auto bi = make_tensor<TestType>({b, n, k});
      auto ci = make_tensor<TestType>({b, n, m});

      auto ap = permute(ai, perm);
      auto bp = permute(bi, perm);
      auto cp = permute(ci, perm);

      // copy data into permuted inputs
      (ap = a3).run(this->exec);
      (bp = b3).run(this->exec);

      // Perform a GEMM with the last two dimensions permuted
      (ci = matmul(ai, bi, axis)).run(this->exec);
      // example-end matmul-test-6

      // copy result from permuted output
      (c3 = cp).run(this->exec);

      this->exec.sync();

      MATX_TEST_ASSERT_COMPARE(this->pb, c3, "c", this->thresh);
    }

    { // first and last
      const int axis[2] = {0 ,2};
      cuda::std::array<int, 3> perm({1, 0, 2});

      tensor_t<TestType, 3> ai{{m, b, k}};
      tensor_t<TestType, 3> bi{{k, b, n}};
      tensor_t<TestType, 3> ci{{m, b, n}};

      auto ap = permute(ai, perm);
      auto bp = permute(bi, perm);
      auto cp = permute(ci, perm);

      // copy data into permuted inputs
      (ap = a3).run(this->exec);
      (bp = b3).run(this->exec);

      (ci = matmul(ai, bi, axis)).run(this->exec);

      // copy result from permuted output
      (c3 = cp).run(this->exec);

      this->exec.sync();

      MATX_TEST_ASSERT_COMPARE(this->pb, c3, "c", this->thresh);
    }

    {  // affine not supported
      const int axis[2] = {0, 1};
      cuda::std::array<int, 3> perm({2, 0, 1});

      tensor_t<TestType, 3> ai{{m, k, b}};
      tensor_t<TestType, 3> bi{{k, n, b}};
      tensor_t<TestType, 3> ci{{m, n, b}};

      auto ap = permute(ai, perm);
      auto bp = permute(bi, perm);
      auto cp = permute(ci, perm);

      // copy data into permuted inputs
      (ap = a3).run(this->exec);
      (bp = b3).run(this->exec);

      (ci = matmul(ai, bi, axis)).run(this->exec);

      // copy result from permuted output
      (c3 = cp).run(this->exec);

      this->exec.sync();

      MATX_TEST_ASSERT_COMPARE(this->pb, c3, "c", this->thresh);
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatNonHalfTypes,  MatMulOp)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 16;
    constexpr index_t k = 32;
    constexpr index_t n = 64;
    constexpr index_t b = 8;

    tensor_t<TestType, 3> a3{{b, m, k}};
    tensor_t<TestType, 3> b3{{b, k, n}};
    tensor_t<TestType, 3> c3{{b, m, n}};

    this->pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "matmul_operators", "run", {b, m, k, n});

    this->pb->NumpyToTensorView(a3, "a");
    this->pb->NumpyToTensorView(b3, "b");

    { // simple identity remaps

      auto rb = range<0>({b},0, 1);

      auto ar = remap<0>(a3, rb);
      auto br = remap<0>(b3, rb);
      auto cr = remap<0>(c3, rb);

      (cr = matmul(ar, br)).run(this->exec);

      MATX_TEST_ASSERT_COMPARE(this->pb, c3, "c", this->thresh);
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatNonHalfTypes,  MatMulBroadcast)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t n = 16;
    constexpr index_t b = 8;
    constexpr index_t x = 3;
    constexpr index_t y = 4;

    tensor_t<TestType, 2> eye2{{n, n}};
    tensor_t<TestType, 5> a5{{x, y, b, n, n}};
    tensor_t<TestType, 5> c5{{x, y, b, n, n}};

    const TestType two { 2.0 };
    const TestType three { 3.0 };

    (eye2 = two*eye<TestType>({n,n})).run(this->exec);
    (a5 = three).run(this->exec);

    (c5 = TestType(0)).run(this->exec);
    // Broadcast eye2, scaling each entry in a5 by 2
    (c5 = matmul(eye2, a5)).run(this->exec);

    this->exec.sync();

    for (index_t i0 = 0; i0 < x; i0++)
      for (index_t i1 = 0; i1 < y; i1++)
        for (index_t i2 = 0; i2 < b; i2++)
          for (index_t i3 = 0; i3 < n; i3++)
            for (index_t i4 = 0; i4 < n; i4++) {
              if constexpr (is_complex_v<TestType>) {
                ASSERT_NEAR(c5(i0,i1,i2,i3,i4).real(), 2.0*a5(i0,i1,i2,i3,i4).real(), this->thresh);
                ASSERT_NEAR(c5(i0,i1,i2,i3,i4).imag(), 2.0*a5(i0,i1,i2,i3,i4).imag(), this->thresh);
              } else {
                ASSERT_NEAR(c5(i0,i1,i2,i3,i4), two*a5(i0,i1,i2,i3,i4), this->thresh);
              }
            }

    (c5 = TestType(0)).run(this->exec);
    // Broadcast eye2, scaling each entry in a5 by 2
    (c5 = matmul(a5, eye2)).run(this->exec);

    this->exec.sync();

    for (index_t i0 = 0; i0 < x; i0++)
      for (index_t i1 = 0; i1 < y; i1++)
        for (index_t i2 = 0; i2 < b; i2++)
          for (index_t i3 = 0; i3 < n; i3++)
            for (index_t i4 = 0; i4 < n; i4++) {
              if constexpr (is_complex_v<TestType>) {
                ASSERT_NEAR(c5(i0,i1,i2,i3,i4).real(), 2.0*a5(i0,i1,i2,i3,i4).real(), this->thresh);
                ASSERT_NEAR(c5(i0,i1,i2,i3,i4).imag(), 2.0*a5(i0,i1,i2,i3,i4).imag(), this->thresh);
              } else {
                ASSERT_NEAR(c5(i0,i1,i2,i3,i4), two*a5(i0,i1,i2,i3,i4), this->thresh);
              }
            }

  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, MediumMatVec)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 128;
    constexpr index_t k = 256;
    constexpr index_t n = 1;

    tensor_t<TestType, 2> a{{m, k}};
    tensor_t<TestType, 2> b{{k, n}};
    tensor_t<TestType, 2> c{{m, n}};
    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    auto cs = slice<1>(c, {0,0}, {matxEnd, matxDropDim});
    auto bs = slice<1>(b, {0,0}, {matxEnd, matxDropDim});
    // example-begin matvec-test-1
    // "a" is a matrix and "bs" is a vector
    (cs = matvec(a, bs)).run(this->exec);
    // example-end matvec-test-1

    // Test the rank/size of the matvec operator
    auto a_times_bs = matvec(a, bs);
    ASSERT_EQ(a_times_bs.Rank(), 1);
    ASSERT_EQ(a_times_bs.Size(0), m);
    ASSERT_EQ(cs.Size(0), m);

    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);

    // Test also with rank-1 tensors rather than just slices
    tensor_t<TestType, 1> bv{{k}};
    tensor_t<TestType, 1> cv{{m}};
    (bv = bs).run(this->exec);
    (cv = cs).run(this->exec);
    (cv = matvec(a, bv)).run(this->exec);;

    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);

    // Test with batching
    constexpr index_t batch1 = 5;
    constexpr index_t batch2 = 9;
    auto a_batch = clone<4>(a, {batch1, batch2, matxKeepDim, matxKeepDim});
    auto b_batch = clone<3>(bs, {batch1, batch2, matxKeepDim});
    auto batched_matvec = matvec(a_batch, b_batch);
    ASSERT_EQ(batched_matvec.Rank(), 3);
    ASSERT_EQ(batched_matvec.Size(0), batch1);
    ASSERT_EQ(batched_matvec.Size(1), batch2);
    ASSERT_EQ(batched_matvec.Size(2), m);
    auto result = make_tensor<TestType>(batched_matvec.Shape());
    (result = batched_matvec).run(this->exec);
    for (index_t i = 0; i < batch1; i++) {
      for (index_t j = 0; j < batch2; j++) {
        auto rs = slice<1>(result, {i,j,0}, {matxDropDim,matxDropDim,matxEnd});
        auto rsc = clone<2>(rs, {matxKeepDim,1});
        MATX_TEST_ASSERT_COMPARE(this->pb, rsc, "c", this->thresh);
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, MediumMatVecBatch)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    constexpr index_t m = 128;
    constexpr index_t k = 256;
    constexpr index_t n = 1;
    constexpr index_t blocks = 8;

    tensor_t<TestType, 3> a{{blocks, m, k}};
    tensor_t<TestType, 3> b{{blocks, k, n}};
    tensor_t<TestType, 3> c{{blocks, m, n}};
    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {blocks, m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    auto cs = slice<2>(c, {0,0,0}, {matxEnd, matxEnd, matxDropDim});
    auto bs = slice<2>(b, {0,0,0}, {matxEnd, matxEnd, matxDropDim});
    (cs = matvec(a, bs)).run(this->exec);

    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);

    tensor_t<TestType, 2> bv{{blocks, k}};
    tensor_t<TestType, 2> cv{{blocks, m}};
    (bv = bs).run(this->exec);
    (cv = cs).run(this->exec);
    (cv = matvec(a, bv)).run(this->exec);

    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(MatMulTestFloatTypes, MatVecRowVector)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    // Test that the second-to-last dimension of A can be 1 (i.e. A can be a row
    // vector). In the case of matvec, this means that A*b is effectively a dot product.
    constexpr index_t m = 1;
    constexpr index_t k = 256;
    constexpr index_t n = 1;
    constexpr index_t blocks = 8;

    tensor_t<TestType, 3> a{{blocks, m, k}};
    tensor_t<TestType, 3> b{{blocks, k, n}};
    tensor_t<TestType, 3> c{{blocks, m, n}};
    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "matmul_operators", "run", {blocks, m, k, n});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    auto cs = slice<2>(c, {0,0,0}, {matxEnd, matxEnd, matxDropDim});
    auto bs = slice<2>(b, {0,0,0}, {matxEnd, matxEnd, matxDropDim});
    (cs = matvec(a, bs)).run(this->exec);

    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);

    tensor_t<TestType, 2> bv{{blocks, k}};
    tensor_t<TestType, 2> cv{{blocks, m}};
    (bv = bs).run(this->exec);
    (cv = cs).run(this->exec);
    (cv = matvec(a, bv)).run(this->exec);

    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);
  }
  MATX_EXIT_HANDLER();
}



TYPED_TEST(MatMulTestFloatTypes, OuterProduct)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  } else {
    [[maybe_unused]] constexpr index_t an = 10;
    [[maybe_unused]] constexpr index_t bn = 4;
    [[maybe_unused]] constexpr index_t batches = 5;

    auto a = make_tensor<TestType>({an});
    auto b = make_tensor<TestType>({bn});
    auto c = make_tensor<TestType>({an, bn});
    this->pb->template InitAndRunTVGenerator<TestType>(
        "00_transforms", "outer_operators", "run", {batches, an, bn});

    this->pb->NumpyToTensorView(a, "a");
    this->pb->NumpyToTensorView(b, "b");

    // example-begin outer-test-1
    (c = outer(a, b)).run(this->exec);
    // example-end outer-test-1

    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, c, "c", this->thresh);

    auto ba = make_tensor<TestType>({batches, an});
    auto bb = make_tensor<TestType>({batches, bn});
    this->pb->NumpyToTensorView(ba, "ba");
    this->pb->NumpyToTensorView(bb, "bb");

    auto bc = make_tensor<TestType>({batches, an, bn});
    (bc = outer(ba, bb)).run(this->exec);

    this->exec.sync();
    MATX_TEST_ASSERT_COMPARE(this->pb, bc, "bc", this->thresh);
  }
  MATX_EXIT_HANDLER();
}

#if defined(MATX_EN_JIT) && defined(MATX_EN_MATHDX)
namespace {

constexpr index_t kCuBLASDxPassThroughDim = 4;

template <typename TensorType>
void FillOnes2D(TensorType &t)
{
  for (index_t row = 0; row < kCuBLASDxPassThroughDim; ++row) {
    for (index_t col = 0; col < kCuBLASDxPassThroughDim; ++col) {
      t(row, col) = 1.0f;
    }
  }
}

} // namespace

TEST(MatMulJIT, CuBLASDxUnaryFusion)
{
  MATX_ENTER_HANDLER();
  auto a = make_tensor<float>({kCuBLASDxPassThroughDim, kCuBLASDxPassThroughDim});
  auto b = make_tensor<float>({kCuBLASDxPassThroughDim, kCuBLASDxPassThroughDim});
  auto c = make_tensor<float>({kCuBLASDxPassThroughDim, kCuBLASDxPassThroughDim});
  FillOnes2D(a);
  FillOnes2D(b);

  CUDAJITExecutor exec{};
  (c = sqrt(matmul(a, b))).run(exec);
  exec.sync();
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  for (index_t row = 0; row < kCuBLASDxPassThroughDim; ++row) {
    for (index_t col = 0; col < kCuBLASDxPassThroughDim; ++col) {
      ASSERT_NEAR(c(row, col), 2.0f, 1e-4f);
    }
  }
  MATX_EXIT_HANDLER();
}

TEST(MatMulJIT, CuBLASDxBinaryFusion)
{
  MATX_ENTER_HANDLER();
  auto a = make_tensor<float>({kCuBLASDxPassThroughDim, kCuBLASDxPassThroughDim});
  auto b = make_tensor<float>({kCuBLASDxPassThroughDim, kCuBLASDxPassThroughDim});
  auto c = make_tensor<float>({kCuBLASDxPassThroughDim, kCuBLASDxPassThroughDim});
  FillOnes2D(a);
  FillOnes2D(b);

  CUDAJITExecutor exec{};
  (c = matmul(a, b) + 1.0f).run(exec);
  exec.sync();
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  for (index_t row = 0; row < kCuBLASDxPassThroughDim; ++row) {
    for (index_t col = 0; col < kCuBLASDxPassThroughDim; ++col) {
      ASSERT_NEAR(c(row, col), 5.0f, 1e-4f);
    }
  }
  MATX_EXIT_HANDLER();
}

TEST(MatMulJIT, CuBLASDxCastFusion)
{
  MATX_ENTER_HANDLER();
  auto a = make_tensor<float>({kCuBLASDxPassThroughDim, kCuBLASDxPassThroughDim});
  auto b = make_tensor<float>({kCuBLASDxPassThroughDim, kCuBLASDxPassThroughDim});
  auto c = make_tensor<double>({kCuBLASDxPassThroughDim, kCuBLASDxPassThroughDim});
  auto z = make_tensor<cuda::std::complex<float>>({kCuBLASDxPassThroughDim, kCuBLASDxPassThroughDim});
  FillOnes2D(a);
  FillOnes2D(b);

  CUDAJITExecutor exec{};
  (c = as_type<double>(matmul(a, b))).run(exec);
  (z = as_complex_float(matmul(a, b), matmul(a, b))).run(exec);
  exec.sync();
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  for (index_t row = 0; row < kCuBLASDxPassThroughDim; ++row) {
    for (index_t col = 0; col < kCuBLASDxPassThroughDim; ++col) {
      ASSERT_NEAR(c(row, col), 4.0, 1e-6);
      ASSERT_NEAR(z(row, col).real(), 4.0f, 1e-4f);
      ASSERT_NEAR(z(row, col).imag(), 4.0f, 1e-4f);
    }
  }
  MATX_EXIT_HANDLER();
}
#endif
