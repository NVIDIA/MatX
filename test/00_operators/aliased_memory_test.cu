////////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (c) 2025, NVIDIA Corporation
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

#include "operator_test_types.hpp"
#include "matx.h"
#include "test_types.h"

using namespace matx;
using namespace matx::test;

#ifdef MATX_EN_UNSAFE_ALIAS_DETECTION

// Test that simple element-wise aliasing (a = a + a) does NOT throw
TYPED_TEST(OperatorTestsNumericAllExecs, SimpleAliasing)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto a = make_tensor<TestType>({10, 20});

  // This should NOT throw because it's a simple element-wise operation
  EXPECT_NO_THROW({
    (a = a + a).run(exec);
    exec.sync();
  });

  MATX_EXIT_HANDLER();
}

// Test that non-aliasing (b = a + c) does NOT throw an error
TYPED_TEST(OperatorTestsNumericAllExecs, NoAliasing)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto a = make_tensor<TestType>({10, 20});
  auto b = make_tensor<TestType>({10, 20});
  auto c = make_tensor<TestType>({10, 20});

  // This should NOT throw because a, b, and c are all different tensors
  EXPECT_NO_THROW({
    (b = a + c).run(exec);
    exec.sync();
  });

  MATX_EXIT_HANDLER();
}


// Test that non-overlapping slices do NOT throw
TYPED_TEST(OperatorTestsNumericAllExecs, NonOverlappingSlices)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto a = make_tensor<TestType>({20, 20});

  // Create non-overlapping slices
  auto a_slice1 = slice(a, {0, 0}, {10, 10});
  auto a_slice2 = slice(a, {10, 10}, {20, 20});
  
  // This should NOT throw because the slices don't overlap
  EXPECT_NO_THROW({
    (a_slice1 = a_slice2).run(exec);
    exec.sync();
  });

  MATX_EXIT_HANDLER();
}

// Test overlapping slices with element-wise operations do NOT throw
TYPED_TEST(OperatorTestsNumericAllExecs, OverlappingSlices)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto a = make_tensor<TestType>({20, 20});

  // Create overlapping slices
  auto a_slice1 = slice(a, {0, 0}, {15, 15});
  auto a_slice2 = slice(a, {5, 5}, {20, 20});
  
  // This should throw because it's an overlapping slice operation
  EXPECT_THROW({
    (a_slice1 = a_slice2).run(exec);
    exec.sync();
  }, matx::detail::matxException);

  MATX_EXIT_HANDLER();
}


// Test that cloned tensors do NOT alias
TYPED_TEST(OperatorTestsNumericAllExecs, CloneNoAliasing)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto a = make_tensor<TestType>({10});
  auto b = make_tensor<TestType>({10, 20});
  auto c = make_tensor<TestType>({10, 20});

  // Clone creates a lazy operator, not actual memory, so no aliasing
  auto a_cloned = clone<2>(a, {matxKeepDim, 20});
  
  // This should NOT throw because clone doesn't actually share memory
  EXPECT_NO_THROW({
    (b = a_cloned + c).run(exec);
    exec.sync();
  });

  MATX_EXIT_HANDLER();
}


// Test that different tensors in expression do NOT alias
TYPED_TEST(OperatorTestsNumericAllExecs, ComplexExpressionNoAliasing)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto a = make_tensor<TestType>({10, 10});
  auto b = make_tensor<TestType>({10, 10});
  auto c = make_tensor<TestType>({10, 10});
  auto d = make_tensor<TestType>({10, 10});

  // This should NOT throw - all different tensors
  EXPECT_NO_THROW({
    (d = a + b + c).run(exec);
    exec.sync();
  });

  MATX_EXIT_HANDLER();
}


// Test nested transform operations with aliasing (FFT example)
TYPED_TEST(OperatorTestsComplexNonHalfTypesAllExecs, NestedTransformAliasing)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  if constexpr (!detail::CheckFFTSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  }    

  ExecType exec{};

  auto a = make_tensor<TestType>({128});
  auto b = make_tensor<TestType>({128});

  // This should not throw because PreRun will allocate temporary memory for the FFTs
  EXPECT_NO_THROW({
    (a = ifft(fft(a) * fft(b))).run(exec);
    exec.sync();
  });

  MATX_EXIT_HANDLER();
}

// Test nested transform operations WITHOUT aliasing
TYPED_TEST(OperatorTestsComplexNonHalfTypesAllExecs, NestedTransformNoAliasing)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  if constexpr (!detail::CheckFFTSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  }    

  ExecType exec{};

  auto a = make_tensor<TestType>({128});
  auto b = make_tensor<TestType>({128});
  auto c = make_tensor<TestType>({128});

  // This should NOT throw because c, a, and b are all different
  // c = ifft(fft(a) * fft(b))
  EXPECT_NO_THROW({
    (c = ifft(fft(a) * fft(b))).run(exec);
    exec.sync();
  });

  MATX_EXIT_HANDLER();
}

// Test that shift() with aliasing DOES throw (permutation transform)
TYPED_TEST(OperatorTestsNumericAllExecs, ShiftAliasing)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto a = make_tensor<TestType>({100});

  // This SHOULD throw because shift() is a permutation transform on RHS
  EXPECT_THROW({
    (a = shift<0>(a, 5)).run(exec);
    exec.sync();
  }, matx::detail::matxException);

  MATX_EXIT_HANDLER();
}



// Test that permute() with slice aliasing DOES throw
TYPED_TEST(OperatorTestsNumericAllExecs, PermuteSliceAliasing)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto a = make_tensor<TestType>({20, 20});
  auto a_slice = slice(a, {0, 0}, {10, 10});

  // This SHOULD throw - permute() transforms how a_slice is accessed
  EXPECT_THROW({
    (a_slice = permute(a_slice, {1, 0})).run(exec);
    exec.sync();
  }, matx::detail::matxException);

  MATX_EXIT_HANDLER();
}

// Test that reverse() with aliasing DOES throw (permutation transform)
TYPED_TEST(OperatorTestsNumericAllExecs, ReverseAliasing)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto a = make_tensor<TestType>({100});

  // This SHOULD throw - reverse() is a permutation transform
  EXPECT_THROW({
    (a = reverse<0>(a)).run(exec);
    exec.sync();
  }, matx::detail::matxException);

  MATX_EXIT_HANDLER();
}

// Test that matmul() with aliasing DOES throw (transform operation)
TYPED_TEST(OperatorTestsFloatAllExecs, MatmulAliasing)
{
  MATX_ENTER_HANDLER();
  

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  if constexpr (!detail::CheckMatMulSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  }

  ExecType exec{};

  auto a = make_tensor<TestType>({10, 10});
  auto b = make_tensor<TestType>({10, 10});

  // This SHOULD throw - a appears on LHS and in matmul on RHS
  EXPECT_THROW({
    (a = matmul(a, b)).run(exec);
    exec.sync();
  }, matx::detail::matxException);

  MATX_EXIT_HANDLER();
}

// Test that corrmap() with aliasing DOES throw. Each output element reads a
// window of neighboring input samples, so writing to A while still reading
// from A would corrupt the result.
TYPED_TEST(OperatorTestsFloatAllExecs, CorrMapAliasing)
{
  MATX_ENTER_HANDLER();

  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  auto a = make_tensor<TestType>({10, 10});
  auto b = make_tensor<TestType>({10, 10});

  // a appears on the LHS and as an input to corrmap on the RHS.
  EXPECT_THROW({
    (a = corrmap(a, b, cuda::std::array<index_t, 2>{3, 3})).run(exec);
    exec.sync();
  }, matx::detail::matxException);

  MATX_EXIT_HANDLER();
}

// filter() assigned directly to its own input must throw. Each block reads the
// last inputs of the block before it, which that block may already have
// overwritten, so even the identical layout is unsafe.
TEST(FilterAliasing, InPlaceThrows)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};
  auto a = make_tensor<float>({2, 100});
  auto b = make_tensor<float>({2, 100});
  (a = ones<float>({2, 100})).run(exec);
  const cuda::std::array<float, 1> h_rec{0.5f};
  const cuda::std::array<float, 2> h_nonrec{1.0f, 0.5f};

  // Recursive and FIR-only filters, in place
  EXPECT_THROW((a = filter(a, h_rec, h_nonrec)).run(exec), matx::detail::matxException);
  EXPECT_THROW((a = filter(a, cuda::std::array<float, 0>{}, h_nonrec)).run(exec),
               matx::detail::matxException);

  // A different output is fine
  EXPECT_NO_THROW((b = filter(a, h_rec, h_nonrec)).run(exec));

  // Inside a larger expression, or as the input of another transform, filter()
  // writes a temporary, so assigning the result back to its input is safe
  EXPECT_NO_THROW((a = as_type<float>(filter(a, h_rec, h_nonrec))).run(exec));
  auto c = make_tensor<float>({100});
  auto taps = make_tensor<float>({3});
  (c = ones<float>({100})).run(exec);
  (taps = ones<float>({3})).run(exec);
  EXPECT_NO_THROW((c = conv1d(as_type<float>(filter(c, h_rec, h_nonrec)), taps, MATX_C_MODE_SAME)).run(exec));
  exec.sync();

  // A transform in filter()'s input that reads the output is conservatively
  // flagged. Its temporary is allocated before the check, and must be freed
  // when the check throws.
  size_t before = 0, after = 0, total = 0, max = 0;
  matxGetMemoryStats(&before, &total, &max);
  EXPECT_THROW((c = filter(as_type<float>(conv1d(c, taps, MATX_C_MODE_SAME)), h_rec, h_nonrec)).run(exec),
               matx::detail::matxException);
  exec.sync();
  matxGetMemoryStats(&after, &total, &max);
  EXPECT_EQ(after, before);

  MATX_EXIT_HANDLER();
}

// Dropping the innermost dimension preserves its stride in the resulting view.
TYPED_TEST(OperatorTestsNumericAllExecs, DroppedDimensionInPlaceDivision)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  auto other = make_tensor<TestType>({2, 3, 16, 4});
  (other = static_cast<TestType>(4)).run(exec);
  auto a = slice<3>(other, {0, 0, 0, 1},
                    {matxEnd, matxEnd, matxEnd, matxDropDim});
  ASSERT_FALSE(a.IsContiguous());
  EXPECT_NO_THROW((a = a / static_cast<TestType>(2)).run(exec));
  exec.sync();
  for (index_t i = 0; i < 2; ++i) {
    for (index_t j = 0; j < 3; ++j) {
      for (index_t k = 0; k < 16; ++k) {
        for (index_t channel = 0; channel < 4; ++channel) {
          EXPECT_EQ(other(i, j, k, channel), static_cast<TestType>(channel == 1 ? 2 : 4));
        }
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(OperatorTestsNumericAllExecs, SteppedSliceInPlaceDivision)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  auto other = make_tensor<TestType>({16});
  (other = static_cast<TestType>(4)).run(exec);
  auto a = slice(other, {0}, {16}, {2});
  EXPECT_NO_THROW((a = a / static_cast<TestType>(2)).run(exec));
  exec.sync();
  for (index_t i = 0; i < 16; ++i) {
    EXPECT_EQ(other(i), static_cast<TestType>(i % 2 == 0 ? 2 : 4));
  }
  MATX_EXIT_HANDLER();
}

// Compare both in-place and out-of-place batched strided IFFTs against a
// contiguous transform, including every normalization mode.
TYPED_TEST(OperatorTestsComplexNonHalfTypesAllExecs, DroppedDimensionIFFT)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  if constexpr (!detail::CheckFFTSupport<ExecType, TestType>()) {
    GTEST_SKIP();
  }
  ExecType exec{};
  auto input = make_tensor<TestType>({2, 3, 16});
  auto reference = make_tensor<TestType>({2, 3, 16});
  auto other = make_tensor<TestType>({2, 3, 16, 4});
  auto a = slice<3>(other, {0, 0, 0, 1},
                    {matxEnd, matxEnd, matxEnd, matxDropDim});
  for (index_t i = 0; i < 2; ++i) {
    for (index_t j = 0; j < 3; ++j) {
      for (index_t k = 0; k < 16; ++k) {
        input(i, j, k) = TestType{static_cast<typename TestType::value_type>(i + j + k),
                                 static_cast<typename TestType::value_type>(k % 3)};
      }
    }
  }
  for (auto norm : {FFTNorm::BACKWARD, FFTNorm::ORTHO, FFTNorm::FORWARD}) {
    (reference = ifft(input, 0, norm)).run(exec);
    for (bool in_place : {false, true}) {
      (other = static_cast<TestType>(7)).run(exec);
      if (in_place) {
        (a = input).run(exec);
        EXPECT_NO_THROW((a = ifft(a, 0, norm)).run(exec));
      } else {
        EXPECT_NO_THROW((a = ifft(input, 0, norm)).run(exec));
      }
      exec.sync();
      for (index_t i = 0; i < 2; ++i) {
        for (index_t j = 0; j < 3; ++j) {
          for (index_t k = 0; k < 16; ++k) {
            EXPECT_NEAR(static_cast<double>(a(i, j, k).real()),
                        static_cast<double>(reference(i, j, k).real()), 1e-4);
            EXPECT_NEAR(static_cast<double>(a(i, j, k).imag()),
                        static_cast<double>(reference(i, j, k).imag()), 1e-4);
            for (index_t channel : {0, 2, 3}) {
              EXPECT_EQ(other(i, j, k, channel), static_cast<TestType>(7));
            }
          }
        }
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TEST(AliasedMemoryLayoutTests, PlanarComplexStorage)
{
  MATX_ENTER_HANDLER();
  auto check = [](auto planar_tag) {
    using Planar = decltype(planar_tag);
    using Scalar = typename Planar::value_type;
    using Interleaved = detail::complex_from_scalar_t<Scalar>;
    auto planar = make_tensor<Planar>({8});
    auto *base = reinterpret_cast<Scalar *>(planar.Data());
    auto imag_plane = make_tensor(base + 8, {8});
    auto interleaved = make_tensor(reinterpret_cast<Interleaved *>(base), {8});

    EXPECT_FALSE(detail::check_aliased_memory(planar, planar, true));
    EXPECT_TRUE(detail::check_aliased_memory(planar, imag_plane, true));
    EXPECT_TRUE(detail::check_aliased_memory(imag_plane, planar, true));
    // The byte ranges match, but the element mappings differ.
    EXPECT_TRUE(detail::check_aliased_memory(planar, interleaved, true));
    EXPECT_TRUE(detail::check_aliased_memory(interleaved, planar, true));
  };
  check(matxFp16ComplexPlanar{});
  check(matxBf16ComplexPlanar{});
  MATX_EXIT_HANDLER();
}

TEST(AliasedMemoryLayoutTests, ReversedRowsAndBroadcastScalars)
{
  auto storage = make_tensor<float>({10});
  const index_t shape[] = {2, 2};
  const offset_t strides[] = {-4, 1};
  // Logical rows occupy [6, 8) and [2, 4). Neither logical endpoint
  // describes the outer bound of the view.
  auto rows = make_tensor<float>(storage.Data() + 6, shape, strides);
  auto low = slice(storage, {2}, {4});
  auto high = slice(storage, {6}, {8});
  auto after = slice(storage, {8}, {10});
  EXPECT_TRUE(detail::check_aliased_memory(low, rows, true));
  EXPECT_TRUE(detail::check_aliased_memory(rows, high, true));
  EXPECT_FALSE(detail::check_aliased_memory(rows, after, true));

  auto gain = make_tensor(low.Data(), cuda::std::array<index_t, 0>{});
  EXPECT_TRUE(detail::check_aliased_memory(rows, gain, true));
  EXPECT_FALSE(detail::check_aliased_memory(high, gain, true));
}

TEST(AliasedMemoryLayoutTests, DifferentMappingsWithIdenticalEndpoints)
{
  auto storage = make_tensor<float>({16});
  auto contiguous = make_tensor(storage.Data(), DefaultDescriptor<2>{
      cuda::std::array<index_t, 2>{2, 2}, cuda::std::array<offset_t, 2>{2, 1}});
  auto transposed = make_tensor(storage.Data(), DefaultDescriptor<2>{
      cuda::std::array<index_t, 2>{2, 2}, cuda::std::array<offset_t, 2>{1, 2}});
  EXPECT_THROW((contiguous = transposed + 1.0f).run(), detail::matxException);
  auto different_shape = make_tensor(storage.Data(), DefaultDescriptor<2>{
      cuda::std::array<index_t, 2>{2, 3}, cuda::std::array<offset_t, 2>{1, 1}});
  EXPECT_TRUE(detail::check_aliased_memory(contiguous, different_shape + 1.0f, true));
  auto different_rank = make_tensor(storage.Data(), cuda::std::array<index_t, 1>{4});
  EXPECT_TRUE(detail::check_aliased_memory(contiguous, different_rank + 1.0f, true));
}

TEST(AliasedMemoryLayoutTests, InternallyOverlappingViews)
{
  auto storage = make_tensor<float>({16});
  for (auto strides : {cuda::std::array<offset_t, 2>{0, 1},
                       cuda::std::array<offset_t, 2>{1, 1},
                       cuda::std::array<offset_t, 2>{-2, 1}}) {
    auto overlapping = make_tensor(storage.Data() + 2, DefaultDescriptor<2>{
        cuda::std::array<index_t, 2>{2, 2}, std::move(strides)});
    EXPECT_THROW((overlapping = overlapping / 2.0f).run(), detail::matxException);
  }
}

TEST(AliasedMemoryLayoutTests, PermutedMatchingViews)
{
  auto storage = make_tensor<float>({6});
  (storage = 4.0f).run();
  auto a = make_tensor(storage.Data(), DefaultDescriptor<2>{
      cuda::std::array<index_t, 2>{2, 3}, cuda::std::array<offset_t, 2>{1, 2}});
  EXPECT_NO_THROW((a = a / 2.0f).run());
  ASSERT_EQ(cudaStreamSynchronize(0), cudaSuccess);
  for (index_t i = 0; i < 6; ++i) {
    EXPECT_EQ(storage(i), 2.0f);
  }
}

// Permuting an expression uses PermuteOp rather than a concrete tensor view.
// Its alias query must preserve the reordered read through the expression.
TYPED_TEST(OperatorTestsNumericAllExecsWithoutJIT, PermutedStridedExpressionAliasing)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  auto other = make_tensor<TestType>({4, 4, 3});
  auto a = slice<2>(other, {0, 0, 1}, {matxEnd, matxEnd, matxDropDim});
  ASSERT_FALSE(a.IsContiguous());
  EXPECT_THROW((a = permute(a + a, {1, 0})).run(exec), detail::matxException);
  EXPECT_THROW((a = permute(a + a, {1, 0}) / static_cast<TestType>(2)).run(exec),
               detail::matxException);
  // An identity permutation around another permutation must retain its flag.
  EXPECT_THROW((a = permute(permute(a + a, {1, 0}), {0, 1})).run(exec),
               detail::matxException);
  EXPECT_THROW((a = permute(permute(permute(a + a, {1, 0}), {1, 0}), {1, 0})).run(exec),
               detail::matxException);
  // Canceling permutations cannot clear an unrelated reordered-read flag.
  EXPECT_THROW((a = permute(permute(reverse<0>(a), {1, 0}), {1, 0})).run(exec),
               detail::matxException);
  MATX_EXIT_HANDLER();
}

TYPED_TEST(OperatorTestsNumericAllExecsWithoutJIT, IdentityPermutedStridedExpression)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  auto other = make_tensor<TestType>({4, 4, 3});
  (other = static_cast<TestType>(4)).run(exec);
  auto a = slice<2>(other, {0, 0, 1}, {matxEnd, matxEnd, matxDropDim});
  EXPECT_NO_THROW((a = permute(a / static_cast<TestType>(2), {0, 1})).run(exec));
  EXPECT_NO_THROW((a = permute(permute(a + a, {1, 0}), {1, 0})).run(exec));
  exec.sync();
  for (index_t i = 0; i < 4; ++i) {
    for (index_t j = 0; j < 4; ++j) {
      for (index_t channel = 0; channel < 3; ++channel) {
        EXPECT_EQ(other(i, j, channel), static_cast<TestType>(4));
      }
    }
  }
  MATX_EXIT_HANDLER();
}

TYPED_TEST(OperatorTestsNumericAllExecsWithoutJIT, InversePermutedStridedExpression)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  ExecType exec{};
  auto other = make_tensor<TestType>({2, 3, 4, 3});
  (other = static_cast<TestType>(4)).run(exec);
  exec.sync();
  auto a = slice<3>(other, {0, 0, 0, 1}, {matxEnd, matxEnd, matxEnd, matxDropDim});
  for (index_t i = 0; i < 2; ++i) {
    for (index_t j = 0; j < 3; ++j) {
      for (index_t k = 0; k < 4; ++k) {
        a(i, j, k) = static_cast<TestType>(
            static_cast<typename inner_op_type_t<TestType>::type>(i + 2 * j + 3 * k));
      }
    }
  }
  EXPECT_NO_THROW((a = permute(permute(a + a, {2, 0, 1}), {1, 2, 0})).run(exec));
  exec.sync();
  for (index_t i = 0; i < 2; ++i) {
    for (index_t j = 0; j < 3; ++j) {
      for (index_t k = 0; k < 4; ++k) {
        EXPECT_EQ(a(i, j, k), static_cast<TestType>(
            static_cast<typename inner_op_type_t<TestType>::type>(2 * (i + 2 * j + 3 * k))));
        EXPECT_EQ(other(i, j, k, 0), static_cast<TestType>(4));
        EXPECT_EQ(other(i, j, k, 2), static_cast<TestType>(4));
      }
    }
  }
  MATX_EXIT_HANDLER();
}

#endif
