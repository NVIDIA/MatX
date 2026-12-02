#include "matx/core/half_complex.h"
#include "gtest/gtest.h"

#include <array>
#include <complex>
#include <memory>

namespace {

struct MathInput {
  cuda::std::complex<float> value;
  cuda::std::complex<float> magnitude_input;
  float base;
};

template <typename Complex>
std::array<MathInput, 4> MathInputs()
{
  using Half = typename Complex::value_type;
  const float max = static_cast<float>(cuda::std::numeric_limits<Half>::max());
  return {{
      {{1.0f, 0.0f}, {300.0f, 0.0f}, 2.0f},
      {{0.0f, 1.0f}, {200.0f, 200.0f}, 2.0f},
      {{-1.0f, 1.0f}, {0x1p-20f, -0x1p-20f}, -2.0f},
      {{3.0f, -4.0f}, {0.0f, max}, 2.0f},
  }};
}

template <typename Complex>
struct MathResult {
  typename Complex::value_type phase;
  typename Complex::value_type magnitude;
  Complex logarithm;
  Complex sine;
  Complex tangent;
  Complex power;
};

template <typename Complex>
__host__ __device__ MathResult<Complex> EvaluateMath(MathInput input)
{
  using Half = typename Complex::value_type;
  const Complex value{input.value};
  return {matx::arg(value), matx::abs(Complex{input.magnitude_input}),
          matx::log(value), matx::sin(value), matx::tan(value),
          matx::pow(Half{input.base}, value)};
}

template <typename Complex>
__global__ void EvaluateMathOnDevice(MathInput input, MathResult<Complex> *result)
{
  *result = EvaluateMath<Complex>(input);
}

template <typename Complex>
void ExpectMathResult(MathInput input, const MathResult<Complex> &result)
{
  using Half = typename Complex::value_type;
  const std::complex<float> value{input.value.real(), input.value.imag()};
  SCOPED_TRACE(value);

  const auto expect_complex = [](const char *operation, Complex actual, std::complex<float> expected) {
    SCOPED_TRACE(operation);
    const float epsilon = static_cast<float>(cuda::std::numeric_limits<Half>::epsilon());
    EXPECT_NEAR(static_cast<float>(actual.real()), expected.real(),
                epsilon * std::abs(expected.real()));
    EXPECT_NEAR(static_cast<float>(actual.imag()), expected.imag(),
                epsilon * std::abs(expected.imag()));
  };

  EXPECT_FLOAT_EQ(static_cast<float>(result.phase), static_cast<float>(Half{std::arg(value)}));
  EXPECT_FLOAT_EQ(static_cast<float>(result.magnitude), static_cast<float>(Half{
      std::hypot(input.magnitude_input.real(), input.magnitude_input.imag())}));
  expect_complex("log", result.logarithm, std::log(value));
  expect_complex("sin", result.sine, std::sin(value));
  expect_complex("tan", result.tangent, std::tan(value));
  expect_complex("pow", result.power, std::pow(std::complex<float>{input.base}, value));
}

template <typename T>
class HalfComplexTests : public ::testing::Test {};

using HalfComplexTypes = ::testing::Types<matx::matxFp16Complex, matx::matxBf16Complex>;
TYPED_TEST_SUITE(HalfComplexTests, HalfComplexTypes);

TYPED_TEST(HalfComplexTests, HostMath)
{
  for (const auto &input : MathInputs<TypeParam>()) {
    ExpectMathResult(input, EvaluateMath<TypeParam>(input));
  }
}

TYPED_TEST(HalfComplexTests, DeviceMath)
{
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "CUDA device required";
  }

  MathResult<TypeParam> *device_result = nullptr;
  ASSERT_EQ(cudaMalloc(&device_result, sizeof(*device_result)), cudaSuccess);
  const std::unique_ptr<MathResult<TypeParam>, decltype(&cudaFree)> result_buffer{
      device_result, &cudaFree};

  for (const auto &input : MathInputs<TypeParam>()) {
    EvaluateMathOnDevice<<<1, 1>>>(input, result_buffer.get());
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    MathResult<TypeParam> result{};
    ASSERT_EQ(cudaMemcpy(&result, result_buffer.get(), sizeof(result), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ExpectMathResult(input, result);
  }
}

} // namespace
