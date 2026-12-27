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

#include "matx/core/half.h"
#include "gtest/gtest.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace {

constexpr uint16_t Fp16FromU32(uint32_t bits) noexcept
{
  return matx::detail::float_to_fp16_bits(cuda::std::bit_cast<float>(bits));
}

constexpr uint16_t Bf16FromU32(uint32_t bits) noexcept
{
  return matx::detail::float_to_bf16_bits(cuda::std::bit_cast<float>(bits));
}

constexpr bool IsFp16NaN(uint16_t bits) noexcept
{
  return (bits & 0x7fffu) > 0x7c00u;
}

constexpr bool IsBf16NaN(uint16_t bits) noexcept
{
  return (bits & 0x7fffu) > 0x7f80u;
}

// Compile-time constexpr checks: NaN preservation
static_assert(IsBf16NaN(Bf16FromU32(0x7fffffffu)));
static_assert(IsBf16NaN(Bf16FromU32(0xffffffffu)));
static_assert(IsBf16NaN(Bf16FromU32(0x7fff8000u)));
static_assert(IsBf16NaN(Bf16FromU32(0xffff8000u)));
static_assert(IsBf16NaN(Bf16FromU32(0x7f800001u)));
static_assert(IsBf16NaN(Bf16FromU32(0xff800001u)));
static_assert(IsBf16NaN(Bf16FromU32(0x7f808000u)));
static_assert(IsBf16NaN(Bf16FromU32(0xff808000u)));
static_assert(IsFp16NaN(Fp16FromU32(0x7f800001u)));
static_assert(IsFp16NaN(Fp16FromU32(0xff800001u)));
static_assert(IsFp16NaN(Fp16FromU32(0x7f801fffu)));
static_assert(IsFp16NaN(Fp16FromU32(0xff801fffu)));
static_assert(IsFp16NaN(Fp16FromU32(0x7fffffffu)));
static_assert(IsFp16NaN(Fp16FromU32(0xffffffffu)));

// Compile-time constexpr checks: signed zero, infinity, and FP16/BF16 RNE boundaries
static_assert(Fp16FromU32(0x00000000u) == 0x0000u);
static_assert(Fp16FromU32(0x80000000u) == 0x8000u);
static_assert(Fp16FromU32(0x7f800000u) == 0x7c00u);
static_assert(Fp16FromU32(0xff800000u) == 0xfc00u);
static_assert(Fp16FromU32(0x477fefffu) == 0x7bffu); // max finite FP16
static_assert(Fp16FromU32(0x477ff000u) == 0x7c00u); // 65520.0f ties to even (+Inf)
static_assert(Fp16FromU32(0xc77ff000u) == 0xfc00u); // -65520.0f ties to even (-Inf)
static_assert(Fp16FromU32(0x3f801000u) == 0x3c00u); // 1.0 + 0.5 ulp ties to even (0x3c00)
static_assert(Fp16FromU32(0x3f801001u) == 0x3c01u); // 1.0 + >0.5 ulp rounds up
static_assert(Fp16FromU32(0x3f801800u) == 0x3c01u); // 1.0 + 0.75 ulp rounds up
static_assert(Fp16FromU32(0x3f803000u) == 0x3c02u); // 1.0 + 1.5 ulp ties to even (0x3c02)
static_assert(Fp16FromU32(0x38800000u) == 0x0400u); // min normal FP16
static_assert(Fp16FromU32(0x387fe000u) == 0x0400u); // subnormal tie carries to min normal
static_assert(Fp16FromU32(0x387fdfffu) == 0x03ffu); // max subnormal FP16
static_assert(Fp16FromU32(0x33800000u) == 0x0001u); // min subnormal FP16 (2^-24)
static_assert(Fp16FromU32(0x33000001u) == 0x0001u); // >2^-25 rounds up to min subnormal
static_assert(Fp16FromU32(0x33000000u) == 0x0000u); // 2^-25 ties to even (+0.0)
static_assert(Fp16FromU32(0xb3000000u) == 0x8000u); // -2^-25 ties to even (-0.0)

static_assert(Bf16FromU32(0x00000000u) == 0x0000u);
static_assert(Bf16FromU32(0x80000000u) == 0x8000u);
static_assert(Bf16FromU32(0x7f800000u) == 0x7f80u);
static_assert(Bf16FromU32(0xff800000u) == 0xff80u);
static_assert(Bf16FromU32(0x7f7f7fffu) == 0x7f7fu); // max finite BF16
static_assert(Bf16FromU32(0x7f7f8000u) == 0x7f80u); // overflow tie to +Inf
static_assert(Bf16FromU32(0x3f808000u) == 0x3f80u); // tie to even (0x3f80)
static_assert(Bf16FromU32(0x3f818000u) == 0x3f82u); // tie to even (0x3f82)

// Constexpr matxFp16 / matxBf16 construction
constexpr matx::matxFp16 kConstFp16{1.5f};
constexpr matx::matxBf16 kConstBf16{-2.5f};
constexpr matx::matxFp16 kConstFp16FromInt{42};
constexpr matx::matxBf16 kConstBf16FromDouble{3.25};
static_assert(cuda::std::bit_cast<uint16_t>(kConstFp16) == 0x3e00u);
static_assert(cuda::std::bit_cast<uint16_t>(kConstBf16) == 0xc020u);
static_assert(cuda::std::bit_cast<uint16_t>(kConstFp16FromInt) == 0x5140u);
static_assert(cuda::std::bit_cast<uint16_t>(kConstBf16FromDouble) == 0x4050u);

struct ConversionResult {
  uint16_t fp16_bits;
  uint16_t fp16_ctor;
  uint16_t fp16_ref;
  uint16_t bf16_bits;
  uint16_t bf16_ctor;
  uint16_t bf16_ref;
};

__host__ __device__ ConversionResult EvaluateConversions(uint32_t raw)
{
  const float f = cuda::std::bit_cast<float>(raw);
  const matx::matxFp16 h_fp16{f};
  const matx::matxBf16 h_bf16{f};
  return {
      matx::detail::float_to_fp16_bits(f),
      cuda::std::bit_cast<uint16_t>(h_fp16),
      cuda::std::bit_cast<uint16_t>(__float2half_rn(f)),
      matx::detail::float_to_bf16_bits(f),
      cuda::std::bit_cast<uint16_t>(h_bf16),
      cuda::std::bit_cast<uint16_t>(__float2bfloat16_rn(f)),
  };
}

__global__ void EvaluateConversionsOnDevice(const uint32_t *inputs, ConversionResult *results, size_t count)
{
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) {
    results[idx] = EvaluateConversions(inputs[idx]);
  }
}

std::vector<uint32_t> BuildEdgeCaseInputs()
{
  std::vector<uint32_t> inputs = {
      // Zeroes and infinities
      0x00000000u, 0x80000000u, 0x7f800000u, 0xff800000u,
      // NaN boundaries (signaling, quiet, low-payload, max-payload, BF16 rounding overflow)
      0x7f800001u, 0xff800001u, 0x7f801fffu, 0xff801fffu,
      0x7f802000u, 0xff802000u, 0x7f807fffu, 0xff807fffu,
      0x7f808000u, 0xff808000u, 0x7fc00000u, 0xffc00000u,
      0x7fff7fffu, 0xffff7fffu, 0x7fff8000u, 0xffff8000u,
      0x7fffffffu, 0xffffffffu,
      // FP16 overflow / max finite / normal rounding ties
      0x477fe000u, 0x477fefffu, 0x477ff000u, 0x477fffffu,
      0xc77fe000u, 0xc77fefffu, 0xc77ff000u, 0xc77fffffu,
      0x3f800000u, 0x3f800fffu, 0x3f801000u, 0x3f801001u,
      0x3f801800u, 0x3f802fffu, 0x3f803000u, 0x3f803001u,
      0xbf801000u, 0xbf801001u, 0xbf803000u, 0x3fffdfffu,
      0x3fffe000u, 0x3ffff000u, 0x3fffffffu,
      // FP16 subnormal / underflow boundaries across every subnormal exponent
      0x38800000u, 0x387fffffu, 0x387fe000u, 0x387fdfffu,
      0x387fc000u, 0x38000000u, 0x37800000u, 0x37000000u,
      0x36800000u, 0x36000000u, 0x35800000u, 0x35000000u,
      0x34800000u, 0x34000000u, 0x33800000u, 0x33800001u,
      0x33000001u, 0x33000000u, 0x32ffffffu, 0x00800000u,
      0x007fffffu, 0x00000001u,
      0xb8800000u, 0xb87fe000u, 0xb3000001u, 0xb3000000u,
      // BF16 max finite / overflow / subnormal / tie boundaries
      0x7f7f7fffu, 0x7f7f8000u, 0xff7f7fffu, 0xff7f8000u,
      0x007f7fffu, 0x007f8000u, 0x00007fffu, 0x00008000u,
      0x00008001u, 0x00018000u, 0x3f808000u, 0x3f818000u,
  };

  // Sweep every float32 exponent with representative mantissa tie/round patterns (both signs)
  const std::array<uint32_t, 12> mant_patterns = {
      0x000000u, 0x000001u, 0x000fffu, 0x001000u, 0x001001u, 0x002fffu,
      0x003000u, 0x007fffu, 0x008000u, 0x008001u, 0x7fefffu, 0x7fffffu,
  };
  for (uint32_t sign = 0; sign < 2; ++sign) {
    for (uint32_t exp = 0; exp < 256; ++exp) {
      for (const uint32_t mant : mant_patterns) {
        inputs.push_back((sign << 31) | (exp << 23) | mant);
      }
    }
  }
  return inputs;
}

TEST(HalfTests, HostConversionMatchesCudaIntrinsics)
{
  const std::vector<uint32_t> inputs = BuildEdgeCaseInputs();
  for (const uint32_t raw : inputs) {
    const ConversionResult res = EvaluateConversions(raw);
    const bool is_nan = (raw & 0x7fffffffu) > 0x7f800000u;
    if (is_nan) {
      EXPECT_TRUE(IsFp16NaN(res.fp16_bits)) << "raw=0x" << std::hex << raw;
      EXPECT_TRUE(IsFp16NaN(res.fp16_ctor)) << "raw=0x" << std::hex << raw;
      EXPECT_TRUE(IsBf16NaN(res.bf16_bits)) << "raw=0x" << std::hex << raw;
      EXPECT_TRUE(IsBf16NaN(res.bf16_ctor)) << "raw=0x" << std::hex << raw;
    }
    EXPECT_EQ(res.fp16_bits, res.fp16_ref) << "raw=0x" << std::hex << raw;
    EXPECT_EQ(res.fp16_ctor, res.fp16_ref) << "raw=0x" << std::hex << raw;
    EXPECT_EQ(res.bf16_bits, res.bf16_ref) << "raw=0x" << std::hex << raw;
    EXPECT_EQ(res.bf16_ctor, res.bf16_ref) << "raw=0x" << std::hex << raw;
  }
}

TEST(HalfTests, DeviceConversionMatchesCudaIntrinsics)
{
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "CUDA device required";
  }

  const std::vector<uint32_t> inputs = BuildEdgeCaseInputs();
  const size_t count = inputs.size();

  uint32_t *d_inputs = nullptr;
  ConversionResult *d_results = nullptr;
  ASSERT_EQ(cudaMalloc(&d_inputs, count * sizeof(uint32_t)), cudaSuccess);
  const std::unique_ptr<uint32_t, decltype(&cudaFree)> inputs_buf{d_inputs, &cudaFree};
  ASSERT_EQ(cudaMalloc(&d_results, count * sizeof(ConversionResult)), cudaSuccess);
  const std::unique_ptr<ConversionResult, decltype(&cudaFree)> results_buf{d_results, &cudaFree};

  ASSERT_EQ(cudaMemcpy(inputs_buf.get(), inputs.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice),
            cudaSuccess);

  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
  EvaluateConversionsOnDevice<<<blocks, kThreads>>>(inputs_buf.get(), results_buf.get(), count);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);

  std::vector<ConversionResult> results(count);
  ASSERT_EQ(cudaMemcpy(results.data(), results_buf.get(), count * sizeof(ConversionResult), cudaMemcpyDeviceToHost),
            cudaSuccess);

  for (size_t i = 0; i < count; ++i) {
    const uint32_t raw = inputs[i];
    const ConversionResult &res = results[i];
    const bool is_nan = (raw & 0x7fffffffu) > 0x7f800000u;
    if (is_nan) {
      EXPECT_TRUE(IsFp16NaN(res.fp16_bits)) << "raw=0x" << std::hex << raw;
      EXPECT_TRUE(IsFp16NaN(res.fp16_ctor)) << "raw=0x" << std::hex << raw;
      EXPECT_TRUE(IsBf16NaN(res.bf16_bits)) << "raw=0x" << std::hex << raw;
      EXPECT_TRUE(IsBf16NaN(res.bf16_ctor)) << "raw=0x" << std::hex << raw;
    }
    EXPECT_EQ(res.fp16_bits, res.fp16_ref) << "raw=0x" << std::hex << raw;
    EXPECT_EQ(res.fp16_ctor, res.fp16_ref) << "raw=0x" << std::hex << raw;
    EXPECT_EQ(res.bf16_bits, res.bf16_ref) << "raw=0x" << std::hex << raw;
    EXPECT_EQ(res.bf16_ctor, res.bf16_ref) << "raw=0x" << std::hex << raw;
  }
}

} // namespace
