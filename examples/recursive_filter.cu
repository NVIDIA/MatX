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

#include "matx.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cuda/std/ccomplex>

using namespace matx;

int main([[maybe_unused]] int argc, [[maybe_unused]] char **argv)
{
  MATX_ENTER_HANDLER();

  uint32_t iterations = 100;
  index_t numSamples = 16384000;
  constexpr uint32_t recLen = 2;
  constexpr uint32_t nonRecLen = 2;
  index_t batches = 10;
  float time_ms;

  std::cout << "Iterations: " << iterations << std::endl;
  std::cout << "NumSamples: " << numSamples << std::endl;
  std::cout << "Batches: " << batches << std::endl;

  cudaStream_t stream;
  cudaStreamCreate(&stream);
  cudaExecutor exec{stream};

  cudaEvent_t start, stop;

  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  using InType = float;
  using FilterType = float;

  // Create data objects
  tensor_t<InType, 2> inView({batches, numSamples});
  tensor_t<InType, 2> outView({batches, numSamples});
  tensor_t<InType, 1> solView({numSamples});

  // Create views into data objects
  auto rCoeffs = cuda::std::array<FilterType, 2>{0.4f, -0.1f};
  auto nrCoeffs = cuda::std::array<FilterType, 2>{2.0f, 1.0f};

  // initialize input data
  for (index_t b = 0; b < batches; b++) {
    for (index_t i = 0; i < inView.Size(1); i++) {
      inView(b, i) = {static_cast<float>(i & 32) / 16.0f - 1.0f};
      solView(i) = {0.0};
    }
  }

  // Init non-recursive solution
  for (int i = 0; i < (int)numSamples; i++) {
    for (int i_nr = 0; i_nr < (int)nonRecLen; i_nr++) {
      if ((i - i_nr) >= 0) {
        solView(i) += nrCoeffs[i_nr] * inView(0, i - i_nr);
      }
    }
  }

  // Recursive pieces. We do these separately for debugging purposes since the
  // kernel is done in two stages
  for (int i = 1; i < (int)numSamples; i++) {
    for (int i_r = 0; i_r < (int)recLen; i_r++) {
      if ((i - i_r - 1) >= 0) {
        solView(i) += rCoeffs[i_r] * solView(i - i_r - 1);
      }
    }
  }

  // Warm up: the first call builds the filter plan and moves the input to the
  // device, so keep it out of the timing
  (outView = filter(inView, rCoeffs, nrCoeffs)).run(exec);

  // Measure recursive runtime
  exec.sync();
  cudaEventRecord(start, stream);

  for (uint32_t i = 0; i < iterations; i++) {
    // example-begin filter-example-1
    // Perform an IIR filter on "inView" with rCoeffs and nrCoeffs recursive/non-recursive
    // coefficients, respectively
    (outView = filter(inView, rCoeffs, nrCoeffs)).run(exec);
    // example-end filter-example-1
  }

  cudaEventRecord(stop, stream);
  exec.sync();
  cudaEventElapsedTime(&time_ms, start, stop);
  time_ms /= static_cast<float>(iterations);

  printf("Recursive kernel time = %.2fus (%.2fGB/s), %.2f billion/s\n",
         time_ms * 1e3,
         static_cast<double>(batches * inView.Size(1) * sizeof(InType) * 2) /
             1e9 / (time_ms / 1e3),
         static_cast<double>(batches * inView.Size(1)) / 1e9 / (time_ms / 1e3));

  // Every batch has the same input, so compare each against the host solution.
  // A NaN error would compare false and never raise max_err, so count
  // non-finite errors separately.
  double max_err = 0.0;
  index_t non_finite = 0;
  for (index_t b = 0; b < batches; b++) {
    for (index_t i = 0; i < numSamples; i++) {
      const double ref = static_cast<double>(solView(i));
      const double err = std::abs(static_cast<double>(outView(b, i)) - ref) / std::max(1.0, std::abs(ref));
      if (!std::isfinite(err)) {
        non_finite++;
      }
      else {
        max_err = std::max(max_err, err);
      }
    }
  }
  printf("Maximum relative error vs host solution: %.3g\n", max_err);
  if (non_finite > 0) {
    printf("Non-finite outputs: %lld\n", static_cast<long long>(non_finite));
  }
  const bool passed = non_finite == 0 && max_err < 1e-4;
  if (!passed) {
    printf("FAILED: filter() output does not match the host solution\n");
  }

  matxPrintMemoryStatistics();

  // Free the cached filter plan and stream workspaces. This is optional:
  // ClearCaches() does not use the streams, and it also runs at program exit.
  ClearCaches();

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaStreamDestroy(stream);

  MATX_CUDA_CHECK_LAST_ERROR();
  if (!passed) {
    return 1;
  }
  MATX_EXIT_HANDLER();
}
