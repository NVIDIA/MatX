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

#include "matx.h"

#include "gtest/gtest.h"

#include <cuda/std/tuple>
#include <vector>

using namespace matx;

namespace {

struct PlainScalarLikeOp {
  int value;
};

struct CapabilityTestOp {
  using emits_jit_str = void;

  bool supports_jit = true;
  bool async_loads = false;
  bool global_kernel = true;
  bool pass_through_threads = false;
  bool unit_stride_last = true;
  bool element_wise = true;
  int max_ept_vec_load = 32;
  int dyn_shm_size = 0;
  std::string jit_type;
  cuda::std::array<detail::ElementsPerThread, 2> ept_range{
      detail::ElementsPerThread::ONE, detail::ElementsPerThread::MAX};
  cuda::std::array<int, 2> groups_range{1, 32};
  cuda::std::array<int, 2> block_range{1, 1024};

  template <detail::OperatorCapability Cap, typename InType>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability([[maybe_unused]] InType &in) const
  {
    if constexpr (Cap == detail::OperatorCapability::SUPPORTS_JIT) {
      return supports_jit;
    }
    else if constexpr (Cap == detail::OperatorCapability::ASYNC_LOADS_REQUESTED) {
      return async_loads;
    }
    else if constexpr (Cap == detail::OperatorCapability::GLOBAL_KERNEL) {
      return global_kernel;
    }
    else if constexpr (Cap == detail::OperatorCapability::PASS_THROUGH_THREADS) {
      return pass_through_threads;
    }
    else if constexpr (Cap == detail::OperatorCapability::UNIT_STRIDE_LAST) {
      return unit_stride_last;
    }
    else if constexpr (Cap == detail::OperatorCapability::ELEMENT_WISE) {
      return element_wise;
    }
    else if constexpr (Cap == detail::OperatorCapability::MAX_EPT_VEC_LOAD) {
      return max_ept_vec_load;
    }
    else if constexpr (Cap == detail::OperatorCapability::DYN_SHM_SIZE) {
      return dyn_shm_size;
    }
    else if constexpr (Cap == detail::OperatorCapability::JIT_TYPE_QUERY) {
      return jit_type;
    }
    else if constexpr (Cap == detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return ept_range;
    }
    else if constexpr (Cap == detail::OperatorCapability::GROUPS_PER_BLOCK) {
      return groups_range;
    }
    else if constexpr (Cap == detail::OperatorCapability::BLOCK_DIM) {
      return block_range;
    }
    else if constexpr (Cap == detail::OperatorCapability::SET_ELEMENTS_PER_THREAD ||
                       Cap == detail::OperatorCapability::SET_GROUPS_PER_BLOCK ||
                       Cap == detail::OperatorCapability::JIT_CLASS_QUERY ||
                       Cap == detail::OperatorCapability::GENERATE_LTOIR) {
      return true;
    }
    else if constexpr (Cap == detail::OperatorCapability::ALIASED_MEMORY) {
      return false;
    }
    else {
      return detail::capability_attributes<Cap>::default_value;
    }
  }
};

struct JITSupportTestOp {
  using emits_jit_str = void;
  bool supports_jit = true;
  mutable int ept_queries = 0;
  mutable bool queried_jit_ept = false;
  cuda::std::array<detail::ElementsPerThread, 2> ept_range{
      detail::ElementsPerThread::ONE, detail::ElementsPerThread::MAX};

  template <detail::OperatorCapability Cap, typename InType>
  __MATX_HOST__ auto get_capability(InType &in) const
  {
    if constexpr (Cap == detail::OperatorCapability::SUPPORTS_JIT) {
      return supports_jit;
    }
    else if constexpr (Cap == detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      ++ept_queries;
      queried_jit_ept = in.jit;
      return ept_range;
    }
    else {
      return detail::capability_attributes<Cap>::default_value;
    }
  }
};

template <typename T>
void ExpectRange(const cuda::std::array<T, 2> &actual, T lower, T upper)
{
  EXPECT_EQ(actual[0], lower);
  EXPECT_EQ(actual[1], upper);
}

void ExpectQueryType(detail::OperatorCapability cap, detail::CapabilityQueryType type)
{
  EXPECT_EQ(static_cast<int>(detail::get_query_type(cap)), static_cast<int>(type));
}

} // namespace

TEST(CapabilitiesTests, DefaultCapabilitiesForNonMatXOps)
{
  PlainScalarLikeOp op{42};
  EXPECT_TRUE(detail::get_operator_capability<detail::OperatorCapability::SUPPORTS_JIT>(op));
  EXPECT_TRUE(jit_supported(op));
  EXPECT_FALSE(detail::get_operator_capability<detail::OperatorCapability::ASYNC_LOADS_REQUESTED>(op));
  EXPECT_TRUE(detail::get_operator_capability<detail::OperatorCapability::GLOBAL_KERNEL>(op));
  EXPECT_TRUE(detail::get_operator_capability<detail::OperatorCapability::UNIT_STRIDE_LAST>(op));
  // The device's vector width does not affect non-MatX operators.
  detail::EPTQueryInput ept_input{false, detail::DeviceAttributes{}};
  EXPECT_EQ(detail::get_operator_capability<detail::OperatorCapability::MAX_EPT_VEC_LOAD>(op, ept_input), 32);
  ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(op, ept_input),
              detail::ElementsPerThread::ONE, detail::ElementsPerThread::MAX);
  EXPECT_FALSE(detail::get_operator_capability<detail::OperatorCapability::JIT_TYPE_QUERY>(op).empty());
  EXPECT_TRUE(detail::get_operator_capability<detail::OperatorCapability::JIT_CACHE_KEY>(op).valid);
}

TEST(CapabilitiesTests, JITSupportChecksEPTRange)
{
  using detail::ElementsPerThread;
  JITSupportTestOp op;
  op.supports_jit = false;
  EXPECT_FALSE(jit_supported(op));
  EXPECT_EQ(op.ept_queries, 0);

  op.supports_jit = true;
  const detail::DeviceAttributes *attrs = nullptr;
  if (detail::TryGetCurrentDeviceAttributes(attrs) != cudaSuccess) {
    cudaGetLastError();
    EXPECT_FALSE(jit_supported(op));
    EXPECT_EQ(op.ept_queries, 0);
    return;
  }

  EXPECT_TRUE(jit_supported(op));
  EXPECT_TRUE(op.queried_jit_ept);
  EXPECT_EQ(op.ept_queries, 1);
  op.ept_range = {ElementsPerThread::INVALID, ElementsPerThread::INVALID};
  EXPECT_TRUE(detail::get_operator_capability<detail::OperatorCapability::SUPPORTS_JIT>(op));
  EXPECT_FALSE(jit_supported(op));
  op.ept_range = {ElementsPerThread::EIGHT, ElementsPerThread::FOUR};
  EXPECT_FALSE(jit_supported(op));
}

TEST(CapabilitiesTests, TensorEPTSupportsBroadcastAndAlignedRows)
{
  using detail::ElementsPerThread;
  const detail::DeviceAttributes attrs{};
  const detail::EPTQueryInput jit_query{true, attrs};
  const detail::EPTQueryInput cuda_query{false, attrs};
  const auto check = [&]<typename T>() {
    const auto cuda_width = static_cast<ElementsPerThread>(cuda_query.max_vec_width_bytes / sizeof(T));
    // Non-owning host views make these capability checks independent of CUDA.
    alignas(512) static T data[4096]{};
    auto model = make_tensor<T>(data, {512});
    auto scalar = make_tensor<T>(data, cuda::std::array<index_t, 0>{});
    ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(scalar, jit_query),
                ElementsPerThread::ONE, ElementsPerThread::ONE);
    for (index_t batches : {1, 3}) {
      const index_t shape[] = {batches, matxKeepDim};
      auto view = clone<2>(model, shape);
      EXPECT_EQ(view.Stride(0), 0);
      ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(view, jit_query),
                  ElementsPerThread::ONE, ElementsPerThread::THIRTY_TWO);
      ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(view, cuda_query),
                  ElementsPerThread::ONE, cuda_width);
      auto cloned_expression = clone<2>(conj(model), shape);
      ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(cloned_expression, jit_query),
                  ElementsPerThread::ONE, ElementsPerThread::ONE);
    }
    const index_t shape3[] = {2, 3, matxKeepDim};
    auto view3 = clone<3>(model, shape3);
    ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(view3, jit_query),
                ElementsPerThread::ONE, ElementsPerThread::THIRTY_TWO);
    ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(view3, cuda_query),
                ElementsPerThread::ONE, cuda_width);

    const struct {
      index_t rows;
      index_t columns;
      index_t row_stride;
      index_t column_stride;
      index_t offset;
      ElementsPerThread max_ept;
    } cases[] = {
      {3, 512, 544, 1, 0, ElementsPerThread::THIRTY_TWO},
      {3, 512, 520, 1, 0, ElementsPerThread::EIGHT},
      {3, 512, 513, 1, 0, ElementsPerThread::ONE},
      {1, 512, 513, 1, 0, ElementsPerThread::THIRTY_TWO},
      {3, 512, 544, 1, 1, ElementsPerThread::ONE},
      {3, 512, 1088, 2, 0, ElementsPerThread::ONE},
      {3, 512, 1, 0, 0, ElementsPerThread::THIRTY_TWO},
      {3, 510, 544, 1, 0, ElementsPerThread::TWO},
    };
    for (const auto &c : cases) {
      SCOPED_TRACE(::testing::Message() << "shape " << c.rows << 'x' << c.columns
                   << " strides " << c.row_stride << ',' << c.column_stride << " offset " << c.offset);
      auto view = make_tensor<T>(data + c.offset, {c.rows, c.columns}, {c.row_stride, c.column_stride});
      ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(view, jit_query),
                  ElementsPerThread::ONE, c.max_ept);
      ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(view, cuda_query),
                  ElementsPerThread::ONE, static_cast<ElementsPerThread>(
                      std::min(static_cast<int>(cuda_width), static_cast<int>(c.max_ept))));
    }
  };
  check.template operator()<cuda::std::complex<float>>();
  check.template operator()<cuda::std::complex<double>>();
}

TEST(CapabilitiesTests, QueryTypeMappingCoversEveryCapability)
{
  ExpectQueryType(detail::OperatorCapability::SUPPORTS_JIT, detail::CapabilityQueryType::AND_QUERY);
  ExpectQueryType(detail::OperatorCapability::ASYNC_LOADS_REQUESTED, detail::CapabilityQueryType::OR_QUERY);
  ExpectQueryType(detail::OperatorCapability::GLOBAL_KERNEL, detail::CapabilityQueryType::AND_QUERY);
  ExpectQueryType(detail::OperatorCapability::ELEMENTS_PER_THREAD, detail::CapabilityQueryType::RANGE_QUERY);
  ExpectQueryType(detail::OperatorCapability::SET_ELEMENTS_PER_THREAD, detail::CapabilityQueryType::AND_QUERY);
  ExpectQueryType(detail::OperatorCapability::SET_GROUPS_PER_BLOCK, detail::CapabilityQueryType::AND_QUERY);
  ExpectQueryType(detail::OperatorCapability::GROUPS_PER_BLOCK, detail::CapabilityQueryType::RANGE_QUERY);
  ExpectQueryType(detail::OperatorCapability::ALIASED_MEMORY, detail::CapabilityQueryType::OR_QUERY);
  ExpectQueryType(detail::OperatorCapability::MAX_EPT_VEC_LOAD, detail::CapabilityQueryType::MIN_QUERY);
  ExpectQueryType(detail::OperatorCapability::JIT_CLASS_QUERY, detail::CapabilityQueryType::AND_QUERY);
  ExpectQueryType(detail::OperatorCapability::JIT_TYPE_QUERY, detail::CapabilityQueryType::STR_CAT_QUERY);
  ExpectQueryType(detail::OperatorCapability::DYN_SHM_SIZE, detail::CapabilityQueryType::MAX_QUERY);
  ExpectQueryType(detail::OperatorCapability::STATIC_SHM_SIZE, detail::CapabilityQueryType::SUM_QUERY);
  ExpectQueryType(detail::OperatorCapability::JIT_STATIC_SHM_TYPES, detail::CapabilityQueryType::STR_CAT_QUERY);
  ExpectQueryType(detail::OperatorCapability::BLOCK_DIM, detail::CapabilityQueryType::RANGE_QUERY);
  ExpectQueryType(detail::OperatorCapability::GENERATE_LTOIR, detail::CapabilityQueryType::AND_QUERY);
  ExpectQueryType(detail::OperatorCapability::PASS_THROUGH_THREADS, detail::CapabilityQueryType::OR_QUERY);
  ExpectQueryType(detail::OperatorCapability::UNIT_STRIDE_LAST, detail::CapabilityQueryType::AND_QUERY);
  ExpectQueryType(detail::OperatorCapability::JIT_CACHE_KEY, detail::CapabilityQueryType::HASH_QUERY);
  ExpectQueryType(detail::OperatorCapability::NONE, detail::CapabilityQueryType::OR_QUERY);
}

TEST(CapabilitiesTests, CombinesBoolCapabilities)
{
  EXPECT_FALSE(detail::combine_capabilities<detail::OperatorCapability::ASYNC_LOADS_REQUESTED>(false));
  EXPECT_TRUE(detail::combine_capabilities<detail::OperatorCapability::ASYNC_LOADS_REQUESTED>(false, true, false));
  EXPECT_TRUE(detail::combine_capabilities<detail::OperatorCapability::SUPPORTS_JIT>(true));
  EXPECT_TRUE(detail::combine_capabilities<detail::OperatorCapability::SUPPORTS_JIT>(true, true, true));
  EXPECT_FALSE(detail::combine_capabilities<detail::OperatorCapability::SUPPORTS_JIT>(true, true, false));
  EXPECT_FALSE(detail::combine_capabilities<detail::OperatorCapability::GLOBAL_KERNEL>(true, true, false));
  EXPECT_TRUE(detail::combine_capabilities<detail::OperatorCapability::PASS_THROUGH_THREADS>(false, false, true));
  EXPECT_FALSE(detail::combine_capabilities<detail::OperatorCapability::UNIT_STRIDE_LAST>(true, true, false));
}

TEST(CapabilitiesTests, CombinesNumericAndStringCapabilities)
{
  EXPECT_EQ(detail::combine_capabilities<detail::OperatorCapability::MAX_EPT_VEC_LOAD>(16), 16);
  EXPECT_EQ(detail::combine_capabilities<detail::OperatorCapability::MAX_EPT_VEC_LOAD>(16, 8, 32), 8);
  EXPECT_EQ(detail::combine_capabilities<detail::OperatorCapability::DYN_SHM_SIZE>(64), 64);
  EXPECT_EQ(detail::combine_capabilities<detail::OperatorCapability::DYN_SHM_SIZE>(64, 128, 32), 128);
  EXPECT_EQ(detail::combine_capabilities<detail::OperatorCapability::JIT_TYPE_QUERY>(
                std::string("self:"), std::string("child0:"), std::string("child1")),
            "self:child0:child1");

  auto self_key = detail::MakeJITCacheKeyForType<PlainScalarLikeOp>("self");
  auto child_key = detail::MakeJITCacheKeyForType<int>("child");
  auto combined_key = detail::combine_capabilities<detail::OperatorCapability::JIT_CACHE_KEY>(self_key, child_key);
  EXPECT_TRUE(combined_key.valid);
  EXPECT_TRUE(combined_key.h1 != self_key.h1 || combined_key.h2 != self_key.h2);
  auto invalid_key = detail::combine_capabilities<detail::OperatorCapability::JIT_CACHE_KEY>(
      detail::MakeInvalidJITCacheKey(), child_key);
  EXPECT_FALSE(invalid_key.valid);
}

TEST(CapabilitiesTests, CombinesRangeCapabilities)
{
  using detail::ElementsPerThread;
  using EptRange = cuda::std::array<ElementsPerThread, 2>;
  using IntRange = cuda::std::array<int, 2>;

  ExpectRange(detail::combine_capabilities<detail::OperatorCapability::ELEMENTS_PER_THREAD>(
                  EptRange{ElementsPerThread::TWO, ElementsPerThread::SIXTEEN}),
              ElementsPerThread::TWO, ElementsPerThread::SIXTEEN);

  ExpectRange(detail::combine_capabilities<detail::OperatorCapability::ELEMENTS_PER_THREAD>(
                  EptRange{ElementsPerThread::TWO, ElementsPerThread::SIXTEEN},
                  EptRange{ElementsPerThread::FOUR, ElementsPerThread::THIRTY_TWO},
                  EptRange{ElementsPerThread::ONE, ElementsPerThread::EIGHT}),
              ElementsPerThread::FOUR, ElementsPerThread::EIGHT);

  ExpectRange(detail::combine_capabilities<detail::OperatorCapability::ELEMENTS_PER_THREAD>(
                  EptRange{ElementsPerThread::ONE, ElementsPerThread::TWO},
                  EptRange{ElementsPerThread::FOUR, ElementsPerThread::EIGHT}),
              ElementsPerThread::INVALID, ElementsPerThread::INVALID);

  ExpectRange(detail::combine_capabilities<detail::OperatorCapability::GROUPS_PER_BLOCK>(
                  IntRange{2, 16}, IntRange{4, 32}, IntRange{1, 8}),
              4, 8);

  ExpectRange(detail::combine_capabilities<detail::OperatorCapability::BLOCK_DIM>(
                  IntRange{128, 1024}, IntRange{256, 512}),
              256, 512);
}

TEST(CapabilitiesTests, GetsAndCombinesMatXOperatorCapabilities)
{
  using detail::ElementsPerThread;

  CapabilityTestOp op0;
  op0.supports_jit = true;
  op0.async_loads = true;
  op0.global_kernel = true;
  op0.max_ept_vec_load = 16;
  op0.dyn_shm_size = 96;
  op0.jit_type = "op0;";
  op0.ept_range = {ElementsPerThread::TWO, ElementsPerThread::SIXTEEN};
  op0.groups_range = {1, 8};

  CapabilityTestOp op1;
  op1.supports_jit = false;
  op1.async_loads = false;
  op1.global_kernel = false;
  op1.max_ept_vec_load = 8;
  op1.dyn_shm_size = 192;
  op1.jit_type = "op1;";
  op1.ept_range = {ElementsPerThread::FOUR, ElementsPerThread::THIRTY_TWO};
  op1.groups_range = {4, 16};

  // The test operators report fixed values, whatever the device.
  detail::EPTQueryInput ept_input{false, detail::DeviceAttributes{}};
  const auto ops = cuda::std::tie(op0, op1);

  EXPECT_TRUE(detail::get_operator_capability<detail::OperatorCapability::ASYNC_LOADS_REQUESTED>(op0));
  EXPECT_FALSE(detail::get_operator_capability<detail::OperatorCapability::SUPPORTS_JIT>(op1));
  EXPECT_FALSE(detail::get_combined_ops_capability<detail::OperatorCapability::SUPPORTS_JIT>(ops));
  EXPECT_TRUE(detail::get_combined_ops_capability<detail::OperatorCapability::ASYNC_LOADS_REQUESTED>(ops));
  EXPECT_FALSE(detail::get_combined_ops_capability<detail::OperatorCapability::GLOBAL_KERNEL>(ops));
  EXPECT_EQ(detail::get_combined_ops_capability<detail::OperatorCapability::MAX_EPT_VEC_LOAD>(ept_input, ops), 8);
  EXPECT_EQ(detail::get_combined_ops_capability<detail::OperatorCapability::DYN_SHM_SIZE>(ops), 192);
  EXPECT_EQ(detail::get_combined_ops_capability<detail::OperatorCapability::JIT_TYPE_QUERY>(ops), "op0;op1;");
  ExpectRange(detail::get_combined_ops_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(ept_input, ops),
              ElementsPerThread::FOUR, ElementsPerThread::SIXTEEN);
  ExpectRange(detail::get_combined_ops_capability<detail::OperatorCapability::GROUPS_PER_BLOCK>(ops), 4, 8);
}

TEST(CapabilitiesTests, CapabilityParamsExposeCompileTimeDefaults)
{
  using Params = detail::CapabilityParams<detail::ElementsPerThread::FOUR, true, true>;

  static_assert(detail::is_scoped_enum_v<detail::ElementsPerThread>);
  static_assert(!detail::is_scoped_enum_v<int>);
  static_assert(detail::DefaultCapabilities::ept == detail::ElementsPerThread::ONE);
  static_assert(!detail::DefaultCapabilities::jit);
  static_assert(!detail::DefaultCapabilities::unit_stride_last);
  static_assert(Params::ept == detail::ElementsPerThread::FOUR);
  static_assert(Params::jit);
  static_assert(Params::unit_stride_last);
  static_assert(Params::osize == 0);
  static_assert(Params::block_size == 0);

  EXPECT_EQ(Params::ept, detail::ElementsPerThread::FOUR);
  EXPECT_TRUE(Params::jit);
  EXPECT_TRUE(Params::unit_stride_last);
}

TEST(CapabilitiesTests, CudaTensorEPTChecksEveryRowAlignment)
{
  using detail::ElementsPerThread;
  const auto check = [&]<typename T>() {
    alignas(512) static T data[4096]{};
    for (int cc : {9, 10}) {
      detail::DeviceAttributes attrs{};
      attrs.cc_major = cc;
      const detail::EPTQueryInput query{false, attrs};
      const int max_width = query.max_vec_width_bytes / static_cast<int>(sizeof(T));
      const auto expect_width = [&](const auto &view, int limit) {
        ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(view, query),
                    ElementsPerThread::ONE, static_cast<ElementsPerThread>(std::min(max_width, limit)));
      };
      // The radar staging copy: the row and channel pitches preserve alignment.
      expect_width(make_tensor<T>(data + 16, {64, 2048, 4080}, {8388608, 4096, 1}), 32);
      expect_width(make_tensor<T>(data, {2, 3, 64}, {512, 96, 1}), 32);
      expect_width(make_tensor<T>(data, {2, 3, 64}, {513, 96, 1}), 1);
      expect_width(make_tensor<T>(data, {2, 3, 64}, {514, 96, 1}), 2);
      expect_width(make_tensor<T>(data, {2, 3, 64}, {512, 65, 1}), 1);
      expect_width(make_tensor<T>(data, {1, 3, 64}, {513, 96, 1}), 32);
      expect_width(make_tensor<T>(data, {2, 3, 64}, {0, 96, 1}), 32);
      expect_width(make_tensor<T>(data + 1, {2, 3, 64}, {512, 96, 1}), 1);
      expect_width(make_tensor<T>(data, {2, 3, 66}, {512, 96, 1}), 2);
      expect_width(make_tensor<T>(data, {2, 3, 64}, {1024, 192, 2}), 1);
      expect_width(make_tensor<T>(data, {2, 2, 3, 64}, {1024, 512, 96, 1}), 32);
      expect_width(make_tensor<T>(data, {2, 2, 3, 64}, {1024, 513, 96, 1}), 1);
      expect_width(make_tensor<T>(data + 512, {2, 3, 64}, {-512, 96, 1}), 32);
    }
  };
  check.template operator()<float>();
  check.template operator()<double>();
  check.template operator()<cuda::std::complex<float>>();
  check.template operator()<cuda::std::complex<double>>();
}

namespace {

template <typename T, size_t Rank>
void CheckPitchedCudaAssignment(const cuda::std::array<index_t, Rank> &shape,
                                const cuda::std::array<index_t, Rank> &strides,
                                index_t offset, bool pitched_output)
{
  index_t lower = 0, upper = 0, count = 1;
  for (size_t dim = 0; dim < Rank; ++dim) {
    const index_t extent = (shape[dim] - 1) * strides[dim];
    lower += std::min(index_t{0}, extent);
    upper += std::max(index_t{0}, extent);
    count *= shape[dim];
  }
  constexpr index_t guard = 32;
  const index_t storage_size = std::max(upper - lower + offset + 2 * guard + 1, count + 2 * guard);
  auto source_storage = make_tensor<T>({storage_size});
  auto output_storage = make_tensor<T>({storage_size});
  const T sentinel{-123};
  for (index_t i = 0; i < storage_size; ++i) {
    if constexpr (is_complex_v<T>) {
      using real_type = typename T::value_type;
      source_storage(i) = T{static_cast<real_type>(i % 17), static_cast<real_type>(i % 7)};
    } else {
      source_storage(i) = static_cast<T>(i % 17);
    }
    output_storage(i) = sentinel;
  }
  auto descriptor = DefaultDescriptor<Rank>{cuda::std::array<index_t, Rank>(shape),
                                             cuda::std::array<index_t, Rank>(strides)};
  auto input = make_tensor<T>(source_storage.Data() + guard + offset - lower, descriptor);
  auto output = pitched_output
      ? make_tensor<T>(output_storage.Data() + guard + offset - lower, descriptor)
      : make_tensor<T>(output_storage.Data() + guard, shape);
  (output = input + input).run(cudaExecutor{});
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  std::vector<bool> written(static_cast<size_t>(storage_size), false);
  for (index_t flat = 0; flat < count; ++flat) {
    cuda::std::array<index_t, Rank> indices{};
    index_t remaining = flat;
    for (int dim = static_cast<int>(Rank) - 1; dim >= 0; --dim) {
      indices[dim] = remaining % shape[dim];
      remaining /= shape[dim];
    }
    EXPECT_EQ(output(indices), input(indices) + input(indices));
    auto position = output.Data() - output_storage.Data();
    for (size_t dim = 0; dim < Rank; ++dim) position += indices[dim] * output.Stride(static_cast<uint32_t>(dim));
    written[static_cast<size_t>(position)] = true;
  }
  for (index_t i = 0; i < storage_size; ++i) {
    if (!written[static_cast<size_t>(i)]) EXPECT_EQ(output_storage(i), sentinel);
  }
}

} // namespace

TEST(CapabilitiesTests, CudaPitchedAssignmentsPreserveValuesAndPadding)
{
  const auto check = [&]<typename T>() {
    for (bool pitched_output : {false, true}) {
      for (index_t offset : {0, 1, 2, 4}) {
        SCOPED_TRACE(::testing::Message() << "offset=" << offset << " pitched_output=" << pitched_output);
        CheckPitchedCudaAssignment<T>(cuda::std::array<index_t, 1>{68}, {1}, offset, pitched_output);
        CheckPitchedCudaAssignment<T>(cuda::std::array<index_t, 2>{3, 68}, {96, 1}, offset, pitched_output);
        CheckPitchedCudaAssignment<T>(cuda::std::array<index_t, 3>{2, 3, 68}, {512, 96, 1}, offset, pitched_output);
        CheckPitchedCudaAssignment<T>(cuda::std::array<index_t, 4>{2, 2, 3, 68}, {1024, 512, 96, 1}, offset, pitched_output);
      }
      CheckPitchedCudaAssignment<T>(cuda::std::array<index_t, 2>{3, 66}, {96, 1}, 0, pitched_output);
      CheckPitchedCudaAssignment<T>(cuda::std::array<index_t, 2>{3, 67}, {96, 1}, 0, pitched_output);
      CheckPitchedCudaAssignment<T>(cuda::std::array<index_t, 2>{3, 64}, {65, 1}, 0, pitched_output);
      CheckPitchedCudaAssignment<T>(cuda::std::array<index_t, 2>{3, 64}, {66, 1}, 0, pitched_output);
      CheckPitchedCudaAssignment<T>(cuda::std::array<index_t, 3>{2, 3, 68}, {513, 96, 1}, 0, pitched_output);
      CheckPitchedCudaAssignment<T>(cuda::std::array<index_t, 3>{2, 3, 68}, {-512, 96, 1}, 0, pitched_output);
      CheckPitchedCudaAssignment<T>(cuda::std::array<index_t, 2>{3, 64}, {192, 2}, 0, pitched_output);
    }
    // Zero-stride batch dimensions are valid for broadcast inputs.
    CheckPitchedCudaAssignment<T>(cuda::std::array<index_t, 3>{2, 3, 64}, {0, 96, 1}, 0, false);
  };
  check.template operator()<float>();
  check.template operator()<double>();
  check.template operator()<cuda::std::complex<float>>();
  check.template operator()<cuda::std::complex<double>>();
}


TEST(CapabilitiesTests, FinalDimensionBroadcastSeparatesReadAndWriteCapabilities)
{
  using detail::ElementsPerThread;
  alignas(512) float data[4096]{};
  for (int cc : {9, 10}) {
    detail::DeviceAttributes attrs{};
    attrs.cc_major = cc;
    for (bool jit : {false, true}) {
      const detail::EPTQueryInput query{jit, attrs};
      const auto width = static_cast<ElementsPerThread>(jit ? 32 : query.max_vec_width_bytes / sizeof(float));
      // Each row holds a single scalar; neither base nor row pitch is vector-aligned.
      auto weights = make_tensor<float>(data + 1, {2, 3, 64}, {3, 1, 0});
      auto output = make_tensor<float>(data + 32, {2, 3, 64});
      ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(weights, query),
                  ElementsPerThread::ONE, width);
      auto load = (output = weights);
      ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(load, query),
                  ElementsPerThread::ONE, width);
      auto store = (weights = output);
      ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(store, query),
                  ElementsPerThread::ONE, ElementsPerThread::ONE);
      EXPECT_FALSE(detail::get_operator_capability<detail::OperatorCapability::UNIT_STRIDE_LAST>(weights));
    }
  }
}

namespace {

template <typename T, typename W, size_t Rank, typename Executor>
void CheckFinalDimensionBroadcast(const cuda::std::array<index_t, Rank> &shape,
                                  const cuda::std::array<index_t, Rank> &weight_strides,
                                  index_t output_offset, const Executor &exec)
{
  index_t low = 0, high = 0, count = 1;
  for (size_t d = 0; d < Rank; ++d) {
    const index_t extent = (shape[d] - 1) * weight_strides[d];
    low += std::min(index_t{0}, extent);
    high += std::max(index_t{0}, extent);
    count *= shape[d];
  }
  // Leave only one scalar at the allocation's end: a vector read of the last
  // broadcast value must fail memcheck, even if its neighboring values happen to match.
  auto storage = make_tensor<W>({high - low + 2});
  for (index_t i = 0; i < storage.Size(0); ++i) {
    if constexpr (is_complex_v<W>) {
      using R = typename W::value_type;
      storage(i) = W{static_cast<R>(i % 5 + 1), static_cast<R>(i % 3)};
    } else {
      storage(i) = static_cast<W>(i % 5 + 1);
    }
  }
  auto weights = make_tensor<W>(storage.Data() + 1 - low,
      DefaultDescriptor<Rank>{cuda::std::array<index_t, Rank>(shape),
                              cuda::std::array<index_t, Rank>(weight_strides)});
  auto input = make_tensor<T>(shape);
  for (index_t i = 0; i < count; ++i) {
    if constexpr (is_complex_v<T>) {
      using R = typename T::value_type;
      input.Data()[i] = T{static_cast<R>(i % 7), static_cast<R>(i % 11)};
    } else {
      input.Data()[i] = static_cast<T>(i % 7);
    }
  }
  cuda::std::array<index_t, Rank> strides{};
  strides[Rank - 1] = 1;
  for (int d = static_cast<int>(Rank) - 2; d >= 0; --d) {
    strides[d] = strides[d + 1] * shape[d + 1] + 32;
  }
  index_t extent = 1;
  for (size_t d = 0; d < Rank; ++d) extent += (shape[d] - 1) * strides[d];
  constexpr index_t guard = 32;
  auto output_storage = make_tensor<T>({extent + 2 * guard + output_offset});
  auto output = make_tensor<T>(output_storage.Data() + guard + output_offset,
      DefaultDescriptor<Rank>{cuda::std::array<index_t, Rank>(shape),
                              cuda::std::array<index_t, Rank>(strides)});
  const T sentinel{-123};
  for (int mode : {0, 1, 2, 3}) {
    SCOPED_TRACE(::testing::Message() << "mode=" << mode);
    const bool copy_only = mode == 1 || mode == 2;
    for (index_t i = 0; i < output_storage.Size(0); ++i) output_storage(i) = sentinel;
    if (mode == 2) {
      (output = self(weights)).run(exec);
    } else if (mode == 3) {
      (output = input * self(self(weights))).run(exec);
    } else if (copy_only) {
      (output = weights).run(exec);
    } else {
      (output = input * weights).run(exec);
    }
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<bool> written(static_cast<size_t>(output_storage.Size(0)), false);
    for (index_t flat = 0; flat < count; ++flat) {
      cuda::std::array<index_t, Rank> idx{};
      index_t n = flat;
      for (int d = static_cast<int>(Rank) - 1; d >= 0; --d) {
        idx[d] = n % shape[d];
        n /= shape[d];
      }
      const T expected = copy_only ? T{weights(idx)} : input(idx) * weights(idx);
      EXPECT_EQ(output(idx), expected);
      index_t position = guard + output_offset;
      for (size_t d = 0; d < Rank; ++d) position += idx[d] * strides[d];
      written[static_cast<size_t>(position)] = true;
    }
    for (index_t i = 0; i < output_storage.Size(0); ++i) {
      if (!written[static_cast<size_t>(i)]) EXPECT_EQ(output_storage(i), sentinel);
    }
  }
}

} // namespace

TEST(CapabilitiesTests, CudaFinalDimensionBroadcastPreservesValuesAndPadding)
{
  const auto check = [&]<typename T, typename W>() {
    const cudaExecutor exec{};
    CheckFinalDimensionBroadcast<T, W>(cuda::std::array<index_t, 1>{64}, {0}, 0, exec);
    CheckFinalDimensionBroadcast<T, W>(cuda::std::array<index_t, 2>{3, 64}, {1, 0}, 0, exec);
    CheckFinalDimensionBroadcast<T, W>(cuda::std::array<index_t, 3>{2, 3, 64}, {0, 1, 0}, 0, exec);
    CheckFinalDimensionBroadcast<T, W>(cuda::std::array<index_t, 4>{2, 2, 3, 64}, {0, 3, 1, 0}, 0, exec);
    CheckFinalDimensionBroadcast<T, W>(cuda::std::array<index_t, 3>{2, 3, 64}, {3, -1, 0}, 0, exec);
    CheckFinalDimensionBroadcast<T, W>(cuda::std::array<index_t, 3>{2, 3, 64}, {0, 1, 0}, 1, exec);
    for (index_t length : {66, 67, 68}) {
      CheckFinalDimensionBroadcast<T, W>(cuda::std::array<index_t, 3>{2, 3, length}, {0, 1, 0}, 0, exec);
    }
  };
  check.template operator()<float, float>();
  check.template operator()<double, double>();
  check.template operator()<cuda::std::complex<float>, float>();
  check.template operator()<cuda::std::complex<double>, double>();
  check.template operator()<cuda::std::complex<float>, cuda::std::complex<float>>();
}

TEST(CapabilitiesTests, JitFinalDimensionBroadcastPreservesValuesAndPadding)
{
#ifndef MATX_EN_JIT
  GTEST_SKIP() << "MATX_EN_JIT required for runtime-compiled broadcast coverage";
#else
  const CUDAJITExecutor exec{};
  CheckFinalDimensionBroadcast<float, float>(cuda::std::array<index_t, 1>{64}, {0}, 0, exec);
  CheckFinalDimensionBroadcast<cuda::std::complex<float>, float>(
      cuda::std::array<index_t, 3>{2, 3, 64}, {0, 1, 0}, 0, exec);
  CheckFinalDimensionBroadcast<float, float>(cuda::std::array<index_t, 3>{2, 3, 67}, {0, 1, 0}, 0, exec);
#endif
}

TEST(CapabilitiesTests, LargeBroadcastElementsKeepScalarCapabilities)
{
  using detail::ElementsPerThread;
  double3 data[65]{};
  auto weights = make_tensor<double3>(data, {64}, {0});
  auto output = make_tensor<double3>(data + 1, {64});
  for (int cc : {9, 10}) {
    detail::DeviceAttributes attrs{};
    attrs.cc_major = cc;
    for (bool jit : {false, true}) {
      const detail::EPTQueryInput query{jit, attrs};
      ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(weights, query),
                  ElementsPerThread::ONE, ElementsPerThread::ONE);
      auto copy = (output = weights);
      ExpectRange(detail::get_operator_capability<detail::OperatorCapability::ELEMENTS_PER_THREAD>(copy, query),
                  ElementsPerThread::ONE, ElementsPerThread::ONE);
    }
  }
}

TEST(CapabilitiesTests, CudaLargeFinalDimensionBroadcastCopiesValues)
{
  // The source ends at the allocation boundary to catch accidental vector loads.
  auto storage = make_tensor<double3>({1});
  storage(0) = double3{1.0, 2.0, 3.0};
  auto weights = make_tensor<double3>(storage.Data(), {64}, {0});
  auto output = make_tensor<double3>({64});
  (output = self(weights)).run(cudaExecutor{});
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (index_t i = 0; i < output.Size(0); ++i) {
    EXPECT_EQ(output(i).x, 1.0);
    EXPECT_EQ(output(i).y, 2.0);
    EXPECT_EQ(output(i).z, 3.0);
  }
}
