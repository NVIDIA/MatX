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

#pragma once

#include <type_traits>
#include <string>
#include <unordered_map>
#include "matx/core/error.h"
#include "matx/core/type_utils.h"
#include "matx/core/tensor_utils.h"
#include "matx/core/capabilities.h"
#include "matx/core/operator_utils.h"

#ifndef MATX_CHECK_NARROWING_CONVERSIONS
#define MATX_CHECK_NARROWING_CONVERSIONS 0
#endif

namespace matx {
template <typename T, int RANK, typename Desc> class tensor_t; ///< Tensor detail type
template <typename T> class BaseOp; ///< Base operator type

namespace detail {

template <typename T, int RANK, typename Desc, typename Data> class tensor_impl_t; ///< Tensor implementation type

#if MATX_CHECK_NARROWING_CONVERSIONS
// Brace initialization rejects arithmetic narrowing, giving set() a shorter
// diagnostic than a kernel instantiation.
template <typename From, typename To>
struct set_assignment_conversion_may_narrow {
private:
  using from_type = remove_cvref_t<From>;
  using to_type = remove_cvref_t<To>;

  template <typename F, typename U>
  static constexpr bool compute()
  {
    if constexpr (cuda::std::is_void_v<F> || cuda::std::is_void_v<U> || cuda::std::is_same_v<F, U>) {
      return false;
    }
    else if constexpr (is_vector_v<F>) {
      return set_assignment_conversion_may_narrow<typename F::value_type, U>::value;
    }
    else if constexpr (is_vector_v<U>) {
      return set_assignment_conversion_may_narrow<F, typename U::value_type>::value;
    }
    else if constexpr (is_complex_v<F> && is_complex_v<U>) {
      return set_assignment_conversion_may_narrow<typename F::value_type, typename U::value_type>::value;
    }
    else if constexpr (!is_complex_v<F> && is_complex_v<U>) {
      return set_assignment_conversion_may_narrow<F, typename U::value_type>::value;
    }
    else if constexpr (is_complex_v<F> && !is_complex_v<U>) {
      return false;
    }
    else if constexpr (!cuda::std::is_assignable_v<U &, F>) {
      return false;
    }
    else {
      // List initialization will reject narrowing conversions, so we can check if the conversion is narrowing by
      // testing if F can be list-initialized into U. We also check that the types are not the same, as some
      // types (e.g. half) have non-narrowing implicit conversions to the same type that are not accepted by list initialization.
      return !requires(F from) { U{from}; };
    }
  }

public:
  static constexpr bool value = compute<from_type, to_type>();
};

template <typename From, typename To>
inline constexpr bool set_assignment_conversion_may_narrow_v =
  set_assignment_conversion_may_narrow<From, To>::value;

#endif


/**
 * Assignment from one operator/View into a View
 *
 * The set function is used in lieu of the assignment operator to avoid
 * ambiguity in certain scenarios. It can be used in the same scenarios
 * as the assignment operator.
 *
 * @tparam T
 *   Operator to use as output
 * @tparam Op
 *   Operator to use as input
 **/
template <typename T, typename Op>
class set : public BaseOp<set<T, Op>> {
private:
  mutable typename detail::base_type_t<T> out_;
  mutable typename detail::base_type_t<Op> op_;

#if MATX_CHECK_NARROWING_CONVERSIONS
  template <typename RhsValueType>
  static __MATX_INLINE__ constexpr __MATX_HOST__ __MATX_DEVICE__ void CheckNarrowingAssignment()
  {
    using lhs_value_type = remove_cvref_t<typename T::value_type>;
    using rhs_value_type = remove_cvref_t<RhsValueType>;
    static_assert(
      !set_assignment_conversion_may_narrow_v<rhs_value_type, lhs_value_type>,
      "MatX assignment may require a narrowing implicit conversion. Cast the RHS or use a typed generator, "
      "for example tensor = T{value}, ones<T>(), zeros<T>(), or as_type<T>(op).");
  }
#endif

public:
  // Type specifier for reflection on class
  using value_type = typename T::value_type;
  using tensor_type = T;
  using op_type = Op;
  using matx_setop = bool;

  // Propagate dynamic tensor marker through expression tree
  using dynamic_tensor_expr = cuda::std::bool_constant<
    is_dynamic_tensor_v<T> || is_dynamic_tensor_v<Op> ||
    is_dynamic_rank_op_v<T> || is_dynamic_rank_op_v<Op>>;

  template <typename Candidate>
  static __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ constexpr bool ContainsBlockReduction()
  {
    if constexpr (requires { typename Candidate::matx_jit_contains_block_reduction; }) {
      return Candidate::matx_jit_contains_block_reduction::value;
    }
    else {
      return requires { typename Candidate::matx_jit_block_reduction; };
    }
  }

  using matx_jit_contains_block_reduction =
      cuda::std::bool_constant<ContainsBlockReduction<Op>()>;

  __MATX_INLINE__ const std::string str() const {
    return get_type_str(out_) + "=" + get_type_str(op_);
  }

  auto &get_lhs() {
    return out_;
  }

  auto &get_rhs() {
    return op_;
  }

  /**
   * Constructor to assign an operator to a view
   *
   * @param out
   *   Output destination view
   *
   * @param op
   *   Input operator
   */
  inline set(T &out, const Op &op) : out_(out), op_(op)
  {
    MATX_LOG_TRACE("{} constructor: rank={}", str(), T::Rank());
    static_assert(is_matx_op_lvalue<T>() == true, "Invalid operator on LHS of set/operator=");
    static_assert(!is_matx_transform_op<T>(), "Cannot use transform operator on LHS of assignment");

    detail::get_operator_capability<detail::OperatorCapability::VALID_USAGE>(op_);

    // set() is a placeholder when using mtie() for multiple return types, so we don't need to check compatible
    // sizes
    if constexpr (!is_mtie<T>()) {
      MATX_ASSERT_COMPATIBLE_OP_SIZES(op);
    }
  }


  // Workaround for nvcc bug. It won't allow the dual if constexpr branch workaround inside of lambda
  // functions, so we have to make a separate one.
  template <typename CapType, typename... Ts>
  __MATX_DEVICE__ __MATX_HOST__ inline auto _internal_mapply(Ts&&... args) const noexcept {
    if constexpr (is_planar_complex_v<typename T::value_type>) {
      const auto r = detail::get_value<detail::DefaultCapabilities>(
          static_cast<const decltype(op_)&>(op_), args...);
#if MATX_CHECK_NARROWING_CONVERSIONS
      CheckNarrowingAssignment<decltype(r)>();
#endif
      out_.template operator()<detail::DefaultCapabilities>(args...) = r;
      return r;
    }
    else {
      const auto r = detail::get_value<CapType>(static_cast<const decltype(op_)&>(op_), args...);
#if MATX_CHECK_NARROWING_CONVERSIONS
      CheckNarrowingAssignment<decltype(r)>();
#endif
      out_.template operator()<CapType>(args...) = r;
      return r;
    }
  }

  template <typename CapType, typename ShapeType>
  __MATX_DEVICE__ __MATX_HOST__ inline decltype(auto) operator()(cuda::std::array<ShapeType, T::Rank()> idx) const noexcept
  {
    auto res = cuda::std::apply([&](auto &&...args)  {
        return _internal_mapply<CapType>(args...);
      }, idx
    );

    return res;
  }

  template <typename CapType, typename... Is>
  __MATX_DEVICE__ __MATX_HOST__ inline decltype(auto) operator()(Is... indices) const noexcept
  {
    if constexpr (is_planar_complex_v<typename T::value_type>) {
      const auto in_val = detail::get_value<detail::DefaultCapabilities>(
          static_cast<const decltype(op_)&>(op_), indices...);
#if MATX_CHECK_NARROWING_CONVERSIONS
      CheckNarrowingAssignment<decltype(in_val)>();
#endif
      out_.template operator()<detail::DefaultCapabilities>(indices...) = in_val;
      return in_val;
    }
    else {
      using ScalarCap = CapabilityParams<ElementsPerThread::ONE, CapType::jit>;
      const auto in_val = detail::get_value<CapType>(static_cast<const decltype(op_)&>(op_), indices...);
      using out_type = decltype(out_.template operator()<CapType>(indices...));

#if MATX_CHECK_NARROWING_CONVERSIONS
      CheckNarrowingAssignment<decltype(in_val)>();
#endif

      if constexpr (ContainsBlockReduction<Op>() && CapType::jit) {
#if defined(__CUDA_ARCH__)
        if (threadIdx.x == 0) {
#endif
          out_.template operator()<ScalarCap>(indices...) = in_val;
#if defined(__CUDA_ARCH__)
        }
#endif
      }
      else if constexpr (!is_vector_v<decltype(in_val)> && is_vector_v<out_type>) {
        Vector<remove_cvref_t<decltype(in_val)>, static_cast<size_t>(CapType::ept)> vec{in_val};
        out_.template operator()<CapType>(indices...) = vec;
      }
      else {
        out_.template operator()<CapType>(indices...) = in_val;
      }
      return in_val;
    }
  }

#ifdef MATX_EN_JIT
  struct JIT_Storage {
    mutable typename detail::inner_storage_or_self_t<detail::base_type_t<T>> out_;
    mutable typename detail::inner_storage_or_self_t<detail::base_type_t<Op>> op_;
  };

  JIT_Storage ToJITStorage() const {
    return JIT_Storage{detail::to_jit_storage(out_), detail::to_jit_storage(op_)};
  }

  __MATX_INLINE__ std::string get_jit_class_name() const {
    // The rank is compiled into the generated code, so assignments of different ranks need distinct names
    return std::format("JITSetOp_r{}", jit_rank());
  }

  __MATX_INLINE__ auto get_jit_op_str() const {
    const std::string func_name = get_jit_class_name();
    const int actual_rank = jit_rank();
    return cuda::std::make_tuple(
       func_name,
       std::string("template <typename T, typename Op> struct " + func_name + "  {\n") +
           "  using value_type = typename T::value_type;\n" +
           "  using matxop = bool;\n" +
          "   template <typename Candidate>\n" +
          "   static __MATX_INLINE__ constexpr bool ContainsBlockReduction()\n" +
          "   {\n" +
          "     if constexpr (requires { typename Candidate::matx_jit_contains_block_reduction; }) {\n" +
          "       return Candidate::matx_jit_contains_block_reduction::value;\n" +
          "     }\n" +
          "     else {\n" +
          "       return requires { typename Candidate::matx_jit_block_reduction; };\n" +
          "     }\n" +
          "   }\n" +
          "   using matx_jit_contains_block_reduction = cuda::std::bool_constant<ContainsBlockReduction<Op>()>;\n" +
          "   mutable typename detail::inner_storage_or_self_t<detail::base_type_t<T>> out_;\n" +
          "   mutable typename detail::inner_storage_or_self_t<detail::base_type_t<Op>> op_;\n" +
           "  template <typename CapType, typename... Is>\n" +
           "  __MATX_INLINE__ __MATX_DEVICE__  auto operator()(Is... indices) const -> \n" +
                "remove_cvref_t<decltype(detail::get_value<CapType>(op_, indices...))>\n" +
          "  {\n" +
          "    using in_val_type = remove_cvref_t<decltype(detail::get_value<CapType>(op_, indices...))>;\n" +
          "    if constexpr (requires { typename Op::matx_jit_block_reduction; }) {\n" +
          "      return op_.template Store<CapType>(out_, indices...);\n" +
          "    }\n" +
          "    bool valid = true;\n" +
          "    if constexpr (Rank() > 0) {\n" +
          "      index_t idx_arr[] = { static_cast<index_t>(indices)... };\n" +
          "      MATX_LOOP_UNROLL\n" +
          "      for (int dim = 0; dim < Rank(); dim++) {\n" +
          "        valid = valid && idx_arr[dim] < out_.Size(dim);\n" +
          "      }\n" +
          "    }\n" +
          "    if (!valid) {\n" +
          "      if constexpr (!CapType::pass_through_threads) {\n" +
          "        if constexpr (is_vector_v<in_val_type>) {\n" +
          "          using scalar_type = typename in_val_type::value_type;\n" +
          "          return in_val_type{scalar_type{}};\n" +
          "        }\n" +
          "        else {\n" +
          "          return in_val_type{};\n" +
          "        }\n" +
          "      }\n" +
          "    }\n" +
          "    auto in_val = detail::get_value<CapType>(static_cast<const decltype(op_)&>(op_), indices...);\n" +
          "    using out_type = decltype(out_.template operator()<CapType>(indices...));\n" +
          "    if (!valid) {\n" +
          "      return in_val;\n" +
          "    }\n" +
          "    else if constexpr (ContainsBlockReduction<Op>()) {\n" +
          "      using ScalarCap = CapabilityParams<ElementsPerThread::ONE, CapType::jit>;\n" +
          "      if (threadIdx.x == 0) {\n" +
          "        out_.template operator()<ScalarCap>(indices...) = in_val;\n" +
          "      }\n" +
          "    }\n" +
          "    else if constexpr (!is_vector_v<in_val_type> && is_vector_v<out_type>) {\n" +
          "      Vector<remove_cvref_t<in_val_type>, static_cast<size_t>(CapType::ept)> vec{in_val};\n" +
          "      out_.template operator()<CapType>(indices...) = vec;\n" +
          "    }\n" +
          "    else {\n" +
          "      out_.template operator()<CapType>(indices...) = in_val;\n" +
          "    }\n" +
          "    return in_val;\n" +
          "  }\n" +
           "  static __MATX_INLINE__ constexpr __MATX_DEVICE__ int32_t Rank()\n" +
           "  {\n" +
           "    return " + std::to_string(actual_rank) + ";\n" +
           "  }\n" +
           "  constexpr __MATX_INLINE__  __MATX_DEVICE__ index_t Size(int dim) const\n" +
           "  {\n" +
           "     if constexpr (" + std::to_string(actual_rank) + " == 0) {\n" +
           "       return 1;\n" +
           "     }\n" +
           "     else {\n" +
           "       return out_.Size(dim);\n" +
           "     }\n" +
           "   }\n" +
           "};\n"
    );
  }
#endif


  template <typename... Is>
  __MATX_DEVICE__ __MATX_HOST__ inline decltype(auto) operator()(Is... indices) const noexcept
  {
    return (*this).template operator()<DefaultCapabilities>(indices...);
  }

  template <typename ShapeType, typename Executor>
  __MATX_INLINE__ void PreRun(ShapeType &&shape, Executor &&ex) const noexcept
  {
    if constexpr (is_matx_op<T>()) {
      out_.PreRun(std::forward<ShapeType>(shape), std::forward<Executor>(ex));
    }
    if constexpr (is_matx_op<Op>()) {
      op_.PreRun(std::forward<ShapeType>(shape), std::forward<Executor>(ex));
    }
  }

  template <typename ShapeType, typename Executor>
  __MATX_INLINE__ void PostRun(ShapeType &&shape, Executor &&ex) const noexcept
  {
    if constexpr (is_matx_op<T>()) {
      out_.PostRun(std::forward<ShapeType>(shape), std::forward<Executor>(ex));
    }
    if constexpr (is_matx_op<Op>()) {
      op_.PostRun(std::forward<ShapeType>(shape), std::forward<Executor>(ex));
    }
  }

  template <detail::OperatorCapability Cap, typename InType>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability([[maybe_unused]] InType& in) const {
    if constexpr (Cap == OperatorCapability::JIT_TYPE_QUERY) {
#ifdef MATX_EN_JIT
      // No need to use combine_capabilities here since we're just returning a string.
      const auto lhs_jit_name = detail::get_operator_capability<Cap>(out_, in);
      const auto rhs_jit_name = detail::get_operator_capability<Cap>(op_, in);
      return get_jit_class_name() + "<" + lhs_jit_name + "," + rhs_jit_name + ">";
#else
      return "";
#endif
    }
    else if constexpr (Cap == OperatorCapability::JIT_CACHE_KEY) {
#ifdef MATX_EN_JIT
      auto key = detail::MakeJITCacheKeyForType<set<T, Op>>("JITSetOp");
      const int actual_rank = jit_rank();
      detail::HashJITCacheValue(key, actual_rank);
      for (int i = 0; i < actual_rank; ++i) {
        detail::HashJITCacheValue(key, Size(i));
      }
      return combine_capabilities<Cap>(key,
                                       detail::get_operator_capability<Cap>(out_, in),
                                       detail::get_operator_capability<Cap>(op_, in));
#else
      return detail::MakeInvalidJITCacheKey();
#endif
    }
    else if constexpr (Cap == OperatorCapability::SUPPORTS_JIT) {
#ifdef MATX_EN_JIT
            return combine_capabilities<Cap>(true, detail::get_operator_capability<Cap>(op_, in), detail::get_operator_capability<Cap>(out_, in));
#else
            return false;
#endif
          }
          else if constexpr (Cap == OperatorCapability::JIT_CLASS_QUERY) {
#ifdef MATX_EN_JIT
      detail::register_jit_class(in, *this);

      // Also handle child operators
      detail::get_operator_capability<Cap>(out_, in);
      detail::get_operator_capability<Cap>(op_, in);

      // Always return true for now
      return true;
#else
      return false;
#endif
        }
        else if constexpr (Cap == OperatorCapability::ELEMENTS_PER_THREAD) {
          if constexpr (is_tensor_view_v<T> && T::Rank() > 0) {
            // Broadcast input loads may vectorize, but a vector store to a
            // zero-stride destination would overwrite unrelated elements.
            if (out_.Stride(T::Rank() - 1) == 0) {
              return cuda::std::array<ElementsPerThread, 2>{ElementsPerThread::ONE,
                                                          ElementsPerThread::ONE};
            }
          }
          if constexpr (ContainsBlockReduction<Op>()) {
            if constexpr (cuda::std::is_same_v<remove_cvref_t<InType>, EPTQueryInput>) {
              if (!in.jit) {
                return cuda::std::array<ElementsPerThread, 2>{ElementsPerThread::ONE,
                                                              ElementsPerThread::ONE};
              }
            }
            return detail::get_operator_capability<Cap>(op_, in);
          }
          // Only force scalar EPT for planar-complex outputs. Non-planar SetOp
          // should retain normal vectorization negotiation with operands.
          const auto my_cap = is_planar_complex_v<typename T::value_type>
          ? cuda::std::array<ElementsPerThread, 2>{ElementsPerThread::ONE,
                                                   ElementsPerThread::ONE}
          : capability_attributes<Cap>::default_value;
          return combine_capabilities<Cap>(
              my_cap, detail::get_operator_capability<Cap>(out_, in),
              detail::get_operator_capability<Cap>(op_, in));
        }
        else if constexpr (Cap == OperatorCapability::MAX_EPT_VEC_LOAD) {
          if constexpr (ContainsBlockReduction<Op>()) {
            return detail::get_operator_capability<Cap>(op_, in);
          }
          auto self_has_cap = capability_attributes<Cap>::default_value;
          return combine_capabilities<Cap>(
              self_has_cap, detail::get_operator_capability<Cap>(out_, in),
              detail::get_operator_capability<Cap>(op_, in));
        }
        else {
          auto self_has_cap = capability_attributes<Cap>::default_value;

      return combine_capabilities<Cap>(self_has_cap,
                                      detail::get_operator_capability<Cap>(out_, in),
                                      detail::get_operator_capability<Cap>(op_, in));
    }
  }

  // Used as a shortcut where the RHS is an executor and LHS is a tensor. In this case we
  // want to avoid the RHS from allocating any temporary output memory, so we call
  // InnerPreRun on it to call any nested PreRun calls, then output directly into the LHS
  // tensor. InnerPostRun cleans up the same nested operators.
  template <typename ShapeType, typename Executor>
  void TransformExec(ShapeType &&shape, Executor &&ex) const {
    constexpr bool has_inner_post_run = requires {
      op_.InnerPostRun(std::forward<ShapeType>(shape), std::forward<Executor>(ex));
    };
    static_assert(has_inner_post_run,
                  "A transform assigned directly to a tensor must define InnerPostRun() to clean up the "
                  "inputs prepared by InnerPreRun(). See the Transform Operators section of the MatX "
                  "developer guide: https://nvidia.github.io/MatX/developer_guide/transforms.html");
    op_.InnerPreRun(std::forward<ShapeType>(shape), std::forward<Executor>(ex));
    op_.Exec(cuda::std::make_tuple(out_), std::forward<Executor>(ex));
    // Guarded so a missing InnerPostRun reports only the static_assert above.
    if constexpr (has_inner_post_run) {
      op_.InnerPostRun(std::forward<ShapeType>(shape), std::forward<Executor>(ex));
    }
  }

  static constexpr bool IsTransformSet() {
    if constexpr (is_matx_transform_op<Op>() && is_tensor_view_v<T>) {
      return true;
    }
    else {
      return false;
    }
  }

  /**
   * Get the rank of the operator
   *
   * @return
   *   Rank of the operator
   */
  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() { return T::Rank(); }

  /**
   * Get the rank of the operator along a single dimension
   *
   * @param dim
   *   Dimension to retrieve size
   * @return
   *   Size of dimension
   */
  constexpr __MATX_INLINE__ __MATX_HOST__ __MATX_DEVICE__ auto Size(int dim) const noexcept
  {
    if constexpr (T::Rank() == 0) {
      return 1;
    }
    else {
      return out_.Size(dim);
    }
  }

  __MATX_INLINE__ __MATX_HOST__ int32_t DynRank() const {
    return detail::get_dyn_rank(out_);
  }

  __MATX_INLINE__ __MATX_HOST__ int32_t jit_rank() const {
    if constexpr (is_dynamic_rank_op_v<set<T, Op>>) return DynRank();
    else return Rank();
  }
};


}
}
