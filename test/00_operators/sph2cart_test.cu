#include "operator_test_types.hpp"
#include "matx.h"
#include "test_types.h"
#include "utilities.h"

using namespace matx;
using namespace matx::test;


TYPED_TEST(OperatorTestsFloatNonComplexAllExecs, Sphere2Cart)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  float thresh = 0.01f;
  if constexpr (is_matx_half_v<TestType>) {
    thresh = 0.35f;
  }  

  ExecType exec{}; 

  int n = 5;

  auto xi = range<0>({n},(TestType)1,(TestType)1);
  auto yi = range<0>({n},(TestType)1,(TestType)1);
  auto zi = range<0>({n},(TestType)1,(TestType)1);

  // example-begin cart2sph-test-1
  auto [theta, phi, r] = cart2sph(xi, yi, zi);
  // example-end cart2sph-test-1

  // example-begin sph2cart-test-1
  auto [x, y, z] = sph2cart(theta, phi, r);
  // example-end sph2cart-test-1

  for(int i=0; i<n; i++) {
    ASSERT_NEAR(xi(i), x(i), thresh);
  }

  // Each coordinate depends on a different subset of the inputs.
  auto f = ones<float>({2});
  auto d = ones<double>({2});
  auto [az, el, radius] = cart2sph(f, f, d);
  MatXUtils::CheckElementType<float>(az);
  MatXUtils::CheckElementType<double>(el);
  MatXUtils::CheckElementType<double>(radius);
  auto [dx, dy, dz] = sph2cart(d, 0.0f, 1.0f);
  MatXUtils::CheckElementType<double>(dx);
  MatXUtils::CheckElementType<double>(dy);
  MatXUtils::CheckElementType<float>(dz);

  auto i = ones({1, 2});
  auto radii = make_tensor<double>({2});
  (radii = flatten(cuda::std::get<2>(cart2sph(i, 1, i)))).run(exec);
  exec.sync();
  EXPECT_NEAR(radii(0), cuda::std::sqrt(3.0), 1e-12);

  auto xs = make_tensor<double>({2});
  (xs = dx).run(exec);
  exec.sync();
  EXPECT_NEAR(xs(0), cuda::std::cos(1.0), 1e-12);

  MATX_EXIT_HANDLER();
}