#include "operator_test_types.hpp"
#include "matx.h"
#include "test_types.h"
#include "utilities.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

using namespace matx;
using namespace matx::test;

template <typename TensorType>
class FilterTestsFloatNonComplexNonHalfCUDA : public ::testing::Test {};

TYPED_TEST_SUITE(FilterTestsFloatNonComplexNonHalfCUDA,
                 MatXFloatNonComplexNonHalfTypesCUDAExec);

template <typename TensorType>
class FilterTestsComplexNonHalfCUDA : public ::testing::Test {};

TYPED_TEST_SUITE(FilterTestsComplexNonHalfCUDA, MatXComplexNonHalfTypesCUDAExec);

constexpr index_t kRecursiveChunkSize = 1024 * 8;

// Host reference precision for a test value type
template <typename T>
using RefType = std::conditional_t<is_complex_v<T>, cuda::std::complex<double>, double>;

// Coefficients of type T from real values. Complex T gets a zero imaginary part.
template <typename T, typename... V>
cuda::std::array<T, sizeof...(V)> Taps(V... v)
{
  using S = detail::filter_scalar_t<T>;
  return {static_cast<T>(static_cast<S>(static_cast<double>(v)))...};
}

// Coefficients shared by tests that do not depend on particular values
template <typename T>
auto DefaultRec() { return Taps<T>(0.4, -0.1); }

template <typename T>
auto DefaultNonrec() { return Taps<T>(2.0, 1.0); }

template <typename T>
T MakeSample(index_t i, index_t b, index_t seed)
{
  const double re = static_cast<double>((((i + 11 * b + 5 * seed) % 23) - 11)) / 7.0;
  if constexpr (is_complex_v<T>) {
    using S = typename T::value_type;
    const double im = static_cast<double>((((3 * i + 7 * b + seed) % 17) - 8)) / 5.0;
    return T(static_cast<S>(re), static_cast<S>(im));
  }
  else {
    return static_cast<T>(re);
  }
}

template <typename T>
RefType<T> ToRef(const T &v)
{
  if constexpr (is_complex_v<T>) {
    return RefType<T>(static_cast<double>(v.real()), static_cast<double>(v.imag()));
  }
  else {
    return static_cast<double>(v);
  }
}

// Input and double-precision host reference for one IIR case. seed shifts the
// input pattern so repeated runs see different data.
template <typename TestType>
struct IIRCase {
  tensor_t<TestType, 2> in;
  tensor_t<TestType, 2> out;
  std::vector<RefType<TestType>> expected;
};

template <typename TestType, typename CoefType, size_t NR, size_t NNR>
IIRCase<TestType> MakeIIRCase(index_t batches, index_t num_samples,
                              const cuda::std::array<CoefType, NR> &h_rec,
                              const cuda::std::array<CoefType, NNR> &h_nonrec,
                              index_t seed = 0)
{
  using R = RefType<TestType>;
  IIRCase<TestType> c{make_tensor<TestType>({batches, num_samples}),
                      make_tensor<TestType>({batches, num_samples}),
                      std::vector<R>(static_cast<size_t>(batches * num_samples), R{})};

  for (index_t b = 0; b < batches; b++) {
    for (index_t i = 0; i < num_samples; i++) {
      c.in(b, i) = MakeSample<TestType>(i, b, seed);

      R y{};
      for (index_t nr = 0; nr < static_cast<index_t>(NNR); nr++) {
        if (i >= nr) {
          y += ToRef(h_nonrec[static_cast<size_t>(nr)]) * ToRef(c.in(b, i - nr));
        }
      }
      for (index_t r = 0; r < static_cast<index_t>(NR); r++) {
        if (i >= (r + 1)) {
          y += ToRef(h_rec[static_cast<size_t>(r)]) *
               c.expected[static_cast<size_t>(b * num_samples + i - r - 1)];
        }
      }

      c.expected[static_cast<size_t>(b * num_samples + i)] = y;
    }
  }

  return c;
}

// tol overrides the default tolerance for the data type when it is nonzero.
// With end set, only the samples before it are checked in each batch.
template <typename TestType>
void CheckIIRCase(const IIRCase<TestType> &c, double tol = 0.0, index_t end = -1)
{
  const index_t batches = c.out.Size(0);
  const index_t num_samples = c.out.Size(1);
  if (end < 0) {
    end = num_samples;
  }

  // Relative to the signal magnitude so slowly decaying filters with larger
  // outputs are held to the same precision. In single precision, the slowest
  // filters here (poles at 0.9999 and near-unit-circle resonators) reach about
  // 3e-4, so 1e-3 still catches errors of a fraction of a percent.
  const bool single = std::is_same_v<TestType, float> ||
                      std::is_same_v<TestType, cuda::std::complex<float>>;
  if (tol == 0.0) {
    tol = single ? 1.0e-3 : 1.0e-8;
  }
  for (index_t b = 0; b < batches; b++) {
    for (index_t i = 0; i < end; i++) {
      const auto ref = c.expected[static_cast<size_t>(b * num_samples + i)];
      const double err = cuda::std::abs(ToRef(c.out(b, i)) - ref);
      ASSERT_LE(err, tol * std::max(1.0, static_cast<double>(cuda::std::abs(ref))))
          << "batches=" << batches << " len=" << num_samples << " batch=" << b
          << " sample=" << i << " chunk=" << i / kRecursiveChunkSize;
    }
  }
}

// Runs one IIR case through filter() against a double-precision host reference
template <typename TestType, typename CoefType, size_t NR, size_t NNR>
void RunIIRCase(cudaExecutor &exec, index_t batches, index_t num_samples,
                const cuda::std::array<CoefType, NR> &h_rec,
                const cuda::std::array<CoefType, NNR> &h_nonrec, index_t seed = 0)
{
  auto c = MakeIIRCase<TestType>(batches, num_samples, h_rec, h_nonrec, seed);
  (c.out = filter(c.in, h_rec, h_nonrec)).run(exec);
  exec.sync();
  CheckIIRCase(c);
}

// Compares filter() with scipy.signal.lfilter. The generator returns SciPy's
// (b, a) coefficients without normalizing by a[0], so this also checks the
// mapping h_nonrec = b / a[0] and h_rec = -a[1:] / a[0]. coeff_set selects the
// coefficients in lfilter_operators. NR and NNR must match its a and b sizes.
template <typename TestType, typename CoefType, size_t NR, size_t NNR>
void RunLfilterCase(cudaExecutor &exec, index_t batches, index_t num_samples,
                    index_t coeff_set, double tol = 0.0)
{
  using CoefRef = RefType<CoefType>;
  auto pb = std::make_unique<detail::MatXPybind>();
  pb->template InitAndRunTVGenerator<TestType>(
      "00_transforms", "lfilter_operators", "run", {batches, num_samples, coeff_set});

  auto b = make_tensor<CoefRef>({static_cast<index_t>(NNR)});
  auto a = make_tensor<CoefRef>({static_cast<index_t>(NR + 1)});
  pb->NumpyToTensorView(b, "b", true);
  pb->NumpyToTensorView(a, "a", true);

  cuda::std::array<CoefType, NR> h_rec;
  cuda::std::array<CoefType, NNR> h_nonrec;
  for (size_t k = 0; k < NNR; k++) {
    h_nonrec[k] = static_cast<CoefType>(b(static_cast<index_t>(k)) / a(0));
  }
  for (size_t k = 0; k < NR; k++) {
    h_rec[k] = static_cast<CoefType>(-(a(static_cast<index_t>(k + 1)) / a(0)));
  }

  IIRCase<TestType> c{make_tensor<TestType>({batches, num_samples}),
                      make_tensor<TestType>({batches, num_samples}),
                      std::vector<RefType<TestType>>(static_cast<size_t>(batches * num_samples))};
  auto y = make_tensor<RefType<TestType>>({batches, num_samples});
  pb->NumpyToTensorView(c.in, "x", true);
  pb->NumpyToTensorView(y, "y", true);
  for (index_t bi = 0; bi < batches; bi++) {
    for (index_t i = 0; i < num_samples; i++) {
      c.expected[static_cast<size_t>(bi * num_samples + i)] = y(bi, i);
    }
  }

  (c.out = filter(c.in, h_rec, h_nonrec)).run(exec);
  exec.sync();

  CheckIIRCase(c, tol);
}

// The first samples of each chunk need the previous chunk's last NNR - 1
// inputs. Check a last chunk (or whole signal) shorter than that halo.
template <typename TestType, typename CoefType>
void RunShortChunkCases(cudaExecutor &exec)
{
  const auto h_rec = Taps<CoefType>(0.9);
  const auto h_nonrec3 = Taps<CoefType>(1.0, -0.5, 0.25);
  const auto h_nonrec4 = Taps<CoefType>(1.0, -0.75, 0.5, 0.25);

  for (const index_t len : {index_t{1}, index_t{2}, index_t{3}, kRecursiveChunkSize + 1,
                            kRecursiveChunkSize + 2, 3 * kRecursiveChunkSize + 1}) {
    RunIIRCase<TestType>(exec, 2, len, h_rec, h_nonrec3);
    RunIIRCase<TestType>(exec, 2, len, h_rec, h_nonrec4);
  }
}

// The maximum supported tap counts: 4 recursive and 4 non-recursive. Their
// halo reaches into the previous warp, sub-block and chunk.
template <typename TestType, typename CoefType>
void RunMaxTapsCase(cudaExecutor &exec)
{
  RunIIRCase<TestType>(exec, 2, 5 * kRecursiveChunkSize + 37,
                       Taps<CoefType>(0.5, -0.2, 0.1, -0.05),
                       Taps<CoefType>(1.0, -0.5, 0.25, 0.125));
}

// Without recursive coefficients filter() is conv1d in SAME mode, so the
// outputs must match exactly.
template <typename T, size_t NNR>
void RunFIRvsConv1d(cudaExecutor &exec, index_t len, const cuda::std::array<T, NNR> &h_nonrec)
{
  auto in = make_tensor<T>({2, len});
  auto out = make_tensor<T>({2, len});
  auto ref = make_tensor<T>({2, len});
  auto taps = make_tensor<T>({static_cast<index_t>(NNR)});
  for (index_t b = 0; b < 2; b++) {
    for (index_t i = 0; i < len; i++) {
      in(b, i) = static_cast<T>(((i * 7 + b * 3) % 11) - 5);
    }
  }
  for (size_t k = 0; k < NNR; k++) {
    taps(static_cast<index_t>(k)) = h_nonrec[k];
  }

  (out = filter(in, cuda::std::array<T, 0>{}, h_nonrec)).run(exec);
  (ref = conv1d(in, taps, MATX_C_MODE_SAME)).run(exec);
  exec.sync();

  for (index_t b = 0; b < 2; b++) {
    for (index_t i = 0; i < len; i++) {
      ASSERT_EQ(out(b, i), ref(b, i)) << "taps=" << NNR << " batch=" << b << " sample=" << i;
    }
  }
}

// A stream for one test. Destroying it first frees the workspaces cached for
// it. ClearCaches() does not use the stream, so this only keeps the cache from
// holding entries for a stream that no longer exists.
struct ScopedStream {
  cudaStream_t stream = nullptr;

  explicit ScopedStream(unsigned int flags = cudaStreamNonBlocking)
  {
    EXPECT_EQ(cudaStreamCreateWithFlags(&stream, flags), cudaSuccess);
  }
  ScopedStream(const ScopedStream &) = delete;
  ScopedStream &operator=(const ScopedStream &) = delete;
  ~ScopedStream()
  {
    ClearCaches();
    cudaStreamDestroy(stream);
  }
};

// A graph captured from a stream and instantiated. Both are destroyed with the
// object.
struct CapturedGraph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;

  CapturedGraph() = default;
  CapturedGraph(const CapturedGraph &) = delete;
  CapturedGraph &operator=(const CapturedGraph &) = delete;
  ~CapturedGraph()
  {
    if (exec != nullptr) {
      EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
    }
    if (graph != nullptr) {
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
  }

  // Captures fn in the given mode and instantiates the graph. Call it through
  // ASSERT_NO_FATAL_FAILURE. An exception from fn is caught so the capture
  // still ends, and then fails the test.
  template <typename Fn>
  void Capture(cudaStream_t stream, cudaStreamCaptureMode mode, Fn &&fn)
  {
    ASSERT_EQ(cudaStreamBeginCapture(stream, mode), cudaSuccess);
    bool threw = false;
    try {
      fn();
    } catch (...) {
      threw = true;
    }
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_FALSE(threw) << "the captured work threw";
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  }

  // Launches the graph count times and waits for it. Call it through
  // ASSERT_NO_FATAL_FAILURE.
  void Launch(cudaStream_t stream, int count = 1)
  {
    for (int i = 0; i < count; i++) {
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  }
};

// Lengths that are not a multiple of the chunk size, and four or more chunks,
// whose inter-chunk look-back composes several partial carries oldest first.
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRManyChunks)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  static_assert(cuda::std::is_same_v<ExecType, cudaExecutor>);

  ExecType exec{};
  const auto h_rec = DefaultRec<TestType>();
  const auto h_nonrec = DefaultNonrec<TestType>();

  RunIIRCase<TestType>(exec, 3, kRecursiveChunkSize + 37, h_rec, h_nonrec);
  RunIIRCase<TestType>(exec, 2, 4 * kRecursiveChunkSize, h_rec, h_nonrec);
  RunIIRCase<TestType>(exec, 2, 24 * kRecursiveChunkSize + 37, h_rec, h_nonrec);

  MATX_EXIT_HANDLER();
}

// Slowly decaying filters keep a chunk's carry significant across later chunks
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRSlowPoles)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};

  // 0.9999^8192 is about 0.44, so the chunk transition factor must be exact
  // rather than effectively zero
  const auto h_pole = Taps<TestType>(0.9999);
  const auto h_one = Taps<TestType>(1.0);
  RunIIRCase<TestType>(exec, 1, 3 * kRecursiveChunkSize, h_pole, h_one);
  RunIIRCase<TestType>(exec, 2, 12 * kRecursiveChunkSize + 101, h_pole, h_one);

  // A resonator couples the two carried outputs, so the chunk transition must
  // be the full 2x2 matrix rather than a per-tap factor
  const double r = 0.9995;
  const double theta = 0.1;
  RunIIRCase<TestType>(exec, 2, 12 * kRecursiveChunkSize + 37,
                       Taps<TestType>(2.0 * r * std::cos(theta), -r * r),
                       Taps<TestType>(1.0, -0.5));

  MATX_EXIT_HANDLER();
}

// A plan depends only on the coefficients, so one plan, cached or built
// directly, must filter signals of any length and batch count. It must not
// reuse an earlier run's look-back state, including for a repeated shape.
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRPlanAcrossShapes)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};
  const auto h_rec = Taps<TestType>(0.93);
  const auto h_nonrec = Taps<TestType>(0.07);

  auto first = MakeIIRCase<TestType>(1, 3 * kRecursiveChunkSize + 37, h_rec, h_nonrec);
  auto plan = matxMakeFilter(first.out, first.in, h_rec, h_nonrec);

  const index_t shapes[][2] = {{1, 3 * kRecursiveChunkSize + 37},
                               {1, 9 * kRecursiveChunkSize + 3},
                               {1, 2 * kRecursiveChunkSize},
                               {6, 4 * kRecursiveChunkSize + 1},
                               {3, 100},
                               {1, 3 * kRecursiveChunkSize + 37}};
  index_t seed = 0;
  for (const auto &shape : shapes) {
    auto c = MakeIIRCase<TestType>(shape[0], shape[1], h_rec, h_nonrec, seed++);
    (c.out = filter(c.in, h_rec, h_nonrec)).run(exec);
    exec.sync();
    CheckIIRCase(c);

    (c.out = zeros<TestType>(c.out.Shape())).run(exec);
    plan->Exec(c.out, c.in, exec);
    exec.sync();
    CheckIIRCase(c);
  }

  MATX_EXIT_HANDLER();
}

// Different coefficients with the same tap counts and shape need their own
// plans.
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRCachedPlanCoefficientChange)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};
  const auto h_nonrec = Taps<TestType>(1.0, 0.5);
  for (const double a : {0.9, 0.5, -0.7, 0.9}) {
    RunIIRCase<TestType>(exec, 2, 4 * kRecursiveChunkSize + 37, Taps<TestType>(a), h_nonrec);
  }

  MATX_EXIT_HANDLER();
}

// The same cached plan launched on two streams at once must keep each launch's
// look-back state separate.
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRConcurrentStreams)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;

  ScopedStream s0;
  ScopedStream s1;
  cudaExecutor exec0{s0.stream};
  cudaExecutor exec1{s1.stream};
  const auto h_rec = DefaultRec<TestType>();
  const auto h_nonrec = DefaultNonrec<TestType>();
  const index_t len = 16 * kRecursiveChunkSize + 37;

  auto c0 = MakeIIRCase<TestType>(4, len, h_rec, h_nonrec, 0);
  auto c1 = MakeIIRCase<TestType>(4, len, h_rec, h_nonrec, 1);

  for (int iter = 0; iter < 8; iter++) {
    (c0.out = filter(c0.in, h_rec, h_nonrec)).run(exec0);
    (c1.out = filter(c1.in, h_rec, h_nonrec)).run(exec1);
  }
  exec0.sync();
  exec1.sync();

  CheckIIRCase(c0);
  CheckIIRCase(c1);

  MATX_EXIT_HANDLER();
}

// The last dimension is filtered and any leading dimensions are batches.
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRRanks)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};
  const auto h_rec = DefaultRec<TestType>();
  const auto h_nonrec = DefaultNonrec<TestType>();
  const index_t len = 4 * kRecursiveChunkSize + 37;

  // Filters views of c's tensors and checks c, whose batches the views reshape
  const auto run_views = [&](const IIRCase<TestType> &c, auto in, auto out) {
    (out = filter(in, h_rec, h_nonrec)).run(exec);
    exec.sync();
    CheckIIRCase(c);
  };

  auto c1 = MakeIIRCase<TestType>(1, len, h_rec, h_nonrec, 0);
  run_views(c1, c1.in.View({len}), c1.out.View({len}));
  auto c3 = MakeIIRCase<TestType>(6, len, h_rec, h_nonrec, 1);
  run_views(c3, c3.in.View({index_t{2}, index_t{3}, len}),
            c3.out.View({index_t{2}, index_t{3}, len}));
  auto c4 = MakeIIRCase<TestType>(12, len, h_rec, h_nonrec, 2);
  run_views(c4, c4.in.View({index_t{2}, index_t{3}, index_t{2}, len}),
            c4.out.View({index_t{2}, index_t{3}, index_t{2}, len}));

  MATX_EXIT_HANDLER();
}

// A strided (non-contiguous) input and output: every other signal of a
// rank-3 tensor.
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRStridedBatches)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};
  const auto h_rec = Taps<TestType>(0.9);
  const auto h_nonrec = Taps<TestType>(0.5, 0.5);
  const index_t len = 4 * kRecursiveChunkSize + 11;

  auto c = MakeIIRCase<TestType>(6, len, h_rec, h_nonrec, 3);
  auto big_in = make_tensor<TestType>({6, 2, len});
  auto big_out = make_tensor<TestType>({6, 2, len});
  (big_in = zeros<TestType>({6, 2, len})).run(exec);
  (big_out = zeros<TestType>({6, 2, len})).run(exec);
  auto in_view = slice<2>(big_in, {0, 0, 0}, {matxEnd, matxDropDim, matxEnd});
  auto out_view = slice<2>(big_out, {0, 1, 0}, {matxEnd, matxDropDim, matxEnd});
  (in_view = c.in).run(exec);
  (out_view = filter(in_view, h_rec, h_nonrec)).run(exec);
  (c.out = out_view).run(exec);
  exec.sync();
  CheckIIRCase(c);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRMaxTaps)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};
  RunMaxTapsCase<TestType, TestType>(exec);

  MATX_EXIT_HANDLER();
}

// More signals than one launch's grid can hold are split across launches.
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRManyBatches)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};
  RunIIRCase<TestType>(exec, detail_filter::MAX_BATCHES_PER_LAUNCH + 1000, 300,
                       Taps<TestType>(0.8), Taps<TestType>(0.2));

  MATX_EXIT_HANDLER();
}

// Complex input with real coefficients, over several chunks and a slowly
// decaying pole.
TYPED_TEST(FilterTestsComplexNonHalfCUDA, IIRComplexInputRealCoeffs)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  using S = typename TestType::value_type;

  ExecType exec{};
  RunIIRCase<TestType>(exec, 2, 6 * kRecursiveChunkSize + 37, Taps<S>(0.4, -0.1),
                       Taps<S>(2.0, 1.0, -0.5));
  RunIIRCase<TestType>(exec, 1, 5 * kRecursiveChunkSize + 3, Taps<S>(0.9999), Taps<S>(1.0));

  MATX_EXIT_HANDLER();
}

// Complex input with complex coefficients: a slowly rotating pole couples the
// real and imaginary parts.
TYPED_TEST(FilterTestsComplexNonHalfCUDA, IIRComplexCoeffs)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;
  using S = typename TestType::value_type;

  ExecType exec{};
  const double r = 0.9995;
  const double theta = 0.05;
  const cuda::std::array<TestType, 1> h_rec{
      TestType(static_cast<S>(r * std::cos(theta)), static_cast<S>(r * std::sin(theta)))};
  const cuda::std::array<TestType, 2> h_nonrec{
      TestType(static_cast<S>(1.0), static_cast<S>(0.0)),
      TestType(static_cast<S>(0.25), static_cast<S>(-0.5))};
  RunIIRCase<TestType>(exec, 2, 6 * kRecursiveChunkSize + 37, h_rec, h_nonrec);

  MATX_EXIT_HANDLER();
}

TYPED_TEST(FilterTestsComplexNonHalfCUDA, IIRComplexMaxTaps)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};
  // complex<double> data with complex coefficients is the one case whose
  // correction table does not fit in shared memory, so it covers the kernel's
  // global-memory table path. The other cases use shared memory.
  static_assert(detail_filter::FilterCorrInShared<TestType, typename TestType::value_type, 4, 4>());
  static_assert(detail_filter::FilterCorrInShared<TestType, TestType, 4, 4>() ==
                std::is_same_v<TestType, cuda::std::complex<float>>);
  RunMaxTapsCase<TestType, TestType>(exec);
  RunMaxTapsCase<TestType, typename TestType::value_type>(exec);

  MATX_EXIT_HANDLER();
}

// With no recursive coefficients filter() is a convolution in SAME mode, up to
// the direct conv1d limit of 1024 taps (more are rejected at compile time).
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, FIROnlyMatchesConv1d)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using ExecType = cuda::std::tuple_element_t<1, TypeParam>;

  ExecType exec{};
  RunFIRvsConv1d(exec, 3 * kRecursiveChunkSize + 37, Taps<TestType>(0.1, 0.2, 0.4, 0.2, 0.1));

  constexpr size_t ntaps = 1024;
  cuda::std::array<TestType, ntaps> h_max;
  for (size_t k = 0; k < ntaps; k++) {
    h_max[k] = static_cast<TestType>(std::cos(0.01 * static_cast<double>(k)) / static_cast<double>(ntaps));
  }
  RunFIRvsConv1d(exec, 4096, h_max);

  MATX_EXIT_HANDLER();
}

TEST(FilterTests, NestedFilterResultType)
{
  MATX_ENTER_HANDLER();
  using Complex = cuda::std::complex<float>;
  cudaExecutor exec{};
  auto x = make_tensor<float>({2});
  x(0) = 1.0f;
  x(1) = 2.0f;
  constexpr double tap = 1.0 + 0x1p-30;
  auto fir = filter(x, cuda::std::array<double, 0>{}, Taps<double>(tap));
  auto iir = filter(x, Taps<double>(0.5), Taps<double>(tap));
  auto complex_fir = filter(x, cuda::std::array<Complex, 0>{}, cuda::std::array<Complex, 1>{Complex{1, 2}});
  MatXUtils::CheckElementType<double>(fir);
  MatXUtils::CheckElementType<float>(iir);
  MatXUtils::CheckElementType<Complex>(complex_fir);
  MatXUtils::CheckElementType<double>(conv1d(x, ones<double>({1}), MATX_C_MODE_SAME));
  MatXUtils::CheckElementType<Complex>(conv1d(x, ones<Complex>({1}), MATX_C_MODE_SAME));

  auto real_out = make_tensor<double>({2});
  auto complex_out = make_tensor<Complex>({2});
  // Like conv1d, real samples use the tap type even when the samples have higher precision.
  using FloatFir = decltype(filter(real_out, cuda::std::array<float, 0>{}, Taps<float>(1)));
  using ComplexFir = decltype(filter(complex_out, cuda::std::array<float, 0>{}, Taps<float>(1)));
  static_assert(std::is_same_v<typename FloatFir::value_type, float>);
  static_assert(std::is_same_v<typename ComplexFir::value_type, Complex>);

  (real_out = fir * 2.0).run(exec);
  (complex_out = complex_fir * 2.0f).run(exec);
  exec.sync();
  EXPECT_EQ(real_out(0), 2.0 * tap);
  EXPECT_EQ(complex_out(1), Complex(4, 8));
  MATX_EXIT_HANDLER();
}

// Real coefficient sets from SciPy filter designs, over several chunks
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRMatchesScipyLfilter)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  cudaExecutor exec{};
  const index_t len = 5 * kRecursiveChunkSize + 123;

  RunLfilterCase<TestType, TestType, 2, 3>(exec, 2, len, 0); // butter(2, 0.1)
  RunLfilterCase<TestType, TestType, 3, 4>(exec, 2, len, 1); // cheby1(3, 1, 0.2)
  // Four poles near 1: in single precision this reaches about 1e-3, the
  // documented accuracy limit for clustered poles
  RunLfilterCase<TestType, TestType, 4, 1>(exec, 2, len, 2,
                                           std::is_same_v<TestType, float> ? 1.0e-2 : 0.0); // all-pole butter(4, 0.05)
  RunLfilterCase<TestType, TestType, 1, 2>(exec, 2, len, 3); // DC blocker, a[0] = 2

  MATX_EXIT_HANDLER();
}

// Complex data with real and complex coefficients
TYPED_TEST(FilterTestsComplexNonHalfCUDA, IIRMatchesScipyLfilter)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using RealType = typename TestType::value_type;
  cudaExecutor exec{};
  const index_t len = 5 * kRecursiveChunkSize + 123;

  RunLfilterCase<TestType, RealType, 2, 3>(exec, 2, len, 0); // butter(2, 0.1)
  RunLfilterCase<TestType, RealType, 1, 2>(exec, 2, len, 3); // DC blocker, a[0] = 2
  RunLfilterCase<TestType, TestType, 1, 2>(exec, 2, len, 4); // complex pole

  MATX_EXIT_HANDLER();
}

// A last chunk, or a whole signal, shorter than the input halo
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRShortLastChunk)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  cudaExecutor exec{};
  RunShortChunkCases<TestType, TestType>(exec);
  MATX_EXIT_HANDLER();
}

TYPED_TEST(FilterTestsComplexNonHalfCUDA, IIRShortLastChunk)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  cudaExecutor exec{};
  RunShortChunkCases<TestType, typename TestType::value_type>(exec);
  RunShortChunkCases<TestType, TestType>(exec);
  MATX_EXIT_HANDLER();
}

// Real data with coefficients of the other precision. The FIR sum and its taps
// use the more precise of the two types, so float data with double
// coefficients keeps the taps' precision.
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRMixedPrecisionCoeffs)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  using CoefType = std::conditional_t<std::is_same_v<TestType, float>, double, float>;
  cudaExecutor exec{};

  const auto h_rec = Taps<CoefType>(0.9, -0.2);
  const auto h_nonrec = Taps<CoefType>(1.0, -0.75, 0.5, 0.25);
  auto c = MakeIIRCase<TestType>(2, 5 * kRecursiveChunkSize + 37, h_rec, h_nonrec);
  (c.out = filter(c.in, h_rec, h_nonrec)).run(exec);
  exec.sync();
  // With float coefficients the correction factors are stored as float, so
  // double data is accurate to about float precision.
  CheckIIRCase(c, std::is_same_v<TestType, double> ? 1.0e-5 : 0.0);

  if constexpr (std::is_same_v<TestType, float>) {
    // x = 1 and h_nonrec = {1, -(1 - 1e-9)} give an FIR sum of 1e-9 after the
    // first sample. Rounding the second tap to float would make it 0, so the
    // output would decay to 0 instead of settling near 2e-9.
    const index_t len = 3 * kRecursiveChunkSize + 37;
    const cuda::std::array<double, 1> rec{0.5};
    const cuda::std::array<double, 2> nonrec{1.0, -(1.0 - 1.0e-9)};
    auto in = make_tensor<float>({len});
    auto out = make_tensor<float>({len});
    for (index_t i = 0; i < len; i++) {
      in(i) = 1.0f;
    }
    (out = filter(in, rec, nonrec)).run(exec);
    exec.sync();

    double y = 0.0;
    for (index_t i = 0; i < len; i++) {
      const double v = nonrec[0] + (i > 0 ? nonrec[1] : 0.0);
      y = v + rec[0] * y;
      if (i >= 64) {
        ASSERT_NEAR(static_cast<double>(out(i)), y, 1.0e-4 * std::abs(y)) << "sample=" << i;
      }
    }
  }

  MATX_EXIT_HANDLER();
}

// An Inf or NaN must only affect its own sample and later ones. Inactive lanes
// in the warp merge must not fold a later lane's value into an earlier one.
// Non-finite inputs go at several positions within a warp, a sub-block and a
// later chunk.
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRNaNDoesNotReachEarlierSamples)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  cudaExecutor exec{};
  const auto h_rec = DefaultRec<TestType>();
  const auto h_nonrec = DefaultNonrec<TestType>();

  for (const index_t bad : {index_t{1}, index_t{7}, index_t{31}, index_t{600}, kRecursiveChunkSize + 5}) {
    for (const TestType bad_val : {std::numeric_limits<TestType>::quiet_NaN(),
                                   std::numeric_limits<TestType>::infinity()}) {
      SCOPED_TRACE(::testing::Message() << "bad=" << bad << " value=" << bad_val);
      auto c = MakeIIRCase<TestType>(1, 2 * kRecursiveChunkSize, h_rec, h_nonrec);
      c.in(0, bad) = bad_val;
      (c.out = filter(c.in, h_rec, h_nonrec)).run(exec);
      exec.sync();
      CheckIIRCase(c, 0.0, bad);
      EXPECT_FALSE(std::isfinite(static_cast<double>(c.out(0, bad))));
    }
  }

  MATX_EXIT_HANDLER();
}

#ifndef MATX_DISABLE_EXCEPTIONS
// The output shape must match the input shape, in every build type
TYPED_TEST(FilterTestsFloatNonComplexNonHalfCUDA, IIRShapeMismatchThrows)
{
  MATX_ENTER_HANDLER();
  using TestType = cuda::std::tuple_element_t<0, TypeParam>;
  cudaExecutor exec{};
  const auto h_rec = Taps<TestType>(0.5);
  const auto h_nonrec = Taps<TestType>(1.0);

  auto in = make_tensor<TestType>({2, 3 * kRecursiveChunkSize});
  auto out = make_tensor<TestType>({2, kRecursiveChunkSize});
  auto plan = matxMakeFilter(out, in, h_rec, h_nonrec);
  EXPECT_THROW(plan->Exec(out, in, exec), matx::detail::matxException);

  MATX_EXIT_HANDLER();
}

// Without recursive coefficients, filter() is conv1d in SAME mode, which would
// write max(signal length, taps) samples into an output the size of the input.
// A signal shorter than the taps must be rejected, in every build type. Inside
// a larger expression the plan runs from a noexcept PreRun(), so the length is
// also checked when the filter() expression is built.
TEST(FilterTests, FIROnlyShortSignalThrows)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};
  const cuda::std::array<float, 0> h_rec{};
  const auto h_nonrec = Taps<float>(1.0, 1.0, 1.0, 1.0, 1.0);
  auto in = make_tensor<float>({2});
  auto out = make_tensor<float>({2});
  auto out_double = make_tensor<double>({2});
  in(0) = 1.0f;
  in(1) = 2.0f;
  EXPECT_THROW((out = filter(in, h_rec, h_nonrec)).run(exec), matx::detail::matxException);
  EXPECT_THROW((out_double = as_type<double>(filter(in, h_rec, h_nonrec))).run(exec),
               matx::detail::matxException);
  MATX_EXIT_HANDLER();
}
#endif

// An empty signal or an empty batch dimension is a no-op with or without
// recursive coefficients, even when the signal is shorter than h_nonrec
TEST(FilterTests, EmptySignal)
{
#ifndef NDEBUG
  // Debug builds reject zero-sized tensors at construction, so empty inputs
  // can reach filter() only when assertions are compiled out
  GTEST_SKIP() << "Zero-sized tensors require NDEBUG";
#else
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};
  const auto h_nonrec = Taps<float>(1.0, 2.0, 1.0);
  for (const auto &shape : {cuda::std::array<index_t, 2>{2, 0}, cuda::std::array<index_t, 2>{0, 2}}) {
    auto in = make_tensor<float>(shape);
    auto out = make_tensor<float>(shape);
    (out = filter(in, cuda::std::array<float, 0>{}, h_nonrec)).run(exec);
    (out = filter(in, Taps<float>(0.5), h_nonrec)).run(exec);
  }
  exec.sync();
  MATX_EXIT_HANDLER();
#endif
}

// With no recursive coefficients, filter() is conv1d in SAME mode, which also
// accepts coefficient types the recursive filter does not
TEST(FilterTests, FIROnlyNonFloatCoefficients)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};
  RunFIRvsConv1d(exec, 1000, cuda::std::array<int, 3>{1, 2, -3});

  // Direct assignment accumulates in the floating-point destination.
  auto in = make_tensor<float>({2});
  auto out = make_tensor<float>({2});
  in(0) = in(1) = 0.5f;
  (out = filter(in, cuda::std::array<int, 0>{}, cuda::std::array<int, 2>{1, 1})).run(exec);
  exec.sync();
  EXPECT_EQ(out(1), 1.0f);
  MATX_EXIT_HANDLER();
}

// Four coincident poles near the unit circle. Their correction factors are
// large terms of opposite sign, which single precision cannot resolve (see the
// filter() documentation), but double precision must match the step response.
// The reference is the closed form y[n] = (1 - r)^4 * sum_{k<=n} C(k+3, 3) r^k,
// a sum of positive terms that does not share the direct form's sensitivity.
TEST(FilterTests, ClusteredPolesDoublePrecisionStepResponse)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};
  const double r = 31.0 / 32.0;
  const cuda::std::array<double, 4> h_rec{4 * r, -6 * r * r, 4 * r * r * r, -r * r * r * r};
  const cuda::std::array<double, 1> h_nonrec{(1 - r) * (1 - r) * (1 - r) * (1 - r)};
  const index_t len = 3 * kRecursiveChunkSize + 37;

  auto in = make_tensor<double>({len});
  auto out = make_tensor<double>({len});
  for (index_t i = 0; i < len; i++) {
    in(i) = 1.0;
  }
  (out = filter(in, h_rec, h_nonrec)).run(exec);
  exec.sync();

  const long double rl = 31.0L / 32.0L;
  const long double gain = (1 - rl) * (1 - rl) * (1 - rl) * (1 - rl);
  long double sum = 0;
  long double rk = 1;
  for (index_t n = 0; n < len; n++) {
    const long double k = static_cast<long double>(n);
    sum += (k + 3) * (k + 2) * (k + 1) / 6 * rk;
    rk *= rl;
    const double ref = static_cast<double>(gain * sum);
    // The parallel merges amplify rounding by about 1e9 for these poles, and
    // fused or unfused multiply-adds shift the result by about 1e-6, so allow
    // 1e-5
    ASSERT_NEAR(out(n), ref, 1.0e-5 * std::max(1.0, std::abs(ref))) << "sample=" << n;
    if (n == 255) {
      EXPECT_NEAR(ref, 0.962366, 1.0e-6);
    }
  }

  MATX_EXIT_HANDLER();
}

// Kernels may copy their operands on the device: conv1d's direct kernel copies
// its filter operand. A filter() expression used there must be copyable and
// destructible in device code.
TEST(FilterTests, AsConv1dFilterOperand)
{
  MATX_ENTER_HANDLER();
  cudaExecutor exec{};
  const index_t len = 1000;
  const index_t ntaps = 16;
  const auto h_rec = Taps<float>(0.5);
  const auto h_nonrec = Taps<float>(1.0);

  auto x = make_tensor<float>({len});
  auto h = make_tensor<float>({ntaps});
  auto h_filtered = make_tensor<float>({ntaps});
  auto out = make_tensor<float>({len});
  auto ref = make_tensor<float>({len});
  for (index_t i = 0; i < len; i++) {
    x(i) = MakeSample<float>(i, 0, 0);
  }
  for (index_t i = 0; i < ntaps; i++) {
    h(i) = MakeSample<float>(i, 1, 0);
  }

  (out = conv1d(x, as_type<float>(filter(h, h_rec, h_nonrec)), MATX_C_MODE_SAME)).run(exec);
  (h_filtered = filter(h, h_rec, h_nonrec)).run(exec);
  (ref = conv1d(x, h_filtered, MATX_C_MODE_SAME)).run(exec);
  exec.sync();

  for (index_t i = 0; i < len; i++) {
    ASSERT_NEAR(out(i), ref(i), 1.0e-5f * std::max(1.0f, std::abs(ref(i)))) << "sample=" << i;
  }

  MATX_EXIT_HANDLER();
}

// Under graph capture, the recursive filter's look-back state is owned by the
// graph rather than taken from the stream's shared workspace, which a later
// call on the stream can free by growing it. The captured graph must allocate
// its own state and never touch the workspace, and replays must stay correct
// after the workspace grows.
TEST(FilterTests, GraphCaptureOwnsScratch)
{
  MATX_ENTER_HANDLER();
  if (!detail::GetCurrentDeviceAttributes().memory_pools_supported) {
    GTEST_SKIP() << "The cudaMalloc fallback cannot be captured";
  }

  ScopedStream s;
  cudaExecutor exec{s.stream};
  const auto h_rec = Taps<float>(0.5);
  const auto h_nonrec = Taps<float>(1.0, 0.25);
  auto c = MakeIIRCase<float>(3, 4 * kRecursiveChunkSize + 37, h_rec, h_nonrec);

  // Build the plan and the stream workspace outside capture
  (c.out = filter(c.in, h_rec, h_nonrec)).run(exec);
  (c.out = zeros<float>(c.out.Shape())).run(exec);
  exec.sync();
  // Already large enough, so this returns the workspace without changing it
  const char *workspace = static_cast<const char *>(detail::GetCache().GetStreamAlloc(s.stream, 1));
  constexpr size_t min_workspace_bytes = size_t{1} << 21;

  CapturedGraph g;
  ASSERT_NO_FATAL_FAILURE(g.Capture(s.stream, cudaStreamCaptureModeGlobal,
                                    [&] { (c.out = filter(c.in, h_rec, h_nonrec)).run(exec); }));

  size_t num_nodes = 0;
  ASSERT_EQ(cudaGraphGetNodes(g.graph, nullptr, &num_nodes), cudaSuccess);
  std::vector<cudaGraphNode_t> nodes(num_nodes);
  ASSERT_EQ(cudaGraphGetNodes(g.graph, nodes.data(), &num_nodes), cudaSuccess);
  int allocs = 0;
  int memsets = 0;
  for (auto node : nodes) {
    cudaGraphNodeType type;
    ASSERT_EQ(cudaGraphNodeGetType(node, &type), cudaSuccess);
    if (type == cudaGraphNodeTypeMemAlloc) {
      allocs++;
    }
    else if (type == cudaGraphNodeTypeMemset) {
      memsets++;
      cudaMemsetParams params{};
      ASSERT_EQ(cudaGraphMemsetNodeGetParams(node, &params), cudaSuccess);
      const char *dst = static_cast<const char *>(params.dst);
      EXPECT_FALSE(dst >= workspace && dst < workspace + min_workspace_bytes)
          << "captured filter() cleared the stream's shared workspace";
    }
  }
  EXPECT_GE(allocs, 1);
  EXPECT_GE(memsets, 1);

  // Grow the stream workspace, which frees the old one, then replay
  detail::GetCache().GetStreamAlloc(s.stream, size_t{64} << 20);
  ASSERT_NO_FATAL_FAILURE(g.Launch(s.stream, 2));
  CheckIIRCase(c);

  MATX_EXIT_HANDLER();
}

#ifndef MATX_DISABLE_EXCEPTIONS
// A captured recursive filter allocates its scratch state in the graph, which
// needs a stream-ordered allocation. On a device without memory pools, the
// allocation falls back to cudaMalloc, which relaxed-mode capture lets run and
// free outside the graph, leaving it with a freed pointer. The plan must reject
// that capture before allocating. The test drives the plan's ExecInternal(),
// which filter() reaches through Exec(), with a query reporting no pools, so it
// also runs on devices that have them. Work captured after the rejection must
// still replay.
TEST(FilterTests, GraphCaptureRejectsScratchWithoutMemoryPools)
{
  MATX_ENTER_HANDLER();
  const bool pools = detail::GetCurrentDeviceAttributes().memory_pools_supported;

  ScopedStream s;
  cudaExecutor exec{s.stream};
  const auto h_rec = Taps<float>(0.5);
  const auto h_nonrec = Taps<float>(1.0, 0.25);
  auto c = MakeIIRCase<float>(3, 4 * kRecursiveChunkSize + 37, h_rec, h_nonrec);
  auto copy = make_tensor<float>(c.in.Shape());
  auto plan = matxMakeFilter(c.out, c.in, h_rec, h_nonrec);
  const detail::StreamOrderedAllocQuery no_pools = [](cudaStream_t) { return false; };

  for (auto mode : {cudaStreamCaptureModeRelaxed, cudaStreamCaptureModeGlobal}) {
    SCOPED_TRACE(mode == cudaStreamCaptureModeRelaxed ? "relaxed" : "global");
    (copy = zeros<float>(copy.Shape())).run(exec);
    (c.out = zeros<float>(c.out.Shape())).run(exec);
    exec.sync();

    CapturedGraph g;
    ASSERT_NO_FATAL_FAILURE(g.Capture(s.stream, mode, [&] {
      EXPECT_THROW(plan->ExecInternal(c.out, c.in, exec, no_pools), matx::detail::matxException);
      (copy = c.in).run(exec);
      // With pools, the same capture can hold a filter() that is allowed
      if (pools) {
        (c.out = filter(c.in, h_rec, h_nonrec)).run(exec);
      }
    }));
    ASSERT_NO_FATAL_FAILURE(g.Launch(s.stream));

    for (index_t b = 0; b < c.in.Size(0); b++) {
      for (index_t i = 0; i < c.in.Size(1); i++) {
        ASSERT_EQ(copy(b, i), c.in(b, i)) << "batch=" << b << " sample=" << i;
      }
    }
    if (pools) {
      CheckIIRCase(c);
    }
  }

  MATX_EXIT_HANDLER();
}
#endif

// A plan for new coefficients can be built during capture, both when filter()
// is assigned directly and inside a larger expression, where an error from the
// plan would terminate. Building it must leave the capture valid on blocking
// and non-blocking streams, and the graph must produce the right output.
TEST(FilterTests, GraphCaptureNewCoefficients)
{
  MATX_ENTER_HANDLER();
  if (!detail::GetCurrentDeviceAttributes().memory_pools_supported) {
    GTEST_SKIP() << "The cudaMalloc fallback cannot be captured";
  }

  const auto h_rec = Taps<float>(0.5);
  const auto h_nonrec = Taps<float>(1.0, 0.25);
  const cuda::std::array<float, 0> no_rec{};

  for (unsigned int flags : {cudaStreamNonBlocking, cudaStreamDefault}) {
    for (bool recursive : {true, false}) {
      for (bool nested : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "blocking=" << (flags == cudaStreamDefault)
                                          << " recursive=" << recursive << " nested=" << nested);
        ScopedStream s{flags};
        cudaExecutor exec{s.stream};
        auto c = recursive ? MakeIIRCase<float>(3, 4 * kRecursiveChunkSize + 37, h_rec, h_nonrec)
                           : MakeIIRCase<float>(3, 4 * kRecursiveChunkSize + 37, no_rec, h_nonrec);
        (c.out = zeros<float>(c.out.Shape())).run(exec);
        exec.sync();
        // No plan is cached, so the captured call builds one
        ClearCaches();

        const auto run = [&](const auto &rec) {
          if (nested) {
            (c.out = as_type<float>(filter(c.in, rec, h_nonrec))).run(exec);
          }
          else {
            (c.out = filter(c.in, rec, h_nonrec)).run(exec);
          }
        };

        CapturedGraph g;
        ASSERT_NO_FATAL_FAILURE(g.Capture(s.stream, cudaStreamCaptureModeGlobal, [&] {
          if (recursive) {
            run(h_rec);
          }
          else {
            run(no_rec);
          }
        }));
        ASSERT_NO_FATAL_FAILURE(g.Launch(s.stream));
        CheckIIRCase(c);
      }
    }
  }

  MATX_EXIT_HANDLER();
}
