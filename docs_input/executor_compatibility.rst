.. _executor_compatibility:

Executor Compatibility
######################

MatX's executor design allows expressions to run on different targets while leaving user code largely unchanged. This page summarizes
which public operators are expected to work with each executor family.

.. |yes| replace:: ✅

.. |partial| replace:: 🟧

.. |no| replace:: ❌

Legend:

* |yes| Fully Supported.
* |partial| Partially supported, or supported with executor-specific limitations described in the notes.
* |no| Not supported.

Note that there can be small differences in results between host executors and CUDA executors because floating-point arithmetic is
performed by different libraries and devices. HostExecutor covers SingleThreadedHostExecutor, SelectThreadsHostExecutor, and
AllThreadsHostExecutor. Host executor support for FFT, BLAS, and solver routines depends on the corresponding CPU backend CMake
options. Without the CPU solver backend, solver routines throw ``matxInvalidExecutor`` on host executors. Optional backend dependencies
such as CPU BLAS, CPU solver libraries, or MathDx requirements are documented in the notes while
still using |yes| when the operator is supported for that executor. CUDAJITExecutor support means the operator can participate in a
fused JIT expression; non-JIT CUDA execution through cudaExecutor remains available for the broader CUDA library paths.

With ``MATX_EN_UNSAFE_ALIAS_DETECTION`` enabled, host and non-JIT CUDA assignments accept in-place element-wise operations on matching
strided tensor layouts whose elements can be proven distinct. This also applies to the normalization step of strided CUDA IFFTs.
See :doc:`basics/debug` for the alias check's conservative limitations.

With a tensor input, assign ``irfft`` or ``irfft2`` directly to a real tensor before using the result in a larger expression.
Both cuFFT and FFTW can overwrite the input spectrum. Copy it first if you need to reuse it.

The experimental ``distributedCUDAExecutor`` is intentionally narrower than
the other executors in this table. It currently supports ``apply`` with
distributed inputs, distributed-to-distributed copies with identical layouts,
materialization from a distributed tensor into a regular tensor, and
batch-sharded ``matmul``, ``chol``, and ``fft`` when their operation dimensions
remain local. See :ref:`distributed-tensors` for its constraints. Other
existing operators do not implicitly become distributed operations.

.. csv-table:: Operator Executor Compatibility Matrix
   :header: "Operator", "HostExecutor", "CUDAExecutor", "CUDAJITExecutor", "distributedCUDAExecutor", "Notes"
   :widths: 22 12 10 12 18 46
   :class: table-alternating-row-colors

   "abs", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "abs2", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "acos", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "acosh", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "all", "|partial|", "|yes|", "|no|", "|no|", "Reduction transform; host execution is available but reductions are not generally parallelized across host threads."
   "allclose", "|partial|", "|yes|", "|no|", "|no|", "Reduction transform with tolerance comparison; host execution is available but reductions are not generally parallelized across host threads."
   "alternate", "|yes|", "|yes|", "|yes|", "|no|", "Generator expression."
   "ambgfun", "|no|", "|yes|", "|no|", "|no|", "CUDA-only radar transform."
   "angle", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "any", "|partial|", "|yes|", "|no|", "|no|", "Reduction transform; host execution is available but reductions are not generally parallelized across host threads."
   "apply", "|yes|", "|yes|", "|partial|", "|partial|", "User callable must be valid for the selected executor; JIT expressions require device/JIT-compatible callable code. Experimental distributedCUDAExecutor support requires distributed tensor operands with identical fragment layouts."
   "apply_idx", "|yes|", "|yes|", "|partial|", "|no|", "User callable receives indices and must be valid for the selected executor; JIT expressions require device/JIT-compatible callable code."
   "argmax", "|partial|", "|yes|", "|no|", "|no|", "Reduction transform; host execution is available but reductions are not generally parallelized across host threads."
   "argmin", "|partial|", "|yes|", "|no|", "|no|", "Reduction transform; host execution is available but reductions are not generally parallelized across host threads."
   "argminmax", "|partial|", "|yes|", "|no|", "|no|", "Reduction transform; host execution is available but reductions are not generally parallelized across host threads."
   "argsort", "|yes|", "|yes|", "|no|", "|no|", "Sort transform; CUDA path uses device sort support."
   "as_complex_double", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "as_complex_float", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "as_double", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "as_float", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "as_int16", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "as_int32", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "as_int64", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "as_int8", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "as_type", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "as_uint16", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "as_uint32", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "as_uint64", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "as_uint8", "|yes|", "|yes|", "|yes|", "|no|", "Cast expression."
   "asin", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "asinh", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "atan", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "atan2", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "atanh", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "at", "|yes|", "|yes|", "|yes|", "|no|", "Indexing/view expression."
   "bartlett", "|yes|", "|yes|", "|yes|", "|no|", "Window generator expression."
   "blackman", "|yes|", "|yes|", "|yes|", "|no|", "Window generator expression."
   "cart2sph", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise coordinate conversion expression."
   "ceil", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "cgsolve", "|no|", "|yes|", "|no|", "|no|", "CUDA iterative solver path."
   "channelize_poly", "|yes|", "|yes|", "|no|", "|no|", "Polyphase channelizer; host path directly computes the per-branch FIR and DFT stages. CUDA has limitations for half-precision outputs; see :ref:`channelize_poly_func`."
   "chirp", "|yes|", "|yes|", "|yes|", "|no|", "Generator expression."
   "chol", "|yes|", "|yes|", "|yes|", "|partial|", "Host support requires the CPU solver backend. CUDAJITExecutor support uses cuSolverDx through MathDx for supported rank 2-4 square float, double, complex-float, and complex-double matrices. Experimental distributedCUDAExecutor support is limited to aligned batch sharding with fully local matrix dimensions. A solver status is supported on host and CUDA executors, not on CUDAJITExecutor or distributedCUDAExecutor."
   "clone", "|yes|", "|yes|", "|yes|", "|no|", "View expression. CUDA and JIT tensor clones with a unit-stride final dimension can use multiple elements per thread when row alignment permits, including zero-stride batch dimensions. Cloned operator expressions retain scalar-EPT restrictions."
   "concat", "|yes|", "|yes|", "|yes|", "|no|", "View/expression composition."
   "conj", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "conv1d", "|yes|", "|yes|", "|no|", "|no|", "Direct convolution supports host and CUDA executors. FFT convolution can use the CPU FFT backend when enabled."
   "conv2d", "|yes|", "|yes|", "|no|", "|no|", "Direct convolution supports host and CUDA executors."
   "copy", "|yes|", "|yes|", "|no|", "|partial|", "CUDA uses cudaMemcpyAsync on the executor stream for contiguous dense tensor views with matching element types; other copies use executor-dispatched assignment. CUDAJITExecutor fuses expression evaluation instead of using this transform directly. Experimental distributedCUDAExecutor support covers identical-layout distributed copies and distributed-to-regular materialization."
   "corr", "|yes|", "|yes|", "|no|", "|no|", "Direct correlation supports host and CUDA executors. FFT correlation can use the CPU FFT backend when enabled."
   "corrmap", "|yes|", "|yes|", "|yes|", "|no|", "Per-element windowed correlation map (1-D or 2-D window). Inputs must be floating-point or complex floating-point; integer inputs are rejected by static_assert."
   "cos", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "cosh", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "cov", "|no|", "|yes|", "|no|", "|no|", "CUDA-only covariance transform."
   "cross", "|yes|", "|yes|", "|yes|", "|no|", "Small vector expression."
   "cumsum", "|partial|", "|yes|", "|no|", "|no|", "Scan transform; host execution is available but does not generally use multithreaded host executor paths."
   "dct", "|no|", "|yes|", "|no|", "|no|", "CUDA-only DCT transform."
   "det", "|yes|", "|yes|", "|yes|", "|no|", "Built from solver functionality; host support requires the CPU solver backend. JIT support follows cuSolverDx matrix type and shape limits."
   "diag", "|yes|", "|yes|", "|yes|", "|no|", "Generator/view expression."
   "downsample", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "eig", "|yes|", "|yes|", "|yes|", "|no|", "Host support requires the CPU solver backend. CUDAJITExecutor supports the cuSolverDx-backed projection path for supported types and shapes. A solver status is supported on host and CUDA executors, not on CUDAJITExecutor."
   "einsum", "|no|", "|yes|", "|partial|", "|no|", "CUDA transform. JIT support is available when the expression lowers to supported fused element-wise or matmul-style work."
   "erf", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "exp", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "expj", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "eye", "|yes|", "|yes|", "|yes|", "|no|", "Generator expression."
   "fft", "|yes|", "|yes|", "|yes|", "|partial|", "Host support requires the CPU FFT backend. CUDAJITExecutor support uses cuFFTDx through MathDx for supported runtime shapes, precisions, layouts, and compatible EPT ranges across the assignment; aligned tensor batch broadcasts can participate in fusion. Experimental distributedCUDAExecutor support is limited to aligned batch sharding with a fully local transform dimension."
   "fft2", "|yes|", "|yes|", "|yes|", "|no|", "Host support requires the CPU FFT backend. CUDAJITExecutor support uses cuFFTDx through MathDx for supported 2D runtime shapes, precisions, and layouts."
   "fftfreq", "|yes|", "|yes|", "|yes|", "|no|", "Generator expression."
   "fftshift1D", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "fftshift2D", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "fill", "|yes|", "|yes|", "|yes|", "|no|", "Generator expression."
   "filter", "|no|", "|yes|", "|no|", "|no|", "CUDA-only IIR/FIR filter transform. With recursive coefficients, supports up to 4 recursive and 4 non-recursive coefficients on real or complex float/double inputs of rank 1-4. Without recursive coefficients, it is direct conv1d in SAME mode with at most 1024 coefficients. Single precision can be inaccurate for poles near the unit circle; see :ref:`filter_func`."
   "find", "|yes|", "|yes|", "|no|", "|no|", "Search/compaction transform."
   "find_idx", "|yes|", "|yes|", "|no|", "|no|", "Search/compaction transform."
   "find_peaks", "|yes|", "|yes|", "|no|", "|no|", "Search transform."
   "flattop", "|yes|", "|yes|", "|yes|", "|no|", "Window generator expression."
   "flatten", "|yes|", "|yes|", "|yes|", "|no|", "View expression."
   "fliplr", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "flipud", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "floor", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "fmod", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "frexp", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise mantissa/exponent expression."
   "frexpc", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise mantissa/exponent expression for complex values."
   "hamming", "|yes|", "|yes|", "|yes|", "|no|", "Window generator expression."
   "hanning", "|yes|", "|yes|", "|yes|", "|no|", "Window generator expression."
   "hermitianT", "|yes|", "|yes|", "|yes|", "|no|", "View/expression composition."
   "hist", "|no|", "|yes|", "|no|", "|no|", "CUDA-only histogram transform."
   "ifft", "|yes|", "|yes|", "|yes|", "|no|", "Host support requires the CPU FFT backend. CUDAJITExecutor support uses cuFFTDx through MathDx for supported runtime shapes, precisions, layouts, and compatible EPT ranges across the assignment; aligned tensor batch broadcasts can participate in fused FFT/IFFT expressions."
   "ifft2", "|yes|", "|yes|", "|yes|", "|no|", "Host support requires the CPU FFT backend. CUDAJITExecutor support uses cuFFTDx through MathDx for supported 2D runtime shapes, precisions, and layouts."
   "ifftshift1D", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "ifftshift2D", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "IF", "|yes|", "|yes|", "|yes|", "|no|", "Conditional expression."
   "IFELSE", "|yes|", "|yes|", "|yes|", "|no|", "Conditional expression."
   "imag", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "index", "|yes|", "|yes|", "|yes|", "|no|", "Index generator expression."
   "interp1", "|partial|", "|yes|", "|partial|", "|no|", "Linear interpolation is expression-friendly. Spline interpolation uses CUDA-only transform support."
   "inv", "|no|", "|yes|", "|yes|", "|no|", "CUDA solver transform. CUDAJITExecutor support uses cuSolverDx through MathDx for supported rank 2-4 square float, double, complex-float, and complex-double matrices. ``MAT_INVERSE_ALGO_POSV`` is available only on the MathDx JIT path and requires Hermitian positive-definite inputs. A solver status is supported with the LU algorithm on CUDA executors, not on CUDAJITExecutor."
   "isclose", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise comparison expression."
   "isinf", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise predicate expression."
   "isnan", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise predicate expression."
   "kaiser", "|yes|", "|yes|", "|yes|", "|no|", "Window generator expression."
   "kron", "|yes|", "|yes|", "|yes|", "|no|", "Kronecker product uses matmul-style support where possible; host requires CPU BLAS support for library-backed paths and JIT follows MathDx BLAS limits."
   "lcollapse", "|yes|", "|yes|", "|yes|", "|no|", "View expression."
   "legendre", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise polynomial expression."
   "linspace", "|yes|", "|yes|", "|yes|", "|no|", "Generator expression."
   "log", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "log10", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "log2", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "logspace", "|yes|", "|yes|", "|yes|", "|no|", "Generator expression."
   "lu", "|yes|", "|yes|", "|yes|", "|no|", "Host support requires the CPU solver backend. CUDAJITExecutor supports cuSolverDx-backed lazy projections for supported types and shapes. A solver status is supported on host and CUDA executors, not on CUDAJITExecutor."
   "make_channelize_poly_stream", "|yes|", "|yes|", "|no|", "|no|", "Streaming (segmented) polyphase channelizer object; feeds segments through the one-shot channelize_poly over a retained history. Host and CUDA executors; the streaming object is a stateful driver, not a JIT-fusable expression."
   "make_conv1d_stream", "|yes|", "|yes|", "|no|", "|no|", "Streaming (segmented) 1D convolution object built on the direct conv1d; host and CUDA executors. The direct method limits the filter to 1024 taps. The streaming object is a stateful driver, not a JIT-fusable expression."
   "make_resample_poly_stream", "|yes|", "|yes|", "|no|", "|no|", "Streaming (segmented) polyphase resampler object; feeds segments through the one-shot resample_poly over a retained history. Host and CUDA executors; the streaming object is a stateful driver, not a JIT-fusable expression."
   "matmul", "|yes|", "|yes|", "|yes|", "|partial|", "Host support requires the CPU BLAS backend and supported floating or complex types. Sparse CUDA SpMM supports rank-2 COO/CSR/CSC; FP16/BF16 require COO or CSR and reject CSC. CUDAJITExecutor support uses cuBLASDx through MathDx for supported runtime shapes, precisions, layouts, and block-size intersections. Experimental distributedCUDAExecutor support is limited to aligned batch sharding with fully local matrix dimensions."
   "matrix_norm", "|partial|", "|yes|", "|no|", "|no|", "Integer inputs require an explicit cast. Host reductions generally run on one thread."
   "matvec", "|yes|", "|yes|", "|yes|", "|no|", "Host support requires the CPU BLAS backend and supported floating or complex types. CUDAJITExecutor support follows cuBLASDx matmul constraints."
   "max", "|partial|", "|yes|", "|no|", "|no|", "Reduction transform; host execution is available but reductions are not generally parallelized across host threads. Element-wise maximum through binary operators remains JIT-compatible."
   "mean", "|partial|", "|yes|", "|no|", "|no|", "Reduction/statistics transform; host execution is available but reductions are not generally parallelized across host threads."
   "median", "|yes|", "|yes|", "|no|", "|no|", "Sort/statistics transform."
   "meshgrid", "|yes|", "|yes|", "|yes|", "|no|", "Generator/view expression."
   "min", "|partial|", "|yes|", "|no|", "|no|", "Reduction transform; host execution is available but reductions are not generally parallelized across host threads. Element-wise minimum through binary operators remains JIT-compatible."
   "mvdr", "|partial|", "|yes|", "|partial|", "|no|", "Built from solver, BLAS, and expression components; accelerated paths inherit backend and JIT restrictions from those components."
   "normalize", "|partial|", "|yes|", "|no|", "|no|", "Reduction-based expression; host execution is available but reductions are not generally parallelized across host threads."
   "ones", "|yes|", "|yes|", "|yes|", "|no|", "Generator expression."
   "outer", "|yes|", "|yes|", "|yes|", "|no|", "Host support requires the CPU BLAS backend for library-backed paths. CUDAJITExecutor support follows cuBLASDx matmul constraints."
   "overlap", "|yes|", "|yes|", "|yes|", "|no|", "View expression."
   "pad", "|yes|", "|yes|", "|yes|", "|no|", "View/expression composition."
   "percentile", "|yes|", "|yes|", "|no|", "|no|", "Sort/statistics transform."
   "permute", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "pinv", "|yes|", "|yes|", "|no|", "|no|", "SVD-backed solver transform; host support requires the CPU solver backend. cuSolverDx JIT SVD projection is not currently enabled."
   "polyval", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise polynomial evaluation expression."
   "pow", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "prod", "|partial|", "|yes|", "|no|", "|no|", "Reduction transform; host execution is available but reductions are not generally parallelized across host threads."
   "pwelch", "|no|", "|yes|", "|no|", "|no|", "CUDA-only spectral estimation transform."
   "qr", "|no|", "|yes|", "|yes|", "|no|", "CUDA solver transform. CUDAJITExecutor supports cuSolverDx-backed lazy projections for supported types and shapes."
   "qr_econ", "|no|", "|yes|", "|yes|", "|no|", "CUDA solver transform. CUDAJITExecutor supports cuSolverDx-backed lazy projections for supported types and shapes; the Q projection is limited to non-wide matrices where m >= n. A solver status is not supported on CUDAJITExecutor."
   "qr_solver", "|yes|", "|yes|", "|yes|", "|no|", "Host support requires the CPU solver backend. CUDAJITExecutor supports cuSolverDx-backed lazy projections for supported types and shapes. A solver status is supported on host and CUDA executors, not on CUDAJITExecutor."
   "r2c", "|yes|", "|yes|", "|yes|", "|no|", "Real-to-complex view/cast expression."
   "random", "|yes|", "|yes|", "|partial|", "|no|", "Direct CUDA tensor assignment uses a low-memory fill path reproducible for the same shape/layout/path. CUDAJITExecutor uses cuRANDDx through MathDx for floating-point and complex random expressions with at most 1024 elements; larger random tensors materialize temporary values on the non-JIT CUDA path."
   "randomi", "|yes|", "|yes|", "|no|", "|no|", "Direct CUDA tensor assignment uses a low-memory fill path reproducible for the same shape/layout/path; generic CUDA expressions materialize temporary random integer values and are not JIT-fused."
   "range", "|yes|", "|yes|", "|yes|", "|no|", "Generator expression."
   "rcollapse", "|yes|", "|yes|", "|yes|", "|no|", "View expression."
   "real", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "reduce", "|no|", "|yes|", "|no|", "|no|", "Generic custom reduction currently uses CUDA reduction support."
   "remap", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "repmat", "|yes|", "|yes|", "|yes|", "|no|", "View/expression composition."
   "resample_poly", "|yes|", "|yes|", "|no|", "|no|", "Polyphase resampling transform for host and CUDA executors."
   "reshape", "|yes|", "|yes|", "|yes|", "|no|", "View expression."
   "reverse", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "round", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "rsqrt", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "sar_bp", "|no|", "|yes|", "|no|", "|no|", "CUDA-only SAR backprojection transform."
   "sar_bulk_mocomp", "|yes|", "|yes|", "|yes|", "|no|", "Experimental element-wise SAR bulk motion-compensation expression."
   "select", "|yes|", "|yes|", "|yes|", "|no|", "Selection expression."
   "shift", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "sign", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "sin", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "sincos", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "sinh", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "slice", "|yes|", "|yes|", "|yes|", "|no|", "View expression; JIT specializes starts and strides."
   "softmax", "|no|", "|yes|", "|no|", "|no|", "CUDA-only reduction-style transform."
   "solve", "|yes|", "|yes|", "|yes|", "|no|", "Solver transform; host support requires the CPU solver backend. JIT support follows the underlying cuSolverDx factorization limits when it lowers to a supported solver projection. A solver status is supported for dense A on host and CUDA executors, not on CUDAJITExecutor."
   "sort", "|partial|", "|yes|", "|no|", "|no|", "Sort transform; host execution is available but does not generally use multithreaded host executor paths."
   "sph2cart", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise coordinate conversion expression."
   "sqrt", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "stack", "|yes|", "|yes|", "|yes|", "|no|", "View/expression composition."
   "stdd", "|partial|", "|yes|", "|no|", "|no|", "Reduction/statistics transform; host execution is available but reductions are not generally parallelized across host threads."
   "sum", "|partial|", "|yes|", "|no|", "|no|", "Reduction transform; host execution is available but reductions are not generally parallelized across host threads."
   "svd", "|yes|", "|yes|", "|no|", "|no|", "Host support requires the CPU solver backend. CUDAJITExecutor SVD projection is not currently enabled. A solver status is supported on host and CUDA executors."
   "svdbpi", "|no|", "|yes|", "|no|", "|no|", "CUDA-only batched power-iteration SVD transform."
   "svdpi", "|no|", "|yes|", "|no|", "|no|", "CUDA-only power-iteration SVD transform."
   "tan", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "tanh", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise expression."
   "taylor", "|yes|", "|yes|", "|yes|", "|no|", "Window generator expression."
   "toeplitz", "|yes|", "|yes|", "|yes|", "|no|", "Generator/expression composition."
   "trace", "|partial|", "|yes|", "|no|", "|no|", "Reduction-style matrix transform; host execution is available but reductions are not generally parallelized across host threads."
   "transpose", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "transpose_matrix", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "unique", "|yes|", "|yes|", "|no|", "|no|", "Sort/compaction transform."
   "unwrap", "|yes|", "|yes|", "|yes|", "|no|", "Element-wise/reindex expression."
   "upsample", "|yes|", "|yes|", "|yes|", "|no|", "View/reindex expression."
   "var", "|partial|", "|yes|", "|no|", "|no|", "Reduction/statistics transform; host execution is available but reductions are not generally parallelized across host threads."
   "vector_norm", "|partial|", "|yes|", "|no|", "|no|", "Integer inputs require an explicit cast. Host reductions generally run on one thread."
   "zeros", "|yes|", "|yes|", "|yes|", "|no|", "Generator expression."
   "zipvec", "|yes|", "|yes|", "|yes|", "|no|", "Vector packing expression."
   "arithmetic operators", "|yes|", "|yes|", "|yes|", "|no|", "Includes unary minus and binary ``+``, ``-``, ``*``, ``/``, and ``%`` element-wise operators."
   "comparison operators", "|yes|", "|yes|", "|yes|", "|no|", "Includes ``==``, ``!=``, ``<``, ``<=``, ``>``, and ``>=`` element-wise operators."
   "logical operators", "|yes|", "|yes|", "|yes|", "|no|", "Includes element-wise ``!``, ``&&``, ``||``, ``&``, ``|``, and ``^`` operators."

Zero-stride input broadcasts
----------------------------

Both ``cudaExecutor`` and ``CUDAJITExecutor`` support final-dimension zero-stride tensor inputs in vectorized
elementwise assignments. They load a scalar and broadcast it across the vector lanes. Vectorized destination
stores still require a unit final stride and compatible alignment; assigning to a zero-final-stride tensor
selects scalar execution and does not guarantee safe overlapping writes.
