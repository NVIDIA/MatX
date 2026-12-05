.. _filter_func:

filter
======

`filter` provides an interface for executing IIR and FIR filters on tensors. It is primarily
used for IIR filters, but it will call the appropriate functions for FIR if the number of recursive coefficients is
0.

With recursive coefficients ``h_rec`` (length ``NR``) and non-recursive coefficients ``h_nonrec`` (length ``NNR``),
each output sample is

.. math::

   y[n] = \sum_{k=0}^{NNR-1} h\_nonrec[k] \, x[n-k] + \sum_{k=0}^{NR-1} h\_rec[k] \, y[n-k-1]

with zero initial conditions. Note that the recursive coefficients are added, so their signs are the opposite of the
denominator coefficients ``a[1:]`` used by SciPy's ``lfilter``. When ``NR`` is 0, the output is ``conv1d`` of the input
with ``h_nonrec`` in ``MATX_C_MODE_SAME`` mode, which centers the filter rather than applying it causally.

The last dimension of the input is filtered, and any leading dimensions are treated as independent signals. Inputs of
rank 1 to 4 are supported, including strided views, and plans are cached per set of coefficients.

Limitations:

* Only CUDA executors are supported.
* With recursive coefficients, at most 4 recursive and 4 non-recursive coefficients are supported, and at least one
  non-recursive coefficient is required.
* With recursive coefficients, the input must be ``float``, ``double``, ``cuda::std::complex<float>`` or
  ``cuda::std::complex<double>``. Coefficients may be real or complex; complex coefficients require a complex input,
  and a complex input requires coefficients of the same precision.
* Without recursive coefficients, ``h_nonrec`` may have at most 1024 coefficients, the limit of direct ``conv1d``, and
  longer filters fail to compile. For longer FIR filters use ``conv1d`` with ``MATX_C_METHOD_FFT``.
* Without recursive coefficients, the signal must be at least as long as ``h_nonrec``.
* The output must not overlap the input, so filtering in place (for example ``(x = filter(x, ...)).run()``) is not
  supported. Each block of the signal reads the last few inputs of the block before it, which that block may
  already have overwritten with its output. With ``MATX_EN_UNSAFE_ALIAS_DETECTION`` enabled (see
  :doc:`../../../basics/debug`), such an assignment throws ``matxInvalidParameter`` instead of running. The check
  is conservative: it also rejects an input that only reaches the output through another transform, such as
  ``(x = filter(conv1d(x, ...), ...)).run()``, even though that transform writes a temporary first. Assign to a
  different tensor in that case.
* ``filter()`` can be captured into a CUDA graph. The first call with a set of coefficients builds a cached plan,
  which allocates and uploads the coefficient tables outside the capture. The tables then stay in the plan cache
  until ``matx::ClearCaches()``, so do not clear the caches while a graph that uses them may still run. A captured
  recursive filter allocates its scratch state in the graph, which needs a device with CUDA memory pool support
  (see :doc:`../../../basics/memory`). The graph then contains memory allocation and free nodes, so CUDA allows only
  one executable graph instantiated from it at a time. Destroy that ``cudaGraphExec_t`` before instantiating the
  graph again.

Numerical accuracy:

The recursive part is solved in parallel: blocks of the signal are solved independently and then corrected with
precomputed responses of the filter. The recursive state is kept in the input's precision, and the precomputed
responses are stored in the coefficients' precision. The non-recursive sum uses the more precise of the input and
coefficient types.

* In single precision, filters with 3 or 4 recursive coefficients whose poles are close to the unit circle can lose
  most or all of their accuracy, even when the coefficients are exact. For example, four poles at 0.97 give outputs
  wrong by more than a factor of 10. The corrections for clustered poles are large terms of opposite sign that cancel,
  and single precision cannot represent the small difference. Use ``double`` data and coefficients for such filters,
  or split the filter into a cascade of ``filter`` calls with at most two recursive coefficients each.
* With two recursive coefficients, a pair of poles very close to 1 also loses accuracy in single precision (for
  example, two poles at 0.999 give errors of about 3%). Use ``double`` for such filters. A single recursive
  coefficient is not affected.
* With ``double`` data and ``float`` coefficients, the precomputed responses are stored as ``float``, so the output is
  accurate to about single precision. Use ``double`` coefficients for full double-precision results.

.. versionadded:: 0.6.0

.. doxygenfunction:: matx::filter(const OpA &a, const cuda::std::array<FilterType, NR> h_rec, const cuda::std::array<FilterType, NNR> h_nonrec)

Examples
~~~~~~~~

.. literalinclude:: ../../../../examples/recursive_filter.cu
   :language: cpp
   :start-after: example-begin filter-example-1
   :end-before: example-end filter-example-1
   :dedent:

