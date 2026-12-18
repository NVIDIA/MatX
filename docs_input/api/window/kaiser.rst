.. _kaiser_func:

kaiser
======

Generate a Kaiser window.

Sample ``n`` of an ``N``-point symmetric Kaiser window is ``I0(beta * sqrt(1 - r^2)) / I0(beta)`` with
``r = 2n / (N - 1) - 1``, where ``I0`` is the zeroth-order modified Bessel function of the first kind. The symmetric
window is exactly symmetric, and the center sample of an odd-length window is exactly 1. Pass ``sym = false`` for a
periodic window for spectral analysis: the first ``N`` samples of an ``N + 1``-point symmetric window.

The shape parameter ``beta`` must be non-negative and no larger than the largest finite value of the window's data
type. It trades mainlobe width for sidelobe level: ``beta = 0`` gives a rectangular window, and larger values lower the
sidelobes and widen the mainlobe. For a 256-point window:

.. list-table::
   :header-rows: 1

   * - ``beta``
     - Peak sidelobe (dB)
     - 3 dB mainlobe width (bins)
   * - 0
     - -13.3
     - 0.89
   * - 2
     - -18.5
     - 1.00
   * - 5
     - -36.8
     - 1.31
   * - 6
     - -43.8
     - 1.41
   * - 8.6
     - -63.1
     - 1.64
   * - 10
     - -74.1
     - 1.76
   * - 14
     - -105.8
     - 2.05

A 2D window for a rectangular aperture is the product of two 1D windows.

The ``window_functions`` example (``examples/window_functions.cu``) compares the frequency response of the Kaiser window
with the other windows MatX provides.

.. versionadded:: 1.3.0

.. doxygenfunction:: matx::kaiser(ShapeType &&s, double beta, bool sym)
.. doxygenfunction:: matx::kaiser(const index_t (&s)[RANK], double beta, bool sym)

Examples
~~~~~~~~

.. literalinclude:: ../../../test/00_operators/GeneratorTests.cu
   :language: cpp
   :start-after: example-begin kaiser-gen-test-1
   :end-before: example-end kaiser-gen-test-1
   :dedent:

.. literalinclude:: ../../../test/00_operators/GeneratorTests.cu
   :language: cpp
   :start-after: example-begin kaiser-gen-test-2
   :end-before: example-end kaiser-gen-test-2
   :dedent:

.. literalinclude:: ../../../test/00_operators/GeneratorTests.cu
   :language: cpp
   :start-after: example-begin kaiser-gen-test-3
   :end-before: example-end kaiser-gen-test-3
   :dedent:
