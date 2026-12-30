.. _resample_poly_func:

resample_poly
=============

Polyphase resampler with configurable upsampling and downsampling factors.
The resampled signal is complex when either the signal or the filter has a
supported complex floating-point type.

.. versionadded:: 0.6.0

.. doxygenfunction:: matx::resample_poly(const InType &in, const FilterType &f, index_t up, index_t down)

Examples
~~~~~~~~

.. literalinclude:: ../../../../test/00_transform/ResamplePoly.cu
   :language: cpp
   :start-after: example-begin resample_poly-test-1
   :end-before: example-end resample_poly-test-1
   :dedent:

