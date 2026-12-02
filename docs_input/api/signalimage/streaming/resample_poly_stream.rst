.. _make_resample_poly_stream_func:

make_resample_poly_stream
=========================

Streaming polyphase resampler: resample a signal delivered in segments,
equivalent to a one-shot :ref:`resample_poly <resample_poly_func>` over the
concatenated stream

A batched object resamples a batch of independent streams using a shared
filter, running one batched transform per call; see :ref:`streaming` for the
batching rules.

.. versionadded:: 1.1.0

.. doxygenstruct:: matx::ResamplePolyStreamParams
   :members:

.. doxygenfunction:: matx::make_resample_poly_stream(const FilterOp &filter, const ResamplePolyStreamParams &params, Exec exec)
.. doxygenfunction:: matx::make_resample_poly_stream(const FilterOp &filter, const ResamplePolyStreamParams &params, const index_t (&batch_shape)[BATCH_RANK], Exec exec)
.. doxygenfunction:: matx::make_resample_poly_stream(const FilterOp &filter, const ResamplePolyStreamParams &params, const cuda::std::array<index_t, BATCH_RANK> &batch_shape, Exec exec)

.. doxygenclass:: matx::ResamplePolyStream
   :members:

Examples
~~~~~~~~

.. literalinclude:: ../../../../examples/streaming.cu
   :language: cpp
   :start-after: example-begin resample_poly_stream-1
   :end-before: example-end resample_poly_stream-1
   :dedent:

.. literalinclude:: ../../../../examples/streaming.cu
   :language: cpp
   :start-after: example-begin resample_poly_stream-2
   :end-before: example-end resample_poly_stream-2
   :dedent:

A batched object resamples several streams per call:

.. literalinclude:: ../../../../examples/streaming.cu
   :language: cpp
   :start-after: example-begin resample_poly_stream-3
   :end-before: example-end resample_poly_stream-3
   :dedent:

.. literalinclude:: ../../../../examples/streaming.cu
   :language: cpp
   :start-after: example-begin resample_poly_stream-4
   :end-before: example-end resample_poly_stream-4
   :dedent:
