.. _make_channelize_poly_stream_func:

make_channelize_poly_stream
===========================

Streaming polyphase channelizer: channelize a signal delivered in segments,
equivalent to a one-shot :ref:`channelize_poly <channelize_poly_func>` over
the concatenated stream

A batched object channelizes a batch of independent streams (for example,
several antennas) using a shared filter, writing
``[batch..., blocks, num_channels]`` outputs; see :ref:`streaming` for the
batching rules.

.. versionadded:: 1.1.0

.. doxygenstruct:: matx::ChannelizePolyStreamParams
   :members:

.. doxygenfunction:: matx::make_channelize_poly_stream(const FilterOp &filter, const ChannelizePolyStreamParams &params, Exec exec)
.. doxygenfunction:: matx::make_channelize_poly_stream(const FilterOp &filter, const ChannelizePolyStreamParams &params, const index_t (&batch_shape)[BATCH_RANK], Exec exec)
.. doxygenfunction:: matx::make_channelize_poly_stream(const FilterOp &filter, const ChannelizePolyStreamParams &params, const cuda::std::array<index_t, BATCH_RANK> &batch_shape, Exec exec)

.. doxygenclass:: matx::ChannelizePolyStream
   :members:

Examples
~~~~~~~~

.. literalinclude:: ../../../../examples/streaming.cu
   :language: cpp
   :start-after: example-begin channelize_poly_stream-1
   :end-before: example-end channelize_poly_stream-1
   :dedent:

.. literalinclude:: ../../../../examples/streaming.cu
   :language: cpp
   :start-after: example-begin channelize_poly_stream-2
   :end-before: example-end channelize_poly_stream-2
   :dedent:

A batched object channelizes several streams per call, writing
``[batch, blocks, num_channels]`` frames:

.. literalinclude:: ../../../../examples/streaming.cu
   :language: cpp
   :start-after: example-begin channelize_poly_stream-3
   :end-before: example-end channelize_poly_stream-3
   :dedent:

.. literalinclude:: ../../../../examples/streaming.cu
   :language: cpp
   :start-after: example-begin channelize_poly_stream-4
   :end-before: example-end channelize_poly_stream-4
   :dedent:
