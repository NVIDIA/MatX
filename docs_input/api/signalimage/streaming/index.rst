.. _streaming:

Streaming
#########

Streaming objects process arbitrarily long signals delivered in segments. An
object is constructed once via its ``make_*_stream()`` factory, then fed
segments of any (possibly varying) size with ``feed()``. A final ``flush()`` is called
at the end of the stream to emit any trailing outputs. ``flush()`` ends the stream:
further ``flush()`` calls return 0, and ``feed()`` throws until
``reset()`` starts a new stream. The concatenation of the
produced outputs equals a single one-shot call of the corresponding transform
over the whole signal, with a few caveats as documented for each streaming object.
Each object owns only a small history buffer that scales with the filter and some
object parameters (e.g., the downsampling factor for ``resample_poly``). No object-owned
allocation scales directly with the segment size.
All work runs asynchronously on the executor bound at construction.

The canonical pattern sizes one reusable output buffer with
``max_output(largest_input_segment_size)`` and passes it to every ``feed()`` and
``flush()`` call. Each call writes its outputs to the front of that buffer and
returns the number written (which may be 0). Consume the produced region
``slice(out, {0}, {count})`` before reusing the buffer. Note that zero-sized slices
are not valid, so check ``count > 0`` before creating and using the slice.
This pattern prevents any dynamic memory allocation for the outputs during the streaming operation.
See ``examples/streaming.cu`` for complete programs.

Batching
--------

Every streaming object can run a batch of independent streams, for
example one resampler per receiver channel. Pass the batch shape to the factory
after the parameters, e.g. ``make_resample_poly_stream<float>(h, {.up = 3, .down = 2}, {B}, exec)``.
Segments and outputs then carry the batch dimensions first and time last:
``feed()`` takes a ``[batch..., n]`` segment and writes ``[batch..., count]``
outputs (``[batch..., count, num_channels]`` for the channelizer). Every stream
of the batch shares the filter and receives the same number of new samples per
call, so each call returns one count that applies to every stream, and
``reset()`` and ``flush()`` act on the whole batch. Each call runs a single
batched transform over all streams rather than one per stream, and each batch
row of the concatenated output equals the one-shot transform over that row's
signal, under the same conditions as for an unbatched object (for
:ref:`make_conv1d_stream <make_conv1d_stream_func>`, a signal at least as long
as the filter unless the mode is FULL). The retained history holds one row per
stream. The batch shape is fixed at construction and every extent must be
positive. A segment or output buffer whose batch dimensions differ from the
stream's is rejected with ``matxInvalidSize`` before any work is queued.

The fast two-segment read of ``[history | segment]`` on CUDA executors applies
to batched segments that are tensor views with a unit stride in time. Other
segments (e.g. strided views or computed operators such as ``remap`` of a
subset of rows) are read through ``concat``. They give the same results but
can be significantly slower per sample, so in a hot loop it may be faster to
gather such rows into a contiguous tensor first and feed that.

.. toctree::
   :maxdepth: 1
   :glob:

   *
