.. _write_mat_func:

write_mat
=========

Write one or more variables to a MAT file

.. note::
   Enable file I/O with ``-DMATX_EN_FILEIO=ON`` and install NumPy and SciPy

The tensor overload writes one variable under the name passed in ``var``.
The map overload writes each entry as a named variable. A map of tensors can
hold different shapes of one C++ tensor type. Use a ``std::variant`` as the map
value type to mix tensor types or ranks. Map keys must be nonempty UTF-8 names
with characters representable in Latin-1, without embedded NUL bytes or a leading
``_``. MatX checks these names before opening the output file. Both overloads
replace an existing file at the given path.


.. versionadded:: 0.3.0
.. doxygenfunction:: write_mat(const TensorType &t, const std::string fname, const std::string var)
.. doxygenfunction:: write_mat(const std::map<std::string, TensorType> &tensors, const std::string &filename)

Examples
~~~~~~~~

.. literalinclude:: ../../../test/00_io/FileIOTests.cu
   :language: cpp
   :start-after: example-begin write_mat-test-1
   :end-before: example-end write_mat-test-1
   :dedent:

To save two tensors in one file, pass a map from MATLAB variable names to the
tensors. The tensor data must be host-accessible, and any pending GPU writes
must finish before the call.

.. literalinclude:: ../../../test/00_io/FileIOTests.cu
   :language: cpp
   :start-after: example-begin write_mat-map
   :end-before: example-end write_mat-map
   :dedent:

To save a ``float`` matrix and an ``int16_t`` tensor of rank three together,
declare a ``std::variant`` containing both tensor types.

.. literalinclude:: ../../../test/00_io/FileIOTests.cu
   :language: cpp
   :start-after: example-begin write_mat-mixed-map
   :end-before: example-end write_mat-mixed-map
   :dedent:
