.. _nvtx-profiling:

NVTX Profiling
##############

Overview
--------
MatX provides an NVTX API to enable native compile-in profiling capabilities. The MatX NVTX API enable a user to 
easily profile all MatX calls using built-in NVTX ranges, while also providing a convenient API for the user to insert 
custom ranges in their own code. This API provides many convenience features such as:

- A convenient compile-in/compile-out MACRO based API 
- verbosity levels allowing varying levels of profiling detail
- Deterministic colors based on source file, line, and range text
- Automatic scope management and range naming 
- Overloaded API for manual range specification

The MatX NVTX API is implemented as a set of C++ Macros, allowing the user to compile all calls out of the project for 
maximum performance when profiling is not needed. 

Enabling NVTX API and Setting Log Level
---------------------------------------
To enable the NVTX Profiling API, simple compile with the ``MATX_NVTX_FLAGS=ON`` enabled in the cmake command.
Once the flags are enabled at compile time, the project defaults to logging at the API level, which will provide NVTX
ranges for all MatX API calls. If another logging level is desired, this can be changed using the ``matx::setNVTXLogLevel()`` call. 
Possible log levels are defined in ``matx_nvxtLogLevels``.

Automatic execution locations
-----------------------------
With NVTX enabled, ``.run()`` ranges retain the expression description as their
label and attach the call site as structured NVTX payload attributes named
``file`` (a registered string) and ``line`` (an unsigned 32-bit integer), in the
``source location`` schema. No extra annotation is needed:

.. code-block:: cpp

    (y = sin(x)).run();       // Payload contains this file and line
    (y = sin(x)).run(exec);   // Also supported with an explicit executor

The stream and event overloads also capture the caller's location and forward
it to the executor overload. Location capture uses C++20 ``std::source_location``
when the header and library feature are available. Otherwise, ``.run()`` still
works but omits the source payload and determines colors from range text alone.
Manual range macros retain file/line payloads using ``__FILE__`` and ``__LINE__``
on those toolchains. Define ``MATX_DISABLE_STD_SOURCE_LOCATION`` to exercise
this NVTX fallback on a modern compiler. This fallback does not remove other
MatX dependencies on C++20 facilities such as ``std::format``. NVTX-enabled
builds also require ``nvtx3/nvToolsExtPayload.h``. Use a profiler with structured
NVTX payload support to inspect the attributes (verified with Nsight Systems
2026.3.2). The file
name is the compiler-provided path. For expressions constructed separately,
the location identifies the ``.run()`` call, rather than expression construction.
For multiline expressions, the compiler may report the expression's first line.
The range covers host execution and asynchronous work submission; it does not
add GPU synchronization. During CUDA graph capture it describes capture-time
submission, rather than individual graph replays. Payload registration and
attachment are compiled out when ``MATX_NVTX_FLAGS`` is disabled.

All ``MATX_NVTX_START_RANGE`` overloads also attach the same payload automatically,
using the location where the range starts. This applies to returned handles,
explicit logging levels, and explicit range IDs. Labels and
``MATX_NVTX_END_RANGE`` usage are unchanged:

.. code-block:: cpp

    int id = MATX_NVTX_START_RANGE("Processing");
    // ... work ...
    MATX_NVTX_END_RANGE(id);

    MATX_NVTX_START_RANGE("Processing", matx::MATX_NVTX_LOG_USER, 42);
    // ... work ...
    MATX_NVTX_END_RANGE(42);

To include payload values in an Nsight Systems SQLite export:

.. code-block:: shell

    nsys export --type sqlite --include-json=true -o profile.sqlite profile.nsys-rep

The exported ``NVTX_EVENTS.jsonText`` contains the payload fields. Registered
file strings are represented by IDs referencing the ``StringIds`` table.

Using the NVTX API
------------------
The MatX NVTX API consists of two modes: auto managed, and manual range. The auto-managed API will automatically match the NVTX range to 
the scope in which it is declared, establishing the NVTX range from the call’s instantiation to the end of its parent scope. Only a single 
call is needed, with optional inputs defined below. If no message is provided, the call defaults to using the calling function’s name as 
the NVTX range’s message.

The Manual Range NVTX API requires the user to make a call to the NVTX API at both the beginning and end of the desired range. The Manual 
Range API uses a user defined handle (int) to reference the NVTX range. A Manual NVTX Range can be fully qualified, or the user can allow the API to auto-enumerate the range. 
If the user chooses to allow the API to define the handle, an int is returned from the call for the user.

.. note::
  If a user chooses to use a manual range, they must manually call ``MATX_NVTX_END_RANGE(RANGE_HANDLE)``, or the range will not terminate until the end of execution.

NVTX Examples
-------------

.. list-table::
  :widths: 60 40
  :header-rows: 1
  
  * - Command 
    - Result
  * - MATX_NVTX_START("")
    - NVTX range scoped to this function, named the same as function with log level of User 
  * - MATX_NVTX_START("MY_MESSAGE")
    - NVTX range scoped to this function, named “MY_MESSAGE” with log level of User
  * - MATX_NVTX_START("MY_MESSAGE", matx::MATX_NVTX_LOG_API )
    - NVTX range scoped to this function, named “MY_MESSAGE” with log level of API
  * - MATX_NVTX_START_SOURCE("MY_MESSAGE", matx::MATX_NVTX_LOG_API, loc)
    - Scope-managed range with a source payload from a ``matx::detail::SourceLocation`` variable named ``loc``
  * - MATX_NVTX_START_RANGE( "MY_MESSAGE" )
    - NVTX range with manual scope, named “MY_MESSAGE”, log level of User, and an auto-enumerated handle
  * - MATX_NVTX_START_RANGE( "MY_MESSAGE", matx_nvxtLogLevels::MATX_NVTX_LOG_INTERNAL )
    - NVTX range with manual scope, named “MY_MESSAGE”, log level of Internal, and an auto-enumerated handle    
  * - MATX_NVTX_START_RANGE( "MY_MESSAGE", matx_nvxtLogLevels::MATX_NVTX_LOG_USER, 1 )
    - NVTX range with manual scope, named “MY_MESSAGE”, log level of USER, and handle ID of 1
  * - MATX_NVTX_END_RANGE(1)
    - Ends the NVTX range of range with a handle of 1 used in NVTX_START_RANGE        
    
Code examples are provided in the ``simple_radar_pipeline`` code to show user utilization of the MatX NVTX API. 

MatX NVTX API 
-------------
.. doxygenfunction:: matx::setNVTXLogLevel
.. doxygenfunction:: matx::registerEvent
.. doxygenfunction:: matx::endEvent

MatX NVTX Logging Levels
------------------------
.. doxygenenum:: matx::matx_nvxtLogLevels

MatX NVTX Auto Range Colors
---------------------------
Range colors are computed from a fixed hash of the compiler-provided source file
path, line number, and displayed range text (or function name for empty messages).
The same key receives the same opaque ARGB color across executions, independent
of call order and logging level. For ``.run()`` ranges the forwarded user location
is used; when standard source-location capture is available, ordinary
``MATX_NVTX_START`` ranges use their macro location for color even when no
source payload is attached. Without location capture, colors depend on text
alone. Colors use RGB channels between 64 and
223. Distinct keys can share a color. Moving a call or changing a build's source
path can change its color. No mutable color counter is used.

The legacy palette remains available but is no longer used for automatic colors:

.. doxygenvariable:: matx::nvtxColors    
