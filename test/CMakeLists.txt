cmake_minimum_required(VERSION 3.18)

include(00_operators/CMakeLists.txt)
list(TRANSFORM OPERATOR_TEST_FILES PREPEND "00_operators/")

set (test_sources
    00_misc/AllocatorTests.cu
    00_misc/CapabilitiesTests.cu
    00_misc/ClearCacheTests.cu
    00_misc/CudaExecutorCommonTests.cu
    00_misc/DeviceAttributeCacheTests.cu
    00_misc/ErrorTests.cu
    00_misc/FloatFloatTests.cu
    00_misc/GridDimTests.cu
    00_misc/HalfComplexTests.cu
    00_misc/HalfTests.cu
    00_misc/ProfilingTests.cu
    00_misc/PropertyTests.cu
    00_misc/TensorAccessorTests.cu
    00_tensor/BasicTensorTests.cu
    00_tensor/DLPackTests.cu
    00_tensor/MakeTensorTests.cu
    00_tensor/MinimalTensorTests.cu
    00_tensor/CUBTests.cu
    00_tensor/Storage.cu
    00_tensor/ViewTests.cu
    00_tensor/VizTests.cu
    00_tensor/TensorCreationTests.cu
    00_tensor/EinsumTests.cu
    00_tensor/DynamicTensorTests.cu
    00_tensor/DistributedTensorTests.cu
    00_tensor/DistributedTensorMultiGpuTests.cu
    ${OPERATOR_TEST_FILES}
    00_operators/GeneratorTests.cu
    00_operators/PWelch.cu
    00_operators/ReductionTests.cu
    00_transform/ConvCorr.cu
    00_transform/MatMul.cu
    00_transform/ChannelizePoly.cu
    00_transform/Copy.cu
    00_transform/Cov.cu
    00_transform/FFT.cu
    00_transform/Norm.cu
    00_transform/ResamplePoly.cu
    00_transform/SarBp.cu
    00_transform/StreamingConv.cu
    00_transform/StreamingResample.cu
    00_transform/StreamingChannelize.cu
    00_transform/StreamingBuffer.cu
    00_transform/Solve.cu
    00_solver/Cholesky.cu
    00_solver/LU.cu
    00_solver/QR.cu
    00_solver/QR2.cu
    00_solver/QREcon.cu
    00_solver/SolverStatus.cu
    00_solver/SVD.cu
    00_solver/Eigen.cu
    00_solver/Det.cu
    00_solver/Inverse.cu
    00_solver/SolveDense.cu
    00_solver/Pinv.cu
    00_operators/PythonEmbed.cu
    00_io/FileIOTests.cu
    00_io/PrintTests.cu
    00_io/NvtxTests.cu
    01_radar/MultiChannelRadarPipeline.cu
    01_radar/MVDRBeamformer.cu
    01_radar/ambgfun.cu
    01_radar/dct.cu
    00_sparse/Basic.cu
    00_sparse/Convert.cu
    00_sparse/Dia.cu
    00_sparse/Matmul.cu
    00_sparse/Matvec.cu
    00_sparse/Solve.cu
)

# Some of <00_io> tests need csv files and binaries which all
# are located under 'CMAKE_CURRENT_SOURCE_DIR/00_io'. When calling the test
# executable <matx_test> from its location in 'CMAKE_BINARY_DIR/test' the
# search paths according <FileIOTests.cu> are
# '../test/00_io/small_csv_comma_nh.csv' and
# '../test/00_io/small_csv_complex_comma_nh.csv' respectively. Therefore
# they must be copied to the correct location:
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/test/00_io)
file(COPY
	${CMAKE_CURRENT_SOURCE_DIR}/00_io/small_csv_comma_nh.csv
	DESTINATION ${CMAKE_BINARY_DIR}/test/00_io
)
file(COPY
	${CMAKE_CURRENT_SOURCE_DIR}/00_io/small_csv_complex_comma_nh.csv
	DESTINATION ${CMAKE_BINARY_DIR}/test/00_io
)
file(COPY
	${CMAKE_CURRENT_SOURCE_DIR}/00_io/test.mat
	DESTINATION ${CMAKE_BINARY_DIR}/test/00_io
)
file(COPY
	${CMAKE_CURRENT_SOURCE_DIR}/00_io/test.npy
	DESTINATION ${CMAKE_BINARY_DIR}/test/00_io
)

# Find proprietary parameters
file (GLOB_RECURSE proprietary_sources ../proprietary/*/tests/*.cu)
foreach (ptest ${proprietary_sources})
    get_filename_component(incdir ${ptest} DIRECTORY)
    list(APPEND proprietary_inc_list ${incdir}/../examples)
endforeach()

set(target_inc ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/../examples/ ${proprietary_inc_list})
set(system_inc ${CUTLASS_INC} ${GTEST_INC_DIRS} ${pybind11_INCLUDE_DIR} ${PYTHON_INCLUDE_DIRS})

enable_testing()

# Function to create individual test executables
function(create_test_executable test_file)
    # Get the filename without path and extension for the target name
    get_filename_component(test_name ${test_file} NAME_WE)
    # Get the directory to make target names unique
    get_filename_component(test_dir ${test_file} DIRECTORY)
    string(REPLACE "/" "_" test_dir_clean ${test_dir})
    set(target_name "test_${test_dir_clean}_${test_name}")

    # Create executable with main.cu and the specific test file
    add_executable(${target_name} main.cu ${test_file})

    # Set all the flags/other properties
    set_property(TARGET ${target_name} PROPERTY ENABLE_EXPORTS 1)

    if (DEFINED cupy_PYTHON_PACKAGE)
        target_compile_definitions(${target_name} PRIVATE CUPY_INSTALLED)
    endif()

    if (MSVC)
        # /W4 and /WX must be wrapped in -Xcompiler for CUDA source files.
        # nvcc does not recognize MSVC-style /flags as its own options; passing them
        # directly without -Xcompiler causes nvcc to treat them as extra input files,
        # triggering "A single input file is required for a non-link phase".
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/W4>
            $<$<COMPILE_LANGUAGE:CXX>:/WX>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/WX>
            # /wd4459: local declaration hides global — triggered inside Google Test's
            # gtest-matchers.h header; cannot be fixed in MatX.
            $<$<COMPILE_LANGUAGE:CXX>:/wd4459>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4459>
            # /wd4244: conversion from int64/int to float/double — triggered by
            # intentional (TestType)(Size() * ...) casts in typed tests and by
            # GTest macro internals when comparing mixed integer/float types.
            $<$<COMPILE_LANGUAGE:CXX>:/wd4244>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4244>
            # /wd4189: local variable initialized but not referenced. Triggered by
            # constexpr/helper values in MatX and third-party CCCL/CUB headers.
            $<$<COMPILE_LANGUAGE:CXX>:/wd4189>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4189>
        )

        matx_suppress_msvc_dynamic_runtime_mismatch(${target_name} PRIVATE)
    else()
        target_compile_options(${target_name} PRIVATE ${WARN_FLAGS})
        target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${MATX_CUDA_FLAGS}>)

        # GCC 13 can diagnose a potential null dereference in Thrust's inlined
        # OpenMP reductions when compiling optimized CUDA test code.
        if (CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND
            CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND IS_NVCPP EQUAL -1 AND
            CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "13" AND
            CMAKE_CXX_COMPILER_VERSION VERSION_LESS "14")
            target_compile_options(${target_name} PRIVATE
                "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xcompiler=-Wno-error=null-dereference>"
            )
        endif()
    endif()

    target_include_directories(${target_name} PRIVATE "${target_inc}")
    target_include_directories(${target_name} SYSTEM PRIVATE "${system_inc}")
    target_link_libraries(${target_name} PRIVATE matx::matx) # Transitive properties
    target_link_libraries(${target_name} PRIVATE gtest)

    add_test(NAME ${target_name} COMMAND ${target_name})
    set_tests_properties(${target_name} PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )
endfunction()

# Create individual executables for each test file
foreach(test_file ${test_sources})
    create_test_executable(${test_file})
endforeach()

target_sources(test_00_tensor_MinimalTensorTests PRIVATE
    00_tensor/MinimalTensorBeforeMatx.cu
    00_tensor/MinimalTensorAfterMatx.cu)

add_library(test_minimal_tensor_host OBJECT 00_tensor/MinimalTensorHost.cpp)
target_link_libraries(test_minimal_tensor_host PRIVATE matx::matx)
add_dependencies(test_00_tensor_MinimalTensorTests test_minimal_tensor_host)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME test_00_tensor_MinimalTensorIncludes
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/00_tensor/MinimalTensorIncludes.py)

# Create individual executables for proprietary tests
foreach(test_file ${proprietary_sources})
    create_test_executable(${test_file})
endforeach()

# Number of test jobs to run in parallel
set(CTEST_PARALLEL_JOBS 4)

set_tests_properties(test_00_misc_ClearCacheTests PROPERTIES RUN_SERIAL TRUE)
set_tests_properties(test_00_tensor_DistributedTensorMultiGpuTests PROPERTIES
    LABELS "multi_gpu" RUN_SERIAL TRUE)

# Keep the intended multi-node assignment semantics visible in CTest until a
# communicator-backed two-rank launcher is available.
add_test(
    NAME test_00_tensor_DistributedTensorTwoRankMaterialization
    COMMAND $<TARGET_FILE:test_00_tensor_DistributedTensorMultiGpuTests>
            --gtest_also_run_disabled_tests
            --gtest_filter=DistributedTensorMultiGpu.DISABLED_ReplicatedTwoRankMaterialization
)
set_tests_properties(
    test_00_tensor_DistributedTensorTwoRankMaterialization
    PROPERTIES DISABLED TRUE LABELS "multi_node;future"
)

# Create a legacy matx_test script for CI compatibility
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/matx_test.sh
    ${CMAKE_CURRENT_BINARY_DIR}/matx_test
    COPYONLY
)
# Make the script executable
file(CHMOD ${CMAKE_CURRENT_BINARY_DIR}/matx_test
    PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                GROUP_READ GROUP_EXECUTE
                WORLD_READ WORLD_EXECUTE)

# Add a custom target to run CTest from the main build directory
add_custom_target(test
    COMMAND ${CMAKE_CTEST_COMMAND} -j${CTEST_PARALLEL_JOBS} --output-on-failure
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Running all MatX tests in parallel (${CTEST_PARALLEL_JOBS} cores)"
    VERBATIM
)
