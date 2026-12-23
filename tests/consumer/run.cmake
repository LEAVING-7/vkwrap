if(NOT DEFINED VKWRAP_SOURCE_DIR
   OR NOT DEFINED CONSUMER_SOURCE_DIR
   OR NOT DEFINED CONSUMER_BINARY_DIR
   OR NOT DEFINED CMAKE_GENERATOR)
    message(FATAL_ERROR "consumer test script is missing required arguments")
endif()

file(REMOVE_RECURSE "${CONSUMER_BINARY_DIR}")

set(configure_command
    "${CMAKE_COMMAND}"
    -S "${CONSUMER_SOURCE_DIR}"
    -B "${CONSUMER_BINARY_DIR}"
    -G "${CMAKE_GENERATOR}"
    "-DVKWRAP_SOURCE_DIR=${VKWRAP_SOURCE_DIR}")
if(DEFINED CMAKE_BUILD_TYPE AND NOT CMAKE_BUILD_TYPE STREQUAL "")
    list(APPEND configure_command "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")
endif()
if(DEFINED CMAKE_C_COMPILER AND NOT CMAKE_C_COMPILER STREQUAL "")
    list(APPEND configure_command "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}")
endif()
if(DEFINED CMAKE_CXX_COMPILER AND NOT CMAKE_CXX_COMPILER STREQUAL "")
    list(APPEND configure_command "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}")
endif()
if(DEFINED CMAKE_MAKE_PROGRAM AND NOT CMAKE_MAKE_PROGRAM STREQUAL "")
    list(APPEND configure_command "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}")
endif()
if(DEFINED CMAKE_GENERATOR_PLATFORM AND NOT CMAKE_GENERATOR_PLATFORM STREQUAL "")
    list(APPEND configure_command -A "${CMAKE_GENERATOR_PLATFORM}")
endif()
if(DEFINED CMAKE_GENERATOR_TOOLSET AND NOT CMAKE_GENERATOR_TOOLSET STREQUAL "")
    list(APPEND configure_command -T "${CMAKE_GENERATOR_TOOLSET}")
endif()

execute_process(COMMAND ${configure_command} RESULT_VARIABLE configure_result)
if(NOT configure_result EQUAL 0)
    message(FATAL_ERROR "consumer configure failed (${configure_result})")
endif()

set(build_command "${CMAKE_COMMAND}" --build "${CONSUMER_BINARY_DIR}")
if(DEFINED CMAKE_BUILD_TYPE AND NOT CMAKE_BUILD_TYPE STREQUAL "")
    list(APPEND build_command --config "${CMAKE_BUILD_TYPE}")
endif()

execute_process(COMMAND ${build_command} RESULT_VARIABLE build_result)
if(NOT build_result EQUAL 0)
    message(FATAL_ERROR "consumer build failed (${build_result})")
endif()
