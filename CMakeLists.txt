cmake_minimum_required(VERSION 3.25)
project(fugue LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
endif()

option(FUGUE_ASAN "Build everything with AddressSanitizer + UBSan" OFF)
option(FUGUE_TSAN "Build everything with ThreadSanitizer" OFF)

if (FUGUE_ASAN AND FUGUE_TSAN)
    message(FATAL_ERROR "FUGUE_ASAN and FUGUE_TSAN cannot be used together")
endif()

# Sanitizers must also cover llama.cpp/ggml, so they are set before add_subdirectory.
if (FUGUE_ASAN)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()
if (FUGUE_TSAN)
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
    add_link_options(-fsanitize=thread)
    # libgomp is not instrumented and floods TSan with false positives
    set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
endif()

#
# llama.cpp (library only)
#

set(LLAMA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)
if (NOT EXISTS ${LLAMA_DIR}/CMakeLists.txt)
    message(FATAL_ERROR "llama.cpp submodule is missing, run: git submodule update --init --depth 1")
endif()

set(BUILD_SHARED_LIBS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP      OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_DIR} llama.cpp EXCLUDE_FROM_ALL SYSTEM)

# cpp-httplib and nlohmann/json come vendored with llama.cpp, so their versions move with the pinned commit.
find_package(Threads REQUIRED)

add_library(fugue_httplib STATIC ${LLAMA_DIR}/vendor/cpp-httplib/httplib.cpp)
target_include_directories(fugue_httplib SYSTEM PUBLIC ${LLAMA_DIR}/vendor/cpp-httplib)
target_compile_definitions(fugue_httplib PUBLIC CPPHTTPLIB_TCP_NODELAY=1)
target_compile_options(fugue_httplib PRIVATE -w)
target_link_libraries(fugue_httplib PUBLIC Threads::Threads)

#
# fugue
#

set(FUGUE_WARNINGS -Wall -Wextra -Wpedantic -Wshadow)

# The dashboard page is compiled into the binary, so the server needs no files at run time.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/web/dashboard.html)
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/src/web/dashboard.html FUGUE_DASHBOARD_HTML)
configure_file(src/web/dashboard.cpp.in ${CMAKE_CURRENT_BINARY_DIR}/dashboard.cpp @ONLY)

add_library(fugue_core STATIC
    ${CMAKE_CURRENT_BINARY_DIR}/dashboard.cpp
    src/engine.cpp
    src/http_server.cpp
    src/metrics.cpp
    src/tokenizer.cpp
)
target_include_directories(fugue_core PUBLIC src)
target_link_libraries(fugue_core PUBLIC llama fugue_httplib nlohmann Threads::Threads)
target_compile_options(fugue_core PRIVATE ${FUGUE_WARNINGS})

add_executable(fugue src/main.cpp)
target_link_libraries(fugue PRIVATE fugue_core)
target_compile_options(fugue PRIVATE ${FUGUE_WARNINGS})

enable_testing()

add_executable(test_basics tests/test_basics.cpp)
target_link_libraries(test_basics PRIVATE fugue_core)
target_compile_options(test_basics PRIVATE ${FUGUE_WARNINGS})
add_test(NAME basics COMMAND test_basics)

# Needs a real model; skipped (exit 77) when the file is missing.
set(FUGUE_TEST_MODEL "${CMAKE_CURRENT_SOURCE_DIR}/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" CACHE FILEPATH "GGUF model for test_engine")
add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE fugue_core)
target_compile_options(test_engine PRIVATE ${FUGUE_WARNINGS})
foreach (case prefix_reuse preempt_keep_kv preempt_recompute state_and_events optimistic_under_pressure
        background_share share_under_kv_pressure turn_keeps_its_kv json_mode cancel_while_queued
        http_port_in_use http_queue_places http_workers_at_worst)
    add_test(NAME engine.${case} COMMAND test_engine ${case})
    if (EXISTS "${FUGUE_TEST_MODEL}")
        set_tests_properties(engine.${case} PROPERTIES ENVIRONMENT "FUGUE_TEST_MODEL=${FUGUE_TEST_MODEL}")
    endif()
    set_tests_properties(engine.${case} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
endforeach()
