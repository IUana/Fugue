cmake_minimum_required(VERSION 3.25)
project(lantern LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
endif()

option(LANTERN_ASAN "Build everything with AddressSanitizer + UBSan" OFF)
option(LANTERN_TSAN "Build everything with ThreadSanitizer" OFF)

if (LANTERN_ASAN AND LANTERN_TSAN)
    message(FATAL_ERROR "LANTERN_ASAN and LANTERN_TSAN cannot be used together")
endif()

# Sanitizers must also cover llama.cpp/ggml, so they are set before add_subdirectory.
if (LANTERN_ASAN)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()
if (LANTERN_TSAN)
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

add_library(lantern_httplib STATIC ${LLAMA_DIR}/vendor/cpp-httplib/httplib.cpp)
target_include_directories(lantern_httplib SYSTEM PUBLIC ${LLAMA_DIR}/vendor/cpp-httplib)
target_compile_definitions(lantern_httplib PUBLIC CPPHTTPLIB_TCP_NODELAY=1)
target_compile_options(lantern_httplib PRIVATE -w)
target_link_libraries(lantern_httplib PUBLIC Threads::Threads)

#
# lantern
#

set(LANTERN_WARNINGS -Wall -Wextra -Wpedantic -Wshadow)

add_library(lantern_core STATIC
    src/engine.cpp
    src/http_server.cpp
    src/metrics.cpp
    src/tokenizer.cpp
)
target_include_directories(lantern_core PUBLIC src)
target_link_libraries(lantern_core PUBLIC llama lantern_httplib nlohmann Threads::Threads)
target_compile_options(lantern_core PRIVATE ${LANTERN_WARNINGS})

add_executable(lantern src/main.cpp)
target_link_libraries(lantern PRIVATE lantern_core)
target_compile_options(lantern PRIVATE ${LANTERN_WARNINGS})

enable_testing()

add_executable(test_basics tests/test_basics.cpp)
target_link_libraries(test_basics PRIVATE lantern_core)
target_compile_options(test_basics PRIVATE ${LANTERN_WARNINGS})
add_test(NAME basics COMMAND test_basics)

# Needs a real model; skipped (exit 77) when the file is missing.
set(LANTERN_TEST_MODEL "${CMAKE_CURRENT_SOURCE_DIR}/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" CACHE FILEPATH "GGUF model for test_engine")
add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE lantern_core)
target_compile_options(test_engine PRIVATE ${LANTERN_WARNINGS})
add_test(NAME engine COMMAND test_engine)
if (EXISTS "${LANTERN_TEST_MODEL}")
    set_tests_properties(engine PROPERTIES ENVIRONMENT "LANTERN_TEST_MODEL=${LANTERN_TEST_MODEL}")
endif()
set_tests_properties(engine PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
