cmake_minimum_required(VERSION 3.16)
# Version single source of truth: bump here, `fluxcore --version`,
# bench/doctor output and the CLI smoke test all follow. Release tags
# are v${PROJECT_VERSION}.
project(fluxcore VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(FLUXCORE_NATIVE "Build non-kernel TUs with -march=native" ON)
option(FLUXCORE_STATIC "Statically link libstdc++/libgcc (and libgomp with GNU) into the fluxcore CLI, for prebuilt release tarballs" OFF)
find_package(OpenMP)

add_library(fluxcore
  src/gemv.cpp
  src/gemv_scalar.cpp
  src/gemv_avx2.cpp
  src/gemv_vnni.cpp
  src/gemv_neon.cpp
  src/expert_cache.cpp
  src/repack_store.cpp
  src/gguf.cpp
  src/tokenizer.cpp
  src/model.cpp
  src/json.cpp
  src/server.cpp)
target_include_directories(fluxcore PUBLIC include)
target_compile_options(fluxcore PRIVATE -O3 -Wall -Wextra)

# Per-ISA kernel translation units: explicit target flags, runtime CPUID
# dispatch in gemv.cpp picks the best one the host actually supports.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(src/gemv_avx2.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx2;-mfma")
  set_source_files_properties(src/gemv_vnni.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mfma;-mf16c")
  # Keep the scalar baseline honest: no auto-vectorization.
  set_source_files_properties(src/gemv_scalar.cpp PROPERTIES
    COMPILE_OPTIONS "-fno-tree-vectorize;-mno-avx512f;-mno-avx2")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  # NEON baseline: FEAT_DotProd + FP16 (every Apple Silicon chip,
  # Armv8.2+ servers). FEAT_I8MM is used via a target-attributed
  # function inside the TU and dispatched at runtime, so this one
  # binary also runs on DotProd-only cores.
  if(APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    set_source_files_properties(src/gemv_neon.cpp PROPERTIES
      COMPILE_OPTIONS "-mcpu=apple-m1")
  elseif(APPLE)
    # Upstream clang / zig cc spelling of the same baseline.
    set_source_files_properties(src/gemv_neon.cpp PROPERTIES
      COMPILE_OPTIONS "-mcpu=apple_m1")
  elseif(CMAKE_CXX_COMPILER MATCHES "zig")
    # zig cc rejects -march=armv8.2-a+...; feature spelling differs.
    set_source_files_properties(src/gemv_neon.cpp PROPERTIES
      COMPILE_OPTIONS "-mcpu=generic+dotprod+fullfp16")
  else()
    set_source_files_properties(src/gemv_neon.cpp PROPERTIES
      COMPILE_OPTIONS "-march=armv8.2-a+dotprod+fp16")
  endif()
  set_source_files_properties(src/gemv_scalar.cpp PROPERTIES
    COMPILE_OPTIONS "-fno-tree-vectorize")
else()
  # Other arch: kernel TUs compile to scalar stubs.
  set_source_files_properties(src/gemv_scalar.cpp PROPERTIES
    COMPILE_OPTIONS "-fno-tree-vectorize")
endif()
if(FLUXCORE_NATIVE)
  # AppleClang has no -march=native; -mcpu=native is its spelling.
  if(APPLE)
    set(FLUXCORE_NATIVE_FLAG "-mcpu=native")
  else()
    set(FLUXCORE_NATIVE_FLAG "-march=native")
  endif()
  set_source_files_properties(src/gemv.cpp src/expert_cache.cpp src/repack_store.cpp src/gguf.cpp src/tokenizer.cpp src/model.cpp src/json.cpp src/server.cpp PROPERTIES
    COMPILE_OPTIONS "${FLUXCORE_NATIVE_FLAG}")
endif()
# quantize_activation_batch rounds via a magic-number add that must match
# lrintf in quantize_activation bit for bit; FMA contraction of
# src*inv + magic would flip near-tie values by 1 LSB. (After the native
# block above, which would otherwise overwrite COMPILE_OPTIONS.)
set_property(SOURCE src/gemv.cpp APPEND PROPERTY
  COMPILE_OPTIONS "-ffp-contract=off")
if(OpenMP_CXX_FOUND)
  target_link_libraries(fluxcore PUBLIC OpenMP::OpenMP_CXX)
endif()
find_package(Threads REQUIRED)
target_link_libraries(fluxcore PUBLIC Threads::Threads)

add_executable(fluxcore-bench bench/bench.cpp)
target_link_libraries(fluxcore-bench PRIVATE fluxcore)
target_compile_options(fluxcore-bench PRIVATE -O3)
if(FLUXCORE_NATIVE)
  target_compile_options(fluxcore-bench PRIVATE ${FLUXCORE_NATIVE_FLAG})
endif()

add_executable(fluxcore-bench-compact bench/bench_compact.cpp)
target_link_libraries(fluxcore-bench-compact PRIVATE fluxcore)
target_compile_options(fluxcore-bench-compact PRIVATE -O3)
if(FLUXCORE_NATIVE)
  target_compile_options(fluxcore-bench-compact PRIVATE ${FLUXCORE_NATIVE_FLAG})
endif()

add_executable(fluxcore-cli apps/fluxcore_main.cpp)
set_target_properties(fluxcore-cli PROPERTIES OUTPUT_NAME fluxcore)
target_compile_definitions(fluxcore-cli PRIVATE
  FLUXCORE_VERSION="${PROJECT_VERSION}")
target_link_libraries(fluxcore-cli PRIVATE fluxcore)
target_compile_options(fluxcore-cli PRIVATE -O3)
if(FLUXCORE_NATIVE)
  target_compile_options(fluxcore-cli PRIVATE ${FLUXCORE_NATIVE_FLAG})
endif()
if(FLUXCORE_STATIC AND NOT APPLE)
  # Release tarballs: no libstdc++/libgcc/libgomp runtime dependency, so the
  # binary runs on any reasonably recent glibc. glibc itself stays dynamic.
  target_link_options(fluxcore-cli PRIVATE -static-libstdc++ -static-libgcc)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # GCC has no -static-libgomp; link the archive by path instead. It is
    # appended after libfluxcore.a, so it resolves the OpenMP symbols and
    # --as-needed drops the shared libgomp that -fopenmp would add.
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libgomp.a
      OUTPUT_VARIABLE FLUXCORE_LIBGOMP_A OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(EXISTS "${FLUXCORE_LIBGOMP_A}")
      target_link_libraries(fluxcore-cli PRIVATE "${FLUXCORE_LIBGOMP_A}")
    else()
      message(WARNING "FLUXCORE_STATIC: libgomp.a not found, OpenMP runtime stays dynamic")
    endif()
  endif()
endif()

enable_testing()
add_executable(test_gemv tests/test_gemv.cpp)
target_link_libraries(test_gemv PRIVATE fluxcore)
add_test(NAME gemv_correctness COMMAND test_gemv)

add_executable(test_gguf_tokenizer tests/test_gguf_tokenizer.cpp)
target_link_libraries(test_gguf_tokenizer PRIVATE fluxcore)
add_test(NAME gguf_tokenizer_json COMMAND test_gguf_tokenizer)

add_executable(test_prefill tests/test_prefill.cpp)
target_link_libraries(test_prefill PRIVATE fluxcore)
add_test(NAME prefill_equivalence COMMAND test_prefill)

add_executable(test_moe tests/test_moe.cpp)
target_link_libraries(test_moe PRIVATE fluxcore)
add_test(NAME moe_router COMMAND test_moe)

add_executable(test_repack_store tests/test_repack_store.cpp)
target_link_libraries(test_repack_store PRIVATE fluxcore)
add_test(NAME repack_store COMMAND test_repack_store)

add_executable(test_speculative tests/test_speculative.cpp)
target_link_libraries(test_speculative PRIVATE fluxcore)
add_test(NAME speculative COMMAND test_speculative)

add_executable(test_glimmer tests/test_glimmer.cpp)
target_link_libraries(test_glimmer PRIVATE fluxcore)
add_test(NAME glimmer_arch COMMAND test_glimmer)

# CLI smoke: --version must equal the CMake project version (guards
# against the stale hard-coded version string shipped in v0.2.0),
# doctor/help output, bench argument errors. No model file needed.
add_test(NAME cli_smoke
  COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.sh
          $<TARGET_FILE:fluxcore-cli> ${PROJECT_VERSION})
