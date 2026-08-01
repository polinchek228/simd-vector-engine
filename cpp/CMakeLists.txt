cmake_minimum_required(VERSION 3.20)
project(simd_vector_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---------------------------------------------------------------- Архитектура
if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64|i686|x86)")
  set(SVE_ARCH_X86 ON)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(aarch64|arm64|ARM64)")
  set(SVE_ARCH_ARM ON)
endif()

set(SVE_SOURCES
  src/cpu.cpp
  src/dispatch.cpp
  src/parallel.cpp
  src/kernels_scalar.cpp
)

# std::thread: на Linux тянет -pthread, на Windows — no-op.
# THREADS_PREFER_PTHREAD_FLAG даёт именно -pthread, а не голый -lpthread
# (важно для GCC: -pthread ещё и выставляет _REENTRANT).
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

if(SVE_ARCH_X86)
  list(APPEND SVE_SOURCES src/kernels_avx2.cpp src/kernels_avx512.cpp)
elseif(SVE_ARCH_ARM)
  list(APPEND SVE_SOURCES src/kernels_neon.cpp)
endif()

add_library(sve STATIC ${SVE_SOURCES})
target_include_directories(sve PUBLIC include)
target_link_libraries(sve PUBLIC Threads::Threads)

if(SVE_ARCH_X86)
  target_compile_definitions(sve PUBLIC SVE_X86)
elseif(SVE_ARCH_ARM)
  target_compile_definitions(sve PUBLIC SVE_ARM)
endif()

# --------------------------------------------------- Общие флаги оптимизации
# ВАЖНО: baseline ЦЕЛЕНАПРАВЛЕННО остаётся узким (SSE2). Никаких
# -march=native глобально: иначе двоичный файл упадёт с #UD на чужом CPU,
# и весь смысл рантайм-диспетчера теряется.
if(MSVC)
  # /utf-8 обязателен: исходники в UTF-8, без него MSVC читает их как CP-1251/1252
  # и русские строковые литералы превращаются в мусор (warning C4566).
  add_compile_options(/utf-8)
  target_compile_options(sve PRIVATE /O2 /Oi /GL /fp:fast /W4)
else()
  target_compile_options(sve PRIVATE -O3 -fno-math-errno -Wall -Wextra)
endif()

# ------------------------------------- ПОФАЙЛОВЫЕ ФЛАГИ ISA (ядро диспетчера)
# Только так можно собрать AVX-512 код в одном бинарнике со скалярным.
if(SVE_ARCH_X86)
  if(MSVC)
    set_source_files_properties(src/kernels_avx2.cpp   PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties(src/kernels_avx2.cpp   PROPERTIES COMPILE_OPTIONS "-mavx2")
    set_source_files_properties(src/kernels_avx512.cpp
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl")
  endif()
endif()

add_executable(bench src/bench.cpp)
target_link_libraries(bench PRIVATE sve)
if(MSVC)
  target_compile_options(bench PRIVATE /O2)
else()
  target_compile_options(bench PRIVATE -O3)
endif()
