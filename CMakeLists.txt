# The rdna3_int4 kernel library for Radiance.
#
#   GPU build      -DCMAKE_PREFIX_PATH=<installed radiance> -DRADIANCE_SRC=<its source tree>
#   CPU check      -DRX_CPU_CHECK=ON -DRADIANCE_SRC=<source tree>   (clang++, no ROCm, no card)
#
# scripts/build.sh and scripts/check_cpu.sh run these.
cmake_minimum_required(VERSION 3.21)
option(RX_CPU_CHECK "Build only the CPU emulation test" OFF)
project(rdna3_int4 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Radiance's weight decoder and stored-form code are included from its source tree. They must match
# the installation the plugin loads into, so point this at the tree that was built.
set(RADIANCE_SRC "" CACHE PATH "The Radiance source tree")
set(R3D ${RADIANCE_SRC}/libr3d)
foreach(f abi/rad_abi.h libr3d/r3dh_iqr_dec.h libr3d/r3dh_iqr_layout.cpp libr3d/r3dh_hsimd_kernels.cpp
          kernelcommon/rad_gpu_iqr_dec.h cmake/RadSimdLevels.cmake)
  if(NOT EXISTS ${RADIANCE_SRC}/${f})
    message(FATAL_ERROR "RADIANCE_SRC='${RADIANCE_SRC}' has no ${f}. Give the Radiance source tree "
                        "(written against 2.13.0).")
  endif()
endforeach()

set(RX_UNITS src/rx_table.hip src/rx_trellis_row_lo.hip src/rx_trellis_row_hi.hip src/rx_trellis_grp.hip)
set(RX_HOST src/rx_rows.cpp ${R3D}/r3dh_iqr_layout.cpp ${R3D}/r3dh_hsimd.cpp)
include(${RADIANCE_SRC}/cmake/RadSimdLevels.cmake)
rad_simd_level_objects(rx_hsimd ${R3D}/r3dh_hsimd_kernels.cpp RX_HSIMD
                       DEFINE R3DH_HSIMD_LEVEL INCLUDES ${R3D} ${RADIANCE_SRC}/abi)

if(RX_CPU_CHECK)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "The CPU check needs clang++ (its vector types); ROCm ships one in llvm/bin.")
  endif()
  find_package(Threads REQUIRED)
  set_source_files_properties(${RX_UNITS} PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-xc++")
  add_executable(check_cpu tests/check_cpu.cpp ${RX_UNITS} ${RX_HOST} ${RX_HSIMD})
  target_include_directories(check_cpu PRIVATE tests/emu src ${R3D} ${RADIANCE_SRC}/abi)
  # -fmax-type-align: the card's loads take 4-byte alignment, a CPU's vector loads do not
  target_compile_options(check_cpu PRIVATE -O2 -ffp-contract=off -fmax-type-align=4 -w)
  target_link_libraries(check_cpu PRIVATE Threads::Threads)
  return()
endif()

enable_language(HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

file(STRINGS ${RADIANCE_SRC}/abi/rad_abi.h _abi REGEX "^#define[ \t]+RAD_ABI_VERSION[ \t]")
string(REGEX MATCH "[0-9]+" _abi "${_abi}")
if(NOT _abi STREQUAL RADIANCE_ABI_VERSION)
  message(FATAL_ERROR "RADIANCE_SRC is plugin interface ${_abi}, the installed radiance "
                      "${RADIANCE_ABI_VERSION}. Use the source tree it was built from.")
endif()

rad_plugin_gpu_targets(RX_GPU_TARGETS "^gfx110[0-3]$" "^gfx11-generic$")
if(NOT RX_GPU_TARGETS)
  message(FATAL_ERROR "RDNA3 only; this radiance was built for '${RAD_GPU_TARGETS}'. "
                      "Pass -DRAD_GPU_TARGETS=gfx1100 if the card is one.")
endif()

rad_add_plugin(rdna3_int4 kernels
  SOURCES ${RX_HOST} ${RX_HSIMD}
  HIP_SOURCES ${RX_UNITS}
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/src ${R3D}
  GPU_TARGETS ${RX_GPU_TARGETS})
# Radiance's decoder loads 4-byte aligned vectors through 16-byte types, which the card allows.
target_compile_options(rdna3_int4 PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-Wno-align-mismatch>)

# A home of its own that the search path accepts: the loader expects all three directories.
file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/architectures ${RAD_PLUGIN_OUT}/quantizers)
