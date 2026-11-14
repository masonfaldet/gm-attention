// The CUDA vocabulary as plain C++, so that src/gm_attention/nn/fused/stencil_cuda.cu can be type-checked where
// nvcc is absent (tests/nn/test_fused_stencil.py compiles it with -fsyntax-only after including this header and
// defining GM_STENCIL_SYNTAX_CHECK). Only the names that file uses are stubbed: the qualifiers, the launch
// geometry, the barrier and shuffle intrinsics, the dynamic-shared-memory attribute, and the few torch CUDA
// helpers its host side calls. Nothing here runs.
#pragma once
#include <cmath>
#include <cstdint>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__
#define __launch_bounds__(...)

struct dim3 {
  unsigned x, y, z;
  dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct uint3 {
  unsigned x, y, z;
};
extern uint3 threadIdx, blockIdx;
extern dim3 blockDim, gridDim;

inline void __syncthreads() {}
inline void __syncwarp(unsigned = 0xffffffffu) {}
template <typename T>
inline T __shfl_xor_sync(unsigned, T value, int) {
  return value;
}
template <typename T>
inline T atomicAdd(T* target, T value) {
  const T previous = *target;
  *target += value;
  return previous;
}

struct float4 {
  float x, y, z, w;
};
struct double2 {
  double x, y;
};

typedef int cudaError_t;
constexpr cudaError_t cudaSuccess = 0;
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };
inline cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { return cudaSuccess; }

#define C10_CUDA_CHECK(expr) (void)(expr)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() (void)0

namespace c10 {
namespace cuda {
struct CUDAGuard {
  template <typename Device>
  explicit CUDAGuard(const Device&) {}
};
}  // namespace cuda
}  // namespace c10

struct cudaDeviceProp {
  int multiProcessorCount = 80;
};

namespace at {
namespace cuda {
struct CUDAStream {
  int id = 0;
};
inline CUDAStream getCurrentCUDAStream() { return {}; }
inline cudaDeviceProp* getCurrentDeviceProperties() {
  static cudaDeviceProp properties;
  return &properties;
}
}  // namespace cuda
}  // namespace at
