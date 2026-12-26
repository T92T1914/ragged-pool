#include <Python.h>
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace {

void check_metadata(const at::Tensor& values, const at::Tensor& logits,
                    const at::Tensor& offsets) {
  for (const auto* tensor : {&values, &logits, &offsets}) {
    TORCH_CHECK(tensor->is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(tensor->layout() == at::kStrided, "inputs must have strided layout");
    TORCH_CHECK(tensor->is_contiguous(), "forward inputs must be contiguous");
    TORCH_CHECK(!tensor->is_neg() && !tensor->is_conj(),
                "logical negative/conjugate primal views are not supported");
    TORCH_CHECK(tensor->device() == values.device(), "inputs must share one CUDA device");
  }
  TORCH_CHECK(values.dim() == 2, "values must have shape [N,D]");
  TORCH_CHECK(logits.dim() == 1, "logits must have shape [N]");
  TORCH_CHECK(offsets.dim() == 1, "offsets must have shape [B+1]");
  TORCH_CHECK(values.scalar_type() == at::kFloat || values.scalar_type() == at::kDouble,
              "values must be float32 or float64");
  TORCH_CHECK(logits.scalar_type() == values.scalar_type(), "values/logits dtypes must match");
  TORCH_CHECK(offsets.scalar_type() == at::kLong, "offsets must be int64");
  TORCH_CHECK(values.size(0) == logits.size(0), "values/logits N must match");
  TORCH_CHECK(values.size(0) <= 4096, "N must be <=4096");
  TORCH_CHECK(values.size(1) >= 1 && values.size(1) <= 128, "D must be in [1,128]");
  TORCH_CHECK(offsets.numel() >= 1 && offsets.numel() <= 129, "B must be in [0,128]");
}

void check_grad_metadata(const at::Tensor& grad, const at::Tensor& values,
                         const at::Tensor& offsets) {
  TORCH_CHECK(grad.device() == values.device() && grad.layout() == at::kStrided,
              "grad_output must be strided on the input CUDA device");
  TORCH_CHECK(grad.scalar_type() == values.scalar_type(), "grad_output dtype must match values");
  TORCH_CHECK(grad.dim() == 2 && grad.size(0) == offsets.numel() - 1 &&
              grad.size(1) == values.size(1), "grad_output must have shape [B,D]");
}

void check_tangent_metadata(const at::Tensor& tangent, const at::Tensor& primal) {
  TORCH_CHECK(tangent.device() == primal.device() && tangent.layout() == at::kStrided,
              "tangents must be strided on the primal CUDA device");
  TORCH_CHECK(tangent.scalar_type() == primal.scalar_type(),
              "tangent dtype must match its primal");
  TORCH_CHECK(tangent.sizes() == primal.sizes(), "tangent shape must match its primal");
  TORCH_CHECK(!tangent.is_conj(), "conjugate tangent views are not supported");
}

// The tests both admission paths apply to one entry. COMPLETE_CALL.md explains
// why sharing them keeps the two paths' codes equal for every input.
__device__ __forceinline__ int offset_fault(const int64_t* offsets, int64_t b, int64_t n,
                                            int64_t groups) {
  const int64_t current = offsets[b];
  return (current < 0 || current > n || (b == 0 && current != 0) ||
          (b == groups && current != n) || (b > 0 && offsets[b - 1] > current)) ? 1 : 0;
}

template <typename scalar_t>
__device__ __forceinline__ bool outside_contract(scalar_t entry) {
  const double value = static_cast<double>(entry);
  return !isfinite(value) || fabs(value) > 1000.0;
}

template <typename scalar_t>
__global__ void validate_contents(const scalar_t* values, const scalar_t* logits,
                                  const int64_t* offsets, const scalar_t* grad,
                                  int64_t n, int64_t width, int64_t groups,
                                  int* status) {
  // One writer, linear bounded reads only. No untrusted offset is an address.
  int invalid = 0;
  for (int64_t b = 0; b <= groups; ++b) invalid |= offset_fault(offsets, b, n, groups);
  for (int64_t i = 0; i < n * width; ++i) {
    if (outside_contract(values[i])) invalid |= 2;
  }
  for (int64_t i = 0; i < n; ++i) {
    if (outside_contract(logits[i])) invalid |= 4;
  }
  if (grad != nullptr) {
    for (int64_t i = 0; i < groups * width; ++i) {
      if (outside_contract(grad[i])) invalid |= 8;
    }
  }
  *status = invalid;
}

constexpr unsigned kFullWarp = 0xffffffffu;
constexpr int kAdmissionThreads = 256;
constexpr int64_t kAdmissionItemsPerBlock = 2048;
constexpr int64_t kAdmissionMaximumBlocks = 512;

// Combines every thread's bits into one code. A grid of one block stores its
// code, so its status needs no zeroing. A larger grid ORs into a status the
// host zeroed on the same stream, and only warps that found a fault write.
__device__ void combine_status(int invalid, int* status) {
  __shared__ int warp_codes[kAdmissionThreads / 32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int code = static_cast<int>(__reduce_or_sync(kFullWarp, static_cast<unsigned>(invalid)));
  if (gridDim.x == 1) {
    if (lane == 0) warp_codes[warp] = code;
    __syncthreads();
    if (threadIdx.x == 0) {
      int block_code = 0;
      for (int w = 0; w < kAdmissionThreads / 32; ++w) block_code |= warp_codes[w];
      *status = block_code;
    }
  } else if (lane == 0 && code != 0) {
    atomicOr(status, code);
  }
}

// The same tests as validate_contents over the same entries, spread over the
// grid. Every loop bound comes from admitted metadata, never from an offset.
template <typename scalar_t>
__global__ void __launch_bounds__(kAdmissionThreads) validate_contents_parallel(
    const scalar_t* values, const scalar_t* logits, const int64_t* offsets,
    const scalar_t* grad, int64_t n, int64_t width, int64_t groups, int* status) {
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  int invalid = 0;
  for (int64_t b = first; b <= groups; b += stride) invalid |= offset_fault(offsets, b, n, groups);
  for (int64_t i = first; i < n * width; i += stride) {
    if (outside_contract(values[i])) invalid |= 2;
  }
  for (int64_t i = first; i < n; i += stride) {
    if (outside_contract(logits[i])) invalid |= 4;
  }
  if (grad != nullptr) {
    for (int64_t i = first; i < groups * width; i += stride) {
      if (outside_contract(grad[i])) invalid |= 8;
    }
  }
  combine_status(invalid, status);
}

constexpr int64_t kSerialAdmission = 0;
constexpr int64_t kParallelAdmission = 1;

// RAGGED_POOL_CUDA_ADMISSION is read once, when the library loads. Unset selects the
// parallel check, the default since the complete call study in COMPLETE_CALL.md.
// deferred is the parallel check too. It changes only when pool reads the code,
// see deferred_admission.
const std::string kAdmissionChoice = [] {
  const char* choice = std::getenv("RAGGED_POOL_CUDA_ADMISSION");
  return std::string(choice == nullptr ? "" : choice);
}();

// With deferred, pool launches the guarded kernel before it reads the code of
// the check. Every other operation, and pool with another kernel, reads the
// code first as with parallel.
bool deferred_admission() { return kAdmissionChoice == "deferred"; }

int64_t public_admission() {
  if (kAdmissionChoice.empty() || kAdmissionChoice == "parallel" || deferred_admission()) {
    return kParallelAdmission;
  }
  TORCH_CHECK(kAdmissionChoice == "serial",
              "RAGGED_POOL_CUDA_ADMISSION must be unset, serial, parallel or deferred");
  return kSerialAdmission;
}

void check_admission_choice(int64_t admission) {
  TORCH_CHECK(admission == kSerialAdmission || admission == kParallelAdmission,
              "admission must be 0 for the serial check or 1 for the parallel check");
}

int64_t admission_blocks(int64_t items) {
  const int64_t blocks = (items + kAdmissionItemsPerBlock - 1) / kAdmissionItemsPerBlock;
  return blocks < 1 ? 1 : (blocks > kAdmissionMaximumBlocks ? kAdmissionMaximumBlocks : blocks);
}

// A grid of more than one block ORs into its status, so the status is zeroed
// first on the same stream. A grid of one block stores its code and skips that.
int64_t prepare_parallel_admission(int64_t items, int* status, cudaStream_t stream) {
  const int64_t blocks = admission_blocks(items);
  if (blocks > 1) C10_CUDA_CHECK(cudaMemsetAsync(status, 0, sizeof(int), stream));
  return blocks;
}

// Launch one check that leaves its code in `code` on the card. Nothing here
// waits on the host. pool_deferred in CUDA_GRAPH.md relies on that.
void launch_admission(const at::Tensor& values, const at::Tensor& logits,
                      const at::Tensor& offsets, const at::Tensor* grad, int* code,
                      cudaStream_t stream, int64_t admission) {
  const int64_t n = values.size(0), width = values.size(1), groups = offsets.numel() - 1;
  const int64_t items = (groups + 1) + n * width + n + (grad ? groups * width : 0);
  AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "ragged_cuda_admission", [&] {
    const scalar_t* grad_data = grad ? grad->const_data_ptr<scalar_t>() : nullptr;
    if (admission == kParallelAdmission) {
      const int64_t blocks = prepare_parallel_admission(items, code, stream);
      validate_contents_parallel<scalar_t><<<blocks, kAdmissionThreads, 0, stream>>>(
          values.const_data_ptr<scalar_t>(), logits.const_data_ptr<scalar_t>(),
          offsets.const_data_ptr<int64_t>(), grad_data, n, width, groups, code);
    } else {
      validate_contents<scalar_t><<<1, 1, 0, stream>>>(
          values.const_data_ptr<scalar_t>(), logits.const_data_ptr<scalar_t>(),
          offsets.const_data_ptr<int64_t>(), grad_data, n, width, groups, code);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Raise the refusal a status code stands for. Every route that reads a code
// calls this, so a refused input gives the same message on all of them.
void refuse_invalid(int invalid) {
  TORCH_CHECK(!(invalid & 1), "offsets must start at zero, end at N, stay in [0,N] and be nondecreasing");
  TORCH_CHECK(!(invalid & 6), "values/logits must be finite and within [-1000,1000]");
  TORCH_CHECK(!(invalid & 8), "grad_output must be finite and within [-1000,1000]");
}

void admit_contents(const at::Tensor& values, const at::Tensor& logits,
                    const at::Tensor& offsets, const at::Tensor* grad,
                    cudaStream_t stream, int64_t admission) {
  check_admission_choice(admission);
  auto status = at::empty({1}, values.options().dtype(at::kInt));
  launch_admission(values, logits, offsets, grad, status.mutable_data_ptr<int>(), stream, admission);
  int invalid = 0;
  // An explicit four-byte device-to-host transfer synchronizes this stream.
  // Keep status alive until the copy completes. Indexing is admitted only after.
  c10::cuda::memcpy_and_sync(&invalid, status.const_data_ptr<int>(), sizeof(invalid),
                            cudaMemcpyDeviceToHost, stream);
  refuse_invalid(invalid);
}

void admit_contents(const at::Tensor& values, const at::Tensor& logits,
                    const at::Tensor& offsets, const at::Tensor* grad,
                    cudaStream_t stream) {
  admit_contents(values, logits, offsets, grad, stream, public_admission());
}

template <typename scalar_t>
__global__ void validate_tangents(const scalar_t* dvalues, const scalar_t* dlogits,
                                  int64_t value_count, int64_t logit_count,
                                  int* status) {
  // Tensor lengths come from admitted metadata. Offsets are never addresses here.
  int invalid = 0;
  for (int64_t i = 0; i < value_count; ++i) {
    if (outside_contract(dvalues[i])) invalid = 1;
  }
  for (int64_t i = 0; i < logit_count; ++i) {
    if (outside_contract(dlogits[i])) invalid = 1;
  }
  *status = invalid;
}

template <typename scalar_t>
__global__ void __launch_bounds__(kAdmissionThreads) validate_tangents_parallel(
    const scalar_t* dvalues, const scalar_t* dlogits, int64_t value_count,
    int64_t logit_count, int* status) {
  const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  int invalid = 0;
  for (int64_t i = first; i < value_count; i += stride) {
    if (outside_contract(dvalues[i])) invalid = 1;
  }
  for (int64_t i = first; i < logit_count; i += stride) {
    if (outside_contract(dlogits[i])) invalid = 1;
  }
  combine_status(invalid, status);
}

void admit_tangents(const at::Tensor& dvalues, const at::Tensor& dlogits,
                    cudaStream_t stream) {
  const int64_t admission = public_admission();
  auto status = at::empty({1}, dvalues.options().dtype(at::kInt));
  int* code = status.mutable_data_ptr<int>();
  AT_DISPATCH_FLOATING_TYPES(dvalues.scalar_type(), "ragged_cuda_tangent_admission", [&] {
    if (admission == kParallelAdmission) {
      const int64_t blocks = prepare_parallel_admission(dvalues.numel() + dlogits.numel(), code, stream);
      validate_tangents_parallel<scalar_t><<<blocks, kAdmissionThreads, 0, stream>>>(
          dvalues.const_data_ptr<scalar_t>(), dlogits.const_data_ptr<scalar_t>(),
          dvalues.numel(), dlogits.numel(), code);
    } else {
      validate_tangents<scalar_t><<<1, 1, 0, stream>>>(
          dvalues.const_data_ptr<scalar_t>(), dlogits.const_data_ptr<scalar_t>(),
          dvalues.numel(), dlogits.numel(), code);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int invalid = 0;
  c10::cuda::memcpy_and_sync(&invalid, status.const_data_ptr<int>(), sizeof(invalid),
                            cudaMemcpyDeviceToHost, stream);
  TORCH_CHECK(!invalid, "tangents must be finite and within [-1000,1000]");
}

template <typename scalar_t>
__device__ double group_maximum(const scalar_t* logits, int64_t start, int64_t end) {
  double maximum = static_cast<double>(logits[start]);
  for (int64_t i = start + 1; i < end; ++i) {
    const double value = static_cast<double>(logits[i]);
    maximum = maximum > value ? maximum : value;
  }
  return maximum;
}

template <typename scalar_t>
__device__ double group_denominator(const scalar_t* logits, int64_t start,
                                    int64_t end, double maximum) {
  double denominator = 0.0;
  for (int64_t i = start; i < end; ++i) {
    denominator += exp(static_cast<double>(logits[i]) - maximum);
  }
  return denominator;
}

template <typename scalar_t>
__global__ void pool_forward(const scalar_t* values, const scalar_t* logits,
                             const int64_t* offsets, int64_t width,
                             scalar_t* output) {
  const int64_t group = blockIdx.x;
  const int64_t start = offsets[group], end = offsets[group + 1];
  if (start == end) return;  // The host allocated a zero-filled output.
  const double maximum = group_maximum(logits, start, end);
  const double denominator = group_denominator(logits, start, end, maximum);
  double pooled[128] = {};
  for (int64_t i = start; i < end; ++i) {
    const double weight = exp(static_cast<double>(logits[i]) - maximum) / denominator;
    for (int64_t d = 0; d < width; ++d) {
      pooled[d] += weight * static_cast<double>(values[i * width + d]);
    }
  }
  for (int64_t d = 0; d < width; ++d) {
    output[group * width + d] = static_cast<scalar_t>(pooled[d]);
  }
}

// The adaptive forward kernel. FORWARD_KERNEL.md gives the design and the
// study. pool_forward above stays selectable. COMPLETE_CALL.md adds an
// adaptive backward below beside pool_backward, and the JVP and double
// backward kernels keep one thread per group.
constexpr int kAdaptiveThreads = 256;
constexpr int kAdaptiveWarps = kAdaptiveThreads / 32;
constexpr int64_t kMaximumItems = 4096;

// Butterfly reductions. Every lane ends with the same bits, because a + b
// and b + a round identically.
__device__ __forceinline__ double warp_maximum(double value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    const double other = __shfl_xor_sync(kFullWarp, value, offset);
    value = value > other ? value : other;
  }
  return value;
}

__device__ __forceinline__ double warp_total(double value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(kFullWarp, value, offset);
  }
  return value;
}

// Lanes that share one row: the smallest power of two covering min(D, 32).
__host__ __device__ __forceinline__ int row_lanes(int64_t width) {
  int lanes = 1;
  while (lanes < 32 && lanes < width) lanes <<= 1;
  return lanes;
}

// The longest group pool sends down the warp path for rows of this width.
// A lone warp runs 32 / lanes item slots side by side, so each lane walks
// ceil(L * lanes / 32) rows, and ceil(L / 32) items in the maximum and the
// weights. The warp path keeps a group while a lane walks at most 8 rows and
// at most 4 of those items. That is 128 for D <= 2, 64 for D <= 4, 32 for
// D <= 8, 16 for D <= 16 and 8 above. FORWARD_KERNEL.md gives the measurements
// behind the 8 and the 4.
int64_t switch_length_for_width(int64_t width) {
  const int64_t rows_per_lane = 8;
  const int64_t items_per_lane = 4;
  const int64_t by_rows = rows_per_lane * (32 / row_lanes(width));
  const int64_t by_items = items_per_lane * 32;
  return by_rows < by_items ? by_rows : by_items;
}

// Each lane keeps up to four column sums over the items of its slot, then the
// slots of this warp are combined. Every lane takes part in every shuffle.
template <typename scalar_t>
__device__ void accumulate_slots(const scalar_t* values, const double* weights,
                                 int64_t start, int64_t length, int64_t width,
                                 int lanes, int64_t first_slot, int64_t slot_stride,
                                 double partial[4]) {
  const int column = (threadIdx.x & 31) % lanes;
  if (width <= lanes) {
    // At most one entry of a row belongs to a lane, so each item needs one read of values.
    if (column < width) {
      for (int64_t i = first_slot; i < length; i += slot_stride) {
        partial[0] += weights[i] * static_cast<double>(values[(start + i) * width + column]);
      }
    }
  } else {
    for (int64_t i = first_slot; i < length; i += slot_stride) {
      const double weight = weights[i];
      const scalar_t* row = values + (start + i) * width;
      // The row is read before the arithmetic, so the compiler can keep a lane's loads together.
      double item[4] = {0.0, 0.0, 0.0, 0.0};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int64_t d = column + static_cast<int64_t>(c) * lanes;
        if (d < width) item[c] = static_cast<double>(row[d]);
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (column + static_cast<int64_t>(c) * lanes < width) partial[c] += weight * item[c];
      }
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    for (int offset = lanes; offset < 32; offset <<= 1) {
      partial[c] += __shfl_xor_sync(kFullWarp, partial[c], offset);
    }
  }
}

// The softmax weights of one group on a lone warp, left in shared memory. The
// adaptive forward and the adaptive backward both call it, so they compute
// the same bits.
template <typename scalar_t>
__device__ void group_weights_warp(const scalar_t* logits, int64_t start, int64_t length,
                                   double* weights) {
  const int lane = threadIdx.x & 31;
  double maximum = -CUDART_INF;
  for (int64_t i = lane; i < length; i += 32) {
    const double value = static_cast<double>(logits[start + i]);
    maximum = maximum > value ? maximum : value;
  }
  maximum = warp_maximum(maximum);
  double denominator = 0.0;
  for (int64_t i = lane; i < length; i += 32) {
    const double unnormalized = exp(static_cast<double>(logits[start + i]) - maximum);
    weights[i] = unnormalized;
    denominator += unnormalized;
  }
  denominator = warp_total(denominator);
  // Each lane rescales only the entries it wrote, then the warp shares them.
  for (int64_t i = lane; i < length; i += 32) weights[i] /= denominator;
  __syncwarp();
}

template <typename scalar_t>
__device__ void pool_group_warp(const scalar_t* values, const scalar_t* logits,
                                int64_t start, int64_t length, int64_t width,
                                double* weights, scalar_t* output_row) {
  const int lane = threadIdx.x & 31;
  group_weights_warp(logits, start, length, weights);
  const int lanes = row_lanes(width);
  double partial[4] = {0.0, 0.0, 0.0, 0.0};
  accumulate_slots(values, weights, start, length, width, lanes, lane / lanes, 32 / lanes, partial);
  if (lane / lanes == 0) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int64_t d = lane + static_cast<int64_t>(c) * lanes;
      if (d < width) output_row[d] = static_cast<scalar_t>(partial[c]);
    }
  }
}

// The softmax weights of one group on the whole block, left in shared memory
// behind a barrier. Shared by the adaptive forward and backward.
template <typename scalar_t>
__device__ void group_weights_block(const scalar_t* logits, int64_t start, int64_t length,
                                    double* weights) {
  __shared__ double warp_values[kAdaptiveWarps];
  const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
  double maximum = -CUDART_INF;
  for (int64_t i = thread; i < length; i += kAdaptiveThreads) {
    const double value = static_cast<double>(logits[start + i]);
    maximum = maximum > value ? maximum : value;
  }
  maximum = warp_maximum(maximum);
  if (lane == 0) warp_values[warp] = maximum;
  __syncthreads();
  maximum = warp_values[0];
  for (int w = 1; w < kAdaptiveWarps; ++w) {
    maximum = maximum > warp_values[w] ? maximum : warp_values[w];
  }
  __syncthreads();  // Every thread has read the maxima before the slots are reused.
  double denominator = 0.0;
  for (int64_t i = thread; i < length; i += kAdaptiveThreads) {
    const double unnormalized = exp(static_cast<double>(logits[start + i]) - maximum);
    weights[i] = unnormalized;
    denominator += unnormalized;
  }
  denominator = warp_total(denominator);
  if (lane == 0) warp_values[warp] = denominator;
  __syncthreads();
  denominator = warp_values[0];
  for (int w = 1; w < kAdaptiveWarps; ++w) denominator += warp_values[w];
  for (int64_t i = thread; i < length; i += kAdaptiveThreads) weights[i] /= denominator;
  __syncthreads();
}

// Each warp's column sums over its item slots, in shared memory behind a barrier.
template <typename scalar_t>
__device__ void block_partials(const scalar_t* values, const double* weights, int64_t start,
                               int64_t length, int64_t width, double* partials) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int lanes = row_lanes(width);
  const int slots_per_warp = 32 / lanes;
  double partial[4] = {0.0, 0.0, 0.0, 0.0};
  accumulate_slots(values, weights, start, length, width, lanes,
                   static_cast<int64_t>(warp) * slots_per_warp + lane / lanes,
                   static_cast<int64_t>(kAdaptiveWarps) * slots_per_warp, partial);
  if (lane / lanes == 0) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int64_t d = lane + static_cast<int64_t>(c) * lanes;
      if (d < width) partials[warp * width + d] = partial[c];
    }
  }
  __syncthreads();
}

// The column total of the warp partials, always in warp order.
__device__ __forceinline__ double block_column_total(const double* partials, int64_t width,
                                                     int64_t d) {
  double total = partials[d];
  for (int w = 1; w < kAdaptiveWarps; ++w) total += partials[w * width + d];
  return total;
}

template <typename scalar_t>
__device__ void pool_group_block(const scalar_t* values, const scalar_t* logits,
                                 int64_t start, int64_t length, int64_t width,
                                 double* weights, double* partials, scalar_t* output_row) {
  group_weights_block(logits, start, length, weights);
  block_partials(values, weights, start, length, width, partials);
  for (int64_t d = threadIdx.x; d < width; d += kAdaptiveThreads) {
    output_row[d] = static_cast<scalar_t>(block_column_total(partials, width, d));
  }
}

// One block of 256 threads per group. The group's own length picks the path,
// so the branch is uniform across the block and the warp path never reaches a
// block barrier. Dynamic shared memory holds `capacity` weights, then 8 rows
// of `width` partial sums.
template <typename scalar_t>
__global__ void __launch_bounds__(kAdaptiveThreads) pool_forward_adaptive(
    const scalar_t* values, const scalar_t* logits, const int64_t* offsets,
    int64_t width, int64_t capacity, int64_t switch_length, scalar_t* output) {
  extern __shared__ double shared[];
  const int64_t group = blockIdx.x;
  const int64_t start = offsets[group], length = offsets[group + 1] - start;
  if (length == 0) return;  // The host already zeroed this row.
  scalar_t* row = output + group * width;
  if (length <= switch_length) {
    if (threadIdx.x >= 32) return;
    pool_group_warp(values, logits, start, length, width, shared, row);
  } else {
    pool_group_block(values, logits, start, length, width, shared, shared + capacity, row);
  }
}

// pool_forward_adaptive for a caller that has not read the code of the check.
// The check ran before it on the same stream. Any code but 0 means that the
// offsets may point anywhere, so no block reads one, and every row becomes NaN
// so that a refused batch cannot pass for a result. The kernel writes the
// zeros of an empty group too, so each launch writes the whole output and a
// replayed launch leaves nothing of the one before it.
template <typename scalar_t>
__global__ void __launch_bounds__(kAdaptiveThreads) pool_forward_adaptive_guarded(
    const scalar_t* values, const scalar_t* logits, const int64_t* offsets,
    int64_t width, int64_t capacity, int64_t switch_length, const int* status,
    scalar_t* output) {
  extern __shared__ double shared[];
  const int64_t group = blockIdx.x;
  scalar_t* row = output + group * width;
  const bool refused = *status != 0;
  const int64_t start = refused ? 0 : offsets[group];
  const int64_t length = refused ? 0 : offsets[group + 1] - start;
  if (length == 0) {
    const scalar_t fill = refused ? static_cast<scalar_t>(CUDART_NAN) : scalar_t(0);
    for (int64_t d = threadIdx.x; d < width; d += kAdaptiveThreads) row[d] = fill;
    return;
  }
  if (length <= switch_length) {
    if (threadIdx.x >= 32) return;
    pool_group_warp(values, logits, start, length, width, shared, row);
  } else {
    pool_group_block(values, logits, start, length, width, shared, shared + capacity, row);
  }
}

// Keeps the stream busy while the host enqueues a block of timed launches,
// so no event pair contains time the GPU spent waiting for the host.
__global__ void hold_stream(unsigned long long nanoseconds) {
  unsigned long long begin = 0, now = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  } while (now - begin < nanoseconds);
}

template <typename scalar_t>
__global__ void pool_backward(const scalar_t* grad, const scalar_t* values,
                              const scalar_t* logits, const int64_t* offsets,
                              int64_t width, scalar_t* grad_values,
                              scalar_t* grad_logits) {
  const int64_t group = blockIdx.x;
  const int64_t start = offsets[group], end = offsets[group + 1];
  if (start == end) return;
  const double maximum = group_maximum(logits, start, end);
  const double denominator = group_denominator(logits, start, end, maximum);
  double pooled[128] = {};
  for (int64_t i = start; i < end; ++i) {
    const double weight = exp(static_cast<double>(logits[i]) - maximum) / denominator;
    for (int64_t d = 0; d < width; ++d) {
      pooled[d] += weight * static_cast<double>(values[i * width + d]);
    }
  }
  for (int64_t i = start; i < end; ++i) {
    const double weight = exp(static_cast<double>(logits[i]) - maximum) / denominator;
    double dot = 0.0;
    for (int64_t d = 0; d < width; ++d) {
      const double upstream = static_cast<double>(grad[group * width + d]);
      grad_values[i * width + d] = static_cast<scalar_t>(weight * upstream);
      dot += upstream * (static_cast<double>(values[i * width + d]) - pooled[d]);
    }
    grad_logits[i] = static_cast<scalar_t>(weight * dot);
  }
}

// Writes both gradients of one group with the lanes mapped to columns as in
// accumulate_slots. y and g hold this lane's columns of the output row and of
// the upstream gradient, in double. The loop runs the same number of times in
// every lane of the warp, so every lane reaches every shuffle, and the
// butterfly offsets stay below lanes, so a sum never leaves its row.
template <typename scalar_t>
__device__ void write_gradients(const scalar_t* values, const double* weights, int64_t start,
                                int64_t length, int64_t width, int lanes, int64_t first_slot,
                                int64_t slot_stride, const double y[4], const double g[4],
                                scalar_t* grad_values, scalar_t* grad_logits) {
  const int column = (threadIdx.x & 31) % lanes;
  for (int64_t base = 0; base < length; base += slot_stride) {
    const int64_t i = base + first_slot;
    const bool owned = i < length;
    double weight = 0.0, dot = 0.0;
    if (owned) {
      weight = weights[i];
      const scalar_t* row = values + (start + i) * width;
      scalar_t* grad_row = grad_values + (start + i) * width;
      if (width <= lanes) {
        // At most one entry of the row belongs to this lane, as in accumulate_slots.
        if (column < width) {
          const double item = static_cast<double>(row[column]);
          grad_row[column] = static_cast<scalar_t>(weight * g[0]);
          dot += g[0] * (item - y[0]);
        }
      } else {
        // The row is read before the arithmetic, as in accumulate_slots, and before the writes,
        // because the compiler may not move a read over a write that could reach the same memory.
        double item[4] = {0.0, 0.0, 0.0, 0.0};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int64_t d = column + static_cast<int64_t>(c) * lanes;
          if (d < width) item[c] = static_cast<double>(row[d]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int64_t d = column + static_cast<int64_t>(c) * lanes;
          if (d < width) {
            grad_row[d] = static_cast<scalar_t>(weight * g[c]);
            dot += g[c] * (item[c] - y[c]);
          }
        }
      }
    }
    for (int offset = lanes >> 1; offset > 0; offset >>= 1) {
      dot += __shfl_xor_sync(kFullWarp, dot, offset);
    }
    if (owned && column == 0) grad_logits[start + i] = static_cast<scalar_t>(weight * dot);
  }
}

// The adaptive backward from COMPLETE_CALL.md. The grid and the paths of
// pool_forward_adaptive, the weights and the output row recomputed by the
// same code, then both gradients. Dynamic shared memory holds `capacity`
// weights, 8 rows of `width` partial sums and the `width` entries of y.
template <typename scalar_t>
__global__ void __launch_bounds__(kAdaptiveThreads) pool_backward_adaptive(
    const scalar_t* grad, const scalar_t* values, const scalar_t* logits,
    const int64_t* offsets, int64_t width, int64_t capacity, int64_t switch_length,
    scalar_t* grad_values, scalar_t* grad_logits) {
  extern __shared__ double shared[];
  const int64_t group = blockIdx.x;
  const int64_t start = offsets[group], length = offsets[group + 1] - start;
  if (length == 0) return;  // No item belongs to this group.
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int lanes = row_lanes(width);
  const int column = lane % lanes;
  // The warp path needs only warp 0, which never reaches a block barrier.
  const bool warp_path = length <= switch_length;
  if (warp_path && threadIdx.x >= 32) return;
  double g[4], y[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int64_t d = column + static_cast<int64_t>(c) * lanes;
    g[c] = d < width ? static_cast<double>(grad[group * width + d]) : 0.0;
  }
  double* weights = shared;
  if (warp_path) {
    group_weights_warp(logits, start, length, weights);
    // After the butterfly over the slots every lane holds y for its columns.
    for (int c = 0; c < 4; ++c) y[c] = 0.0;
    accumulate_slots(values, weights, start, length, width, lanes, lane / lanes, 32 / lanes, y);
    write_gradients(values, weights, start, length, width, lanes, lane / lanes, 32 / lanes,
                    y, g, grad_values, grad_logits);
  } else {
    double* partials = shared + capacity;
    double* output_row = partials + kAdaptiveWarps * width;
    group_weights_block(logits, start, length, weights);
    block_partials(values, weights, start, length, width, partials);
    for (int64_t d = threadIdx.x; d < width; d += kAdaptiveThreads) {
      output_row[d] = block_column_total(partials, width, d);
    }
    __syncthreads();  // y is whole before any thread reads it.
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int64_t d = column + static_cast<int64_t>(c) * lanes;
      y[c] = d < width ? output_row[d] : 0.0;
    }
    const int slots_per_warp = 32 / lanes;
    write_gradients(values, weights, start, length, width, lanes,
                    static_cast<int64_t>(warp) * slots_per_warp + lane / lanes,
                    static_cast<int64_t>(kAdaptiveWarps) * slots_per_warp,
                    y, g, grad_values, grad_logits);
  }
}

template <typename scalar_t>
__global__ void pool_jvp(const scalar_t* values, const scalar_t* logits,
                         const int64_t* offsets, const scalar_t* dvalues,
                         const scalar_t* dlogits, int64_t width,
                         scalar_t* tangent_output) {
  const int64_t group = blockIdx.x;
  const int64_t start = offsets[group], end = offsets[group + 1];
  if (start == end) return;
  const double maximum = group_maximum(logits, start, end);
  const double denominator = group_denominator(logits, start, end, maximum);
  double pooled[128] = {};
  for (int64_t i = start; i < end; ++i) {
    const double weight = exp(static_cast<double>(logits[i]) - maximum) / denominator;
    for (int64_t d = 0; d < width; ++d) {
      pooled[d] += weight * static_cast<double>(values[i * width + d]);
    }
  }
  double tangent[128] = {};
  for (int64_t i = start; i < end; ++i) {
    const double weight = exp(static_cast<double>(logits[i]) - maximum) / denominator;
    const double dlogit = static_cast<double>(dlogits[i]);
    for (int64_t d = 0; d < width; ++d) {
      tangent[d] += weight * (static_cast<double>(dvalues[i * width + d]) +
          (static_cast<double>(values[i * width + d]) - pooled[d]) * dlogit);
    }
  }
  for (int64_t d = 0; d < width; ++d) {
    tangent_output[group * width + d] = static_cast<scalar_t>(tangent[d]);
  }
}

template <typename scalar_t>
__global__ void pool_double_backward(
    const scalar_t* value_upstream, const scalar_t* logit_upstream,
    const scalar_t* grad, const scalar_t* values, const scalar_t* logits,
    const int64_t* offsets, int64_t width, scalar_t* grad_grad_output,
    scalar_t* grad_values, scalar_t* grad_logits) {
  const int64_t group = blockIdx.x;
  const int64_t start = offsets[group], end = offsets[group + 1];
  if (start == end) return;
  if (end - start == 1) {
    // The singleton backward is dv=g, dl=0. Its only derivative is dg=p.
    for (int64_t d = 0; d < width; ++d) {
      grad_grad_output[group * width + d] = value_upstream[start * width + d];
    }
    return;
  }
  const double maximum = group_maximum(logits, start, end);
  const double denominator = group_denominator(logits, start, end, maximum);
  double pooled[128] = {};
  double combined[128] = {};
  double mean_logit_upstream = 0.0;
  for (int64_t i = start; i < end; ++i) {
    const double weight = exp(static_cast<double>(logits[i]) - maximum) / denominator;
    mean_logit_upstream += weight * static_cast<double>(logit_upstream[i]);
    for (int64_t d = 0; d < width; ++d) {
      pooled[d] += weight * static_cast<double>(values[i * width + d]);
      combined[d] += weight * static_cast<double>(value_upstream[i * width + d]);
    }
  }
  // For S=<p,dv>+<q,dl>, H=E[p]+E[(q-E[q])*(v-E[v])] is dS/dg.
  // Center both covariance factors before accumulating in float64.
  for (int64_t i = start; i < end; ++i) {
    const double weight = exp(static_cast<double>(logits[i]) - maximum) / denominator;
    const double centered_q = static_cast<double>(logit_upstream[i]) - mean_logit_upstream;
    for (int64_t d = 0; d < width; ++d) {
      combined[d] += weight * centered_q *
                     (static_cast<double>(values[i * width + d]) - pooled[d]);
    }
  }
  for (int64_t d = 0; d < width; ++d) {
    grad_grad_output[group * width + d] = static_cast<scalar_t>(combined[d]);
  }
  for (int64_t i = start; i < end; ++i) {
    const double weight = exp(static_cast<double>(logits[i]) - maximum) / denominator;
    const double centered_q = static_cast<double>(logit_upstream[i]) - mean_logit_upstream;
    double logit_dot = 0.0;
    for (int64_t d = 0; d < width; ++d) {
      const double upstream = static_cast<double>(grad[group * width + d]);
      const double centered_value = static_cast<double>(values[i * width + d]) - pooled[d];
      grad_values[i * width + d] = static_cast<scalar_t>(weight * centered_q * upstream);
      logit_dot += upstream * (static_cast<double>(value_upstream[i * width + d]) -
                              combined[d] + centered_q * centered_value);
    }
    grad_logits[i] = static_cast<scalar_t>(weight * logit_dot);
  }
}

constexpr int64_t kExistingForward = 0;
constexpr int64_t kAdaptiveForward = 1;
// A public choice only. The Triton kernel is launched from Python, so
// launch_forward and the private study and route operations never see it.
constexpr int64_t kTritonForward = 2;

// Launch one forward kernel on admitted inputs into an output of zeros.
void launch_forward(const at::Tensor& values, const at::Tensor& logits,
                    const at::Tensor& offsets, at::Tensor& output, int64_t kernel,
                    int64_t switch_length, cudaStream_t stream) {
  const int64_t groups = offsets.numel() - 1, width = values.size(1);
  if (groups == 0) return;
  AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "ragged_cuda_forward", [&] {
    if (kernel == kExistingForward) {
      pool_forward<scalar_t><<<groups, 1, 0, stream>>>(
          values.const_data_ptr<scalar_t>(), logits.const_data_ptr<scalar_t>(),
          offsets.const_data_ptr<int64_t>(), width, output.mutable_data_ptr<scalar_t>());
    } else {
      // No group is longer than N, and admission keeps N <= 4096 and D <= 128,
      // so this stays under the 48 KiB a launch may request without opting in.
      const int64_t capacity = values.size(0);
      const size_t bytes = static_cast<size_t>(capacity + kAdaptiveWarps * width) * sizeof(double);
      pool_forward_adaptive<scalar_t><<<groups, kAdaptiveThreads, bytes, stream>>>(
          values.const_data_ptr<scalar_t>(), logits.const_data_ptr<scalar_t>(),
          offsets.const_data_ptr<int64_t>(), width, capacity, switch_length,
          output.mutable_data_ptr<scalar_t>());
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// RAGGED_POOL_CUDA_FORWARD is read once, when the library loads. Unset selects the
// adaptive kernel, the default since the complete call study in COMPLETE_CALL.md.
const std::string kForwardChoice = [] {
  const char* choice = std::getenv("RAGGED_POOL_CUDA_FORWARD");
  return std::string(choice == nullptr ? "" : choice);
}();

int64_t public_forward_kernel() {
  if (kForwardChoice.empty() || kForwardChoice == "adaptive") return kAdaptiveForward;
  if (kForwardChoice == "triton") return kTritonForward;
  TORCH_CHECK(kForwardChoice == "existing",
              "RAGGED_POOL_CUDA_FORWARD must be unset, existing, adaptive or triton");
  return kExistingForward;
}

void check_kernel_choice(int64_t kernel) {
  TORCH_CHECK(kernel == kExistingForward || kernel == kAdaptiveForward,
              "kernel must be 0 for the existing kernel or 1 for the adaptive kernel");
}

// What pool does, with both choices given.
at::Tensor routed_forward(const at::Tensor& values, const at::Tensor& logits,
                          const at::Tensor& offsets, int64_t admission, int64_t kernel) {
  check_metadata(values, logits, offsets);
  const c10::cuda::CUDAGuard guard(values.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(values.get_device()).stream();
  admit_contents(values, logits, offsets, nullptr, stream, admission);
  auto output = at::zeros({offsets.numel() - 1, values.size(1)}, values.options());
  launch_forward(values, logits, offsets, output, kernel,
                 switch_length_for_width(values.size(1)), stream);
  return output;
}

// Admission and the zeros of routed_forward without a launch. The Triton
// operation calls it first and its kernel fills the result. Returning the
// output, and not a flag, makes the launch depend on admission in a traced
// graph, so a compiler can neither drop the check nor move it after the kernel.
at::Tensor admitted_output_cuda(const at::Tensor& values, const at::Tensor& logits,
                                const at::Tensor& offsets) {
  const int64_t admission = public_admission();
  check_metadata(values, logits, offsets);
  const c10::cuda::CUDAGuard guard(values.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(values.get_device()).stream();
  admit_contents(values, logits, offsets, nullptr, stream, admission);
  return at::zeros({offsets.numel() - 1, values.size(1)}, values.options());
}

// pool with RAGGED_POOL_CUDA_FORWARD=triton. triton_forward.py registers the
// operation when the package loads with that choice. The guard matters here,
// because Triton launches on the current device.
at::Tensor triton_forward(const at::Tensor& values, const at::Tensor& logits,
                          const at::Tensor& offsets) {
  check_metadata(values, logits, offsets);
  const auto operation =
      c10::Dispatcher::singleton().findSchema({"ragged_pool_cuda::pool_triton", ""});
  TORCH_CHECK(operation.has_value(),
              "RAGGED_POOL_CUDA_FORWARD=triton needs ragged_pool_cuda.triton_forward to be imported");
  const c10::cuda::CUDAGuard guard(values.device());
  return operation->typed<at::Tensor(const at::Tensor&, const at::Tensor&, const at::Tensor&)>()
      .call(values, logits, offsets);
}

// The route from CUDA_GRAPH.md. It returns the output and the code of the check
// and never waits on the host, so a CUDA graph can capture it. The caller reads
// the code with _raise_for_status.
std::tuple<at::Tensor, at::Tensor> deferred_forward_cuda(
    const at::Tensor& values, const at::Tensor& logits, const at::Tensor& offsets) {
  check_metadata(values, logits, offsets);
  const c10::cuda::CUDAGuard guard(values.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(values.get_device()).stream();
  const int64_t groups = offsets.numel() - 1, width = values.size(1);
  auto status = at::empty({1}, values.options().dtype(at::kInt));
  launch_admission(values, logits, offsets, nullptr, status.mutable_data_ptr<int>(), stream,
                   kParallelAdmission);
  auto output = at::empty({groups, width}, values.options());
  if (groups == 0) return {output, status};
  AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "ragged_cuda_deferred_forward", [&] {
    // The shared memory of launch_forward.
    const int64_t capacity = values.size(0);
    const size_t bytes = static_cast<size_t>(capacity + kAdaptiveWarps * width) * sizeof(double);
    pool_forward_adaptive_guarded<scalar_t><<<groups, kAdaptiveThreads, bytes, stream>>>(
        values.const_data_ptr<scalar_t>(), logits.const_data_ptr<scalar_t>(),
        offsets.const_data_ptr<int64_t>(), width, capacity, switch_length_for_width(width),
        status.const_data_ptr<int>(), output.mutable_data_ptr<scalar_t>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, status};
}

// The one host wait of the deferred route. It copies the four bytes on the
// current stream and raises what the default route raises for that code.
void raise_for_status_cuda(const at::Tensor& status) {
  TORCH_CHECK(status.is_cuda() && status.layout() == at::kStrided &&
              status.scalar_type() == at::kInt && status.numel() == 1,
              "status must be the one int32 entry pool_deferred returned on its CUDA device");
  const c10::cuda::CUDAGuard guard(status.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(status.get_device()).stream();
  int invalid = 0;
  c10::cuda::memcpy_and_sync(&invalid, status.const_data_ptr<int>(), sizeof(invalid),
                            cudaMemcpyDeviceToHost, stream);
  // Capture runs no kernel, so before the first replay the entry holds whatever
  // the memory held. This finds the values that cannot be a code and no others.
  TORCH_CHECK((invalid & ~15) == 0,
              "status holds no code of the check. Replay a captured call before reading its status");
  refuse_invalid(invalid);
}

at::Tensor forward_cuda(const at::Tensor& values, const at::Tensor& logits,
                        const at::Tensor& offsets) {
  const int64_t kernel = public_forward_kernel();
  if (kernel == kTritonForward) return triton_forward(values, logits, offsets);
  if (kernel == kAdaptiveForward && deferred_admission()) {
    const auto [output, status] = deferred_forward_cuda(values, logits, offsets);
    raise_for_status_cuda(status);
    return output;
  }
  const int64_t admission = public_admission();
  return routed_forward(values, logits, offsets, admission, kernel);
}

// The private route from COMPLETE_CALL.md. The choices are checked before
// any tensor is read.
at::Tensor route_forward_cuda(const at::Tensor& values, const at::Tensor& logits,
                              const at::Tensor& offsets, int64_t admission, int64_t kernel) {
  check_admission_choice(admission);
  check_kernel_choice(kernel);
  return routed_forward(values, logits, offsets, admission, kernel);
}

// Destroys the events it created, including after a failed check.
struct StudyEvents {
  std::vector<cudaEvent_t> events;
  StudyEvents() = default;
  StudyEvents(const StudyEvents&) = delete;
  StudyEvents& operator=(const StudyEvents&) = delete;
  ~StudyEvents() {
    for (cudaEvent_t event : events) cudaEventDestroy(event);
  }
  cudaEvent_t add() {
    cudaEvent_t event = nullptr;
    C10_CUDA_CHECK(cudaEventCreate(&event));
    events.push_back(event);
    return event;
  }
};

// The private study operation from FORWARD_KERNEL.md. With repeats > 0 the
// timing tensor holds the milliseconds of each launch from its own event pair,
// then one more entry for the span from the first start to the last stop.
std::tuple<at::Tensor, at::Tensor> forward_study_cuda(
    const at::Tensor& values, const at::Tensor& logits, const at::Tensor& offsets,
    int64_t kernel, int64_t switch_length, int64_t repeats) {
  check_kernel_choice(kernel);
  TORCH_CHECK(switch_length >= 0 && switch_length <= kMaximumItems,
              "switch_length must be in [0,4096]");
  // Each repeat queues three commands. Staying well under the driver's queue
  // keeps the host from blocking while the hold spins.
  TORCH_CHECK(repeats >= 0 && repeats <= 200, "repeats must be in [0,200]");
  check_metadata(values, logits, offsets);
  const c10::cuda::CUDAGuard guard(values.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(values.get_device()).stream();
  admit_contents(values, logits, offsets, nullptr, stream);
  auto output = at::zeros({offsets.numel() - 1, values.size(1)}, values.options());
  auto timing = at::empty({repeats == 0 ? 0 : repeats + 1}, at::TensorOptions().dtype(at::kDouble));
  if (repeats == 0) {
    launch_forward(values, logits, offsets, output, kernel, switch_length, stream);
    return {output, timing};
  }
  StudyEvents owned;
  const cudaEvent_t held = owned.add();
  std::vector<cudaEvent_t> starts, stops;
  for (int64_t r = 0; r < repeats; ++r) {
    starts.push_back(owned.add());
    stops.push_back(owned.add());
  }
  // Hold the stream until the host has enqueued every timed launch. If the
  // hold ended first, the GPU may have waited inside a pair, so hold longer
  // and run the block again. The output is the same each time.
  unsigned long long hold = 5000000ull;
  for (int attempt = 0;; ++attempt) {
    hold_stream<<<1, 1, 0, stream>>>(hold);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaEventRecord(held, stream));
    for (int64_t r = 0; r < repeats; ++r) {
      C10_CUDA_CHECK(cudaEventRecord(starts[r], stream));
      launch_forward(values, logits, offsets, output, kernel, switch_length, stream);
      C10_CUDA_CHECK(cudaEventRecord(stops[r], stream));
    }
    const cudaError_t state = cudaEventQuery(held);
    if (state == cudaErrorNotReady) {
      (void)cudaGetLastError();  // Not ready is a state, not a failure.
      break;
    }
    C10_CUDA_CHECK(state);
    TORCH_CHECK(attempt < 4, "the stream hold ended before the host enqueued the timed launches");
    hold *= 4;
  }
  C10_CUDA_CHECK(cudaEventSynchronize(stops.back()));
  auto* times = timing.mutable_data_ptr<double>();
  for (int64_t r = 0; r < repeats; ++r) {
    float milliseconds = 0.0f;
    C10_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, starts[r], stops[r]));
    times[r] = milliseconds;
  }
  float span = 0.0f;
  C10_CUDA_CHECK(cudaEventElapsedTime(&span, starts.front(), stops.back()));
  times[repeats] = span;
  return {output, timing};
}

constexpr int64_t kExistingBackward = 0;
constexpr int64_t kAdaptiveBackward = 1;

// RAGGED_POOL_CUDA_BACKWARD is read once, when the library loads. Unset selects the
// adaptive backward, the default since the complete call study in COMPLETE_CALL.md.
const std::string kBackwardChoice = [] {
  const char* choice = std::getenv("RAGGED_POOL_CUDA_BACKWARD");
  return std::string(choice == nullptr ? "" : choice);
}();

int64_t public_backward_kernel() {
  if (kBackwardChoice.empty() || kBackwardChoice == "adaptive") return kAdaptiveBackward;
  TORCH_CHECK(kBackwardChoice == "existing",
              "RAGGED_POOL_CUDA_BACKWARD must be unset, existing or adaptive");
  return kExistingBackward;
}

// Launch one backward kernel on admitted inputs. Every entry of both
// gradients belongs to a group, so each launch writes all of them.
void launch_backward(const at::Tensor& grad, const at::Tensor& values, const at::Tensor& logits,
                     const at::Tensor& offsets, at::Tensor& grad_values, at::Tensor& grad_logits,
                     int64_t kernel, int64_t switch_length, cudaStream_t stream) {
  const int64_t groups = offsets.numel() - 1, width = values.size(1);
  if (groups == 0) return;
  AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "ragged_cuda_backward", [&] {
    if (kernel == kExistingBackward) {
      pool_backward<scalar_t><<<groups, 1, 0, stream>>>(
          grad.const_data_ptr<scalar_t>(), values.const_data_ptr<scalar_t>(),
          logits.const_data_ptr<scalar_t>(), offsets.const_data_ptr<int64_t>(),
          width, grad_values.mutable_data_ptr<scalar_t>(),
          grad_logits.mutable_data_ptr<scalar_t>());
    } else {
      // As in the forward launch, with one more row for y. At the bounds that
      // is 41984 bytes, and 64 more are static, under the 48 KiB a launch may
      // request without opting in.
      const int64_t capacity = values.size(0);
      const size_t bytes =
          static_cast<size_t>(capacity + (kAdaptiveWarps + 1) * width) * sizeof(double);
      pool_backward_adaptive<scalar_t><<<groups, kAdaptiveThreads, bytes, stream>>>(
          grad.const_data_ptr<scalar_t>(), values.const_data_ptr<scalar_t>(),
          logits.const_data_ptr<scalar_t>(), offsets.const_data_ptr<int64_t>(), width,
          capacity, switch_length, grad_values.mutable_data_ptr<scalar_t>(),
          grad_logits.mutable_data_ptr<scalar_t>());
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// What _backward does, with both choices given.
std::tuple<at::Tensor, at::Tensor> routed_backward(
    const at::Tensor& grad_output, const at::Tensor& values,
    const at::Tensor& logits, const at::Tensor& offsets, int64_t admission, int64_t kernel) {
  check_metadata(values, logits, offsets);
  check_grad_metadata(grad_output, values, offsets);
  const c10::cuda::CUDAGuard guard(values.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(values.get_device()).stream();
  const auto grad = grad_output.resolve_neg().contiguous();
  admit_contents(values, logits, offsets, &grad, stream, admission);
  auto grad_values = at::zeros_like(values);
  auto grad_logits = at::zeros_like(logits);
  launch_backward(grad, values, logits, offsets, grad_values, grad_logits, kernel,
                  switch_length_for_width(values.size(1)), stream);
  return {grad_values, grad_logits};
}

std::tuple<at::Tensor, at::Tensor> backward_cuda(
    const at::Tensor& grad_output, const at::Tensor& values,
    const at::Tensor& logits, const at::Tensor& offsets) {
  const int64_t kernel = public_backward_kernel();
  const int64_t admission = public_admission();
  return routed_backward(grad_output, values, logits, offsets, admission, kernel);
}

std::tuple<at::Tensor, at::Tensor> route_backward_cuda(
    const at::Tensor& grad_output, const at::Tensor& values, const at::Tensor& logits,
    const at::Tensor& offsets, int64_t admission, int64_t kernel) {
  check_admission_choice(admission);
  check_kernel_choice(kernel);
  return routed_backward(grad_output, values, logits, offsets, admission, kernel);
}

// The private admission study from COMPLETE_CALL.md. Each repeat waits for
// the stream outside the timed span, then reads the host clock around the
// whole admission of a call, from the status allocation to the last check.
// The result holds those spans in microseconds. With repeats = 0 it admits
// once untimed, so a refusal still reaches Python.
at::Tensor admission_study_cuda(const at::Tensor& values, const at::Tensor& logits,
                                const at::Tensor& offsets,
                                const std::optional<at::Tensor>& grad_output,
                                int64_t admission, int64_t repeats) {
  check_admission_choice(admission);
  TORCH_CHECK(repeats >= 0 && repeats <= 1000, "repeats must be in [0,1000]");
  check_metadata(values, logits, offsets);
  if (grad_output.has_value()) check_grad_metadata(*grad_output, values, offsets);
  const c10::cuda::CUDAGuard guard(values.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(values.get_device()).stream();
  // A backward call makes this contiguous copy before its admission starts.
  const at::Tensor grad =
      grad_output.has_value() ? grad_output->resolve_neg().contiguous() : at::Tensor();
  const at::Tensor* checked = grad_output.has_value() ? &grad : nullptr;
  auto timing = at::empty({repeats}, at::TensorOptions().dtype(at::kDouble));
  if (repeats == 0) {
    admit_contents(values, logits, offsets, checked, stream, admission);
    return timing;
  }
  auto* times = timing.mutable_data_ptr<double>();
  for (int64_t r = 0; r < repeats; ++r) {
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto begin = std::chrono::steady_clock::now();
    admit_contents(values, logits, offsets, checked, stream, admission);
    const auto end = std::chrono::steady_clock::now();
    times[r] = std::chrono::duration<double, std::micro>(end - begin).count();
  }
  return timing;
}

// The private backward study from COMPLETE_CALL.md. It admits once with the
// public admission, then times one backward kernel as forward_study_cuda times
// a forward kernel: the milliseconds of each launch from its own event pair
// behind the same stream hold, then the span from the first start to the
// last stop. The gradients are the same after every launch.
std::tuple<at::Tensor, at::Tensor, at::Tensor> backward_study_cuda(
    const at::Tensor& grad_output, const at::Tensor& values, const at::Tensor& logits,
    const at::Tensor& offsets, int64_t kernel, int64_t switch_length, int64_t repeats) {
  check_kernel_choice(kernel);
  TORCH_CHECK(switch_length >= 0 && switch_length <= kMaximumItems,
              "switch_length must be in [0,4096]");
  TORCH_CHECK(repeats >= 0 && repeats <= 200, "repeats must be in [0,200]");
  check_metadata(values, logits, offsets);
  check_grad_metadata(grad_output, values, offsets);
  const c10::cuda::CUDAGuard guard(values.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(values.get_device()).stream();
  const auto grad = grad_output.resolve_neg().contiguous();
  admit_contents(values, logits, offsets, &grad, stream);
  auto grad_values = at::zeros_like(values);
  auto grad_logits = at::zeros_like(logits);
  auto timing = at::empty({repeats == 0 ? 0 : repeats + 1}, at::TensorOptions().dtype(at::kDouble));
  if (repeats == 0) {
    launch_backward(grad, values, logits, offsets, grad_values, grad_logits, kernel,
                    switch_length, stream);
    return {grad_values, grad_logits, timing};
  }
  StudyEvents owned;
  const cudaEvent_t held = owned.add();
  std::vector<cudaEvent_t> starts, stops;
  for (int64_t r = 0; r < repeats; ++r) {
    starts.push_back(owned.add());
    stops.push_back(owned.add());
  }
  unsigned long long hold = 5000000ull;
  for (int attempt = 0;; ++attempt) {
    hold_stream<<<1, 1, 0, stream>>>(hold);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaEventRecord(held, stream));
    for (int64_t r = 0; r < repeats; ++r) {
      C10_CUDA_CHECK(cudaEventRecord(starts[r], stream));
      launch_backward(grad, values, logits, offsets, grad_values, grad_logits, kernel,
                      switch_length, stream);
      C10_CUDA_CHECK(cudaEventRecord(stops[r], stream));
    }
    const cudaError_t state = cudaEventQuery(held);
    if (state == cudaErrorNotReady) {
      (void)cudaGetLastError();  // Not ready is a state, not a failure.
      break;
    }
    C10_CUDA_CHECK(state);
    TORCH_CHECK(attempt < 4, "the stream hold ended before the host enqueued the timed launches");
    hold *= 4;
  }
  C10_CUDA_CHECK(cudaEventSynchronize(stops.back()));
  auto* times = timing.mutable_data_ptr<double>();
  for (int64_t r = 0; r < repeats; ++r) {
    float milliseconds = 0.0f;
    C10_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, starts[r], stops[r]));
    times[r] = milliseconds;
  }
  float span = 0.0f;
  C10_CUDA_CHECK(cudaEventElapsedTime(&span, starts.front(), stops.back()));
  times[repeats] = span;
  return {grad_values, grad_logits, timing};
}

at::Tensor jvp_cuda(const at::Tensor& values, const at::Tensor& logits,
                    const at::Tensor& offsets, const at::Tensor& dvalues,
                    const at::Tensor& dlogits) {
  check_metadata(values, logits, offsets);
  check_tangent_metadata(dvalues, values);
  check_tangent_metadata(dlogits, logits);
  const c10::cuda::CUDAGuard guard(values.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(values.get_device()).stream();
  const auto contiguous_dvalues = dvalues.resolve_neg().contiguous();
  const auto contiguous_dlogits = dlogits.resolve_neg().contiguous();
  admit_contents(values, logits, offsets, nullptr, stream);
  admit_tangents(contiguous_dvalues, contiguous_dlogits, stream);
  const int64_t groups = offsets.numel() - 1;
  auto output = at::zeros({groups, values.size(1)}, values.options());
  if (groups > 0) {
    AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "ragged_cuda_jvp", [&] {
      pool_jvp<scalar_t><<<groups, 1, 0, stream>>>(
          values.const_data_ptr<scalar_t>(), logits.const_data_ptr<scalar_t>(),
          offsets.const_data_ptr<int64_t>(), contiguous_dvalues.const_data_ptr<scalar_t>(),
          contiguous_dlogits.const_data_ptr<scalar_t>(), values.size(1),
          output.mutable_data_ptr<scalar_t>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return output;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> double_backward_cuda(
    const at::Tensor& grad_grad_values, const at::Tensor& grad_grad_logits,
    const at::Tensor& grad_output, const at::Tensor& values,
    const at::Tensor& logits, const at::Tensor& offsets) {
  check_metadata(values, logits, offsets);
  check_grad_metadata(grad_output, values, offsets);
  check_tangent_metadata(grad_grad_values, values);
  check_tangent_metadata(grad_grad_logits, logits);
  const c10::cuda::CUDAGuard guard(values.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(values.get_device()).stream();
  // Only derivative inputs are normalized. Admission sees the original primals.
  const auto value_upstream = grad_grad_values.resolve_neg().contiguous();
  const auto logit_upstream = grad_grad_logits.resolve_neg().contiguous();
  const auto grad = grad_output.resolve_neg().contiguous();
  admit_contents(values, logits, offsets, &grad, stream);
  admit_tangents(value_upstream, logit_upstream, stream);
  const int64_t groups = offsets.numel() - 1;
  auto grad_grad_output = at::zeros({groups, values.size(1)}, values.options());
  auto grad_values = at::zeros_like(values);
  auto grad_logits = at::zeros_like(logits);
  if (groups > 0) {
    AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "ragged_cuda_double_backward", [&] {
      pool_double_backward<scalar_t><<<groups, 1, 0, stream>>>(
          value_upstream.const_data_ptr<scalar_t>(), logit_upstream.const_data_ptr<scalar_t>(),
          grad.const_data_ptr<scalar_t>(), values.const_data_ptr<scalar_t>(),
          logits.const_data_ptr<scalar_t>(), offsets.const_data_ptr<int64_t>(), values.size(1),
          grad_grad_output.mutable_data_ptr<scalar_t>(), grad_values.mutable_data_ptr<scalar_t>(),
          grad_logits.mutable_data_ptr<scalar_t>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {grad_grad_output, grad_values, grad_logits};
}

}  // namespace

TORCH_LIBRARY(ragged_pool_cuda, library) {
  library.def("pool(Tensor values, Tensor logits, Tensor offsets) -> Tensor");
  library.def("pool_deferred(Tensor values, Tensor logits, Tensor offsets) -> (Tensor, Tensor)");
  library.def("_raise_for_status(Tensor status) -> ()");
  library.def("_backward(Tensor grad_output, Tensor values, Tensor logits, Tensor offsets) -> (Tensor, Tensor)");
  library.def("_jvp(Tensor values, Tensor logits, Tensor offsets, Tensor dvalues, Tensor dlogits) -> Tensor");
  library.def("_double_backward(Tensor grad_grad_values, Tensor grad_grad_logits, Tensor grad_output, Tensor values, Tensor logits, Tensor offsets) -> (Tensor, Tensor, Tensor)");
  library.def("_forward_study(Tensor values, Tensor logits, Tensor offsets, int kernel, int switch_length, int repeats) -> (Tensor, Tensor)");
  library.def("_admitted_output(Tensor values, Tensor logits, Tensor offsets) -> Tensor");
  library.def("_route_forward(Tensor values, Tensor logits, Tensor offsets, int admission, int kernel) -> Tensor");
  library.def("_route_backward(Tensor grad_output, Tensor values, Tensor logits, Tensor offsets, int admission, int kernel) -> (Tensor, Tensor)");
  library.def("_admission_study(Tensor values, Tensor logits, Tensor offsets, Tensor? grad_output, int admission, int repeats) -> Tensor");
  library.def("_backward_study(Tensor grad_output, Tensor values, Tensor logits, Tensor offsets, int kernel, int switch_length, int repeats) -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(ragged_pool_cuda, CUDA, library) {
  library.impl("pool", forward_cuda);
  library.impl("pool_deferred", deferred_forward_cuda);
  library.impl("_raise_for_status", raise_for_status_cuda);
  library.impl("_backward", backward_cuda);
  library.impl("_jvp", jvp_cuda);
  library.impl("_double_backward", double_backward_cuda);
  library.impl("_forward_study", forward_study_cuda);
  library.impl("_admitted_output", admitted_output_cuda);
  library.impl("_route_forward", route_forward_cuda);
  library.impl("_route_backward", route_backward_cuda);
  library.impl("_admission_study", admission_study_cuda);
  library.impl("_backward_study", backward_study_cuda);
}
// Inspect original primals before a generic Negative fallback could copy them.
// Backward intentionally resolves only its admitted logical upstream gradient.
TORCH_LIBRARY_IMPL(ragged_pool_cuda, Negative, library) {
  library.impl("pool", forward_cuda);
  library.impl("pool_deferred", deferred_forward_cuda);
  library.impl("_raise_for_status", raise_for_status_cuda);
  library.impl("_backward", backward_cuda);
  library.impl("_jvp", jvp_cuda);
  library.impl("_double_backward", double_backward_cuda);
  library.impl("_forward_study", forward_study_cuda);
  library.impl("_admitted_output", admitted_output_cuda);
  library.impl("_route_forward", route_forward_cuda);
  library.impl("_route_backward", route_backward_cuda);
  library.impl("_admission_study", admission_study_cuda);
  library.impl("_backward_study", backward_study_cuda);
}

// Setuptools exports this CPython symbol on Windows. Tensor calls use the
// dispatcher registrations above, without a separate pybind11 interface.
PyMODINIT_FUNC PyInit__C() {
  static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_C", nullptr, -1, nullptr};
  return PyModule_Create(&module);
}
