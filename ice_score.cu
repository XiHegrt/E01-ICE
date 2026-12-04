#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int threads = 128;
constexpr int warp_width = 32;

__device__ int assignment(double score) {
    return (score > 1.0) - (score < 1.0);
}

__global__ void score_losses(const double* scores, const int8_t* labels,
                             const int64_t* anchors, int* losses,
                             int samples, int dimensions) {
    const int row = blockIdx.x;
    const int thread = threadIdx.x;
    const int lane = thread % warp_width;
    const double* row_scores = scores + static_cast<int64_t>(row) * samples;
    int mismatches = 0;
    for (int i = thread; i < samples; i += blockDim.x) {
        mismatches += assignment(row_scores[i]) != labels[i];
    }
    for (int i = thread; i < dimensions; i += blockDim.x) {
        const int64_t sample = anchors[static_cast<int64_t>(row) * dimensions + i];
        mismatches -= assignment(row_scores[sample]) != labels[sample];
    }

    __shared__ int warp_counts[threads / warp_width];
    for (int offset = warp_width / 2; offset > 0; offset /= 2) {
        mismatches += __shfl_down_sync(0xffffffff, mismatches, offset);
    }
    if (lane == 0) warp_counts[thread / warp_width] = mismatches;
    __syncthreads();

    if (thread == 0) {
        int pos = 0;
        for (int count : warp_counts) pos += count;
        losses[row] = min(pos, samples - dimensions - pos);
    }
}
}  // namespace

extern "C" int ice_score(const double* scores, const int8_t* labels,
                         const int64_t* anchors, int* losses, int candidates,
                         int samples, int dimensions, cudaStream_t stream) {
    score_losses<<<candidates, threads, 0, stream>>>(
        scores, labels, anchors, losses, samples, dimensions);
    return cudaGetLastError();
}
