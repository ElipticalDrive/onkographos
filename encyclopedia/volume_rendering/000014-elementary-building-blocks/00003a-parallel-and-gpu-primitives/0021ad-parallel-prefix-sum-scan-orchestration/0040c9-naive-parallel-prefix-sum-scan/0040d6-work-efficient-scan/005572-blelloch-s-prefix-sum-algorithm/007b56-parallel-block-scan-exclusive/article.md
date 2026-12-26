# Parallel Block Scan (Exclusive)


## Overview
Parallel Block Scan is a CUDA kernel that computes the exclusive prefix sum of an array using a single thread block [S1, unofficial]. It is suitable for input sizes up to 2048 elements [S1, unofficial]. It builds on [Blelloch’s Prefix Sum Algorithm](15466-blelloch-s-prefix-sum-algorithm.md) by implementing the two-phase (up-sweep/down-sweep) approach within a single block's shared memory, avoiding the overhead of grid-level coordination required for larger arrays [G].

## How it works
**Inputs and Outputs:**
- Input: `data` (global memory array of size $N$) [S1, unofficial].
- Output: `prefix_sum` (global memory array of size $N$) [S1, unofficial].
- Constraint: $N \le 2048$ [S1, unofficial].

**Data Structures:**
- `tmp`: Shared memory array of type `int`, declared as `extern __shared__ int tmp[]` [S1, unofficial]. It is sized to hold $2 \times \text{blockDim.x}$ elements [S1, unofficial]. Let $L = 2 \times \text{blockDim.x}$ be the leaf count [S1, unofficial]. The array indices range from $0$ to $L-1$ [S1, unofficial].

**Parameters:**
- `MAX_THREADS_PER_BLOCK`: 1024 [S1, unofficial].
- `MAX_ELEMENTS_PER_BLOCK`: 2048 [S1, unofficial].

**Algorithm Steps:**
1. **Load Data:** Each thread $tid$ loads two elements from global memory `data` into shared memory `tmp` [S1, unofficial]. `tmp[tid * 2] = data[tid * 2]` if `tid * 2 < N`, else `0` [S1, unofficial]. `tmp[tid * 2 + 1] = data[tid * 2 + 1]` if `tid * 2 + 1 < N`, else `0` [S1, unofficial]. Threads with `tid * 2 >= N` do not write to `tmp` (or write 0s, effectively padding) [S1, unofficial].
2. **Up-sweep (Reduce) Phase:** Initialize `offset = 1` [S1, unofficial]. Iterate `d` from $L/2$ down to $1$ (inclusive), halving `d` each step [S1, unofficial]. If `tid < d`, calculate indices $ai = \text{offset} \times (2 \times tid + 1) - 1$ and $bi = \text{offset} \times (2 \times tid + 2) - 1$ [S1, unofficial]. Update `tmp[bi] += tmp[ai]` [S1, unofficial]. Double `offset` each iteration [S1, unofficial].
3. **Clear Last Element:** Thread 0 sets `tmp[L - 1] = 0` [S1, unofficial].
4. **Down-sweep (Scan) Phase:** Initialize `offset = 1` [S1, unofficial]. Iterate `d` from $1$ up to $L$ (inclusive), doubling `d` each step [S1, unofficial]. If `tid < d`, calculate indices $ai$ and $bi$ as in the up-sweep phase [S1, unofficial]. Save `v = tmp[ai]` [S1, unofficial]. Set `tmp[ai] = tmp[bi]` [S1, unofficial]. Set `tmp[bi] += v` [S1, unofficial]. Double `offset` each iteration [S1, unofficial].
5. **Write Results:** Each thread $tid$ writes results back to global memory `prefix_sum` [S1, unofficial]. If `tid * 2 < N`, `prefix_sum[tid * 2] = tmp[tid * 2]` [S1, unofficial]. If `tid * 2 + 1 < N`, `prefix_sum[tid * 2 + 1] = tmp[tid * 2 + 1]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def barrier():
    """Synchronization primitive for all threads in the block."""
    pass

def parallel_block_scan_gpu(data, N, block_size):
    leaf_num = 2 * block_size
    tmp = [0] * leaf_num

    # 1. Load input data into shared memory
    for tid in range(block_size):
        if tid * 2 < N:
            tmp[tid * 2] = data[tid * 2]
        if tid * 2 + 1 < N:
            tmp[tid * 2 + 1] = data[tid * 2 + 1]
    barrier()

    # 2. Up-sweep (reduce) phase
    offset = 1
    d = leaf_num // 2
    while d >= 1:
        for tid in range(block_size):
            if tid < d:
                ai = offset * (2 * tid + 1) - 1
                bi = offset * (2 * tid + 2) - 1
                tmp[bi] += tmp[ai]
        barrier()
        offset *= 2
        d //= 2

    # 3. Clear the last element
    if 0 < block_size:
        tmp[leaf_num - 1] = 0
    barrier()

    # 4. Down-sweep (scan) phase
    offset = 1
    d = 1
    while d <= leaf_num:
        for tid in range(block_size):
            if tid < d:
                ai = offset * (2 * tid + 1) - 1
                bi = offset * (2 * tid + 2) - 1
                v = tmp[ai]
                tmp[ai] = tmp[bi]
                tmp[bi] += v
        barrier()
        offset *= 2
        d *= 2

    # 5. Write results to global memory
    prefix_sum = [0] * N
    for tid in range(block_size):
        if tid * 2 < N:
            prefix_sum[tid * 2] = tmp[tid * 2]
        if tid * 2 + 1 < N:
            prefix_sum[tid * 2 + 1] = tmp[tid * 2 + 1]
    return prefix_sum
```

**Edge Cases and Pitfalls:**
- **Input Size:** The algorithm assumes $N \le 2048$ [S1, unofficial]. If $N > 2048$, the block size required would exceed `MAX_THREADS_PER_BLOCK` or the shared memory size would be insufficient [G]. For larger arrays, a multi-block approach (e.g., Parallel Large Scan) is needed [G].
- **Padding:** Elements beyond $N$ must be treated as 0 to ensure correct prefix sum calculation [S1, unofficial]. The load step handles this by writing 0 for out-of-bounds indices [S1, unofficial].
- **Synchronization:** `__syncthreads()` is critical between phases and within loops to ensure all threads have completed their updates before proceeding [G].

## Operating characteristics
- **Time Complexity:** $O(\log N)$ parallel time with $O(N)$ work, where $N$ is the number of elements processed by the block [G].
- **Memory Complexity:** $O(N)$ shared memory for the `tmp` array [G].
- **Performance:** On an i5-11400 @ 2.60GHz + GeForce RTX 2060 Super, for $N=1000$, the kernel time is approximately 0.01190 ms [S1, unofficial]. For $N=10,000,000$, this method is not directly applicable as a single block; however, the multi-block variant (`parallel_large_scan_gpu`) achieves a kernel time of 1.15578 ms [S1, unofficial].
- **Strengths:** Low overhead for small arrays; efficient use of shared memory; no need for grid-level synchronization [G].
- **Limitations:** Limited to small input sizes ($N \le 2048$); not suitable for large-scale scans without decomposition [G].

## Background
Parallel Block Scan is a specific implementation of the parallel prefix sum algorithm tailored for CUDA single-block execution [S1, unofficial]. It follows the Blelloch algorithm's two-phase approach [S1, unofficial]. The implementation is based on an NVIDIA paper on parallel prefix sum [S1, unofficial].

## Sources
[S1] li199603/parallel_prefix_sum, https://github.com/li199603/parallel_prefix_sum, fetched 2026-11-04 (unofficial)
