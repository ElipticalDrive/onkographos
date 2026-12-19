# Parallel Prefix Sum (Scan) Orchestration

Also called: Blelloch Scan, Exclusive/Inclusive Scan via Ping-Pong, Parallel Prefix Sum, Prefix Sum (Scan), Up-Sweep Down-Sweep Scan, Work-Efficient GPU Scan

## Overview
Parallel Prefix Sum (Scan) Orchestration computes cumulative sums of an input array in parallel using a multi-timestep iterative reduction with a ping-pong buffer strategy [S1, unofficial]. It implements a work-efficient balanced binary tree approach with up-sweep and down-sweep phases to optimize memory access and parallelism [S2, unofficial].

## How it works
### Inputs and Outputs
- Input: An array of size $N$ [S1, unofficial].
- Output: The computed prefix sum array [S1, unofficial].
- Auxiliary: A host-accessible buffer to retrieve the total sum from the last element of the active buffer [S1, unofficial].

### Data Structures
- `prefixSumPingBuffer` and `prefixSumPongBuffer`: Ping-pong storage buffers used for intermediate scan results, swapped each iteration with explicit read/write barriers to prevent race conditions [S1, unofficial].
- `totalSumBufferHost`: Host-accessible buffer receiving the final prefix sum total from index $N-1$ of the active ping/pong buffer after the loop completes [S1, unofficial].
- `push_constant`: A 32-bit integer indicating the current iteration step $t$ of the scan algorithm [S1, unofficial].

### Numbered Steps
1. **Initialization:** Initialize the compute shader with a local group size of 256x1x1 and bind the two ping-pong storage buffers [S1, unofficial].
2. **Iteration Setup:** Calculate the iteration count as `iters = ceil(log2(N))` and the workgroup count as `numGroups = ceil(N / 256)` [S1, unofficial].
3. **Timestep Loop:** Loop over timesteps $t$ from 0 to `iters` inclusive. Push the current timestep as a 32-bit constant and dispatch the compute shader [S1, unofficial].
4. **Thread Execution:** Each thread calculates its global index `index = gl_GlobalInvocationID.x`. If `index >= N`, the thread returns immediately [S1, unofficial].
5. **Timestep Formulas:** Apply the even/odd timestep formulas to read from the source buffer and write to the destination buffer based on the current stride $s = 2^t$ [S1, unofficial].
6. **Buffer Swap & Synchronization:** Swap the ping-pong buffers and apply synchronization barriers based on timestep parity to ensure write completion before the next read [S1, unofficial].
7. **Finalization:** After the loop, copy the final sum from index $N-1$ of the active buffer to `totalSumBufferHost` based on iteration parity [S1, unofficial]. Convert to an inclusive scan if required [S2, unofficial].

### Formulas
For a given timestep $t$ and stride $s = 2^t$:
- **Even timesteps ($t \pmod 2 = 0$):** $dst[i] = src[i]$ if $i < s$, else $dst[i] = src[i] + src[i - s]$ [S1, unofficial].
- **Odd timesteps ($t \pmod 2 = 1$):** $src[i] = dst[i]$ if $i < s$, else $src[i] = dst[i] + dst[i - s]$ [S1, unofficial].
- **Total Sum:** $S_{total} = \text{active\_buffer}[N-1]$ [S1, unofficial].

### Parameters
- $N$: Input array size [S1, unofficial].
- `iters`: Number of prefix sum iterations, calculated as $\lceil \log_2 N \rceil$ [S1, unofficial].
- `numGroups`: Number of compute shader workgroups, calculated as $\lceil N / 256 \rceil$ [S1, unofficial].
- `local_group_size`: Thread block size, fixed at 256x1x1 [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_prefix_sum_orchestration(src, N):
    # Initialize ping-pong buffers
    ping = list(src)
    pong = [0] * N
    iters = (N - 1).bit_length() if N > 0 else 0
    
    for t in range(iters + 1):
        stride = 1 << t
        # Simulate compute shader dispatch for each thread [G]
        for idx in range(N):
            if t % 2 == 0: # Even timestep: read from ping, write to pong
                if idx < stride:
                    pong[idx] = ping[idx]
                else:
                    pong[idx] = ping[idx] + ping[idx - stride]
            else: # Odd timestep: read from pong, write to ping
                if idx < stride:
                    ping[idx] = pong[idx]
                else:
                    ping[idx] = pong[idx] + pong[idx - stride]
        # GPU barrier synchronization [G]
        ping, pong = pong, ping
        
    # Determine active buffer after loop
    active = ping if iters % 2 == 0 else pong
    total_sum = active[N - 1]
    return active, total_sum
```

### Edge Cases and Pitfalls
- **Power of Two Padding:** Input may need padding to the next power of two to ensure the tree structure is complete [S2, unofficial].
- **Barrier Ordering:** Barrier ordering must strictly match the ping-pong swap direction to avoid GPU read/write conflicts [S1, unofficial].
- **Inefficient Power Calculation:** Using a naive loop for power calculation instead of bit shifting is inefficient for large exponents [S1, unofficial].
- **Bounds Checking:** Threads with `index >= N` must return immediately to prevent out-of-bounds memory access [S1, unofficial].

## Subtopics

### [CUDA-based Exclusive Prefix Sum for Vertex Indexing](1112-cuda-based-exclusive-prefix-sum-for-vertex-indexing.md)
This method solves the duplicate vertex calculation problem in GPU-based parallel isosurface extraction by using an exclusive prefix sum to compute correct global vertex indices. Unlike sibling methods that may only apply stream compaction to triangles, this approach applies scan-based indexing to both vertices and triangles, ensuring unique, non-overlapping global indices without expensive post-processing merging.

### [Wait-Free Radix Sort](1879-wait-free-radix-sort.md)
A parallel sorting algorithm for GPU execution that avoids inter-workgroup spin-waiting by using a hierarchical Blelloch scan to compute element positions. It sets itself apart from [Global Accumulator + Compaction](10410-global-accumulator-compaction.md) by eliminating cross-workgroup polling and busy-waits, which can degenerate into wasted cycles on devices without fixed scheduling guarantees.

### [Group Prefix Sum for Shell Lists](2746-group-prefix-sum-for-shell-lists.md)
A parallel shell list compaction method used in GPU-based isosurface extraction. It replaces sequential processing by thread 0 with a parallel prefix sum approach. It coordinates with the octree to derive block offsets from the first active octree nodes (AOs) in each shell.

### [Exclusive Prefix Sum (Scan)](3007-exclusive-prefix-sum-scan.md)
Computes an output array $O$ from an input array $I$ such that $O[i] = \sum_{j=0}^{i-1} I[j]$ with $O[0]=0$. It differs from its siblings by serving as the fundamental indexing engine for stream compaction and hierarchical subdivision, whereas [CUDA-based Exclusive Prefix Sum for Vertex Indexing](1112-cuda-based-exclusive-prefix-sum-for-vertex-indexing.md) targets specific vertex buffer layouts and [Naive Parallel Prefix Sum (Scan)](10348-naive-parallel-prefix-sum-scan.md) lacks the work-efficient tree-based optimization.

### [Naive Parallel Prefix Sum (Scan)](10348-naive-parallel-prefix-sum-scan.md)
A GPU-based algorithm for computing the inclusive prefix sum using global memory and multiple kernel invocations. It serves as a baseline implementation compatible with arbitrary input sizes, distinguishing itself from work-efficient variants by its iterative, level-by-level reduction approach which results in higher computational work but simpler synchronization logic within each kernel launch. Unlike in-place tree-based methods, it avoids race conditions by double-buffering data between two device arrays across iterations.

### [Global Accumulator + Compaction](10410-global-accumulator-compaction.md)
A two-pass GPU compute system that gathers per-proxy visible splat counts and computes prefix sums to generate indirect dispatch and draw arguments for global Phase-3 passes. It determines global memory offsets and dispatch parameters for subsequent distance calculation, sorting, and drawing operations by aggregating per-proxy visibility data. Unlike sibling methods that focus on internal block sorting [Wait-Free Radix Sort](1879-wait-free-radix-sort.md) or vertex indexing [CUDA-based Exclusive Prefix Sum for Vertex Indexing](1112-cuda-based-exclusive-prefix-sum-for-vertex-indexing.md), this method bridges per-proxy visibility culling and global execution.

### Chunked Parallel Prefix Sum (Scan) with Backward Pass
Python-bound CUDA functions for chunked inclusive/exclusive prefix sums and products [S3, unofficial]. They support normalization and backward passes for gradients [S3, unofficial]. Parameters include `chunk_starts` (start indices for each chunk), `chunk_cnts` (counts of elements in each chunk), `inputs` (input tensor), `normalize` (flag to normalize the output), and `backward` (flag to compute backward pass/gradients) [S3, unofficial].

### Distributed Scan Algorithm
A distributed parallel scan algorithm for multi-process environments [S4, unofficial]. Steps include:
1. **Local Scan:** Each process $P_i$ runs `thrust::inclusive_scan` on its local data segment [S4, unofficial].
2. **Gather Local Sums:** Collect the final element (total sum) from each process's local scan result using `MPI_Gather` [S4, unofficial]. Alternatively, use `MPI_Exscan` to compute prefix sums of the local sums directly [S4, unofficial].
3. **Global Prefix Sum:** Run `thrust::inclusive_scan` on the gathered local sums to compute the cumulative offsets for each process [S4, unofficial].
4. **Apply Offsets:** Use `thrust::transform` to add the scattered offset to each element in the local scan results, producing the final distributed prefix sum [S4, unofficial].

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Strengths:** Work-efficient tree-based reduction and race-condition avoidance via ping-pong buffers [S1, unofficial][S2, unofficial].
- **Limitations:** Requires power-of-two padding (potential memory waste), complex synchronization logic in tree-based approaches, and careful barrier management in ping-pong strategies [S1, unofficial][S2, unofficial].
- **When to Use:** When stream compaction or hierarchical indexing is required in parallel computing pipelines [S2, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
The parallel prefix sum is a fundamental primitive in parallel computing [G]. It has been widely adopted in GPU programming for tasks such as stream compaction [S2, unofficial].

## Sources
[S1] Show HN: 3DGS.cpp – performant, cross platform Gaussian Splatting with Vulkan, https://github.com/shg8/3DGS.cpp, fetched 2026-10-26 (unofficial)
[S2] GitHub - jichumao/Stream-Compaction, https://github.com/jichumao/Stream-Compaction, fetched 2026-10-29 (unofficial)
[S3] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
[S4] Visualization and Data Analysis for High-Performance Computing, https://doi.org/10.2172/1329547, fetched 2026-10-26 (unofficial)
