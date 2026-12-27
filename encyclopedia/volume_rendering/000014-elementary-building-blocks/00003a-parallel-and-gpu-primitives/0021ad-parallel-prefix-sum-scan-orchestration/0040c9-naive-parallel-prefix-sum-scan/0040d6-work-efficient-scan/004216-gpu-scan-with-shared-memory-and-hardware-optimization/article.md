# GPU Scan with Shared Memory and Hardware Optimization

Also called: GPU Gem Ch 39 Example 39.1/39.2, GPU Gems 3 Ch 39 Example 39.1/39.2, Optimized GPU Scan, Parallel Block Scan (GPU)

## Overview
This method implements a parallel prefix sum (scan) on the GPU by processing data in blocks using shared memory, optimizing for bank conflict avoidance and occupancy [S1][S2, unofficial]. It builds on [Work-Efficient Scan](10349-work-efficient-scan.md) by providing a concrete GPU kernel implementation that handles memory layout and hardware constraints [S1][S2, unofficial]. It differs from [Blelloch’s Prefix Sum Algorithm](15466-blelloch-s-prefix-sum-algorithm.md) by using a specific upsweep/downsweep tree structure within shared memory rather than the two-phase global memory approach, and by explicitly addressing shared memory bank conflicts [S1][S2, unofficial].

## How it works
The method computes the inclusive prefix sum of an array of $N$ elements [S2, unofficial]. It supports two variants: a standard block scan and a bank-conflict-avoidance (BCAO) block scan [S2, unofficial]. For arrays larger than a single block, it recursively scans block totals and adds them to the block results [S2, unofficial].

### Inputs and Outputs
- **Input**: `data` (array of $N$ integers), `N` (number of elements), `bcao` (boolean flag for bank conflict avoidance) [S2, unofficial].
- **Output**: `prefix_sum` (array of $N$ integers, inclusive prefix sum) [S2, unofficial].
- **Auxiliary**: `sums` (array of block totals, size equal to number of blocks) [S2, unofficial].

### Data Structures
- **Shared Memory (`tmp`)**: Array of integers. Size depends on `bcao` and `padding_N` (next power of two $\ge N$) [S2, unofficial].
  - Standard: `padding_N * sizeof(int)` [S2, unofficial].
  - BCAO: `(padding_N + CONFLICT_FREE_OFFSET(padding_N - 1)) * sizeof(int)` [S2, unofficial].
- **Global Memory**: Input `d_data`, Output `d_prefix_sum`, Auxiliary `d_sums`, `d_sums_prefix_sum` [S2, unofficial].

### Parameters
- `MAX_ELEMENTS_PER_BLOCK`: Maximum elements processed per block (hardware-dependent) [S2, unofficial].
- `MAX_THREADS_PER_BLOCK`: Threads per block (e.g., 512) [S2, unofficial].
- `bcao`: If `true`, uses conflict-free addressing; if `false`, uses standard addressing [S2, unofficial].
- `CONFLICT_FREE_OFFSET(i)`: A function that returns an offset to avoid shared memory bank conflicts. Typically, this involves skipping elements to ensure threads accessing adjacent words do not hit the same bank [S1]. The exact implementation is not provided in the sources, but it is applied to indices `ai` and `bi` [S2, unofficial].

### Steps
1. **Memory Allocation and Data Copy**: Allocate device memory for `d_data` and `d_prefix_sum` of size $N \times \text{sizeof(int)}$ [S2, unofficial]. Copy `data` from host to `d_data` [S2, unofficial].
2. **Single Block Scan (if $N \le \text{MAX_ELEMENTS_PER_BLOCK}$)**: Calculate `padding_N` as the next power of two $\ge N$ [S2, unofficial]. Determine shared memory size and launch kernel: If `bcao` is true, launch `parallel_block_scan_bcao_kernel` with grid size 1, block size `padding_N / 2`, and shared memory size `(padding_N + CONFLICT_FREE_OFFSET(padding_N - 1)) * sizeof(int)` [S2, unofficial]. Else, launch `parallel_block_scan_kernel` with grid size 1, block size `padding_N / 2`, and shared memory size `padding_N * sizeof(int)` [S2, unofficial].
3. **Multi-Block Scan (if $N > \text{MAX_ELEMENTS_PER_BLOCK}$)**: Calculate `block_num = ceil(N / MAX_ELEMENTS_PER_BLOCK)` [S2, unofficial]. Allocate `d_sums` and `d_sums_prefix_sum` of size `block_num * sizeof(int)` [S2, unofficial]. Launch block scan kernel (`parallel_large_scan_bcao_kernel` or `parallel_large_scan_kernel`) with `block_num` blocks and `MAX_THREADS_PER_BLOCK` threads per block, outputting block totals to `d_sums` [S2, unofficial]. If `block_num > 1`, recursively call `recursive_scan` on `d_sums` to compute prefix sums of block totals, storing result in `d_sums_prefix_sum` [S2, unofficial]. Launch `add_kernel` to add block prefix sums to each element in the corresponding block of `d_prefix_sum` [S2, unofficial].
4. **Copy Back**: Copy `d_prefix_sum` to host `prefix_sum` [S2, unofficial]. Free device memory [S2, unofficial].

### Kernel Implementation Details

#### Standard Block Scan Kernel (`parallel_block_scan_kernel`)
Each thread `tid` loads two elements into shared memory `tmp` [S2, unofficial].
- **Load**:
  - `tmp[tid * 2] = (tid * 2 + block_offset < N) ? data[tid * 2 + block_offset] : 0` [S2, unofficial]
  - `tmp[tid * 2 + 1] = (tid * 2 + 1 + block_offset < N) ? data[tid * 2 + 1 + block_offset] : 0` [S2, unofficial]
  - `__syncthreads()` [S2, unofficial]
- **Upsweep (Reduce)**:
  - `offset = 1` [S2, unofficial]
  - For `d` from `leaf_num >> 1` down to 1: [S2, unofficial]
    - If `tid < d`: [S2, unofficial]
      - `ai = offset * (2 * tid + 1) - 1` [S2, unofficial]
      - `bi = offset * (2 * tid + 2) - 1` [S2, unofficial]
      - `tmp[bi] += tmp[ai]` [S2, unofficial]
    - `offset *= 2` [S2, unofficial]
    - `__syncthreads()` [S2, unofficial]
- **Reset Root**:
  - If `tid == 0`: [S2, unofficial]
    - `sums[bid] = tmp[leaf_num - 1]` [S2, unofficial]
    - `tmp[leaf_num - 1] = 0` [S2, unofficial]
  - `__syncthreads()` [S2, unofficial]
- **Downsweep (Scan)**:
  - For `d` from 1 up to `leaf_num` (doubling `d` each iteration): [S2, unofficial]
    - `offset >>= 1` [S2, unofficial]
    - If `tid < d`: [S2, unofficial]
      - `ai = offset * (2 * tid + 1) - 1` [S2, unofficial]
      - `bi = offset * (2 * tid + 2) - 1` [S2, unofficial]
      - `v = tmp[ai]` [S2, unofficial]
      - `tmp[ai] = tmp[bi]` [S2, unofficial]
      - `tmp[bi] += v` [S2, unofficial]
    - `__syncthreads()` [S2, unofficial]
- **Store**:
  - If `tid * 2 + block_offset < N`: `prefix_sum[tid * 2 + block_offset] = tmp[tid * 2]` [S2, unofficial]
  - If `tid * 2 + 1 + block_offset < N`: `prefix_sum[tid * 2 + 1 + block_offset] = tmp[tid * 2 + 1]` [S2, unofficial]

#### BCAO Block Scan Kernel (`parallel_block_scan_bcao_kernel`)
Similar to standard, but uses `CONFLICT_FREE_OFFSET` for shared memory indices [S2, unofficial].
- **Load**:
  - `ai = tid`, `bi = tid + (leaf_num >> 1)` [S2, unofficial]
  - `offset_ai = CONFLICT_FREE_OFFSET(ai)`, `offset_bi = CONFLICT_FREE_OFFSET(bi)` [S2, unofficial]
  - `tmp[ai + offset_ai] = (ai + block_offset < N) ? data[ai + block_offset] : 0` [S2, unofficial]
  - `tmp[bi + offset_bi] = (bi + block_offset < N) ? data[bi + block_offset] : 0` [S2, unofficial]
  - `__syncthreads()` [S2, unofficial]
- **Upsweep**:
  - `offset = 1` [S2, unofficial]
  - For `d` from `leaf_num >> 1` down to 1: [S2, unofficial]
    - If `tid < d`: [S2, unofficial]
      - `ai = offset * (2 * tid + 1) - 1` [S2, unofficial]
      - `bi = offset * (2 * tid + 2) - 1` [S2, unofficial]
      - `ai += CONFLICT_FREE_OFFSET(ai)` [S2, unofficial]
      - `bi += CONFLICT_FREE_OFFSET(bi)` [S2, unofficial]
      - `tmp[bi] += tmp[ai]` [S2, unofficial]
    - `offset *= 2` [S2, unofficial]
    - `__syncthreads()` [S2, unofficial]
- **Reset Root**:
  - If `tid == 0`: [S2, unofficial]
    - `last_idx = leaf_num - 1 + CONFLICT_FREE_OFFSET(leaf_num - 1)` [S2, unofficial]
    - `sums[bid] = tmp[last_idx]` [S2, unofficial]
    - `tmp[last_idx] = 0` [S2, unofficial]
  - `__syncthreads()` [S2, unofficial]
- **Downsweep**:
  - For `d` from 1 up to `leaf_num`: [S2, unofficial]
    - `offset >>= 1` [S2, unofficial]
    - If `tid < d`: [S2, unofficial]
      - `ai = offset * (2 * tid + 1) - 1` [S2, unofficial]
      - `bi = offset * (2 * tid + 2) - 1` [S2, unofficial]
      - `ai += CONFLICT_FREE_OFFSET(ai)` [S2, unofficial]
      - `bi += CONFLICT_FREE_OFFSET(bi)` [S2, unofficial]
      - `v = tmp[ai]` [S2, unofficial]
      - `tmp[ai] = tmp[bi]` [S2, unofficial]
      - `tmp[bi] += v` [S2, unofficial]
    - `__syncthreads()` [S2, unofficial]
- **Store**:
  - If `ai + block_offset < N`: `prefix_sum[ai + block_offset] = tmp[ai + offset_ai]` [S2, unofficial]
  - If `bi + block_offset < N`: `prefix_sum[bi + block_offset] = tmp[bi + offset_bi]` [S2, unofficial]

#### Add Kernel (`add_kernel`)
- For each thread `tid` in block `bid`: [S2, unofficial]
  - `ai = tid + block_offset` [S2, unofficial]
  - `bi = tid + (MAX_ELEMENTS_PER_BLOCK >> 1) + block_offset` [S2, unofficial]
  - If `ai < N`: `prefix_sum[ai] += valus[bid]` [S2, unofficial]
  - If `bi < N`: `prefix_sum[bi] += valus[bid]` [S2, unofficial]

### Edge Cases and Pitfalls
- **Bank Conflicts**: Standard access patterns may cause shared memory bank conflicts, reducing performance. The BCAO variant mitigates this but requires careful offset calculation [S1][S2, unofficial].
- **Occupancy**: Using maximum shared memory per block reduces occupancy (e.g., 1 block per SM), which may not yield best performance [S1].
- **Boundary Conditions**: Elements beyond $N$ must be treated as 0 to avoid out-of-bounds access and incorrect sums [S2, unofficial].
- **Recursion Depth**: For very large $N$, recursion depth may be significant, but the sources do not specify a limit or iterative alternative [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: Depends on shared memory size and bank conflict avoidance. BCAO avoids bank conflicts at the cost of additional offset calculations [S1][S2, unofficial].
- **Strengths**: Efficient for moderate $N$ within a block; handles large $N$ via recursion; bank conflict avoidance improves performance [S1][S2, unofficial].
- **Limitations**: Shared memory limits block size [S1]. Bank conflict offset calculation is non-trivial [S1][S2, unofficial].
- **When to Use**: When $N$ fits within shared memory or can be efficiently partitioned; when bank conflicts are a concern [S1][S2, unofficial].
- **When Not to Use**: For very large $N$ where recursion overhead is significant; when shared memory is limited [S1][S2, unofficial].

## Background
This method is based on GPU Gems 3 Chapter 39 Examples 39.1 and 39.2 [S1]. It is part of a stream compaction project and is used as a building block for radix sort [S1]. The BCAO variant is an optimization to avoid shared memory bank conflicts [S1][S2, unofficial].

## Sources
[S1] Project2-Stream-Compaction/INSTRUCTION.md at main, https://github.com/CIS565-Fall-2022/Project2-Stream-Compaction/blob/main/INSTRUCTION.md, fetched 2026-10-29
[S2] li199603/parallel_prefix_sum, https://github.com/li199603/parallel_prefix_sum, fetched 2026-11-04 (unofficial)
