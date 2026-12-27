# Binning State Allocation and Sorting

Also called: Radix Sort on Point List Keys

## Overview
This method allocates and initializes the `BinningState` structure and performs a radix sort on point list keys [S1, unofficial]. It serves as a specialized orchestration step within GPU-based volume rendering pipelines to reorder point cloud data [G].

## How it works
**Inputs:** `P` (number of points), `binning` (context holding `BinningState` fields) [G].
**Outputs:** Sorted `binning.point_list_keys` and permuted `binning.point_list` [S1, unofficial].

**Data Structures:**
The `BinningState` is a struct containing pointers to device memory [S2, unofficial]. Its fields are allocated via `obtain` [S1, unofficial]. The layout is:
- `point_list`: `uint32_t*`, size `P` [S2, unofficial].
- `point_list_unsorted`: `uint32_t*`, size `P` [S2, unofficial].
- `point_list_keys`: `uint32_t*`, size `P` [S2, unofficial].
- `point_list_keys_unsorted`: `uint32_t*`, size `P` [S2, unofficial].
- `list_sorting_space`: `char*`, dynamic size from sort [S1, S2, unofficial].

**Steps:**
1. Allocate the `BinningState` structure and its device memory buffers using `obtain` [S1, S2, unofficial].
2. Initialize `point_list_keys_unsorted` and `point_list_unsorted` with raw point data [G].
3. Perform radix sort on pairs of keys and indices using `cub::DeviceRadixSort::SortPairs` [S1, unofficial].
4. The sort reorders `point_list_keys` in ascending order and permutes `point_list` accordingly [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def allocate_device_memory(size, dtype):
    return [0] * size

def radix_sort_pairs_32(keys_in, keys_out, values_in, values_out, num_items):
    # Standard 32-bit radix sort for pairs [G]
    pairs = list(zip(keys_in, values_in))
    for shift in range(0, 32, 8):
        buckets = [[] for _ in range(256)]
        for k, v in pairs:
            byte_val = (k >> shift) & 0xFF
            buckets[byte_val].append((k, v))
        pairs = [item for bucket in buckets for item in bucket]
    for i in range(num_items):
        keys_out[i] = pairs[i][0]
        values_out[i] = pairs[i][1]

def binning_state_allocation_and_sorting(P, binning):
    # Step 1: Allocate BinningState fields via obtain
    binning.point_list = allocate_device_memory(P, 'uint32_t')
    binning.point_list_unsorted = allocate_device_memory(P, 'uint32_t')
    binning.point_list_keys = allocate_device_memory(P, 'uint32_t')
    binning.point_list_keys_unsorted = allocate_device_memory(P, 'uint32_t')
    # Temporary space size is dynamic; exact formula not given in sources [G]
    sorting_size = P * 4
    binning.list_sorting_space = allocate_device_memory(sorting_size, 'char')
    binning.sorting_size = sorting_size

    # Step 2: Initialize unsorted arrays with raw point data [G]
    # binning.point_list_keys_unsorted[:] = raw_keys
    # binning.point_list_unsorted[:] = raw_indices

    # Step 3: Perform radix sort on pairs of keys and indices
    # The sources provide a CUDA C++ API call: cub::DeviceRadixSort::SortPairs(nullptr, binning.sorting_size, binning.point_list_keys_unsorted, binning.point_list_keys, binning.point_list_unsorted, binning.point_list, P) [S1, unofficial]
    radix_sort_pairs_32(
        keys_in=binning.point_list_keys_unsorted,
        keys_out=binning.point_list_keys,
        values_in=binning.point_list_unsorted,
        values_out=binning.point_list,
        num_items=P
    )
```

**Parameters:**
- `P`: Number of points. Typical values: Not given in the sources [S1, S2, unofficial].
- `sorting_size`: Size of temporary memory for radix sort. Typical values: Not given in the sources [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
- Not given in the sources [S1, S2, unofficial].

## Subtopics

### BinningState Buffer Layout
This variant focuses specifically on the memory layout of the `BinningState` struct [S2, unofficial]. It defines the five fields (`point_list`, `point_list_unsorted`, `point_list_keys`, `point_list_keys_unsorted`, `list_sorting_space`) and their types (`uint32_t*` or `char*`) and sizes (`P` or dynamic) [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, S2, unofficial].
- **Memory Complexity:** Not given in the sources [S1, S2, unofficial].
- **Performance:** Not given in the sources [S1, S2, unofficial].
- **Strengths:** Not given in the sources [S1, S2, unofficial].
- **Limitations:** Not given in the sources [S1, S2, unofficial].

## Background
The method appears in implementations such as r2_gaussian and PFGS [S1, S2, unofficial]. It relies on `cub::DeviceRadixSort` for high-performance sorting [S1, unofficial].

## Sources
[S1] Ruyi-Zha/r2_gaussian, https://github.com/Ruyi-Zha/r2_gaussian, fetched 2026-10-26 (unofficial)
[S2] Mercerai/PFGS, https://github.com/Mercerai/PFGS, fetched 2026-10-28 (unofficial)
