# Radix Sort (GPU)

Also called: RadixSortCountCS, RadixSortDigitPrefixSumCS, RadixSortPrefixSumCS, RadixSortScatterCS

## Overview
A GPU-based integer sorting algorithm implemented via four compute shader passes: histogram counting, prefix sum, digit prefix sum, and scatter [S1, unofficial]. It is implemented using a parallel prefix sum (scan) subroutine [S2].

## How it works
The method sorts integer keys digit-by-digit using four distinct compute shader stages [S1, unofficial]. Each stage operates on tiles of the input data to maximize parallel throughput [G].

### Inputs and Outputs
*   **Input Keys:** `SrcKeys` (`SRV StructuredBuffer<uint>`) [S1, unofficial].
*   **Input Values:** `SrcVals` (`UAV RWStructuredBuffer<uint>`) [S1, unofficial].
*   **Output Keys:** `DstKeys` (`UAV RWStructuredBuffer<uint>`) [S1, unofficial].
*   **Output Values:** `DstVals` (`UAV RWStructuredBuffer<uint>`) [S1, unofficial].
*   **Parameters:** `SortParams` (`SRV StructuredBuffer<uint>`) containing `RadixShift`, `Count`, `NumTiles`, and `UseIndirectSort` [S1, unofficial].

### Data Structures
The implementation relies on two primary `RWStructuredBuffer<uint>` arrays for coordination between passes [S1, unofficial]:
1.  **HistogramBuffer**: Stores the count of keys falling into each digit bin for each tile [S1, unofficial].
2.  **DigitOffsetBuffer**: Stores the starting offset for each digit bin within each tile after the prefix sum is computed [S1, unofficial].

### Numbered Steps
1.  **Histogram Counting Pass (`RadixSortCountCS`)**
    *   **Goal:** Count occurrences of each digit value in the current radix position for each tile [S1, unofficial].
    *   **Logic:** Each thread block processes a subset of the `Count` elements [G]. For each element, extract the current radix digit and atomically increment the corresponding bin in `HistogramBuffer` [S1, unofficial].
2.  **Prefix Sum Pass (`RadixSortPrefixSumCS`)**
    *   **Goal:** Compute the exclusive prefix sum of the histogram counts to determine starting offsets for each bin [S1, unofficial].
    *   **Logic:** Flatten the `HistogramBuffer` into a 1D array of size $256 \times \text{NumTiles}$ [G]. Perform a parallel prefix sum (scan) on this array [S2]. Store results in `DigitOffsetBuffer` [S1, unofficial].
3.  **Digit Prefix Sum Pass (`RadixSortDigitPrefixSumCS`)**
    *   **Goal:** Adjust offsets to ensure stable sorting and correct bin boundaries across tiles [S1, unofficial].
    *   **Logic:** Apply additional adjustments to `DigitOffsetBuffer` based on specific binning requirements or inter-tile dependencies [S1, unofficial].
4.  **Scatter Pass (`RadixSortScatterCS`)**
    *   **Goal:** Distribute elements into their sorted positions based on the computed offsets [S1, unofficial].
    *   **Logic:** Each thread block processes its subset of elements [G]. For each element, extract the digit, compute the bin offset from `DigitOffsetBuffer`, atomically increment the offset to get the write position, and write the key and value to `DstKeys` and `DstVals` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def atomic_add(buffer, index, val):
    """Simulates GPU atomic add; returns the old value at buffer[index]."""
    old = buffer[index]
    buffer[index] = old + val
    return old

def exclusive_scan(arr):
    """Computes an exclusive prefix sum (scan) on a 1D array."""
    n = len(arr)
    if n == 0: return []
    out = [0] * n
    for i in range(1, n):
        out[i] = out[i-1] + arr[i-1]
    return out

def RadixSortCountCS(SrcKeys, HistogramBuffer, RadixShift, Count, NumTiles, thread_id, block_id, block_dim):
    tile_id = block_id
    tile_size = (Count + NumTiles - 1) // NumTiles
    tile_start = tile_id * tile_size
    tile_end = min(tile_start + tile_size, Count)
    local_hist = [0] * 256
    for i in range(thread_id, tile_end - tile_start, block_dim):
        key = SrcKeys[tile_start + i]
        digit = (key >> RadixShift) & 0xFF
        local_hist[digit] += 1
    for b in range(256):
        HistogramBuffer[tile_id * 256 + b] = local_hist[b]

def RadixSortPrefixSumCS(HistogramBuffer, DigitOffsetBuffer, NumTiles):
    flat_hist = []
    for t in range(NumTiles):
        for b in range(256):
            flat_hist.append(HistogramBuffer[t * 256 + b])
    flat_scan = exclusive_scan(flat_hist)
    for t in range(NumTiles):
        for b in range(256):
            DigitOffsetBuffer[t * 256 + b] = flat_scan[t * 256 + b]

def RadixSortDigitPrefixSumCS(DigitOffsetBuffer):
    # Adjusts offsets for inter-tile binning or specific requirements
    # Implementation details not provided in sources [G]
    pass

def RadixSortScatterCS(SrcKeys, SrcVals, DstKeys, DstVals, DigitOffsetBuffer, RadixShift, Count, NumTiles, thread_id, block_id, block_dim):
    tile_id = block_id
    tile_size = (Count + NumTiles - 1) // NumTiles
    tile_start = tile_id * tile_size
    tile_end = min(tile_start + tile_size, Count)
    for i in range(thread_id, tile_end - tile_start, block_dim):
        key = SrcKeys[tile_start + i]
        val = SrcVals[tile_start + i]
        digit = (key >> RadixShift) & 0xFF
        idx = tile_id * 256 + digit
        pos = atomic_add(DigitOffsetBuffer, idx, 1)
        DstKeys[pos] = key
        DstVals[pos] = val
```

### Parameters
*   **RadixShift**: The bit shift amount for the current radix digit being processed [S1, unofficial].
*   **Count**: The total number of elements to sort [S1, unofficial].
*   **NumTiles**: The number of tiles used for parallel histogramming [S1, unofficial].
*   **UseIndirectSort**: Flag indicating whether indirect dispatch is used [S1, unofficial].

### Edge Cases and Pitfalls
*   **Key Width**: For keys wider than 8 bits, multiple passes are required, each with an incremented `RadixShift` [G].
*   **Buffer Management**: Care must be taken to reuse buffers or unbind them between passes to stay within GPU UAV limits [G].
*   **Precision**: Ensure that the `RadixShift` and digit extraction logic correctly handle the full range of integer keys without overflow [G].

## Subtopics

### [Binning State Allocation and Sorting](18582-binning-state-allocation-and-sorting.md)
This method allocates and initializes the `BinningState` structure and performs a radix sort on point list keys [G]. It serves as a specialized orchestration step within GPU-based volume rendering pipelines to reorder point cloud data [G].

## Operating characteristics
*   **Time Complexity**: $O(N \cdot \frac{B}{R})$, where $N$ is the number of elements, $B$ is the total number of bits in the key, and $R$ is the radix (typically 8) [G]. Each pass is $O(N)$ or $O(\text{NumTiles} \cdot 256)$ for the scan [S2].
*   **Memory Complexity**: $O(N)$ for input/output buffers, plus $O(\text{NumTiles} \cdot 256)$ for histogram and offset buffers [G].
*   **Strengths**: Efficient for large datasets on GPU; leverages parallel histogramming and scan primitives [S2].
*   **Limitations**: Requires multiple passes (4 in this implementation); overhead for small datasets; sensitive to memory bandwidth for large histograms [G].
*   **When to Use**: Large-scale point cloud sorting where stability and parallelism are critical [G].
*   **When Not to Use**: Small datasets where CPU-based sorts might be faster due to lower overhead [G].

## Background
The method is part of the OpenSplat4D project [S1, unofficial]. It is designed to handle large-scale data efficiently by decomposing the sort into histogram, scan, and scatter stages [S1, unofficial]. The implementation relies on a parallel prefix sum subroutine [S2].

## Sources
[S1] YuanBaoSMadLab/OpenSplat4D, https://github.com/YuanBaoSMadLab/OpenSplat4D, fetched 2026-10-27 (unofficial)
[S2] Project2-Stream-Compaction/INSTRUCTION.md at main, https://github.com/CIS565-Fall-2022/Project2-Stream-Compaction/blob/main/INSTRUCTION.md, fetched 2026-10-29
