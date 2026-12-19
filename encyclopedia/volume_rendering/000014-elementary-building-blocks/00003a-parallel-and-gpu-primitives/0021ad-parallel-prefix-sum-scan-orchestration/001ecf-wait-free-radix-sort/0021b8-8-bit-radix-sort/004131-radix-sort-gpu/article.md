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
*   **Coordination Buffers:** `HistogramBuffer` and `DigitOffsetBuffer` (`UAV RWStructuredBuffer<uint>`) coordinate data between passes [S1, unofficial].

### Data Structures
The implementation uses `RWStructuredBuffer<uint>` arrays for histogram accumulation and offset storage across the four passes [S1, unofficial]. `HistogramBuffer` stores per-tile digit counts, while `DigitOffsetBuffer` stores computed bin offsets after the prefix sum stage [G].

### Numbered Steps
1.  **Histogram Counting Pass (`RadixSortCountCS`)**
    *   **Goal:** Populate `HistogramBuffer` with digit frequencies for each tile [S1, unofficial].
    *   **Logic:** Threads iterate over their assigned tile's elements, extract the current radix digit, and atomically increment the corresponding bin in `HistogramBuffer` [G].
2.  **Prefix Sum Pass (`RadixSortPrefixSumCS`)**
    *   **Goal:** Compute starting offsets for each digit bin across all tiles [S1, unofficial].
    *   **Logic:** Flatten the `HistogramBuffer` into a 1D array of size $\text{NumTiles} \times 256$, perform an exclusive parallel prefix sum, and store the results in `DigitOffsetBuffer` [G].
3.  **Digit Prefix Sum Pass (`RadixSortDigitPrefixSumCS`)**
    *   **Goal:** Finalize bin boundaries for the scatter stage [S1, unofficial].
    *   **Logic:** Process `DigitOffsetBuffer` to adjust offsets for inter-tile dependencies or specific binning requirements [G].
4.  **Scatter Pass (`RadixSortScatterCS`)**
    *   **Goal:** Write elements to their sorted positions in `DstKeys` and `DstVals` [S1, unofficial].
    *   **Logic:** Threads iterate over their tile, extract the digit, compute the write position using `DigitOffsetBuffer`, atomically increment the offset, and store the key and value [G].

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
    for i in range(thread_id, tile_end - tile_start, block_dim):
        key = SrcKeys[tile_start + i]
        digit = (key >> RadixShift) & 0xFF
        atomic_add(HistogramBuffer, tile_id * 256 + digit, 1)

def RadixSortPrefixSumCS(HistogramBuffer, DigitOffsetBuffer, NumTiles):
    flat_hist = [HistogramBuffer[t * 256 + b] for t in range(NumTiles) for b in range(256)]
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
*   **DX11 Limits**: DX11 cannot run the full pipeline due to UAV limits [S1, unofficial].
*   **Precision**: Ensure that the `RadixShift` and digit extraction logic correctly handle the full range of integer keys without overflow [G].

## Subtopics

### [Binning State Allocation and Sorting](18582-binning-state-allocation-and-sorting.md)
This method allocates and initializes the `BinningState` structure and performs a radix sort on point list keys [G]. It serves as a specialized orchestration step within GPU-based volume rendering pipelines to reorder point cloud data [G].

## Operating characteristics
*   **Time Complexity**: $O(N \cdot \lceil B/R \rceil)$, where $N$ is the number of elements, $B$ is the total number of bits in the key, and $R$ is the radix (typically 8) [G].
*   **Memory Complexity**: $O(N)$ for input/output buffers, plus $O(\text{NumTiles} \cdot 256)$ for histogram and offset buffers [G].
*   **Strengths**: Leverages parallel histogramming and scan primitives for throughput [S2].
*   **Limitations**: Requires four passes; overhead for small datasets; sensitive to UAV limits on older APIs [S1, unofficial].
*   **When to Use**: Large-scale point cloud sorting where stability and parallelism are critical [G].
*   **When Not to Use**: Small datasets where CPU-based sorts might be faster due to lower overhead [G].

## Background
The method originates from the OpenSplat4D project [S1, unofficial]. It decomposes the sort into histogram, scan, and scatter stages [S1, unofficial]. The implementation relies on a parallel prefix sum (scan) subroutine [S2].

## Sources
[S1] YuanBaoSMadLab/OpenSplat4D, https://github.com/YuanBaoSMadLab/OpenSplat4D, fetched 2026-10-27 (unofficial)
[S2] Project2-Stream-Compaction/INSTRUCTION.md at main, https://github.com/CIS565-Fall-2022/Project2-Stream-Compaction/blob/main/INSTRUCTION.md, fetched 2026-10-29
