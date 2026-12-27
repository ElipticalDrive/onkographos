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
The implementation uses `RWStructuredBuffer<uint>` arrays for histogram accumulation and offset storage across the four passes [S1, unofficial].

### Numbered Steps
1.  **Histogram Counting Pass (`RadixSortCountCS`)**
    *   Invoked with `HistogramBuffer`, `SrcKeys`, `SortParams`, `RadixShift`, `Count`, `NumTiles`, `UseIndirectSort` [S1, unofficial].
    *   Threads extract the current radix digit from `SrcKeys` and accumulate counts into `HistogramBuffer` [G].
2.  **Prefix Sum Pass (`RadixSortPrefixSumCS`)**
    *   Invoked with `HistogramBuffer`, `DigitOffsetBuffer`, `SortParams`, `NumTiles`, `UseIndirectSort` [S1, unofficial].
    *   An exclusive parallel prefix sum is computed over the flattened histogram data and stored in `DigitOffsetBuffer` [G].
3.  **Digit Prefix Sum Pass (`RadixSortDigitPrefixSumCS`)**
    *   Invoked with `DigitOffsetBuffer` [S1, unofficial].
    *   Adjusts the computed offsets to finalize bin boundaries for scattering [G].
4.  **Scatter Pass (`RadixSortScatterCS`)**
    *   Invoked with `SrcKeys`, `SrcVals`, `DstKeys`, `DstVals`, `HistogramBuffer`, `DigitOffsetBuffer`, `SortParams`, `RadixShift`, `Count`, `NumTiles`, `UseIndirectSort` [S1, unofficial].
    *   Threads scatter elements to `DstKeys` and `DstVals` using positions derived from `DigitOffsetBuffer` [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def atomic_add(buffer, index, val):
    old = buffer[index]
    buffer[index] = old + val
    return old

def exclusive_scan(arr):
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
    # Sources do not specify the exact transformation applied to DigitOffsetBuffer here [G]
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
*   **DX11 Limits**: DX11 cannot run the full pipeline due to UAV limits [S1, unofficial].
*   **Key Width**: For keys wider than 8 bits, multiple passes are required, each with an incremented `RadixShift` [G].
*   **Buffer Management**: Care must be taken to reuse buffers or unbind them between passes to stay within GPU UAV limits [G].
*   **Precision**: Ensure that the `RadixShift` and digit extraction logic correctly handle the full range of integer keys without overflow [G].

## Subtopics

### [Binning State Allocation and Sorting](18582-binning-state-allocation-and-sorting.md)
This method allocates and initializes the `BinningState` structure and performs a radix sort on point list keys [G]. It serves as a specialized orchestration step within GPU-based volume rendering pipelines to reorder point cloud data [G].

## Operating characteristics
*   **Time Complexity**: $O(N \cdot \lceil B/R \rceil)$, where $N$ is the number of elements, $B$ is the total number of bits in the key, and $R$ is the radix (typically 8) [G].
*   **Memory Complexity**: $O(N)$ for input/output buffers, plus $O(\text{NumTiles} \cdot 256)$ for histogram and offset buffers [G].
*   **Measured Performance**: Measured performance, scaling, and specific hardware benchmarks are not given in the sources.
*   **Strengths**: Leverages parallel histogramming and scan primitives for throughput [G].
*   **Limitations**: Requires four passes; overhead for small datasets; sensitive to UAV limits on older APIs [G].
*   **When to Use**: Large-scale point cloud sorting where stability and parallelism are critical [G].
*   **When Not to Use**: Small datasets where CPU-based sorts might be faster due to lower overhead [G].

## Background
The method is a GPU primitive used in volume rendering pipelines to reorder point cloud data [G]. It decomposes the sort into histogram, scan, and scatter stages [S1, unofficial]. The implementation relies on a parallel prefix sum (scan) subroutine [S2].

## Sources
[S1] YuanBaoSMadLab/OpenSplat4D, https://github.com/YuanBaoSMadLab/OpenSplat4D, fetched 2026-10-27 (unofficial)
[S2] Project2-Stream-Compaction/INSTRUCTION.md at main, https://github.com/CIS565-Fall-2022/Project2-Stream-Compaction/blob/main/INSTRUCTION.md, fetched 2026-10-29
