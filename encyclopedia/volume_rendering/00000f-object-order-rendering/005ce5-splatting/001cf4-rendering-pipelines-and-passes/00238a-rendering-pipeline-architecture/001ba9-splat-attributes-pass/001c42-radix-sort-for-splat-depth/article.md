# Radix Sort for Splat Depth

Also called: 16-bit Radix Sort for Splatting, Depth Sorting via Radix Sort, Tsplat depth sort

## Overview
Radix Sort for Splat Depth sorts projected 2D splats by their depth relative to the camera to ensure correct alpha blending during rasterization [S1, unofficial]. It sets itself apart from sibling methods by using a 2-pass 16-bit radix sort on the bit pattern of `f32` depths, leveraging the fact that positive float bit patterns preserve ordering when reinterpreted as `u32` [S1, unofficial].

## How it works
**Inputs:**
- `projected`: A list or array of splat objects, each containing a `depth` field (f32) and other attributes [S1, unofficial].
- `scratch`: A buffer for intermediate storage, sized at least equal to `projected` [S1, unofficial].

**Outputs:**
- `projected`: The same list or array, reordered in-place such that splats are sorted by `depth` in ascending order (front-to-back) [S1, unofficial].

**Data Structures:**
- `counts_lo`: Array of 65,536 unsigned integers (u32), initialized to zero [S1, unofficial].
- `counts_hi`: Array of 65,536 unsigned integers (u32), initialized to zero [S1, unofficial].
- `offsets`: Array of 65,536 unsigned integers (u32), used for prefix sums [S1, unofficial].
- `aux`: Temporary array of splat objects, same size as `projected` [S1, unofficial].

**Steps:**
1. **Base Case:** If the number of splats $n \le 1$, return immediately [S1, unofficial].
2. **Histogram Construction:** Initialize `counts_lo` and `counts_hi` to zero [S1, unofficial]. Iterate through each splat $i$ in `projected` [S1, unofficial]. Convert the float depth $d_i$ to its IEEE 754 bit pattern as an unsigned 32-bit integer $k_i$ [S1, unofficial]. Increment `counts_lo[k_i & 0xFFFF]` and `counts_hi[k_i >> 16]` [S1, unofficial].
3. **Pass 1 (Low 16 bits):** Compute the prefix sum of `counts_lo` into `offsets` [S1, unofficial]. Scatter each splat from `projected` into `aux` based on its low 16-bit key [S1, unofficial].
4. **Pass 2 (High 16 bits):** Compute the prefix sum of `counts_hi` into `offsets` [S1, unofficial]. Scatter each splat from `aux` back into `projected` based on its high 16-bit key [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def radix_sort_splat_depth(projected: list) -> None:
    n = len(projected)
    if n <= 1:
        return

    counts_lo = [0] * 65536
    counts_hi = [0] * 65536

    for splat in projected:
        k = float_to_u32_bits(splat.depth)
        counts_lo[k & 0xFFFF] += 1
        counts_hi[k >> 16] += 1

    aux = [None] * n

    # Pass 1: Low 16 bits
    offsets = [0] * 65536
    for i in range(1, 65536):
        offsets[i] = offsets[i-1] + counts_lo[i-1]

    working_offsets = list(offsets)
    for splat in projected:
        k = float_to_u32_bits(splat.depth)
        idx = working_offsets[k & 0xFFFF]
        aux[idx] = splat
        working_offsets[k & 0xFFFF] += 1

    # Pass 2: High 16 bits
    offsets = [0] * 65536
    for i in range(1, 65536):
        offsets[i] = offsets[i-1] + counts_hi[i-1]

    working_offsets = list(offsets)
    for splat in aux:
        k = float_to_u32_bits(splat.depth)
        idx = working_offsets[k >> 16]
        projected[idx] = splat
        working_offsets[k >> 16] += 1

def float_to_u32_bits(f: float) -> int:
    import struct
    return struct.unpack('I', struct.pack('f', f))[0]
```

**Parameters:**
- **Parallel Sort Threshold:** If the number of splats is less than 50,000 or no thread pool is available, use a sequential radix sort implementation. Otherwise, use `par_sort_unstable_by_key` on the depth bits [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Negative Depths:** The bit-pattern reinterpretation trick only preserves ordering for non-negative floats. If splats can have negative depths (behind the camera), they must be handled separately or the depth values must be biased/offset to be positive before bit conversion [G].
- **Precision:** The method relies on the exact IEEE 754 representation of f32. Using f64 or non-standard float formats will break the ordering property [S1, unofficial].
- **Stability:** The described 2-pass radix sort is stable if the scatter operations preserve the relative order of elements with equal keys [G].

## Subtopics

### [Gaussian Sorting](2845-gaussian-sorting.md)
Orders 3D Gaussian splats by depth for correct alpha blending. Sets itself apart from Radix Sort for Splat Depth by operating on 3D camera-space or projected depth using Bitonic Sort or index buffer radix sorts rather than 2-pass float bit-pattern sorting. Choose when primitives require explicit 3D depth ordering or when hardware lacks efficient float-bit sorting.

### [Fast Splat Sorting](2953-fast-splat-sorting.md)
Optimization replacing single 48-bit tileID+depth radix sort with sequential 32-bit depth and 16-bit tileID sorts. Sets itself apart by decoupling depth ordering from tile assignment and using explicit fragment duplication rather than implicit spatial partitioning. Choose when visible splat count $n$ is significantly smaller than fragment count $m$ to reduce computational complexity.

### [Gaussian Splat Sorting](3372-gaussian-splat-sorting.md)
Sorts 3D Gaussian splats front-to-back within screen-space tiles for correct alpha blending. Sets itself apart by using monotonic clip-space $w$ projection as a depth proxy and packing tile IDs directly into the sort key for tile-based processing. Choose when tile-based rasterization pipelines benefit from embedded spatial grouping.

### [Default Camera Sort](7960-default-camera-sort.md)
Compositing technique sorting oriented Gaussian ellipses back-to-front relative to camera for translucent blending. Sets itself apart by automatically sorting for the scene camera without manual `cameraPositionProvider` tracking, eliminating view-independent loading order issues. Choose for standard orbiting cameras where automatic depth ordering is preferred.

### [32-bit Tile-Depth Pair Sorting](9408-32-bit-tile-depth-pair-sorting.md)
Compresses 64-bit depth sorting keys into 32 bits to reduce sorting traffic and radix passes. Sets itself apart by mapping depth to a range where only lower 23 mantissa bits vary, reserving higher bits for tile IDs, unlike standard 64-bit CUDA implementations. Choose for Vulkan sorting implementations where 32-bit keys improve performance while maintaining 64-bit quality.

### [Segmented Depth Sort (Tier Cascade)](23037-segmented-depth-sort-tier-cascade.md)
Partitions splats into contiguous segments defined by an offset array, sorting each independently by depth key. Sets itself apart from global composite-key sorts by operating solely on 32-bit depth keys, halving memory traffic and radix passes. Choose when ordering per-macro-tile gaussian lists from binning where segment index encodes spatial location.

### DistWar
Accelerates sorting by exploiting hardware-accelerated visibility ordering in the rasterizer to perform fast depth tests and bypass CUDA radix sort [S2, unofficial]. Sets itself apart by replacing software sorting with hardware rasterizer visibility checks [S2, unofficial]. Choose when rasterizer depth testing is available and faster than GPU radix sort [S2, unofficial].

### Float16 to uint16 sorting conversion
Converts float16 values to uint16 so lexicographical comparison preserves original float16 ordering [S3, unofficial]. Sets itself apart by using a sign-bit XOR mask (`0x8000`) during int32 casting to enable unsigned integer sorting on half-precision data [S3, unofficial]. Choose when sorting half-precision depths on hardware lacking native float16 comparison support [S3, unofficial].

## Operating characteristics
**Time Complexity:** $O(n)$, where $n$ is the number of splats [S1, unofficial].
**Memory Complexity:** $O(n + K)$, where $K = 65,536$ is the bucket size [S1, unofficial].
**Measured Performance:** For ~100k–200k elements, radix sort is consistently 2 times faster than comparison-based sorts [S1, unofficial].
**Strengths:** Linear time complexity scales to large splat counts [S1, unofficial]. Bit-pattern manipulation avoids expensive floating-point comparisons [S1, unofficial]. Simple implementation with low overhead [S1, unofficial].
**Limitations:** Requires positive depth values for the bit-pattern trick [S1, unofficial]. Memory bandwidth bound due to multiple data passes [S1, unofficial]. Not suitable for negative depths without preprocessing [G].
**When to Use:** When sorting large numbers of splats with positive depths [S1, unofficial]. When hardware-accelerated sorting is unavailable [G].
**When Not to Use:** When splats have negative depths and preprocessing is infeasible [G]. When splat count is very small (< 50,000), where comparison sort overhead is lower [S1, unofficial]. When hardware-accelerated visibility ordering can bypass sorting [S2, unofficial].

## Background
Not given in the sources.

## Sources
[S1] Tsplat – Run Gaussian splatting in your terminal, https://github.com/darshanmakwana412/tsplat, fetched 2026-10-26 (unofficial)
[S2] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S3] Ingyu-Jeong/EGGS, https://github.com/Ingyu-Jeong/EGGS, fetched 2026-10-26 (unofficial)
