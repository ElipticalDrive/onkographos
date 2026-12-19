# Tile Range Identification

Also called: identifyTileRanges, identifyTileRanges kernel

## Overview
Tile Range Identification is a CUDA kernel that determines the contiguous start and end indices of each tile's Gaussian splats within a globally sorted list of keys [S1, unofficial][S3, unofficial]. It maps the flat, sorted array to per-tile ranges, allowing the subsequent rasterizer to quickly locate which Gaussians belong to which tile without searching [S1, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `point_list_keys`, a 1D array of $L$ 64-bit integers representing the sorted sort keys [S1, unofficial][S3, unofficial].
- Input: $L$, the total number of entries in the sorted list [S1, unofficial][S3, unofficial].
- Output: `ranges`, a 1D array of `uint2` structures (or equivalent two-element integer arrays), one per tile [S1, unofficial][S3, unofficial]. Each element stores the start index (`.x`) and end index (`.y`) for that tile's Gaussians in the sorted list [S1, unofficial][S3, unofficial].

**Data Structures:**
- `key`: 64-bit unsigned integer. Layout: upper 32 bits are `tile_id`, lower 32 bits are $Z_c$ (camera-space depth cast to uint32) [Parent].
- `ranges[tile_id]`: `uint2` where `.x` is the inclusive start index and `.y` is the exclusive end index of the tile's range in the sorted list [S1, unofficial][S3, unofficial].

**Steps:**
1. Each GPU thread computes its global index `idx` within the grid [S1, unofficial].
2. If `idx >= L`, the thread terminates [S1, unofficial].
3. The thread reads the sort key at `point_list_keys[idx]` [S1, unofficial].
4. The current tile ID is extracted by shifting the key right by 32 bits: `currtile = key >> 32` [S1, unofficial][S3, unofficial].
5. If `idx == 0`:
   - Set the start of the current tile's range: `ranges[currtile].x = 0` [S1, unofficial][S3, unofficial].
6. If `idx > 0`:
   - Read the previous key: `prev_key = point_list_keys[idx - 1]` [S1, unofficial].
   - Extract the previous tile ID: `prevtile = prev_key >> 32` [S1, unofficial][S3, unofficial].
   - If `currtile != prevtile`:
       - Set the end of the previous tile's range: `ranges[prevtile].y = idx` [S1, unofficial][S3, unofficial].
       - Set the start of the current tile's range: `ranges[currtile].x = idx` [S1, unofficial][S3, unofficial].
7. If `idx == L - 1` (the last element):
   - Set the end of the current tile's range: `ranges[currtile].y = L` [S1, unofficial][S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def identify_tile_ranges(point_list_keys, L, ranges, thread_idx, block_idx, block_dim):
    # Global thread index calculation
    idx = (block_idx * block_dim) + thread_idx
    
    # Check bounds and return if index exceeds list length L
    if idx >= L:
        return

    # Extract current tile ID from the key by shifting right 32 bits
    currtile = point_list_keys[idx] >> 32

    # If index is 0, set the start of the current tile's range to 0
    if idx == 0:
        ranges[currtile].x = 0

    # If index is not 0, extract previous tile ID
    if idx > 0:
        prevtile = point_list_keys[idx - 1] >> 32
        # If current tile differs from previous tile, set previous tile's end to current index
        # and current tile's start to current index
        if currtile != prevtile:
            ranges[prevtile].y = idx
            ranges[currtile].x = idx

    # If index is the last element (L-1), set the end of the current tile's range to L
    if idx == L - 1:
        ranges[currtile].y = L
```

**Parameters:**
- $L$: Total number of sorted keys. Given in the sources [S1, unofficial][S3, unofficial].
- Tile count: Implicitly determined by the maximum `tile_id` encountered [G].

**Edge cases and pitfalls:**
- **Empty Tiles:** If a tile has no Gaussians, its range in the `ranges` array will remain uninitialized unless explicitly cleared beforehand [G]. The sources do not specify initialization of `ranges` before the kernel [G].
- **Concurrent Writes:** Multiple threads may write to the same `ranges` entry if they process consecutive elements of the same tile [G]. However, the logic is idempotent for `.x` on the first element and `.y` on the last [G]. Threads processing different tiles write to different indices [G]. Threads processing the *same* tile boundary (e.g., `idx` where `currtile != prevtile`) write to `ranges[prevtile].y` and `ranges[currtile].x` [G]. Since each boundary is unique to a specific `idx`, there is no race condition on the *same* memory location for the boundary logic itself, provided `ranges` is large enough for all tiles [G].
- **Last Element:** The end index is set to $L$, which is exclusive if the range is interpreted as `[start, end)` [S1, unofficial][S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(L)$, where $L$ is the number of sorted keys. Each key is processed by exactly one thread [G].
- **Memory Complexity:** $O(T)$, where $T$ is the number of tiles, for the `ranges` output array [G].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Simple, parallelizable, and efficient. It leverages the sorted order directly without additional sorting or searching [G].
- **Limitations:** Requires the data to be already sorted by [Tile-based Rasterization with Radix Sort](7921-tile-based-rasterization-with-radix-sort.md) [Parent]. Does not handle empty tiles automatically [G].

## Background
Tile Range Identification is a component of the 3D Gaussian Splatting rendering pipeline, specifically within the tiled rasterization implementation [S1, unofficial][S3, unofficial]. It relies on the sorted input produced by the parent step to ensure Gaussians are contiguous per tile [Parent].

## Sources
[S1] Ruyi-Zha/r2_gaussian, https://github.com/Ruyi-Zha/r2_gaussian, fetched 2026-10-26 (unofficial)
[S2] yulunwu0108/Perturbed-Gaussian-Ensemble, https://github.com/yulunwu0108/Perturbed-Gaussian-Ensemble, fetched 2026-10-26 (unofficial)
[S3] NorahCadeJS/GAI-GS, https://github.com/NorahCadeJS/GAI-GS, fetched 2026-10-27 (unofficial)
[S4] Mercerai/PFGS, https://github.com/Mercerai/PFGS, fetched 2026-10-28 (unofficial)
