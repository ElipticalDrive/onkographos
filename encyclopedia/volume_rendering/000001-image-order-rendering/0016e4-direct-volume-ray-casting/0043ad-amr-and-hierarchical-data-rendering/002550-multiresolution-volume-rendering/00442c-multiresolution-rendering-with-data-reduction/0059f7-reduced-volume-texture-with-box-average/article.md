# Reduced Volume Texture with Box Average

Also called: Box average reduction, Coarse grid representation, Multi-resolution volume textures, Reduced slice store

## Overview
Reduced Volume Texture with Box Average is a technique for handling volumetric datasets that exceed the maximum texture dimensions supported by the GPU (e.g., 2048 voxels per axis) [S1, unofficial]. It solves the problem of rendering failure and main-thread stalling by maintaining multiple representations of the data: a full-resolution grid for high-quality rendering and a coarser grid created by box averaging for preview or low-resolution display [S1, S2, unofficial]. This approach allows the viewport to select the representation that fits the device's texture limits, ensuring continuous rendering even when the full volume cannot be loaded into GPU memory [S1, unofficial]. It builds on [Multiresolution Rendering with Data Reduction](11186-multiresolution-rendering-with-data-reduction.md) and complements [ROI-based High-Resolution Rendering](13686-roi-based-high-resolution-rendering.md).

## How it works
**Inputs and Outputs:**
*   **Input:** A sequence of source frames (slices) delivered by a loader, potentially arriving asynchronously [S1, S2, unofficial].
*   **Output:** A reduced volume texture (coarse grid) stored in CPU memory, which is uploaded to the GPU as needed [S2, unofficial]. The size of this reduced copy is bounded by the maximum texture size supported by the hardware (e.g., $256 \times 256 \times 256$ int16, which is 32 MB) [S2, unofficial].

**Data Structures:**
*   **VoxelGrid:** A type representing the grid descriptor and the box average arithmetic [S1, unofficial].
*   **CompositeVoxelManager:** An object that holds the different representations (full and reduced) and reads the best one for the current viewport [S1, unofficial].
*   **Quality Record:** Tracks what the loader has delivered and at which quality level [S1, unofficial].
*   **Reduced Texture:** A 3D texture array or volume texture where each slice corresponds to a reduced representation of the source data [S1, unofficial].

**Algorithm Steps:**
1.  **Box Averaging Reduction:** Reduce a grid by a box on each axis to compute the coarser representation [S1, unofficial]. For a target voxel at $(i, j, k)$ in the reduced grid, the value is the average of the source voxels within the corresponding box [S1, unofficial].
2.  **Batch Derivation:** The volume reduces each delivered frame into a reduced representation in CPU memory in batches, outside the render loop [S2, unofficial]. This is managed by `CompositeVoxelManager.createVoxelRepresentation`, `refreshDerivedFrames`, and `deriveInBatches` with `scheduleIdle` [S2, unofficial].
3.  **Handling Missing Frames:** If a frame has not arrived, it must not be treated as zero, which would incorrectly lower the average [S1, unofficial]. A reduced slice reads only the frames that have arrived [S1, unofficial]. A replicate (previous value) counts only when no frame of the box arrived [S1, unofficial].
4.  **Rounding and Storage:** To prevent integer truncation, the reduction uses `fillPlaneByAverage`, which reads the target column from a table, keeps one row of sums, and applies rounding before storing in an integer texture [S1, unofficial].
5.  **Incremental Fill:** A render fills at most 16 reduced slices that hold data [S1, unofficial]. The render stops after 8 ms, but only after filling one slice [S1, unofficial]. The texture requests another render, and the next fill starts where the last fill stopped [S1, unofficial]. This is controlled by the `rendering.reducedTextureFill` configuration object [S1, unofficial].
6.  **Fast Path Optimization:** The derived path uses the `fillPlane` fast path of the statistic [S2, unofficial]. The `getAtIJK` reducer is identified as slow for $i$ or $j$ factors and should be avoided in the derived path [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def box_average_reduce(source_grid, reduction_factor):
    """
    Reduces a source grid by averaging blocks of voxels.
    source_grid: 3D list of shape (D, H, W) containing numeric values for arrived frames
                 and None for missing frames.
    reduction_factor: integer, the factor by which to reduce each axis.
    """
    src_d = len(source_grid)
    src_h = len(source_grid[0])
    src_w = len(source_grid[0][0])
    dst_d = src_d // reduction_factor
    dst_h = src_h // reduction_factor
    dst_w = src_w // reduction_factor

    sums = [[[0.0 for _ in range(dst_w)] for _ in range(dst_h)] for _ in range(dst_d)]
    counts = [[[0 for _ in range(dst_w)] for _ in range(dst_h)] for _ in range(dst_d)]

    for d in range(dst_d):
        for h in range(dst_h):
            for w in range(dst_w):
                d_start = d * reduction_factor
                h_start = h * reduction_factor
                w_start = w * reduction_factor
                block_sum = 0.0
                block_count = 0
                for sd in range(d_start, d_start + reduction_factor):
                    for sh in range(h_start, h_start + reduction_factor):
                        for sw in range(w_start, w_start + reduction_factor):
                            val = source_grid[sd][sh][sw]
                            if val is not None:
                                block_sum += val
                                block_count += 1
                sums[d][h][w] = block_sum
                counts[d][h][w] = block_count

    reduced_grid = [[[0 for _ in range(dst_w)] for _ in range(dst_h)] for _ in range(dst_d)]
    for d in range(dst_d):
        for h in range(dst_h):
            for w in range(dst_w):
                if counts[d][h][w] > 0:
                    avg = sums[d][h][w] / counts[d][h][w]
                    reduced_grid[d][h][w] = int(avg + 0.5)
                else:
                    reduced_grid[d][h][w] = 0
    return reduced_grid

def fill_reduced_slice_incrementally(reduced_texture, start_slice, max_slices=16, max_time_ms=8):
    """
    Fills reduced slices incrementally to avoid stalling the main thread.
    reduced_texture: 3D list to fill.
    start_slice: index of the first slice to fill.
    max_slices: maximum number of slices to fill per call.
    max_time_ms: maximum time in milliseconds per call.
    """
    filled_count = 0
    current_slice = start_slice
    elapsed_ms = 0
    while current_slice < len(reduced_texture) and filled_count < max_slices:
        # [G] Standard pacing logic checks wall-clock time; here simulated by elapsed_ms
        if elapsed_ms >= max_time_ms:
            break
        fill_plane(reduced_texture, current_slice)
        current_slice += 1
        filled_count += 1
        elapsed_ms += 1
    return current_slice

def fill_plane(texture, slice_index):
    """Fills a single slice plane in the reduced texture."""
    # [G] Standard plane upload logic; implementation depends on GPU API
    pass
```

**Parameters:**
*   `rendering.reducedTextureFill`: Configuration object that sets the limits for reduced texture fill work per render [S1, unofficial]. Specifically, it limits the number of slices filled per render (e.g., 16) and the time spent (e.g., 8 ms) [S1, unofficial].
*   **Maximum Texture Size:** The size of the reduced copy is at most the size of the texture supported by the device (e.g., 2048 voxels/axis limit, or a reduced size like $256 \times 256 \times 256$) [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Missing Frames:** If a frame has not arrived, treating it as zero causes the average to be too low [S1, unofficial]. The fix is to read only the frames that arrived and count replicates only when no frame of the box arrived [S1, unofficial].
*   **Integer Truncation:** Integer textures previously truncated the average value [S1, unofficial]. The fix is to use `fillPlaneByAverage` which applies rounding [S1, unofficial].
*   **Main Thread Stall:** Deriving the full volume previously stalled the main thread for seconds [S2, unofficial]. This is avoided by deriving for each delivery in batches [S2, unofficial].
*   **Slow Reducer:** The `getAtIJK` reducer is slow for $i$ or $j$ factors [S2, unofficial]. The `fillPlane` fast path should be used instead [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The reduction is performed in batches on the CPU, outside the render loop, to avoid stalling the main thread [S2, unofficial]. The fill of the reduced texture is incremental, limited to 16 slices or 8 ms per render [S1, unofficial].
*   **Memory Complexity:** The reduced texture size is bounded by the maximum texture size supported by the GPU (e.g., 32 MB for a $256 \times 256 \times 256$ int16 texture) [S2, unofficial].
*   **Performance:** This method allows rendering of volumes that exceed GPU texture limits by providing a lower-quality preview [S1, S2, unofficial]. It prevents rendering stalls and failures [S1, S2, unofficial].
*   **Strengths:** Enables rendering of large volumes on devices with limited texture memory [S1, unofficial]. Prevents main-thread blocking during derivation [S2, unofficial].
*   **Limitations:** The reduced texture is a lower-quality approximation [S1, S2, unofficial]. Requires CPU-based reduction [S2, unofficial]. Incremental filling may result in partial updates if the render is interrupted [S1, unofficial].
*   **When to Use:** When the volume size exceeds the GPU's maximum texture dimensions or when a quick preview is needed before full loading [S1, S2, unofficial].
*   **When Not to Use:** When high-fidelity rendering of the full resolution is required and the device supports it [S1, unofficial].

## Background
This technique was developed as part of the cornerstone3D project, specifically in PR #2931 and Issue #2966 [S1, S2, unofficial]. It addresses the limitation of 2048 voxels per axis on known devices, which previously caused texture allocation failures and empty viewers [S1, unofficial]. The work is based on task T2 of PR #2931 and includes refactoring of the `IVoxelManager` interface, addition of `VoxelGrid` and box average arithmetic, and the creation of `CompositeVoxelManager` [S1, unofficial]. The approach was refined to avoid main-thread stalls by moving reduction to CPU batches and implementing incremental texture filling [S2, unofficial].

## Sources
[S1] feat(core): multi-resolution volume textures, the base for task T2, https://github.com/cornerstonejs/cornerstone3D/pull/2931, fetched 2026-10-26 (unofficial)
[S2] Volume textures: brick copies in the render, a recorded update copy, paced renders, and a preload that states its loader, https://github.com/cornerstonejs/cornerstone3D/issues/2966, fetched 2026-10-27 (unofficial)
