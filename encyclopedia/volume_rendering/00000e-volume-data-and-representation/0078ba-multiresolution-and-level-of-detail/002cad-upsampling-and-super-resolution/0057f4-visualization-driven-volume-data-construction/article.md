# Visualization-Driven Volume Data Construction

Also called: On-the-fly Stitching and Resampling, Visualization-Driven Volume Construction

## Overview
This method constructs 3D volume blocks on-demand only when requested by a ray-caster for visible blocks at a specific resolution level, making the construction process independent of the total data size [S1, unofficial][S2]. Unlike octree-based systems that require lower or higher resolutions to be available, this approach allows direct resampling to the requested grid resolution without intermediate up-sampling or down-sampling steps [S2]. It solves the problem of efficiently visualizing large microscopy data streams by decoupling data construction from the visualization stage, ensuring that only visible and necessary data are processed [S1, unofficial][S2].

## How it works
**Inputs:**
*   A 3D target block definition (position and resolution level) issued by the ray-caster [S1, unofficial][S2].
*   A visualization archive containing 2D image tiles (sub-tiles) at various mipmap levels [S1, unofficial].
*   An index structure based on Morton order traversal for efficient sub-tile retrieval [S1, unofficial][S2].
*   Alignment matrices associated with each image tile [S1, unofficial].

**Outputs:**
*   A 3D volume block at the requested resolution, transmitted to the visualization stage [S2].

**Data Structures:**
*   **Morton Index:** A compact index structure fitting in main memory, mapping spatial coordinates to 2D sub-tiles. It enables $O(\log_2 N)$ retrieval, where $N$ is the number of slices [S2].
*   **Alignment Matrix:** A transformation matrix associated with each image tile, used to determine the correct spatial positioning during stitching [S1, unofficial].

**Steps:**
1.  **Request Validation:** The ray-caster issues a 3D block construction request only if the block is visible on screen and cannot be fulfilled from existing caches [S1, unofficial][S2].
2.  **Sub-tile Determination:** Determine all 2D sub-tiles that intersect the 3D target block. This reduces the 3D intersection problem to a 2D problem using the Morton index [S2].
3.  **Resolution Selection:** For each identified sub-tile, choose the mipmap level that matches the desired resampling resolution [S2].
4.  **Fetch:** Retrieve the 2D image sub-tiles from the visualization archive using the compact index structure [S1, unofficial].
5.  **Stitching and Resampling:** Stitch and resample the 2D sub-tiles directly into the 3D target grid.
    *   For anisotropic data (e.g., aspect ratio 1:10), this is simplified by stitching sub-tiles in 2D without actual 3D filtering, storing results into the correct 3D location [S1, unofficial].
    *   For each 2D slice comprising the 3D target block, the corresponding 2D sub-tile images are resampled directly into the corresponding location in the 3D target grid [S2].
    *   The alignment matrix is used to determine the precise stitching coordinates [S1, unofficial].
    *   Reconstruction filters (e.g., GPU bi-linear filtering or higher-order filters in fragment shaders) are applied during resampling [S1, unofficial].
6.  **Transmission:** Transmit the resampled 3D block to the visualization stage [S2].
7.  **Empty Block Handling:** If the requested data has not yet been scanned by the microscope, report the block as empty and skip construction [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_volume_block(target_block, visualization_archive, morton_index):
    # Step 1: Determine all 2D sub-tiles intersecting the 3D target block
    intersecting_subtiles = morton_index.find_intersecting(target_block)
    if not intersecting_subtiles:
        return None  # Block empty or unscanned

    # Initialize empty 3D grid for the target block at requested resolution
    target_grid = allocate_3d_array(target_block.width, target_block.height, target_block.depth)

    for subt in intersecting_subtiles:
        # Step 2: Choose mipmap level matching desired resampling resolution
        mipmap_level = max(0, int(log2(target_block.resolution / subt.base_resolution)))
        image_tile = visualization_archive.fetch(subt.id, mipmap_level)
        if image_tile is None:
            continue

        # Step 3: Resample 2D sub-tile into corresponding 2D slice of 3D target grid
        alignment = subt.alignment_matrix
        target_z = subt.z_slice_index

        # Apply reconstruction filter (bi-linear or higher-order)
        # Map 2D tile to 3D grid slice using alignment matrix
        resampled_slice = resample_2d_to_slice(image_tile, alignment, target_block.resolution)

        # Store result into correct 3D location
        target_grid.set_slice(target_z, resampled_slice)

    # Step 4: Transmit the resampled 3D block to the visualization stage
    return target_grid

def allocate_3d_array(w, h, d):
    return [[[0.0] * d for _ in range(h)] for _ in range(w)]

def resample_2d_to_slice(tile, alignment, target_res):
    # Standard bi-linear interpolation using alignment matrix to map coordinates [G]
    output = [[0.0] * target_res for _ in range(target_res)]
    for y in range(target_res):
        for x in range(target_res):
            src_x, src_y = transform_coords(x, y, alignment)
            output[y][x] = bilinear_sample(tile, src_x, src_y)
    return output

def transform_coords(x, y, alignment):
    # Apply affine transformation from alignment matrix to source tile coordinates [G]
    return x * alignment.scale_x, y * alignment.scale_y

def bilinear_sample(tile, src_x, src_y):
    # Standard bi-linear sampling from 2D tile array [G]
    return tile[int(src_y)][int(src_x)]
```

**Parameters:**
*   **Reconstruction Filter:** GPU bi-linear filtering or higher-order filters implemented in the fragment shader [S1, unofficial].
*   **Index Structure:** Morton order traversal [S1, unofficial][S2].

**Edge Cases and Pitfalls:**
*   **Unscanned Data:** If the requested data has not been scanned, the block must be reported as empty to avoid blocking [S1, unofficial].
*   **Anisotropy:** For highly anisotropic data (e.g., 1:10 aspect ratio), 3D filtering is simplified to 2D stitching to maintain performance [S1, unofficial].
*   **Cache Misses:** Requests originate from cache misses in the visualization stage; efficient handling prevents rendering delays [S2].

## Operating characteristics
*   **Time Complexity:** Sub-tile retrieval is $O(\log_2 N)$, where $N$ is the number of slices [S2]. Registration on a 256x256 reference grid takes approximately 3 ms on an NVIDIA Fermi GPU (GTX 580) [S1, unofficial].
*   **Memory Complexity:** The index structure is compact and fits in main memory [S1, unofficial][S2]. Construction is independent of total data size, relying only on visible blocks [S1, unofficial].
*   **Strengths:** Decouples construction from data size; allows direct resampling to requested resolution; efficient for petascale data streams [S1, unofficial][S2].
*   **Limitations:** Requires a robust visualization archive and index structure; performance depends on GPU texture mapping and shader efficiency [S1, unofficial].
*   **When to Use:** Ideal for interactive visualization of large, streaming microscopy data where only a fraction of the volume is visible at any time [S1, unofficial][S2].

## Background
This method was developed for the visualization of petascale microscopy data streams [S1, unofficial][S2]. It addresses the limitations of octree-based systems by eliminating the need for multi-resolution hierarchies in the storage format, allowing for direct on-the-fly construction [S2]. The approach was implemented in a system designed to handle real-time visualization of massive datasets, leveraging GPU-based stitching and resampling [S1, unofficial].

## Sources
[S1] Petascale Volume Visualization of Microscopy Data Streams, https://vcg.seas.harvard.edu/publications/20130101-exploring-the-connectome-petascale-volume-visualization-of-microscopy-data-streams/paper, fetched 2026-10-27 (unofficial)
[S2] PDF Interactive Volume Exploration of Petascale Microscopy Data Streams ..., https://vccvisualization.org/publications/2012_hadwiger_petascale.pdf, fetched 2026-10-28
