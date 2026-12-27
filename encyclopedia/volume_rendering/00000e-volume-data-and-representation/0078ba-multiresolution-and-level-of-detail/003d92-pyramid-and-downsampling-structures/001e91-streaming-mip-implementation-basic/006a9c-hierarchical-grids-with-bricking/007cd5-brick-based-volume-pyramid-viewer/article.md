# Brick-based Volume Pyramid Viewer

Also called: baillarger.viewer.bricks, bricks viewer

## Overview
A WebGL2 volume rendering technique that streams a server-side multi-resolution pyramid of fixed-size 3D bricks to a client, using a texture atlas and page table to select the finest level of detail that fits in the atlas [S1, unofficial]. It differs from NiiVue by using a custom brick-based pyramid with server-side mean downsampling and WebGL2 texture atlas rendering [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset (e.g., NIfTI, Zarr) with an initial finest resolution $n = (n_x, n_y, n_z)$ [S1, unofficial].
*   **Output:** A rendered view (axial, coronal, sagittal, or 3D) of the volume at the selected level of detail [S1, unofficial].

**Data Structures:**
1.  **Pyramid Levels:** A sequence of levels $L=0, 1, \dots$ [S1, unofficial]. Level $L$ has shape $\lceil n / 2^L \rceil$ [S1, unofficial]. The pyramid stops at the first level that fits within a single brick [S1, unofficial].
2.  **Bricks:** Each level is partitioned into 3D bricks of size $32^3$ voxels [S1, unofficial]. Bricks at the far edges of odd axes are smaller [S1, unofficial].
3.  **Texture Atlas:** A single 3D texture containing 2048 brick slots [S1, unofficial]. For `int16` data, this requires 128 MB [S1, unofficial].
4.  **Page Table:** A data structure mapping spatial coordinates to the currently loaded brick and level [S1, unofficial].

**Formulas:**
*   **Shape of Level L:**
    $$ \text{shape}_L = \lceil n / 2^L \rceil $$
    where $n$ is the shape of the finest level (Level 0) [S1, unofficial].
*   **Affine Transformation for Level L:**
    $$ A_L = A_0 \times \begin{bmatrix} s & 0 & 0 & (s-1)/2 \\ 0 & s & 0 & (s-1)/2 \\ 0 & 0 & s & (s-1)/2 \\ 0 & 0 & 0 & 1 \end{bmatrix} $$
    where $s = 2^L$. This ensures each coarse voxel represents the center of its $2^L$ block [S1, unofficial].
*   **Zoom Sensitivity:**
    $$ \text{zoom\_factor} = e^{-0.01 \cdot \Delta y} $$
    where $\Delta y$ is the wheel delta, capped at $|\Delta y| \le 50$ per event [S1, unofficial].

**Parameters:**
*   **Brick Size:** $32^3$ voxels per brick [S1, unofficial].
*   **Atlas Slots:** 2048 [S1, unofficial].
*   **Batch Size:** 64 bricks per load request [S1, unofficial].
*   **Data Types:** Integer images remain `int16` at coarse levels (rounding ties to even); all other images are converted to `float32` [S1, unofficial].
*   **Default Window:** Defined by the 0.5–99.5 percentiles of the finest level that fits in $2^{22}$ voxels [S1, unofficial].

**Numbered Steps:**
1.  **Pyramid Construction (Server-side):**
    *   On first use, compute Level $L+1$ as the mean of $2 \times 2 \times 2$ blocks of Level $L$ [S1, unofficial].
    *   If an axis is odd at the far edge, the block has fewer voxels; the mean is calculated only over the available voxels in those partial blocks [S1, unofficial].
    *   Continue until the first level fits in one brick [S1, unofficial].
2.  **Metadata Retrieval:**
    *   Client requests `/volume/meta` [S1, unofficial].
    *   Server returns each level's shape, affine matrix, brick size, data type, and default window [S1, unofficial].
3.  **Level Selection:**
    *   Determine the target level where voxels are at least one CSS pixel [S1, unofficial].
    *   If the bricks for this level do not fit in the atlas, use the next coarser level [S1, unofficial].
4.  **Loading Strategy:**
    *   Request bricks via `/volume/bricks?level=L&b=i,j,k;…` [S1, unofficial].
    *   Load bricks in batches of 64, starting with coarse levels [S1, unofficial].
    *   Use Least Recently Used (LRU) eviction for bricks not needed by the current view [S1, unofficial].
    *   Response is gzip-compressed if the client accepts it [S1, unofficial].
5.  **Rendering:**
    *   The fragment shader samples the 3D texture atlas through the page table [S1, unofficial].
    *   It shows the finest level loaded at each point, starting from the level the zoom asks for [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_pyramid_level(level_L_data):
    """Computes Level L+1 as the mean of 2x2x2 blocks of Level L."""
    current_shape = level_L_data.shape
    next_shape = tuple(math.ceil(dim / 2) for dim in current_shape)
    next_data = [[[0.0] * next_shape[0] for _ in range(next_shape[1])] for _ in range(next_shape[2])]
    for z in range(next_shape[2]):
        for y in range(next_shape[1]):
            for x in range(next_shape[0]):
                z_start, z_end = z * 2, min((z + 1) * 2, current_shape[2])
                y_start, y_end = y * 2, min((y + 1) * 2, current_shape[1])
                x_start, x_end = x * 2, min((x + 1) * 2, current_shape[0])
                block = level_L_data[z_start:z_end][y_start:y_end][x_start:x_end]
                voxel_count = len(block) * len(block[0]) * len(block[0][0])
                next_data[z][y][x] = sum(v for row in block for col in row for v in col) / voxel_count
    return next_data

def select_zoom_level(css_pixel_size, voxel_size_mm, atlas_capacity):
    """Selects the level whose voxels are at least one CSS pixel and fit in the atlas."""
    for L in range(10):
        s = 2 ** L
        effective_voxel_size = voxel_size_mm * s
        if effective_voxel_size >= css_pixel_size:
            # Exact estimation logic for bricks needed by the current view is not given in sources [G]
            bricks_needed = 0  # Dummy value for structure
            if bricks_needed <= atlas_capacity:
                return L
    return L

def load_bricks(level, brick_indices, atlas, batch_size=64):
    """Loads bricks in batches of 64, coarse levels first, with LRU eviction."""
    for i in range(0, len(brick_indices), batch_size):
        batch = brick_indices[i:i+batch_size]
        query = f"level={level}&b={';'.join(f'{b[0]},{b[1]},{b[2]}' for b in batch)}"
        # HTTP request to /volume/bricks with gzip support [G]
        response = fetch_http(f"/volume/bricks?{query}")
        bricks = parse_binary_response(response)
        for brick in bricks:
            if atlas.slot_count >= 2048:
                lru_brick = atlas.get_lru_brick()
                atlas.remove(lru_brick)
            atlas.insert(brick)

def render_fragment(page_table, atlas_texture):
    """Samples the 3D texture atlas through a page table of all levels."""
    brick_info = page_table.lookup(world_position)
    color = texture(atlas_texture, brick_info.uv)
    return color
```

**Edge Cases and Pitfalls:**
*   **Edge Handling:** At the far edge of an odd axis, blocks have fewer voxels; the mean calculation must only average over the available voxels in those partial blocks [S1, unofficial].
*   **Precision Rounding:** When downsampling integer images to `int16`, ties are rounded to even [S1, unofficial].
*   **Atlas Capacity:** If the required bricks for the selected level exceed the 2048 slots, the viewer must fall back to a coarser level [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** The texture atlas uses fixed memory (128 MB for `int16` with 2048 slots) [S1, unofficial]. Peak memory during pyramid construction for the hemisphere example (700×384×1148 `int16`, 7 levels) was 1.4 GB [S1, unofficial].
*   **Performance:** The hemisphere volume (700×384×1148 `int16`, 7 levels) builds in 6.8 seconds [S1, unofficial].
*   **Strengths:** Dynamic LOD selection based on zoom and atlas capacity; efficient streaming with gzip compression; fixed memory footprint for the atlas [S1, unofficial].
*   **Limitations:** Requires server-side pyramid generation; limited by the 2048-slot atlas capacity; potential latency in brick loading if network is slow [S1, unofficial].
*   **When to Use:** Suitable for large volumes where VRAM is limited and dynamic LOD is needed [S1, unofficial].
*   **When Not to Use:** Not suitable for real-time rendering of very small volumes where pre-computation is faster, or when server-side processing is not available [S1, unofficial].

## Background
The Brick-based Volume Pyramid Viewer was developed as part of the baillarger project as an alternative to NiiVue [S1, unofficial]. It was introduced in a pull request by mdtisdall in October 2026 [S1, unofficial]. It uses a custom brick-based pyramid with server-side multi-resolution generation and WebGL2 texture atlas rendering [S1, unofficial].

## Sources
[S1] feat: our own volume viewer beside NiiVue: slices from bricks at levels of detail, https://github.com/mdtisdall/baillarger/pull/84, fetched 2026-11-03 (unofficial)
