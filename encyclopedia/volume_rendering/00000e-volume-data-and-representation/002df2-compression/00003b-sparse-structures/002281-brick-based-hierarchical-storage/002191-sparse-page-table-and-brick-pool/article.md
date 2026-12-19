# Sparse Page Table and Brick Pool

Also called: Heterogeneous Volumes, MRMS sparse volume, Sparse Volume Textures (SVT), VDB-style sparse volume for web

## Overview
Sparse Page Table and Brick Pool is a volume rendering representation that trades rendering speed for data compression by storing only non-empty 3D tiles (bricks) in a resident pool, mapped via a sparse page table [S1, S2, S3, unofficial]. It solves the problem of rendering massive, sparse voxel datasets (e.g., >2 GB) without materializing a dense 3D grid, enabling full source resolution (up to 2048 cells per axis) while bounding memory usage [S3, unofficial]. It differs from its siblings by using a fixed-size brick pool with apron-padded 8³ texel cores and a direct page-table lookup for empty-space skipping, rather than a hierarchical tree traversal [S3, unofficial] or a generic multi-resolution page table with limited skipping [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A sparse voxel dataset (e.g., OpenVDB) containing non-empty voxels.
*   **Output:** Two GPU textures: a Page Table (RG8 format) and a Brick Pool (dense 3D texture of resident bricks).

**Data Structures:**
1.  **Page Table:** A 3D texture where each entry corresponds to a logical $8^3$-texel page.
    *   **Format:** RG8 (8-bit Red, 8-bit Green).
    *   **Content:** Encodes a pool slot index + 1 if the page contains data (echo), or 0 if empty (no echo) [S3, unofficial].
2.  **Brick Pool:** A collection of resident bricks.
    *   **Capacity:** Capped at `MAX_VOLUME_BRICKS` (default 8192) [S3, unofficial].
    *   **Size:** Each brick is an $8^3$ texel core wrapped in a one-texel apron, totaling $10^3$ texels [S3, unofficial].
    *   **Memory:** Approximately 16.4 MB at default capacity (assuming 2 KB per brick) [S3, unofficial].
    *   **Apron:** The one-texel apron is filled by copying neighboring logical texels, clamped at the grid edge, to ensure trilinear filtering stays within the brick [S3, unofficial].

**Build Phase:**
1.  Iterate through the logical grid.
2.  If a logical $8^3$ page is empty, set the page table entry to 0 [S3, unofficial].
3.  If the page contains data:
    *   Check if the pool has space (`current_bricks < MAX_VOLUME_BRICKS`) [S3, unofficial].
    *   If space exists: Allocate a brick in the pool. Copy the $8^3$ core data. Fill the apron from neighbors [S3, unofficial]. Set the page table entry to `pool_slot_index + 1` [S3, unofficial].
    *   If the pool is full: Trigger grid coarsening. Perform a count-only pass to determine the next whole footprint multiple for coarsening [S3, unofficial].
4.  **Terrain Occlusion Invariant:** Compute `buildGroundPageMax`, which records the highest ground height under each page column (including a one-column halo for linear filtering) [S3, unofficial]. An empty page is only skipped if it lies wholly above this maximum ground height [S3, unofficial].

**Raymarching Step (Shader):**
1.  Calculate the logical page index for the current ray position [S3, unofficial].
2.  Fetch the RG8 entry from the Page Table [S3, unofficial].
3.  **If entry == 0 (Empty Page):**
    *   Jump the ray to the exit face of that $8^3$ page in one loop iteration [S3, unofficial].
    *   Adjust the ray position to land back on the jittered sample lattice to maintain consistent sampling cadence [S3, unofficial].
    *   **Terrain Check:** If the page is not wholly above `buildGroundPageMax`, step through the page with per-sample ground tests but without volume fetches [S3, unofficial].
4.  **If entry != 0 (Resident Page):**
    *   Lookup the brick in the pool at index `(entry - 1)` [S3, unofficial].
    *   Sample the volume trilinearly using the brick data [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
MAX_VOLUME_BRICKS = 8192
PAGE_SIZE = 8
APRON_SIZE = 1 # One texel apron on each side, total brick size 10x10x10

# Data Structures
# page_table: 3D texture, size determined by logical grid dimensions / PAGE_SIZE
# brick_pool: 3D texture, capacity MAX_VOLUME_BRICKS * 10 * 10 * 10
# ground_max: 2D texture, size determined by logical grid dimensions / PAGE_SIZE

def build_volume_texture(logical_voxels, ground_heights):
    """
    Builds the page table and brick pool from logical voxel data.
    logical_voxels: Sparse map of (x, y, z) -> value
    ground_heights: 2D map of (x, y) -> height
    """
    page_table = {}
    brick_pool = []
    brick_map = {} # Maps logical page key to pool index
    
    # Pre-compute ground max for each page
    ground_page_max = {}
    for px in range(grid_width / PAGE_SIZE):
        for py in range(grid_height / PAGE_SIZE):
            max_h = 0
            # One-column halo for linear filtering
            for dx in range(-1, PAGE_SIZE + 1):
                for dy in range(-1, PAGE_SIZE + 1):
                    lx = px * PAGE_SIZE + dx
                    ly = py * PAGE_SIZE + dy
                    if 0 <= lx < grid_width and 0 <= ly < grid_height:
                        max_h = max(max_h, ground_heights[lx, ly])
            ground_page_max[(px, py)] = max_h

    # Iterate logical pages
    for px in range(grid_width / PAGE_SIZE):
        for py in range(grid_height / PAGE_SIZE):
            for pz in range(grid_depth / PAGE_SIZE):
                page_key = (px, py, pz)
                is_empty = True
                has_data = False
                
                # Check if page has any non-empty voxels
                for x in range(px * PAGE_SIZE, (px + 1) * PAGE_SIZE):
                    for y in range(py * PAGE_SIZE, (py + 1) * PAGE_SIZE):
                        for z in range(pz * PAGE_SIZE, (pz + 1) * PAGE_SIZE):
                            if (x, y, z) in logical_voxels:
                                is_empty = False
                                has_data = True
                                break
                        if has_data: break
                    if has_data: break
                if has_data: break

                if is_empty:
                    page_table[page_key] = 0
                else:
                    # Check pool capacity
                    if len(brick_pool) < MAX_VOLUME_BRICKS:
                        # Allocate brick
                        pool_index = len(brick_pool)
                        brick = create_brick(logical_voxels, page_key)
                        brick_pool.append(brick)
                        brick_map[page_key] = pool_index
                        page_table[page_key] = pool_index + 1
                    else:
                        # Pool full, trigger coarsening (not implemented here, just mark)
                        # In practice, this would restart with a coarser grid
                        pass

    return page_table, brick_pool, ground_page_max

def create_brick(logical_voxels, page_key):
    """
    Creates a 10x10x10 brick with an apron.
    """
    px, py, pz = page_key
    brick = zeros(10, 10, 10)
    
    # Fill core (indices 1..8)
    for x in range(1, 9):
        for y in range(1, 9):
            for z in range(1, 9):
                lx = px * PAGE_SIZE + (x - 1)
                ly = py * PAGE_SIZE + (y - 1)
                lz = pz * PAGE_SIZE + (z - 1)
                if (lx, ly, lz) in logical_voxels:
                    brick[x, y, z] = logical_voxels[(lx, ly, lz)]
                else:
                    brick[x, y, z] = 0 # Empty

    # Fill apron (indices 0 and 9)
    for x in range(10):
        for y in range(10):
            for z in range(10):
                if x == 0 or x == 9 or y == 0 or y == 9 or z == 0 or z == 9:
                    # Clamp to grid edge
                    lx = clamp(px * PAGE_SIZE + (x - 1), 0, grid_width - 1)
                    ly = clamp(py * PAGE_SIZE + (y - 1), 0, grid_height - 1)
                    lz = clamp(pz * PAGE_SIZE + (z - 1), 0, grid_depth - 1)
                    if (lx, ly, lz) in logical_voxels:
                        brick[x, y, z] = logical_voxels[(lx, ly, lz)]
                    else:
                        brick[x, y, z] = 0
    return brick

def raymarch(ray_origin, ray_direction, page_table, brick_pool, ground_page_max):
    """
    Raymarching step for a single ray.
    """
    t = 0.0
    while t < MAX_RAY_STEPS:
        # Calculate logical page index
        pos = ray_origin + ray_direction * t
        px = floor(pos.x / PAGE_SIZE)
        py = floor(pos.y / PAGE_SIZE)
        pz = floor(pos.z / PAGE_SIZE)
        
        entry = page_table.get((px, py, pz), 0)
        
        if entry == 0:
            # Empty page
            # Check terrain occlusion
            if pos.y < ground_page_max.get((px, py), 0):
                # Terrain present, step through without volume fetch
                t += PAGE_SIZE
            else:
                # Skip to exit face
                t += PAGE_SIZE
                # Adjust to jittered lattice
                t = adjust_to_lattice(t)
        else:
            # Resident page
            pool_index = entry - 1
            brick = brick_pool[pool_index]
            # Sample trilinearly
            local_pos = pos - (floor(pos.x / PAGE_SIZE) * PAGE_SIZE, ...)
            value = trilinear_sample(brick, local_pos)
            # Accumulate opacity/color
            t += SAMPLE_STEP
```

**Parameters:**
*   `MAX_VOLUME_BRICKS`: 8192 (Default) [S3, unofficial].
*   `MAX_RAY_STEPS`: 384 (Unchanged from dense grid) [S3, unofficial].
*   `Extinction Power`: 2.75 (`pow(t, 2.75)`) to correct for light echo inflation at source resolution [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Trilinear Filtering Boundary:** Without an apron, trilinear filtering at the edge of an $8^3$ brick would sample uninitialized texels or texels from a different brick [S3, unofficial]. The one-texel apron prevents this [S3, unofficial].
*   **Terrain Occlusion with Skipping:** Simply skipping empty pages can cause rays to pass through terrain if the terrain height varies within the page. The `buildGroundPageMax` invariant prevents this [S3, unofficial].
*   **Integer Overflow:** Importing large VDB files (>2 GB) can cause crashes due to `int32` overflows in index types. Using `uint32` is required [S2, unofficial].
*   **GPU Upload Buffer Overflow:** Incorrect memory size calculations can lead to incorrect rendering of lower parts of the volume. The upload buffer size must account for padding and mip levels [S2, unofficial].

## Subtopics

### [Memory Pool Sizing](2898-memory-pool-sizing.md)
Configures the capacity and allocation limits for the node pool and brick pool, bounding resident memory while enabling referencing of large logical volumes. It differs by using a fixed-size node pool to map logical regions to a resident brick pool, enabling empty-space skipping and on-the-fly brick generation.

### [Sparse Brickmap Volume Rendering](2978-sparse-brickmap-volume-rendering.md)
Uses a two-level data structure (coarse brick grid and fine voxel bricks) to render sparse volumes efficiently, integrating hardware depth for correct compositing with rasterized geometry. It builds on this method by replacing the generic page-table indirection with a fixed $8^3$ brick hierarchy optimized for two-level DDA traversal.

### [Multi-Resolution Multi-Channel Page Table (MRMCPT)](3189-multi-resolution-multi-channel-page-table-mrmcpt.md)
A baseline out-of-core volume rendering method that manages a multi-resolution hierarchy using page tables for spatial subdivision and cache residency. It relies on explicit page table lookups to translate virtual addresses to physical brick locations, distinguishing it from tree traversal or hash-based spatial indexing.

### [Raymarch-Preserving Compression via Hierarchical Page States](24533-raymarch-preserving-compression-via-hierarchical-page-states.md)
Compresses sparse voxel grids by replacing individual empty or sky voxels with traversable macro pages that carry proofs of emptiness, allowing the raymarcher to take large certified steps through void space. It differs by focusing on semantic page states rather than just memory allocation.

## Operating characteristics
*   **Time Complexity:** Rendering speed is traded for data compression. Empty-space skipping reduces per-pixel work, but the page table lookup adds overhead compared to direct indexing [S1, S3, unofficial].
*   **Memory Complexity:** Memory usage is bounded by `MAX_VOLUME_BRICKS` (e.g., 16.4 MB for 8192 bricks) plus the page table size [S3, unofficial]. The effective displayed volume size is reduced by a factor of $4^3 = 64$ compared to the original dataset due to the page table lookup and sparse storage [S1, unofficial].
*   **Measured Performance:** On the Kolumbo dataset (2.6 billion non-empty voxels), rendering was achieved at about 20 fps after fixing integer overflows [S2, unofficial]. On a live KATL weather payload (456 × 385 × 96 logical texels), the system used 2,158 bricks and a 5.0 MB pool [S3, unofficial].
*   **Strengths:** Enables full source resolution (up to 2048 cells per axis) and bounds memory usage [S3, unofficial]. Effective for large, sparse datasets [S2, unofficial].
*   **Limitations:** Limited empty-space skipping capabilities compared to octree-based methods (as noted in MRMCPT comparison) [S1, unofficial]. Chunking can cause lighting artifacts at borders [S2, unofficial]. Importing large files requires workarounds for integer overflows [S2, unofficial].
*   **When to Use:** For rendering large general-purpose sparse voxel data where memory footprint is a constraint [S2, unofficial].
*   **When Not to Use:** For dense volumes or when high-quality lighting across chunk borders is required without performance penalties [S2, unofficial].

## Background
Sparse Page Table and Brick Pool, also known as Heterogeneous Volumes or Sparse Volume Textures (SVT), is an experimental feature in Unreal Engine [S1, S2, unofficial]. It was introduced to handle large voxel datasets, such as those from OpenVDB, by using a page table approach to store only non-empty 3D tiles [S1, S2, unofficial]. The method was notably used to render the Kolumbo dataset, which contains about 2.6 billion non-empty voxels [S2, unofficial]. It is considered the most appropriate way to render large general-purpose data in Unreal Engine, compared to Volumetric Fog or Volumetric Cloud [S2, unofficial].

## Sources
[S1] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://arxiv.org/abs/2504.07485, fetched 2026-10-27 (unofficial)
[S2] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://www.researchgate.net/publication/390671564_Rendering_Large_Volume_Datasets_in_Unreal_Engine_5_A_Survey, fetched 2026-10-28 (unofficial)
[S3] Render the MRMS volume through a sparse page table and brick pool, https://github.com/andyfangdz/approach-viz/pull/74, fetched 2026-10-28 (unofficial)
