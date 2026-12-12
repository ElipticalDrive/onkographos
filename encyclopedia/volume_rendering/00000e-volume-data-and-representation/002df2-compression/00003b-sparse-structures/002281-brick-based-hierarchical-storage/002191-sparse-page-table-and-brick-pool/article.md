# Sparse Page Table and Brick Pool

Also called: Heterogeneous Volumes, MRMS sparse volume, Sparse Volume Textures (SVT), Sparse Volume Textures (SVT) / Heterogeneous Volumes, VDB-style sparse volume for web

## Overview
Sparse Page Table and Brick Pool is a sparse volume representation that avoids materializing a dense 3D grid by using a two-level structure: a page table mapping logical $8^3$-texel regions to resident bricks, and a pool of apron-padded bricks [S3, unofficial]. It allows full source resolution (up to 2048 cells per axis) while bounding memory usage and enabling empty-space skipping [S3, unofficial]. Unlike dense voxel grids, it significantly reduces memory footprint by collapsing fully-buried terrain into uniform entries and storing only mixed (surface) bricks in a compact pool [S1, unofficial]. It builds on [Brick-based Hierarchical Storage](2793-brick-based-hierarchical-storage.md) by replacing generic hierarchical traversal with a fixed-size page table lookup optimized for hardware trilinear filtering [S3, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A sparse voxel dataset (e.g., OpenVDB) containing non-empty voxels.
- **Output:** Two GPU textures: a **Page Table** (RG8 format) and a **Brick Pool** (RGB8 or similar, storing $10^3$ texels per brick).

**Data Structures:**
1.  **Page Table:** A 3D volume texture where each entry corresponds to a logical $8^3$-texel page. Each entry is an RG8 value (16 bits). The encoding is:
    -   `0`: The page is empty (no echo/data).
    -   `v > 0`: The page is non-empty. The value `v` encodes the index of the brick in the Brick Pool as `v - 1`.
2.  **Brick Pool:** A contiguous array of resident bricks. Each brick consists of:
    -   An $8^3$ core of voxel data.
    -   A one-texel apron (padding) on all sides, resulting in a total storage size of $10^3$ texels per brick.
    -   The apron is filled by copying neighboring logical texels, clamped at the grid edge, to ensure trilinear filtering stays within the brick [S3, unofficial].

**Parameters:**
-   `MAX_VOLUME_BRICKS`: Maximum number of resident bricks allowed in the pool. Default is 8192 [S3, unofficial]. This caps the pool size at approximately 16.4 MB (assuming 2 KB per brick) [S3, unofficial].
-   `MAX_RAY_STEPS`: Maximum steps per ray. Remains at 384 [S3, unofficial].
-   `Extinction Power`: The extinction ramp uses a power function `pow(t, 2.75)` to correct for the fact that source-resolution rendering does not artificially inflate light echo compared to max-pooled dense grids [S3, unofficial].

**Algorithm:**

### Build Phase
The `build_volume_texture` function emits the page table and brick pool [S3, unofficial].

1.  Initialize an empty Brick Pool and an empty Page Table.
2.  Iterate through the logical grid of $8^3$ pages.
3.  For each page:
    a.  Check if the page contains any non-empty voxels.
    b.  If empty: Set the corresponding Page Table entry to `0`.
    c.  If non-empty:
        i.  Check if `current_brick_count < MAX_VOLUME_BRICKS`.
        ii. If yes:
            -   Allocate a new brick in the pool.
            -   Copy the $8^3$ core data from the logical grid to the brick.
            -   Fill the one-texel apron by sampling neighboring logical texels (clamped at boundaries).
            -   Set the Page Table entry to `current_brick_count + 1`.
            -   Increment `current_brick_count`.
        iii. If no (pool full):
            -   Trigger a coarsening pass. Count the total non-empty pages.
            -   Coarsen the logical grid by the next whole footprint multiple that fits within `MAX_VOLUME_BRICKS`.
            -   Re-run the allocation for the coarsened grid.

### Terrain Occlusion Guard (Special Case)
To prevent rays from skipping over terrain when empty-space skipping is active:
1.  Compute `buildGroundPageMax`: For each page column, record the highest ground height (including a one-column halo for linear filtering).
2.  During rendering, an empty page is skipped **only** if the entire page lies wholly above this maximum ground height. Otherwise, the ray steps through the page with per-sample ground tests but without volume fetches [S3, unofficial].

### Raymarching Step
For each ray step in the shader:
1.  Calculate the logical page index for the current ray position.
2.  Fetch the corresponding RG8 entry from the Page Table.
3.  If entry == `0` (Empty Page):
    a.  Jump the ray position to the exit face of that $8^3$ page in one loop iteration.
    b.  Adjust the ray position to land back on the jittered sample lattice to maintain consistent sampling cadence.
4.  If entry != `0` (Resident Page):
    a.  Lookup the brick in the Brick Pool at index `(entry - 1)`.
    b.  Sample the volume trilinearly using the brick data.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Build Phase
def build_volume_texture(logical_voxels, max_bricks=8192):
    page_table = {}
    brick_pool = []
    
    # Determine logical grid dimensions
    grid_dims = logical_voxels.dimensions
    page_size = 8
    
    # First pass: identify non-empty pages
    non_empty_pages = []
    for z in range(0, grid_dims.z, page_size):
        for y in range(0, grid_dims.y, page_size):
            for x in range(0, grid_dims.x, page_size):
                if has_data(logical_voxels, x, y, z, page_size):
                    non_empty_pages.append((x, y, z))
    
    # Check if we fit within max_bricks
    if len(non_empty_pages) <= max_bricks:
        # Allocate bricks
        for idx, (px, py, pz) in enumerate(non_empty_pages):
            brick = create_brick(logical_voxels, px, py, pz, page_size)
            brick_pool.append(brick)
            page_table[(px, py, pz)] = idx + 1
    else:
        # Pool full, coarsen grid
        # Logic to coarsen grid and re-run allocation is implementation-specific
        # [G] Typically involves doubling page size or merging adjacent pages
        pass
        
    return page_table, brick_pool

def create_brick(logical_voxels, px, py, pz, page_size):
    # Core is page_size^3
    core = []
    for z in range(page_size):
        for y in range(page_size):
            for x in range(page_size):
                core.append(logical_voxels.sample(px + x, py + y, pz + z))
    
    # Apron is 1 texel padding on all sides
    # Total size: (page_size + 2)^3 = 10^3
    apron = []
    for z in range(-1, page_size + 1):
        for y in range(-1, page_size + 1):
            for x in range(-1, page_size + 1):
                # Clamp to grid boundaries
                cx = clamp(px + x, 0, grid_dims.x - 1)
                cy = clamp(py + y, 0, grid_dims.y - 1)
                cz = clamp(pz + z, 0, grid_dims.z - 1)
                apron.append(logical_voxels.sample(cx, cy, cz))
                
    return core + apron

# Raymarching Phase
def raymarch_ray(ray_origin, ray_direction, page_table, brick_pool, max_steps=384):
    t = 0.0
    for _ in range(max_steps):
        # Calculate current position
        pos = ray_origin + ray_direction * t
        
        # Calculate page index
        page_idx = get_page_index(pos, page_size=8)
        
        # Fetch page table entry
        entry = page_table.get(page_idx, 0)
        
        if entry == 0:
            # Empty page: skip to exit
            t = jump_to_page_exit(pos, ray_direction, page_idx, page_size)
            # Adjust to lattice
            t = adjust_to_lattice(t, ray_direction)
        else:
            # Resident page: sample
            brick_idx = entry - 1
            brick = brick_pool[brick_idx]
            sample = trilinear_sample(brick, pos)
            if sample.extinction > threshold:
                return sample
            t += step_size
            
    return empty_result
```

## Subtopics

### [Memory Pool Sizing](2898-memory-pool-sizing.md)
Memory pool sizing configures the capacity and allocation limits for the node pool and brick pool in sparse brick-based volume representations, bounding resident memory while enabling the referencing of large logical volumes. It differs from dense grid approaches by using a fixed-size node pool to map logical regions to a resident brick pool, which enables empty-space skipping and on-the-fly brick generation.

### [Sparse Brickmap Volume Rendering](2978-sparse-brickmap-volume-rendering.md)
Sparse Brickmap Volume Rendering is a voxel rendering technique that uses a two-level data structure (coarse brick grid and fine voxel bricks) to render sparse volumes efficiently, integrating hardware depth for correct compositing with rasterized geometry. It builds on [Sparse Page Table and Brick Pool](2550-sparse-page-table-and-brick-pool.md) by replacing the generic page-table indirection with a fixed $8^3$ brick hierarchy optimized for two-level Digital Differential Analyzer (DDA) traversal. Unlike dense voxel grids, it significantly reduces memory footprint by collapsing fully-buried terrain into uniform entries and storing only mixed (surface) bricks in a compact pool.

### [Multi-Resolution Multi-Channel Page Table (MRMCPT)](3189-multi-resolution-multi-channel-page-table-mrmcpt.md)
Multi-Resolution Multi-Channel Page Table (MRMCPT) is a baseline out-of-core volume rendering method that manages a multi-resolution hierarchy using page tables for spatial subdivision and cache residency. It relies on explicit page table lookups to translate virtual addresses to physical brick locations, distinguishing it from tree traversal or hash-based spatial indexing. Its primary trade-off is limited empty-space skipping capabilities compared to octree-based methods, which results in higher cache usage and lower performance on sparse or multi-channel datasets.

## Operating characteristics
-   **Time Complexity:** Rendering time is proportional to the number of non-empty pages traversed, plus the cost of page table lookups. Empty-space skipping reduces the number of volume samples significantly in sparse regions.
-   **Memory Complexity:** Memory usage is bounded by `MAX_VOLUME_BRICKS` * `brick_size` + `page_table_size`. The page table size is proportional to the logical volume dimensions ($N_x/8 \times N_y/8 \times N_z/8$). The brick pool is fixed at 8192 bricks (16.4 MB) [S3, unofficial].
-   **Measured Performance:** On the Kolumbo dataset (2.6 billion non-empty voxels), rendering achieved approximately 20 fps after fixing integer overflow issues [S2, unofficial]. On a live KATL weather payload (456 × 385 × 96 logical texels), the system used 2,158 bricks and a 5.0 MB pool [S3, unofficial].
-   **Strengths:**
    -   Supports full source resolution (up to 2048 cells per axis) [S3, unofficial].
    -   Bounded memory usage via fixed brick pool [S3, unofficial].
    -   Efficient empty-space skipping [S3, unofficial].
    -   Compatible with hardware trilinear filtering via apron padding [S3, unofficial].
-   **Limitations:**
    -   Limited empty-space skipping compared to octree-based methods if terrain occlusion is not handled [S1, unofficial].
    -   Potential for lighting artifacts at chunk borders if not handled with 4-in-1 materials [S2, unofficial].
    -   Integer overflow issues (int32 vs uint32) can cause crashes or incorrect rendering for datasets exceeding 2GB or 4GB [S2, unofficial].
    -   The 4-in-1 material workaround causes a heavy performance hit, dropping framerates to ~1fps [S2, unofficial].
-   **When to use:** Suitable for large general-purpose sparse volumes where memory bandwidth is a bottleneck and source resolution is desired [S2, unofficial].
-   **When not to use:** Not suitable for dense volumes or when high-quality lighting across chunk boundaries is required without performance penalties [S2, unofficial].

## Background
Sparse Page Table and Brick Pool is an experimental feature in Unreal Engine, also known as Sparse Volume Textures (SVT) or Heterogeneous Volumes [S1, unofficial]. It was introduced as a trade-off between rendering speed and data compression [S1, unofficial]. The method was notably used to render the Kolumbo dataset (2.6 billion non-empty voxels) in Unreal Engine 5 [S2, unofficial]. It was also implemented in a web-based raymarcher for MRMS volume data, allowing full source resolution and bounded uploads [S3, unofficial]. The approach was developed to overcome limitations of dense voxel grids, which capped resolution and wasted memory on empty space [S3, unofficial].

## Sources
[S1] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://arxiv.org/abs/2504.07485, fetched 2026-10-27 (unofficial)
[S2] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://www.researchgate.net/publication/390671564_Rendering_Large_Volume_Datasets_in_Unreal_Engine_5_A_Survey, fetched 2026-10-28 (unofficial)
[S3] Render the MRMS volume through a sparse page table and brick pool, https://github.com/andyfangdz/approach-viz/pull/74, fetched 2026-10-28 (unofficial)
