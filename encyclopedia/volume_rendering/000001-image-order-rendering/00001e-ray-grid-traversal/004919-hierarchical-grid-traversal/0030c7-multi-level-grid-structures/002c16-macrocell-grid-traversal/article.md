# Macrocell Grid Traversal

Also called: Coarse-fine grid, Downscaled Grid Traversal, Macrocell or multigrids, Two-Level Grid (Coarse Macro-Cells), multigrids

## Overview
Macrocell Grid Traversal is a hierarchical acceleration technique for uniform grid-based volume rendering that superimposes a coarse grid over a fine base grid to skip empty regions [S1, S2, S3]. It solves the problem of excessive traversal overhead in sparse or large uniform grids by allowing rays to bypass entire blocks of fine voxels in a single step [S2, S3]. It builds on [Multi-level Grid Structures](6354-multi-level-grid-structures.md) and keeps the CSR structure and host walk, requiring a smaller change than building a BVH [S4, unofficial].

## How it works
**Inputs:**
- Fine grid dimensions
- Fine grid occupancy data
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G]
- Downsampling factor $M$ (integer, typically 6) [S2, S3]

**Outputs:**
- Traversal path through occupied fine voxels [G]

**Data Structures:**
1. **Fine Grid:** A 3D array of occupancy data. Cells are organized in bricks to improve memory locality [S1].
2. **Macrocell Grid:** A 3D array of boolean flags. Each element corresponds to an $M \times M \times M$ block of fine grid cells [S2, S3]. Layout: contiguous or 3D array [G].

**Numbered Steps:**
1. **Build Macrocell Grid:** Iterate through all fine grid cells. For each fine cell at $(x, y, z)$, determine its macrocell index $(i, j, k) = (\lfloor x/M \rfloor, \lfloor y/M \rfloor, \lfloor z/M \rfloor)$. Set the flag in the macrocell grid at $(i, j, k)$ to `true` if the fine cell is occupied [S2, S3]. This top-down process is trivial and cheap to compute [S1, S2, S3].
2. **Frustum Setup:** Compute initial DDA parameters for the macrocell grid [G]. The macrocell grid is an $M \times M \times M$ downscaled version of the fine grid [S2, S3]. Re-use frustum setup values from the fine grid or compute them by dividing by $M$ [S2, S3].
3. **Traverse Macrocell Grid:** Perform standard DDA traversal on the macrocell grid [G]. At each step, consider the slice of macrocells and determine the macrocell overlapped by the frustum (usually one in practice) [S2, S3]. Check the occupancy flag of the current macrocell $(i, j, k)$ [S2, S3]. If the macrocell is empty, skip $M$ traversal steps on the original fine grid [S2, S3]. If occupied, perform standard fine grid traversal steps for the cells within that block [S2, S3].
4. **Termination:** Stop when the ray exits the volume bounds [G].

**Formulas:**
- Macrocell index mapping: $i = \lfloor x / M \rfloor, \quad j = \lfloor y / M \rfloor, \quad k = \lfloor z / M \rfloor$ [S2, S3]
- DDA step advancement: $\mathbf{p}_{new} = \mathbf{p}_{old} + \Delta t \cdot \mathbf{d}$, where $\Delta t$ is the distance to the next slab boundary [G]

**Parameters:**
- $M$: The downsampling factor. Typical value is 6 [S2, S3]. Smaller $M$ yields insufficient savings; larger $M$ reduces the probability of finding empty regions [S2, S3].

**Edge Cases and Pitfalls:**
- **Small $M$:** If $M$ is too small, the overhead of checking the macrocell grid outweighs the savings from skipping [S2, S3].
- **Large $M$:** If $M$ is too large, the macrocells become too coarse, and the probability of a macrocell being empty decreases, reducing the benefit of skipping [S2, S3].
- **Boundary Conditions:** Ensure that the macrocell grid dimensions are correctly calculated as $\lceil W/M \rceil \times \lceil H/M \rceil \times \lceil D/M \rceil$, and that fine grid indices do not exceed bounds when advancing by $M$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def macrocell_grid_traversal(ox, oy, oz, dx, dy, dz, W, H, D, M, macrocell_grid):
    """
    Traverses a fine grid using a macrocell grid to skip empty regions.
    Coordinates and dimensions are in voxel units.
    """
    # 1. DDA Initialization (Standard slab crossing) [G]
    step_x = 1 if dx > 0 else -1
    step_y = 1 if dy > 0 else -1
    step_z = 1 if dz > 0 else -1

    # Initial voxel indices
    x = int(ox) if dx > 0 else int(ox) - 1
    y = int(oy) if dy > 0 else int(oy) - 1
    z = int(oz) if dz > 0 else int(oz) - 1

    # Clamp to grid bounds
    x = max(0, min(W - 1, x))
    y = max(0, min(H - 1, y))
    z = max(0, min(D - 1, z))

    # tMax: distance to next slab boundary
    tMaxX = (x + (1.0 if dx > 0 else 0.0) - ox) / dx if dx != 0 else float('inf')
    tMaxY = (y + (1.0 if dy > 0 else 0.0) - oy) / dy if dy != 0 else float('inf')
    tMaxZ = (z + (1.0 if dz > 0 else 0.0) - oz) / dz if dz != 0 else float('inf')

    # tDelta: distance between slab boundaries
    tDeltaX = 1.0 / abs(dx) if dx != 0 else float('inf')
    tDeltaY = 1.0 / abs(dy) if dy != 0 else float('inf')
    tDeltaZ = 1.0 / abs(dz) if dz != 0 else float('inf')

    # 2. Macrocell Traversal Loop
    while 0 <= x < W and 0 <= y < H and 0 <= z < D:
        # Determine current macrocell index
        mx, my, mz = x // M, y // M, z // M

        # Check macrocell occupancy
        if not macrocell_grid[mx, my, mz]:
            # Macrocell is empty: skip M fine cells
            tMaxX += M * tDeltaX
            tMaxY += M * tDeltaY
            tMaxZ += M * tDeltaZ
            x += M * step_x
            y += M * step_y
            z += M * step_z
        else:
            # Macrocell is occupied: step 1 fine cell
            tMaxX += tDeltaX
            tMaxY += tDeltaY
            tMaxZ += tDeltaZ
            x += step_x
            y += step_y
            z += step_z

    # Note: Volume accumulation is standard and not detailed in the sources [G].
```

## Subtopics

### Multi-Grid
An approach based on adopting a coarse grid at the first stage of reconstruction, often used in tomographic reconstruction to obtain a rapid initial estimate of the volume [S5, unofficial]. It reduces the problem dimension by compressing images while maintaining a 1:1 resolution ratio between voxels and pixels in the coarse stage [S5, unofficial].

### Speculative Macrocell Grid Traversal
An extension of macrocell grid traversal that advances each ray through up to $N_{Spec}$ visible blocks instead of just one, recording multiple block IDs to increase GPU utilization and terminate rays in fewer passes [S6]. The kernel runs over all pixels, calculates offsets for writing block IDs, and saves iterator states after $N_{Spec}$ visible blocks are found to resume traversal later [S6]. If a ray exits early, remaining entries are filled with `UINT_MAX` [S6].

## Operating characteristics
- **Time Complexity:** $O(N_{macrocells} + N_{fine\_voxels\_visited})$. The macrocell traversal adds a small overhead, but skips large portions of the fine grid [G].
- **Memory Complexity:** $O(W_m \times H_m \times D_m)$ for the macrocell grid, which is $1/M^3$ the size of the fine grid occupancy data [G].
- **Performance:** Yields a performance improvement of around 30% compared to single ray grids, consistent with improvements seen for single ray grids [S2, S3].
- **Strengths:** Simple to implement, low memory overhead, effective for sparse volumes. Keeps the CSR structure and host walk, making it a smaller change than building a BVH [S4, unofficial].
- **Limitations:** Fixed downsampling factor $M$ may not be optimal for all scenes. Less effective for dense volumes where empty space is rare [S2, S3].
- **When to Use:** Medium-size animated scenes with sparse occupancy [S2, S3]. When a simple optimization over uniform grid traversal is desired [S4, unofficial].
- **When Not to Use:** Very dense volumes where empty space skipping is minimal [S2, S3]. Scenes with highly varying geometric density where a more robust hierarchical grid might be better [S2, S3].

## Background
Macrocell Grid Traversal was proposed by Parker et al. in 1999 [S1, S2, S3]. It is a simple hierarchical optimization to a base uniform grid, often used to apply grids to scalar volume fields [S2, S3]. The method was designed to formulate a viable grid traversal for medium-size animated scenes [S2, S3]. It is related to multigrid methods in numerical analysis but applied specifically to ray tracing acceleration [S1].

## Sources
[S1] A Survey on Exploiting Grids for Ray Tracing, https://doi.org/10.2312/localchapterevents/italchap/italianchapconf2008/089-096, fetched 2026-10-24
[S2] PDF Ray Tracing Animated Scenes using Coherent Grid Traversal, https://www.sci.utah.edu/~thiago/papers/grid.pdf, fetched 2026-10-25
[S3] PDF Ray Tracing Animated Scenes using Coherent Grid Traversal, https://www.sci.utah.edu/~wald/Publications/2006/CGT/grid.pdf, fetched 2026-10-25
[S4] Radiation: the grid walk's cost is the distance travelled, not the triangles tested — start from the near end and skip empty space, https://github.com/DeGrootResearchGroup/aquaflux/issues/503, fetched 2026-10-25 (unofficial)
[S5] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
[S6] Speculative Progressive Raycasting for Memory Constrained Isosurface Visualization of Massive Volumes, https://doi.org/10.48550/arxiv.2309.10212, fetched 2026-10-26
