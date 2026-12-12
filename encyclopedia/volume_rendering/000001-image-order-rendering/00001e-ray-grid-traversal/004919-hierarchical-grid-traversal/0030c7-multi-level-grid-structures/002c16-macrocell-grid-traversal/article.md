# Macrocell Grid Traversal

Also called: Coarse-fine grid, Downscaled Grid Traversal, Macrocell or multigrids, Two-Level Grid (Coarse Macro-Cells), multigrids

## Overview
Macrocell Grid Traversal is a hierarchical acceleration structure for volume rendering that superimposes a coarse grid over a base uniform fine grid to skip empty space [S1, S2, S3]. It solves the problem of inefficient traversal in sparse or large uniform grids by allowing rays to bypass entire blocks of voxels in a single step [S2, S3]. Unlike [Multi-Level Array Grid](3329-multi-level-array-grid.md) which may use complex indexing, or [BVH](link-to-bvh-if-exists) which requires stack-based traversal, Macrocell Grid Traversal maintains the simplicity of linear grid traversal while adding a two-level hierarchy [S4, unofficial]. It is distinct from [Multi-Grid Ray Traversal](4142-multi-grid-ray-traversal.md) in that it typically uses a fixed downsampling factor rather than adaptive subdivision [S1, S2].

## How it works
**Inputs:**
- Fine grid dimensions: $W_f \times H_f \times D_f$ voxels [G].
- Fine grid occupancy data: boolean or density values for each voxel [G].
- Macrocell size: $M \times M \times M$ (typically $M=6$) [S2, S3].
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].

**Outputs:**
- List of occupied fine voxels intersected by the ray, or a terminated status [G].

**Data Structures:**
1. **Fine Grid:** A 3D array of size $W_f \times H_f \times D_f$ [G]. Cells are organized in bricks to improve memory locality [S1].
2. **Macrocell Grid:** A 3D array of size $W_m \times H_m \times D_m$, where $W_m = \lceil W_f / M \rceil$, $H_m = \lceil H_f / M \rceil$, $D_m = \lceil D_f / M \rceil$ [G].
   - Each cell in the macrocell grid stores a single boolean flag: `occupied` [S2].
   - `occupied` is `true` if any of the $M \times M \times M$ corresponding fine voxels are occupied; otherwise `false` [S1, S2, S3].

**Build Process:**
1. Initialize the macrocell grid with all `false` [S2].
2. Iterate through all fine voxels $(i, j, k)$ [G].
3. Calculate the corresponding macrocell coordinates:
   $$ i_m = \lfloor i / M \rfloor, \quad j_m = \lfloor j / M \rfloor, \quad k_m = \lfloor k / M \rfloor $$
4. If the fine voxel $(i, j, k)$ is occupied, set `macrocell_grid[i_m][j_m][k_m] = true` [S2, S3].
   - This process is top-down and trivial/cheap to compute [S1, S2, S3].

**Traversal Algorithm:**
The traversal reuses frustum setup values from the fine grid, dividing them by $M$ for the macrocell grid [S3].

1. **Frustum Setup:** Compute the entry and exit distances ($t_{min}, t_{max}$) and step directions ($\Delta t_x, \Delta t_y, \Delta t_z$) for the macrocell grid [S3]. These can be derived from the fine grid parameters by dividing by $M$ [S2, S3].
2. **Macrocell Traversal:** Traverse the macrocell grid using standard grid traversal logic (e.g., slab method) [S3].
   - For each macrocell $(i_m, j_m, k_m)$ intersected by the ray:
     - Check `macrocell_grid[i_m][j_m][k_m]`.
     - If `false` (empty): Skip the entire $M \times M \times M$ block [S2]. Advance the ray to the next macrocell. This effectively skips $M$ steps in the fine grid [S2, S3].
     - If `true` (occupied): Proceed to fine grid traversal for the specific voxels within this macrocell [S2, S3].
3. **Fine Grid Traversal (within occupied macrocells):**
   - For the occupied macrocell, determine the local coordinates of the ray entry and exit within the $M \times M \times M$ block [G].
   - Traverse the fine voxels within this block using standard grid traversal [S2, S3].
   - Note: The sources describe considering a "slice" of macrocells. In practice, usually only one macrocell is overlapped by the frustum slice at a time, but the logic holds for multiple [S2, S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_macrocell_grid(ray_origin, ray_direction, fine_grid, macrocell_grid, M, fine_dims):
    """
    ray_origin: (ox, oy, oz)
    ray_direction: (dx, dy, dz)
    fine_grid: 3D array of occupancy/density
    macrocell_grid: 3D array of booleans
    M: downsampling factor (integer)
    fine_dims: (W, H, D)
    """
    # 1. Compute macrocell dimensions
    mc_w = (fine_dims[0] + M - 1) // M
    mc_h = (fine_dims[1] + M - 1) // M
    mc_d = (fine_dims[2] + M - 1) // M

    # 2. Setup slab traversal for macrocells
    inv_d = (1.0/ray_direction[0] if ray_direction[0] != 0 else float('inf'),
             1.0/ray_direction[1] if ray_direction[1] != 0 else float('inf'),
             1.0/ray_direction[2] if ray_direction[2] != 0 else float('inf'))
             
    # Initial macrocell coordinates
    mc_x = int(ray_origin[0] / M)
    mc_y = int(ray_origin[1] / M)
    mc_z = int(ray_origin[2] / M)
    
    # Step directions
    step_m = (1 if ray_direction[0] > 0 else -1, 
              1 if ray_direction[1] > 0 else -1, 
              1 if ray_direction[2] > 0 else -1)
              
    # Initial t-crossings for macrocell boundaries
    t_cross_m = [
        (mc_x * M - ray_origin[0]) * inv_d[0],
        (mc_y * M - ray_origin[1]) * inv_d[1],
        (mc_z * M - ray_origin[2]) * inv_d[2]
    ]
    t_cross_m = [max(0.0, t) for t in t_cross_m]
    
    # Volume exit distance in t-space
    t_max_m = min(
        (fine_dims[0] * M - ray_origin[0]) * inv_d[0] if ray_direction[0] > 0 else (-ray_origin[0]) * inv_d[0],
        (fine_dims[1] * M - ray_origin[1]) * inv_d[1] if ray_direction[1] > 0 else (-ray_origin[1]) * inv_d[1],
        (fine_dims[2] * M - ray_origin[2]) * inv_d[2] if ray_direction[2] > 0 else (-ray_origin[2]) * inv_d[2]
    )
    
    t_min_m = 0.0
    dt_m = (M * inv_d[0], M * inv_d[1], M * inv_d[2])

    while t_min_m < t_max_m:
        # Check bounds
        if not (0 <= mc_x < mc_w and 0 <= mc_y < mc_h and 0 <= mc_z < mc_d):
            break
            
        # Check occupancy
        if not macrocell_grid[mc_x][mc_y][mc_z]:
            # Skip empty macrocell
            t_min_m = max(t_cross_m)
            if t_cross_m[0] == t_min_m:
                mc_x += step_m[0]; t_cross_m[0] += dt_m[0]
            elif t_cross_m[1] == t_min_m:
                mc_y += step_m[1]; t_cross_m[1] += dt_m[1]
            else:
                mc_z += step_m[2]; t_cross_m[2] += dt_m[2]
            continue
        
        # Macrocell is occupied: traverse fine voxels within this block
        traverse_fine_block(ray_origin, ray_direction, fine_grid, mc_x, mc_y, mc_z, M, fine_dims)
        
        # Advance macrocell traversal
        t_min_m = max(t_cross_m)
        if t_cross_m[0] == t_min_m:
            mc_x += step_m[0]; t_cross_m[0] += dt_m[0]
        elif t_cross_m[1] == t_min_m:
            mc_y += step_m[1]; t_cross_m[1] += dt_m[1]
        else:
            mc_z += step_m[2]; t_cross_m[2] += dt_m[2]

def traverse_fine_block(origin, direction, fine_grid, mc_x, mc_y, mc_z, M, fine_dims):
    # Compute intersection of ray with the macrocell bounds in fine coordinates
    inv_d = (1.0/direction[0] if direction[0]!=0 else float('inf'),
             1.0/direction[1] if direction[1]!=0 else float('inf'),
             1.0/direction[2] if direction[2]!=0 else float('inf'))
             
    x0, y0, z0 = mc_x * M, mc_y * M, mc_z * M
    x1, y1, z1 = min(x0 + M, fine_dims[0]), min(y0 + M, fine_dims[1]), min(z0 + M, fine_dims[2])
    
    t_min_f = max(
        (x0 - origin[0]) * inv_d[0] if direction[0] > 0 else (x1 - origin[0]) * inv_d[0],
        (y0 - origin[1]) * inv_d[1] if direction[1] > 0 else (y1 - origin[1]) * inv_d[1],
        (z0 - origin[2]) * inv_d[2] if direction[2] > 0 else (z1 - origin[2]) * inv_d[2]
    )
    t_max_f = min(
        (x1 - origin[0]) * inv_d[0] if direction[0] > 0 else (x0 - origin[0]) * inv_d[0],
        (y1 - origin[1]) * inv_d[1] if direction[1] > 0 else (y0 - origin[1]) * inv_d[1],
        (z1 - origin[2]) * inv_d[2] if direction[2] > 0 else (z0 - origin[2]) * inv_d[2]
    )
    
    if t_min_f > t_max_f: return
    
    # Initialize fine traversal inside block
    fx = int((origin[0] + t_min_f * direction[0]) / M) + mc_x
    fy = int((origin[1] + t_min_f * direction[1]) / M) + mc_y
    fz = int((origin[2] + t_min_f * direction[2]) / M) + mc_z
    
    dt_f = (inv_d[0], inv_d[1], inv_d[2])
    step_f = (1 if direction[0] > 0 else -1, 1 if direction[1] > 0 else -1, 1 if direction[2] > 0 else -1)
    t_cross_f = [
        (fx * M - (origin[0] + t_min_f * direction[0])) * inv_d[0],
        (fy * M - (origin[1] + t_min_f * direction[1])) * inv_d[1],
        (fz * M - (origin[2] + t_min_f * direction[2])) * inv_d[2]
    ]
    t_cross_f = [max(0.0, t) for t in t_cross_f]
    t_min_f = 0.0
    
    while t_min_f < t_max_f:
        if not (0 <= fx < fine_dims[0] and 0 <= fy < fine_dims[1] and 0 <= fz < fine_dims[2]):
            break
        # Process fine voxel (fx, fy, fz)
        # ... sampling or shading logic ...
        
        t_min_f = max(t_cross_f)
        if t_cross_f[0] == t_min_f:
            fx += step_f[0]; t_cross_f[0] += dt_f[0]
        elif t_cross_f[1] == t_min_f:
            fy += step_f[1]; t_cross_f[1] += dt_f[1]
        else:
            fz += step_f[2]; t_cross_f[2] += dt_f[2]
```

**Parameters:**
- $M$: The downsampling factor (block size). Typical value is 6 [S2, S3].
  - Smaller $M$: Insufficient savings, overhead of macrocell checks may outweigh benefits [S2, S3].
  - Larger $M$: Reduced probability of finding empty regions, less skipping [S2, S3].

**Edge Cases and Pitfalls:**
- **Small Resolutions:** For small grids, the overhead of macrocell traversal may not be justified by the savings [S2, S3].
- **Large Resolutions:** Very large $M$ reduces the granularity of empty space skipping [S2, S3].
- **Boundary Conditions:** Ensure macrocell grid dimensions are correctly calculated using ceiling division to cover the entire fine grid [S1, S2].

## Subtopics

### Multi-Grid
An approach based on adopting a coarse grid at the first stage of reconstruction, often used in tomographic reconstruction (e.g., SAPIV method) to obtain a rapid initial estimate of the volume by compressing images while maintaining a 1:1 resolution ratio between voxels and pixels [S5, unofficial].

### Speculative Macrocell Grid Traversal
An extension of macrocell grid traversal that advances each ray through up to $N_{Spec}$ visible blocks instead of just one, recording multiple block IDs to increase GPU utilization and terminate rays in fewer passes [S6].
- **Mechanism:** The kernel runs over all pixels. For each active ray, it calculates an offset $o = O_{Act}[ray] \times N_{Spec}$ and writes up to $N_{Spec}$ visible block IDs into a buffer $R_{BID}$ starting at $o$ [S6]. If the ray exits early, remaining entries are filled with `UINT_MAX` [S6]. Ray IDs are written to $R_{ID}$. Iterator states are saved after $N_{Spec}$ visible blocks are found to resume traversal later [S6].

## Operating characteristics
- **Time Complexity:** Build time is $O(N)$ where $N$ is the number of fine voxels, as it requires a single pass to populate the macrocell grid [S2, S3]. Traversal time is reduced by skipping empty macrocells [S4, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Performance:** Yields a performance improvement of around 30% compared to single ray grids, consistent with improvements seen for single ray grids [S2, S3].
- **Strengths:** Simple to implement, low memory overhead, maintains linear traversal structure [S4, unofficial].
- **Limitations:** Fixed block size $M$ may not be optimal for all scenes; less adaptive than BVH or multi-resolution grids [S2, S3].
- **When to Use:** Medium-size animated scenes with sparse data where a simple acceleration structure is preferred over complex hierarchies [S2, S3].

## Background
Macrocell Grid Traversal was proposed by Parker et al. in 1999 [S1, S2, S3]. It is a simple hierarchical optimization to a base uniform grid, often used to apply grids to scalar volume fields [S2, S3]. The method keeps the CSR structure and host walk, making it a smaller change than building a BVH [S4, unofficial]. It is particularly useful for animated scenes where the acceleration structure is rebuilt every frame, as the build process is trivial and cheap [S2, S3].

## Sources
[S1] A Survey on Exploiting Grids for Ray Tracing, https://doi.org/10.2312/localchapterevents/italchap/italianchapconf2008/089-096, fetched 2026-10-24
[S2] PDF Ray Tracing Animated Scenes using Coherent Grid Traversal, https://www.sci.utah.edu/~thiago/papers/grid.pdf, fetched 2026-10-25
[S3] PDF Ray Tracing Animated Scenes using Coherent Grid Traversal, https://www.sci.utah.edu/~wald/Publications/2006/CGT/grid.pdf, fetched 2026-10-25
[S4] Radiation: the grid walk's cost is the distance travelled, not the triangles tested — start from the near end and skip empty space, https://github.com/DeGrootResearchGroup/aquaflux/issues/503, fetched 2026-10-25 (unofficial)
[S5] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
[S6] Speculative Progressive Raycasting for Memory Constrained Isosurface Visualization of Massive Volumes, https://doi.org/10.48550/arxiv.2309.10212, fetched 2026-10-26
