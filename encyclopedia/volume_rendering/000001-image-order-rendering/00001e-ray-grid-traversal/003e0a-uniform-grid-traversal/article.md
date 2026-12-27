# Uniform Grid Traversal

Also called: Uniform Grid Acceleration

## Overview
Uniform Grid Traversal is a ray-grid traversal method that accelerates volume rendering and ray tracing by partitioning the scene into a regular, axis-aligned lattice of voxels [S1]. It solves the problem of inefficiently sampling dense or sparse data by skipping empty or uniform regions, advancing the ray analytically from one cell boundary to the next rather than using fixed-distance sampling steps [G]. Unlike hierarchical methods such as [Octree and Tree Traversal](4134-octree-and-tree-traversal.md), it uses a flat data structure with constant-time cell access, trading spatial adaptability for hardware-friendly memory access patterns [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray defined by origin $\mathbf{o} = (o_x, o_y, o_z)$ and direction $\mathbf{d} = (d_x, d_y, d_z)$; Uniform grid defined by voxel size $v$ and dimensions $N_x, N_y, N_z$; Grid bounds $[B_{\min}, B_{\max}]$ [G].
*   **Output:** Sequence of visited voxel indices $(i, j, k)$ and corresponding ray parameter intervals $[t_{\text{entry}}, t_{\text{exit}}]$ for integration or intersection testing [G].

**Data Structures:**
The grid is implicitly defined by the voxel size $v$ and origin offset (typically $B_{\min}$) [G]. No explicit adjacency lists are required [G]. The state for a single ray consists of:
*   `voxel`: Integer tuple $(i, j, k)$ representing the current cell [G].
*   `t_max`: Float tuple $(t_{\max, x}, t_{\max, y}, t_{\max, z})$ representing the ray parameter $t$ at which the ray crosses the next boundary in each dimension [G].
*   `t_delta`: Float tuple $(\Delta t_x, \Delta t_y, \Delta t_z)$ representing the distance along the ray to traverse one voxel width [G].
*   `step`: Integer tuple $(\text{step}_x, \text{step}_y, \text{step}_z)$ indicating the direction of index increment [G].

**Numbered Steps:**
1.  **Step Direction ($\text{step}_i$):** Determines the index increment direction for each axis $i \in \{x, y, z\}$ [G].
    $$
    \text{step}_i = \begin{cases} 
    +1 & \text{if } d_i > 0 \\
    -1 & \text{if } d_i < 0 \\
    0 & \text{if } d_i = 0 
    \end{cases}
    $$
    If $d_i = 0$, the ray never crosses a boundary in that dimension, and the corresponding distance is treated as infinity [G].
2.  **Time/Distance Delta ($\Delta t_i$):** The distance along the ray to traverse one voxel width [G].
    $$
    \Delta t_i = \frac{v}{|d_i|}
    $$
3.  **Time/Distance to Next Boundary ($t_{\max, i}$):** The distance from the ray origin to the first boundary crossed [G].
    $$
    t_{\max, i} = \frac{\text{boundary}_i - o_i}{d_i}
    $$
    where $\text{boundary}_i$ is the coordinate of the next grid plane in the direction of $\text{step}_i$.
4.  **Traversal Loop:** Proceed by finding the minimum $t_{\max}$ among the axes, advancing the ray parameter $t$ by this amount, updating the current voxel index, and incrementing the corresponding $t_{\max}$ by $\Delta t_i$ [G]. To prevent floating-point drift, $t_{\max}$ is recomputed from the new boundary coordinate rather than using incremental additions .

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def uniform_grid_traversal(ray_origin, ray_dir, voxel_size, grid_dims, grid_min):
    # 1. Initialization
    step = [1 if d > 0 else (-1 if d < 0 else 0) for d in ray_dir]
    t_delta = [voxel_size / abs(d) if d != 0 else float('inf') for d in ray_dir]
    
    # Initial voxel index containing the ray origin, clamped to grid bounds
    voxel = [int((ray_origin[i] - grid_min[i]) / voxel_size) for i in range(3)]
    voxel = [max(0, min(v, grid_dims[i] - 1)) for i, v in enumerate(voxel)]
    
    # First boundary coordinate in each dimension
    boundaries = [
        (voxel[i] + 1) * voxel_size + grid_min[i] if step[i] > 0 else voxel[i] * voxel_size + grid_min[i]
        for i in range(3)
    ]
    
    # Initial t_max
    t_max = [(boundaries[i] - ray_origin[i]) / ray_dir[i] if ray_dir[i] != 0 else float('inf') for i in range(3)]
    
    # Compute grid entry/exit parameters to handle outside rays
    t_min_grid = float('-inf')
    t_max_grid = float('inf')
    for i in range(3):
        if ray_dir[i] != 0:
            t1 = (grid_min[i] - ray_origin[i]) / ray_dir[i]
            t2 = (grid_min[i] + grid_dims[i] * voxel_size - ray_origin[i]) / ray_dir[i]
            t_min_grid = max(t_min_grid, min(t1, t2))
            t_max_grid = min(t_max_grid, max(t1, t2))
        else:
            if not (grid_min[i] <= ray_origin[i] < grid_min[i] + grid_dims[i] * voxel_size):
                return []
    
    t_current = max(0.0, t_min_grid)
    
    # 2. Traversal Loop
    while t_current <= t_max_grid:
        k = min(range(3), key=lambda i: t_max[i])
        t_exit = t_max[k]
        
        yield voxel, (t_current, t_exit)
        
        t_current = t_exit
        voxel[k] += step[k]
        
        # Robustness: Recompute t_max from new boundary to prevent drift
        new_boundary = voxel[k] * voxel_size + grid_min[k] + step[k] * voxel_size
        t_max[k] = (new_boundary - ray_origin[k]) / ray_dir[k]
```

**Parameters:**
*   **Voxel Size ($v$):** Determined by grid resolution [G]. Optimal resolution yields roughly one particle per voxel for particle-based media [S1]. For the Bench scene with $2 \times 10^5$ particles, $60 \times 60 \times 60$ is optimal [S1].
*   **Tie Tolerance ($\varepsilon_{\mathrm{DDA}}$):** $64 \varepsilon_{\mathrm{machine}} \max(1\ \mathrm{cm}, L_{\mathrm{grid}})$, where $L_{\mathrm{grid}}$ is the largest grid extent .

**Edge Cases and Pitfalls:**
*   **Zero Direction Component:** If $d_i = 0$, the ray never crosses a boundary in that dimension. $\Delta t_i$ and $t_{\max, i}$ must be set to infinity to exclude that axis from the minimum selection [G].
*   **Floating-Point Drift:** Repeated addition of $\Delta t_i$ can cause $t_{\max, i}$ to drift from the true geometric boundary, leading to missed cells or double visits . Recomputing from coordinates or using tolerance is required .
*   **Low Resolution:** If grid resolution is much lower than optimal (e.g., < 60x60x60 for the Bench scene), performance degrades significantly because too many particles reside in each voxel, increasing per-voxel processing cost [S1].
*   **High Resolution:** Runtime grows steadily as grid resolution increases due to additional traversal overhead [S1].

## Subtopics

### [Robust Grid Traversal](9923-robust-grid-traversal.md)
Robust Grid Traversal modifies standard traversal to prevent numerical robustness errors by retaining the closest intersection parameter even if it falls outside the currently visited cell, terminating only when the cell's maximum ray parameter exceeds this retained value. Unlike traditional methods that discard intersections outside the current cell and require scene-dependent epsilon tests, this approach avoids premature rejection of valid candidates.

### [Computational Space Traversal](10339-computational-space-traversal.md)
Computational Space Traversal renders data on curvilinear grids by mapping the irregular physical domain to a regular computational space. It solves the difficulty of resampling scalar values along a ray in distorted geometry by performing the traversal in the regular computational space, where standard incremental grid traversal applies. Unlike Uniform Grid Traversal, which assumes uniform spacing, this method handles arbitrary hexahedral meshes by transforming ray segments and vectors using Jacobian matrices.

### [Grid Traversal Setup (DDA)](12499-grid-traversal-setup-dda.md)
Grid Traversal Setup (DDA) initializes the parameters required to traverse a uniform voxel grid along a ray by determining the next neighboring voxel the ray intersects, leveraging the orthogonality of the grid. It computes the step directions, initial voxel indices, and distances to the next voxel boundaries for each axis. Unlike Robust Grid Traversal which focuses on numerical stability for edge cases, or Computational Space Traversal which maps traversal to integer arithmetic, this method operates in continuous ray parameter space ($t$) using floating-point arithmetic [G]. It serves as the foundational setup phase consumed by the iterative traversal loop [G].

### [Grid Traversal (One-Pass Over-Allocated)](14347-grid-traversal-one-pass-over-allocated.md)
A single-pass algorithm to traverse voxel grids, using pre-allocated maximum memory to avoid a second pass. It differs from Grid Traversal (Two-Pass) by allocating buffers large enough for the worst-case scenario upfront, trading memory for a single kernel launch.

### [Coherent Grid Traversal with Branch-Hinted Single Loop](19610-coherent-grid-traversal-with-branch-hinted-single-loop.md)
This method is a traversal algorithm for uniform grids optimized for the CELL SPU architecture, which replaces standard nested loops with a single loop to avoid branch misprediction penalties. It differs from Robust Grid Traversal by prioritizing branch hint compatibility over robustness, and from Computational Space Traversal by maintaining the logical slice-by-slice order of Uniform Grid Traversal while flattening the control flow.

### [GrUG Traversal](24263-grug-traversal.md)
GrUG is a two-stage hybrid acceleration structure that combines a fixed-hardware uniform grid for coarse ray localization with a user-defined software traversal algorithm for fine-grained intersection testing within grouped cells. It solves the performance bottleneck of starting software traversal at the root of a large scene by breaking the scene into non-overlapping "GrUG groups" that serve as independent root nodes for the software algorithm. Unlike standalone uniform grids, which lack geometric adaptability, GrUG groups similar cells to adapt to scene geometry, reducing traversal steps by an average of 32.5X compared to software-only kd-tree traversal.

### Micro 64-tree
A compact 64-way full tree that summarizes the occupancy of an underlying uniform grid in a hierarchy, designed to speed up grid traversals on a GPU [S2, abstract only, unofficial]. Each node in the tree represents a voxel, with its occupancy represented by a single bit [S2, abstract only, unofficial]. Each node is subdivided into a 64-subgrid, which is stored in a single 64-bit word [S2, abstract only, unofficial]. The micro 64-tree is built bottom-up from the uniform grid using parallel reductions [S2, abstract only, unofficial]. The top levels of the micro 64-tree are pre-loaded into the shared memory of a GPU to support on-chip traversals across coarse levels [S2, abstract only, unofficial]. The traversal algorithm navigates the ray through the 64-subgrids at different levels, with a concise context for each level stored in the GPU's registers to facilitate vertical moves [S2, abstract only, unofficial]. It reduces traversal steps, decreases memory bandwidth consumption, and significantly improves the efficiency of ray tracing on a GPU, with small overheads in memory and building time [S2, abstract only, unofficial].

### GrUG Hash Function
Hardware implementation of a hash function to map ray positions to uniform grid cell IDs [S3]. Uses integer subtraction and shift registers [S3]. Input is a single precision floating point value for one axis (range [-1.0, 1.0]) [S3]. Three hash function pipelines run in parallel for x, y, z axes [S3]. Output is a 9-bit value per axis, concatenated to form cell ID [S3]. For grids smaller than 512, truncate least significant bits of the 9-bit output [S3]. Pipeline Depth: Ray Projection = 2 cycles, Hash Function = 5 cycles [S3]. Hash Table Cache: 64KB, 2-way set associative, on-chip [S3]. Cache Misses stall the pipeline and fetch from global memory [S3].

## Operating characteristics
*   **Time Complexity:** $O(N_{\text{visited}})$ per ray, where $N_{\text{visited}}$ is the number of voxels intersected. The cost per voxel is constant (arithmetic operations) [G].
*   **Memory Complexity:** $O(N_x N_y N_z)$ for the grid structure itself. The traversal state per ray is $O(1)$ [G].
*   **Measured Performance:** In the Bench scene with $2 \times 10^5$ particles, optimal performance is achieved at a grid resolution of $60 \times 60 \times 60$ [S1]. Performance degrades if resolution is too low (too many particles per voxel) or too high (excessive traversal overhead) [S1].
*   **Strengths:** Fast construction time and low memory overhead [S2, abstract only, unofficial].
*   **Limitations:** Sensitive to resolution choice: performance degrades if resolution is too low (too many particles per voxel) or too high (excessive traversal overhead) [S1].
*   **When to Use:** Scenes with uniform particle distribution or dense, homogeneous media where the grid resolution can be tuned to balance per-voxel cost and traversal overhead [S1].
*   **When Not to Use:** Highly sparse scenes or scenes with complex, non-uniform geometry where hierarchical structures (e.g., [Octree and Tree Traversal](4134-octree-and-tree-traversal.md)) would skip large empty regions more effectively [G].

## Background
Uniform Grid Traversal is a foundational technique in volume rendering and ray tracing, leveraging the regularity of voxel grids to accelerate ray intersection tests [G]. It is widely used in rendering discrete participating media, where particles are uniformly distributed in the scene [S1]. The method's performance is heavily dependent on the choice of grid resolution, which must be empirically tuned to the scene's particle density [S1]. Variants like the Micro 64-tree [S2, abstract only, unofficial] and GrUG [S3] have been developed to address the traversal inefficiencies of standard uniform grids on modern hardware.

## Sources
[S1] Rendering discrete participating media using geometrical optics approximation, https://doi.org/10.1007/s41095-021-0253-5, fetched 2026-10-26
[S2] A micro 64-tree structure for accelerating ray tracing on a GPU, https://openalex.org/W195613556, fetched 2026-10-24 (abstract only, unofficial)
[S3] A Hardware Pipeline for Accelerating Ray Traversal ..., https://rcl.ece.iastate.edu/papers/SteZam10A.pdf, fetched 2026-10-25
