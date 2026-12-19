# Digital Differential Analyzer (DDA) Traversal

Also called: 3D DDA Ray Traversal, DDA Algorithm, DDA March, DDA Ray Marching for Voxel Grids, Digital Differential Analyzer

## Overview
Digital Differential Analyzer (DDA) Traversal is a grid traversal algorithm used in volume rendering and ray tracing to efficiently determine the sequence of voxels or grid cells intersected by a ray [S4, unofficial]. It sets itself apart from its siblings by using incremental arithmetic to step through adjacent grid cells along the ray direction, often eliminating branching paths to optimize for GPU execution [S4, unofficial].

## How it works
The algorithm advances analytically from one cell boundary to the next, avoiding fixed-distance sampling steps [S5, unofficial][S7]. The core mechanism determines the next cell by comparing the distances to the upcoming boundaries on the x, y, and z axes, selecting the minimum distance to advance [S2, unofficial][S3, unofficial][S5, unofficial].

### Inputs and Outputs
**Inputs:**
*   Ray origin $\mathbf{o} = (o_x, o_y, o_z)$ in world or local space [S2, unofficial][S4, unofficial].
*   Ray direction $\mathbf{d} = (d_x, d_y, d_z)$, which may be normalized or unnormalized [G].
*   Grid parameters: voxel size $v$ (assumed uniform cubic for standard DDA, though $v_i$ allows anisotropy) and grid bounds $[min_x, max_x] \times [min_y, max_y] \times [min_z, max_z]$ [S1][S2, unofficial].
*   Optional: Maximum traversal distance or step limit [S2, unofficial].

**Outputs:**
*   A sequence of voxel indices $(i, j, k)$ visited by the ray [S1][S4, unofficial].
*   Optional: Parametric intervals $[t_{entry}, t_{exit}]$ for each voxel [S1][S5, unofficial].
*   Optional: Surface normal of the entry face if the ray hits a boundary [S2, unofficial].

### Data Structures
The state is maintained in three primary vectors of size 3 (one per axis):
1.  **`step`**: Integer direction vector. $\text{step}_i \in \{-1, 0, 1\}$ [S1].
2.  **`t_max`**: Float distance vector. $t_{max, i}$ is the parametric distance from the ray origin to the next boundary crossing on axis $i$ [S1][S2, unofficial].
3.  **`t_delta`**: Float distance vector. $t_{\Delta, i}$ is the parametric distance to traverse one voxel width along axis $i$ [S1][S2, unofficial].

Current voxel index `current_voxel` is tracked as an integer triplet $(i, j, k)$ [S1][S4, unofficial].

### Formulas and Initialization
Let the grid have uniform voxel size $v$. For a ray with direction $\mathbf{d}$:

1.  **Step Direction ($\text{step}_i$):**
    $$
    \text{step}_i = \begin{cases} 
    +1 & \text{if } d_i > 0 \\
    -1 & \text{if } d_i < 0 \\
    0 & \text{if } d_i = 0 
    \end{cases}
    $$
    If $d_i = 0$, the ray is parallel to the grid planes of that axis and never crosses a boundary [S2, unofficial]. The corresponding $t_{max}$ is set to infinity, and $t_{\Delta}$ is set to 0 [S2, unofficial][S5, unofficial].

2.  **Distance Delta ($t_{\Delta, i}$):**
    The distance along the ray to traverse one voxel width $v$ in axis $i$:
    $$
    t_{\Delta, i} = \frac{v}{|d_i|} \quad \text{if } d_i \neq 0, \text{ else } 0
    $$
    [S2, unofficial][S5, unofficial]. Note: Some implementations use the inverse direction component directly ($1/|d_i|$) if the voxel size is incorporated into the boundary calculation [S4, unofficial].

3.  **Initial Voxel Index:**
    The starting voxel index is determined by the ray origin [S2, unofficial]. For a grid aligned with the origin, the index $k_i$ for axis $i$ is:
    $$
    k_i = \left\lfloor \frac{o_i - \text{grid\_min}_i}{v} \right\rfloor
    $$
    If the ray origin is exactly on a boundary $k \cdot v$, it belongs to cell $k$ (using floor) [S2, unofficial].

4.  **Time to Next Boundary ($t_{max, i}$):**
    The distance from the ray origin to the first boundary crossed in axis $i$ [S2, unofficial][S3, unofficial][S5, unofficial]. The boundary coordinate is $(k_i + \text{step}_i) \cdot v$ (assuming grid min is 0 for simplicity, otherwise adjust for grid offset) [S1].
    $$
    t_{max, i} = \frac{(k_i + \text{step}_i) \cdot v - o_i}{d_i} \quad \text{if } d_i \neq 0, \text{ else } \infty
    $$
    [S2, unofficial][S3, unofficial][S5, unofficial]. If the ray starts inside the grid, this calculates the distance to the *next* boundary in the direction of travel [S2, unofficial][S3, unofficial][S5, unofficial].

### Traversal Loop
The algorithm iterates while the current voxel is within the grid bounds [S5, unofficial]:

1.  **Identify Axis:** Find the axis $k$ with the minimum $t_{max}$ value: $t_{min} = \min(t_{max, x}, t_{max, y}, t_{max, z})$ [S2, unofficial][S3, unofficial][S5, unofficial].
2.  **Record Cell:** Yield or process the current voxel $(i, j, k)$ and the interval $[t_{entry}, t_{min}]$ [S1][S5, unofficial].
3.  **Advance Index:** Increment the index on the chosen axis: $\text{index}_k \leftarrow \text{index}_k + \text{step}_k$ [S2, unofficial][S3, unofficial][S5, unofficial].
4.  **Update Boundary Distance:** Update the boundary distance for the advanced axis: $t_{max, k} \leftarrow t_{max, k} + t_{\Delta, k}$ [S2, unofficial][S3, unofficial][S5, unofficial].
5.  **Update Entry Time:** Set $t_{entry} \leftarrow t_{min}$ [S2, unofficial][S3, unofficial].

### Edge Cases and Pitfalls
*   **Zero Direction Components:** If $d_i = 0$, the axis never steps. $t_{max, i}$ must be initialized to infinity to prevent it from being selected as the minimum [S2, unofficial][S5, unofficial].
*   **Coincident Crossings:** When the ray crosses an edge or corner (two or three $t_{max}$ values are equal), a fixed priority order (e.g., X, then Y, then Z) must be used to ensure deterministic traversal and avoid missing voxels or double-counting [S2, unofficial].
*   **Precision Errors:** Successive summation of $t_{max}$ can accumulate floating-point errors over long traversals [S6, unofficial]. Recalculating $t_{max}$ from the current voxel index periodically or using higher precision can mitigate this [S6, unofficial].
*   **Ray Origin on Boundary:** If the ray origin lies exactly on a grid boundary, the floor function determines the initial cell [S2, unofficial]. Care must be taken to ensure the first step moves *into* the grid if the ray originates from outside [S2, unofficial].
*   **Termination:** Traversal should stop if the ray exceeds a maximum distance, maximum step count, or exits the defined grid bounds [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dda_traversal(ray_origin, ray_direction, voxel_size, grid_min, grid_max):
    """
    Traverses a 3D uniform voxel grid using DDA.
    
    Args:
        ray_origin: tuple (ox, oy, oz)
        ray_direction: tuple (dx, dy, dz)
        voxel_size: float, size of one voxel
        grid_min: tuple (min_x, min_y, min_z)
        grid_max: tuple (max_x, max_y, max_z)
        
    Yields:
        (voxel_index, t_entry, t_exit) for each visited voxel.
    """
    # 1. Initialize step directions
    step = []
    for i in range(3):
        if ray_direction[i] > 0:
            step.append(1)
        elif ray_direction[i] < 0:
            step.append(-1)
        else:
            step.append(0)
            
    # 2. Initialize current voxel index from origin
    current_voxel = []
    for i in range(3):
        val = (ray_origin[i] - grid_min[i]) / voxel_size
        # Correct floor for negative numbers
        current_voxel.append(int(val) if val >= 0 else int(val) - (1 if val != int(val) else 0))
        
    # 3. Initialize t_max and t_delta
    t_max = []
    t_delta = []
    
    for i in range(3):
        if ray_direction[i] == 0:
            t_max.append(float('inf'))
            t_delta.append(0.0)
        else:
            # Distance to next boundary in direction of travel
            boundary_coord = (current_voxel[i] + step[i]) * voxel_size + grid_min[i]
            t_max.append((boundary_coord - ray_origin[i]) / ray_direction[i])
            # Distance to traverse one voxel
            t_delta.append(voxel_size / abs(ray_direction[i]))
            
    # Handle outside-in rays: step backwards until t_max >= 0 for all axes
    while any(t < 0 for t in t_max):
        min_idx = t_max.index(min(t for t in t_max if t != float('inf')))
        current_voxel[min_idx] += step[min_idx]
        t_max[min_idx] += t_delta[min_idx]
        
    # Clamp to grid bounds to handle rays that miss the grid entirely
    for i in range(3):
        current_voxel[i] = max(grid_min[i], min(grid_max[i], current_voxel[i]))
        
    # Check if ray actually intersects the grid after clamping
    if not (grid_min[0] <= current_voxel[0] <= grid_max[0] and
            grid_min[1] <= current_voxel[1] <= grid_max[1] and
            grid_min[2] <= current_voxel[2] <= grid_max[2]):
        return
        
    t_entry = 0.0
    
    # 4. Traversal Loop
    while (grid_min[0] <= current_voxel[0] <= grid_max[0] and
           grid_min[1] <= current_voxel[1] <= grid_max[1] and
           grid_min[2] <= current_voxel[2] <= grid_max[2]):
        
        # Find axis with minimum t_max
        min_idx = 0
        min_val = t_max[0]
        for i in range(1, 3):
            if t_max[i] < min_val:
                min_val = t_max[i]
                min_idx = i
                
        t_exit = min_val
        
        # Yield current voxel and interval
        yield current_voxel, t_entry, t_exit
        
        # Advance in the chosen axis
        current_voxel[min_idx] += step[min_idx]
        t_max[min_idx] += t_delta[min_idx]
        t_entry = t_exit
```

## Subtopics

### [DDA](2323-dda.md)
The Digital Differential Analyzer (DDA) is a grid traversal algorithm used in volume rendering and ray tracing to efficiently determine the sequence of voxels or grid cells intersected by a ray. It sets itself apart from its siblings by using incremental arithmetic to step through adjacent grid cells along the ray direction, often eliminating branching paths to optimize for GPU execution.

### [Exact Grid Traversal](3218-exact-grid-traversal.md)
Exact Grid Traversal captures all discrete grid points a projection line passes through, primarily used in algebraic image reconstruction. It differs from Cartesian DDA methods by employing a Uniformly Sampled Cylindrical Grid (USCG) structure composed of cylindrical, radial, and axial planes. This approach speeds up line coefficient calculation by avoiding intersection point calculations for radial planes, leveraging the symmetry of the cylindrical geometry.

### [Wide DDA Cell Traversal](5122-wide-dda-cell-traversal.md)
Wide DDA Cell Traversal is an algorithm for traversing a fixed 4x4x4 grid of "wide cells" within an Axis-Aligned Bounding Box (AABB) using a Digital Differential Analyzer (DDA) approach. It generates bounding boxes and t-intervals for each cell to optimize octree traversal by visiting occupied child cells in ray order.

### [Two-Step Discrete Ray Tracing](5204-two-step-discrete-ray-tracing.md)
Two-Step Discrete Ray Tracing is a ray traversal optimization for huge voxel spaces that replaces a single deep octree traversal with a two-level hierarchy of coarser and finer grids. It solves the performance penalty of traversing empty space at high resolution by first stepping through a coarse grid, then transitioning ray parameters into a finer sub-grid only when an occupied coarse voxel is hit. It differs from single-step discrete ray-tracing by using an octree to represent the scene at several resolutions, bypassing memory limits and optimizing traversal time.

### [Voxel Occupancy Mask](5242-voxel-occupancy-mask.md)
Voxel Occupancy Mask is an optimization for brick-level ray traversal that replaces per-brick occupancy flags with a 64-bit bitmask representing the occupancy of every voxel within a small brick. This allows the renderer to skip empty voxels inside an occupied brick without performing additional texture lookups for occupancy data. It differs from the parent [Digital Differential Analyzer (DDA) Traversal](3061-digital-differential-analyzer-dda-traversal.md) by introducing a finer-grained brick structure (4×4×4) and explicit bit-level occupancy checks.

### [Zero-Crossing DDA Traversal](5474-zero-crossing-dda-traversal.md)
Zero-Crossing DDA Traversal performs empty-space ray-marching at all levels of a hierarchical grid using a Hierarchical Digital Differential Analyzer (HDDA) to detect the first voxel where a scalar field changes sign relative to the entry voxel's value. It solves the problem of efficiently skipping empty or uniform regions by combining coarse hierarchical traversal with narrow-band voxel-level detection. Unlike standard DDA methods that visit every voxel, this method returns immediately upon detecting a sign change, making it suitable for isosurface extraction or narrow-band volume rendering. It builds on [Digital Differential Analyzer (DDA) Traversal](3061-digital-differential-analyzer-dda-traversal.md) and differs from [DDA](2323-dda.md), [Two-Step Discrete Ray Tracing](5204-two-step-discrete-ray-tracing.md), [Voxel Occupancy Mask](5242-voxel-occupancy-mask.md), [Parallel 3D-DDA](6247-parallel-3d-dda.md), and [Nearest Neighbor Ray Traversal](8321-nearest-neighbor-ray-traversal.md) by halting traversal at the first sign change rather than sampling all active voxels.

### [Nearest Neighbor Ray Traversal](8321-nearest-neighbor-ray-traversal.md)
Nearest Neighbor Ray Traversal is a volume rendering method that samples data values at the center of each voxel immediately upon entry, requiring zero interpolation. It prioritizes maximum speed over sampling uniformity, making it the fastest but least accurate traversal approach.

### [Hardware/Implementation Optimization](10943-hardware-implementation-optimization.md)
This family encompasses micro-architectural and algorithmic optimizations applied to Digital Differential Analyzer (DDA) ray traversal to maximize throughput on modern GPU hardware [G]. It addresses performance bottlenecks such as low shader occupancy, register spilling, memory latency, and branch divergence inherent in naive ray marching implementations [G]. Unlike high-level traversal strategies (e.g., [Two-Step Discrete Ray Tracing](5204-two-step-discrete-ray-tracing.md)), these methods focus on the efficient execution of the core DDA loop, leveraging SIMD parallelism, shared memory caching, and instruction-level simplifications to reduce overhead per voxel visit [G].

### [Ray Casting via Grid Line Intersection](15934-ray-casting-via-grid-line-intersection.md)
This method is a 2D grid-based raycasting algorithm that traces a ray from a player position through a grid of blocks to find the first wall intersection. It distinguishes itself by explicitly calculating vertical and horizontal grid crossings separately, selecting the closest hit between the two traces, and applying a fish-eye correction to the distance for rendering.

### Grid Traversal Setup (CUDA)
A CUDA device function that initializes the parameters for stepping through a voxel grid along a ray [S5, unofficial]. This typically involves pre-computing `step`, `t_delta`, and `t_max` arrays on the GPU to minimize per-voxel computation during the traversal loop [S1].

### Surface Normal Calculation via Branchless Comparison
A method to determine the surface normal of a voxel hit by a ray by comparing the accumulated distances to the x and y planes, using branchless programming techniques [S6, unofficial]. It creates a comparison vector where each component is 1.0 if the ray hit that plane first (smaller `total_t`), and 0.0 otherwise [S6, unofficial]. The normal components are then calculated by multiplying the comparison vector components by the negative sign of the ray direction [S6, unofficial].

### SplineSplat
A 3D ray-tracing algorithm that computes tomographic projections of a volume represented by a linear combination of shifted B-splines [S7]. It extends DDA to handle overlapping, compactly supported basis functions by using a neural network to compute basis contributions, avoiding the need for closed-form analytical expressions [S7].

### Direct Volume Rendering on Deformed Grids
For each ray originating at the eye, the first cell hit is identified using an item buffer technique (encoding (i,j,k) indices into RGB values) [S8, unofficial]. Subsequent cells are found by finding the nearest intersection among the five remaining walls of the current cell [S8, unofficial]. The next cell entered is the one sharing the hit wall [S8, unofficial]. Explicit checks are required for grid boundaries and potential re-entry [S8, unofficial]. Grid dimensions must be less than 255 elements per axis for unique RGB encoding [S8, unofficial]. If the viewpoint is close, interior cell walls may be visible, requiring all cell walls to be drawn rather than just the outer shell [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels traversed by the ray [G].
*   **Memory Complexity:** $O(1)$ auxiliary space per ray [G].
*   **Performance:** Not given in the sources.
*   **Strengths:** Deterministic, branch-minimal (especially on GPUs), simple to implement, and robust for uniform grids [S4, unofficial][S5, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to Use:** Uniform voxel grids, real-time rendering, GPU implementations where branch divergence is costly [S4, unofficial][S5, unofficial].
*   **When Not to Use:** Sparse grids where most space is empty (use [Hierarchical Grid Traversal](2560-hierarchical-grid-traversal.md) or [Woodcock Tracking](986-woodcock-tracking-with-macrocell-majorant.md)), or non-uniform grids [S4, unofficial].

## Background
The Digital Differential Analyzer (DDA) algorithm for ray traversal was popularized in computer graphics by Amanatides and Woo in their 1987 paper "A Fast Voxel Traversal Algorithm for Ray Tracing" [S2, unofficial]. It has since become a standard technique in volume rendering, medical imaging, and real-time graphics [S4, unofficial][S5, unofficial]. Variants of the algorithm are used in various libraries and frameworks, including OpenVDB [S3, unofficial] and CUDA-based ray tracers [S1].

## Sources
[S1] Ray Model and Voxelization | ai4ce/Occ4cast | DeepWiki, https://deepwiki.com/ai4ce/Occ4cast/3.2-ray-model-and-voxelization, fetched 2026-10-25
[S2] T03 — Fixture worlds, rays, and integer brushes, https://github.com/deranjer/spall/pull/4, fetched 2026-10-25 (unofficial)
[S3] GitHub - openvdbdev/openvdb, https://github.com/openvdbdev/openvdb, fetched 2026-10-27 (unofficial)
[S4] ZephirFXEC/HNanoSolver, https://github.com/ZephirFXEC/HNanoSolver, fetched 2026-10-27 (unofficial)
[S5] nerfstudio-project/nerfacc, https://github.com/nerfstudio-project/nerfacc, fetched 2026-10-26 (unofficial)
[S6] versal algorithm for ray tracing Hur man gör en hierarkisk ..., https://kth.diva-portal.org/smash/get/diva2:2069409/FULLTEXT01.pdf, fetched 2026-10-25 (unofficial)
[S7] SplineSplat: 3D Ray Tracing for Higher-Quality Tomography, https://ieeexplore.ieee.org/abstract/document/11516068/, fetched 2026-10-25
[S8] [PDF] Volume Rendering for Computational Fluid Dynamics: Initial Results, https://www.nas.nasa.gov/assets/nas/pdf/techreports/1991/rnr-91-026.pdf, fetched 2026-10-26 (unofficial)
