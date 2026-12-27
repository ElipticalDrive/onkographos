# Hierarchical Grid Organization with Macrocells

Also called: Macrocell Hierarchy, Two-level Macrocell Grid, Cazals, Drettakis, and Puech approach, Hierarchy of Uniform Grids (HUG)

## Overview
Hierarchical Grid Organization with Macrocells (HUG) is a spatial subdivision method for ray-tracing complex scenes that handles large variance in object sizes by grouping primitives by size and location, then building a hierarchy of uniform grids [S1, unofficial][S3, S4]. Unlike top-down adaptive methods (e.g., Recursive Grid) that subdivide empty space, HUG uses a bottom-up construction starting with objects and grouping them to build the hierarchy [S3]. It avoids the inefficiency of a single cell size when object sizes vary widely, which causes standard uniform grids to fail [S2, unofficial].

## How it works
**Inputs:** A set of primitives (e.g., triangles or particles) with bounding volumes and scalar properties; a scene bounding box [S1, unofficial][S3, S4].
**Outputs:** A hierarchical grid structure where primitives are stored at the finest level, organized into macrocells [S4].

**Data Structures:**
1.  **Primitive Data:** Stored in two consecutive 16-byte aligned SIMD registers/variables [S4, S5]:
    *   Register 1: Position $(x, y, z)$ and radius $r$ [S4, S5].
    *   Register 2: Up to four scalar properties $(v_0, v_1, v_2, v_3)$ [S4, S5].
2.  **Grid Cells:** Contain lists of primitives [S1, unofficial][S3].
3.  **Macrocells:** Each macrocell corresponds to an $M \times M \times M$ block of cells in the underlying grid [S4, S5].
    *   Stores minimum and maximum values of each parameter across all contained particles for run-time parameter range culling, rather than a simple Boolean empty/non-empty flag [S5].
4.  **Hierarchy:** A two-level hierarchy is typical: one level of macrocells imposed on top of the actual grid [S4, S5].

**Parameters:**
*   $\lambda$: A multiplier such that the number of cells is a multiple of the total number of particles $N$ [S4, S5].
*   $N$: Total number of particles/primitives [S4, S5].
*   $V$: Volume of the grid [S4, S5].
*   $d_x, d_y, d_z$: Diagonals of the grid in each dimension [S4, S5].
*   Number of groups: Typically 3 (large, middle, small) [S1, unofficial].
*   Delta-connectivity: Required parameter for clustering criteria [S1, unofficial].

**Steps:**
1.  **Size Filtering:** Compute a histogram of object sizes (e.g., diameter). Gather objects into subsets of similar size [S1, unofficial][S3]. Split objects into groups (e.g., large, middle-size, small) [S1, unofficial].
2.  **Clustering:** For each group of objects of similar size, group neighbors into clusters based on distance [S1, unofficial][S3]. The clustering uses delta-connectivity [S1, unofficial].
3.  **Grid Construction:**
    *   Construct an initial global grid for the large-size group objects [S1, unofficial].
    *   For clusters with a large enough number of objects, construct a grid [S1, unofficial].
    *   Grid resolution $(N_x, N_y, N_z)$ is determined to ensure cubically shaped cells minimize surface area with respect to volume [S4]:
        $$N_x = d_x \sqrt{\frac{\lambda N}{V}}, \quad N_y = d_y \sqrt{\frac{\lambda N}{V}}, \quad N_z = d_z \sqrt{\frac{\lambda N}{V}}$$
        where $N_x, N_y, N_z$ are grid resolutions, $d$ is the diagonal of the grid, $V$ is the volume, $N$ is the total number of particles, and $\lambda$ is a multiple such that the number of cells is a multiple of $N$ [S4, S5].
    *   Insert particle data directly into the appropriate grid cells based on the calculated resolution [S4].
4.  **Hierarchy Assembly:** Insert the constructed grids into the global grid recursively, so smaller grids are contained in bigger ones [S1, unofficial]. This forms a hierarchy of uniform grids [S3].
5.  **Traversal:** Ray traversal requires mailboxes where grids are taken as objects [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def build_hug_hierarchy(primitives, scene_bbox, num_groups=3, delta_connectivity=1.0, lambda_mult=1.0):
    # Step 1: Size Filtering
    # Compute histogram of object sizes (e.g., bounding box diagonal)
    # Split objects into groups (e.g., large, middle, small)
    # [G] Exact binning thresholds not provided in sources
    groups = [[] for _ in range(num_groups)]
    for p in primitives:
        size = math.sqrt((p.max_x - p.min_x)**2 + (p.max_y - p.min_y)**2 + (p.max_z - p.min_z)**2)
        groups[0].append(p)

    # Step 2: Clustering
    # For middle and small groups, group neighbors into clusters based on distance
    # Uses delta-connectivity parameter
    # [G] Exact clustering algorithm (e.g., distance thresholding) not provided in sources
    middle_clusters = []
    small_clusters = []

    # Step 3: Grid Construction
    N = len(primitives)
    V = (scene_bbox.max_x - scene_bbox.min_x) * (scene_bbox.max_y - scene_bbox.min_y) * (scene_bbox.max_z - scene_bbox.min_z)
    d_x = scene_bbox.max_x - scene_bbox.min_x
    d_y = scene_bbox.max_y - scene_bbox.min_y
    d_z = scene_bbox.max_z - scene_bbox.min_z

    # Resolution formula from [S4, S5]
    Nx = int(round(d_x * math.sqrt((lambda_mult * N) / V)))
    Ny = int(round(d_y * math.sqrt((lambda_mult * N) / V)))
    Nz = int(round(d_z * math.sqrt((lambda_mult * N) / V)))

    # Construct global grid for large objects
    global_grid = [[[] for _ in range(Nz)] for _ in range(Ny)]
    for p in groups[0]:
        cx = int((p.center_x - scene_bbox.min_x) / (scene_bbox.max_x - scene_bbox.min_x) * Nx)
        cy = int((p.center_y - scene_bbox.min_y) / (scene_bbox.max_y - scene_bbox.min_y) * Ny)
        cz = int((p.center_z - scene_bbox.min_z) / (scene_bbox.max_z - scene_bbox.min_z) * Nz)
        global_grid[cy][cz][cx].append(p)

    # Construct grids for clusters with sufficient objects
    cluster_grids = []
    for cluster in middle_clusters + small_clusters:
        if len(cluster) > 0: # [G] Minimum object threshold not specified in sources
            cluster_bbox = compute_bbox(cluster)
            # [G] Local resolution calculation omitted
            sub_grid = []
            for p in cluster:
                sub_grid.append(p)
            cluster_grids.append(sub_grid)

    # Step 4: Hierarchy Assembly
    # Insert constructed grids into the global grid recursively
    # Smaller grids are contained in bigger ones
    # [G] Recursive insertion mechanism not specified in sources
    for sub_grid in cluster_grids:
        global_grid.insert(sub_grid)

    # Step 5: Macrocell Organization
    # Impose coarser grid level (macrocells) over finest level
    # Each macrocell corresponds to an M x M x M block of cells
    M = 4 # [G] Typical macrocell block size, not specified in sources
    macrocell_grid = []
    for i in range(0, Ny, M):
        for j in range(0, Nz, M):
            macrocell = []
            min_params = [float('inf')] * 4
            max_params = [float('-inf')] * 4
            for p in global_grid.cells_in_block(i, j, M):
                macrocell.append(p)
                for k in range(4):
                    if p.props[k] < min_params[k]: min_params[k] = p.props[k]
                    if p.props[k] > max_params[k]: max_params[k] = p.props[k]
            macrocell.min_max = (min_params, max_params)
            macrocell_grid.append(macrocell)

    return macrocell_grid
```

**Edge Cases and Pitfalls:**
*   The method is not fully automatic; it requires initial parameter settings for the number of groups and delta-connectivity [S1, unofficial].
*   If $N > MAXP$ polygons are coplanar with non-empty common voxel intersection, recursive grids may fail to terminate; HUG suppresses multiple references to items of different sizes to mitigate overlap issues [S3].
*   Write conflicts during parallel grid construction are avoided by ensuring regions corresponding to each bucket are disjoint, eliminating the need for mutexes [S5].

## Subtopics

### Multi-resolution VDB Grids
A configuration for larger scenes using multiple VDB grids at different resolutions, prioritizing finer voxels when multiple voxels are intersected simultaneously [S6, unofficial]. It uses 4 multi-resolution grids prepared for Mip-NeRF 360, each with resolution $128^3$ and voxel size $2^b$ where $b \in [0, 3]$ [S6, unofficial].

### Adaptive Grid
A hierarchical grid method that clusters objects based on distance and surface area, builds a BVH over clusters, constructs grids for cluster leaves, and creates sub-voxel grids for dense voxels [S1, unofficial]. It clusters objects considering candidates' and resulting cluster's surface areas, ensuring the cluster is small compared to the scene bounding box. A BVH is built over clusters, and grids are constructed only for leaves (interior nodes have few children) [S1, unofficial]. Sub-voxel grids are created for voxels with objects greater than a threshold [S1, unofficial]. Ray traversal traverses the BVH [S1, unofficial]. It requires two parameters for merging and a threshold for subvoxel grid construction [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Construction is efficient, showing a satisfactory compromise between memory usage and computational efficiency [S3]. Parallel construction using sort-middle algorithm avoids synchronization [S5].
*   **Memory Complexity:** Memory requirements grow linearly with the size of the scene [S3].
*   **Performance:** HUG shows better performance than recursive grids for scenes with large variance in object sizes (e.g., "gears" scene: HUG 1.04 vs Recursive 5.06 in construction time) [S2, unofficial].
*   **Strengths:** Handles large variance in object sizes; bottom-up construction avoids unnecessary intermediate levels; suppresses multiple references [S3].
*   **Limitations:** Requires parameter tuning (number of groups, delta-connectivity) [S1, unofficial]; mailboxes required for traversal [S1, unofficial].

## Background
The method was proposed by Cazals, Drettakis, and Puech in EG'95 and SCG'97 [S1, unofficial]. It is also known as the Hierarchy of Uniform Grids (HUG) [S1, unofficial][S3]. It was developed to address the limitations of recursive grids and uniform grids when dealing with complex scenes with large variance in object sizes [S2, unofficial][S3]. The approach is bottom-up, contrasting with top-down adaptive methods [S3].

## Sources
[S1] RTNv12n1.txt, https://realtimerendering.com/resources/RTNews/text/RTNv12n1.txt, fetched 2026-10-24 (unofficial)
[S2] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
[S3] Filtering, Clustering and Hierarchy Construction: a New Solution for Ray-Tracing Complex Scenes, https://doi.org/10.1111/1467-8659.1430371, fetched 2026-10-26
[S4] A coherent grid traversal approach to visualizing particle-based simulation data, https://ieeexplore.ieee.org/abstract/document/4293019/, fetched 2026-10-25
[S5] A Coherent Grid Traversal Approach to Visualizing Particle ..., https://www.sci.utah.edu/~thiago/papers/pcgt_revised.pdf, fetched 2026-10-25
[S6] Plug-and-Play Acceleration of Occupancy Grid-based NeRF Rendering using VDB Grid and Hierarchical Ray Traversal, https://doi.org/10.48550/arxiv.2404.10272, fetched 2026-10-24 (unofficial)
