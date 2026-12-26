# Octree Traversal

Also called: Hierarchical Octree Traversal, Octree Space Subdivision, Octree Spatial Partitioning

## Overview
Octree Traversal is a hierarchical spatial partitioning method that accelerates ray intersection tests in volumetric rendering by recursively subdividing 3D space into eight equal blocks, skipping empty regions to reduce sampling cost [S2, unofficial][S3][S7, unofficial]. It solves the problem of inefficiently traversing large, sparse volumetric datasets where most voxels do not contribute to the final image [S2, unofficial][S3]. It is distinguished from fixed-resolution grids by its dynamic, depth-adaptive tree structure that stores only non-empty octants, enabling efficient empty space skipping [S2, unofficial][S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray defined by origin $\mathbf{o}$ and direction $\mathbf{d}$; an octree root node representing the bounding volume of the dataset [S8].
*   **Output:** A sorted list of leaf nodes (voxels or bricks) intersected by the ray [S2, unofficial].

**Data Structures:**
The octree is a hierarchical indexing mechanism where each parent node contains either 0 or 8 children [S6, S7, unofficial].
*   **Node Layout:** Each node represents an Axis-Aligned Bounding Box (AABB) that is exactly half the size of its parent in each dimension [S3].
*   **Children:** The 8 children achieve a $2 \times 2 \times 2$ regular subdivision of the parent node [S6, S7, unofficial].
*   **Leaf Types:** Leaves may be scalar values, cap nodes (containing voxel data), or interior nodes with pointers to children [S8].
*   **Storage:** On GPUs, the tree is often stored as a partially resident working set, acting as a hierarchical page table [S1].

**Algorithm Steps:**
1.  **Initialization:** Start at the octree root. Initialize ray parameters $t_{enter}$ and $t_{exit}$ [S8].
2.  **Intersection Test:** Test if the ray intersects the current node's AABB. If not, terminate traversal for this branch [S2, unofficial].
3.  **Mid-Plane Calculation:** For an interior node, compute the ray intersection with the X, Y, and Z mid-planes of the node: $t_{midX}, t_{midY}, t_{midZ}$ [S8].
4.  **Ordering:** Sort the mid-plane intersection values to determine the traversal order of the child octants. A ray intersects at most 4 octants in a single step [S8].
5.  **Child Selection:** Use bitwise NAND on the signs of the ray's position relative to the node center to determine the 0–7 octant index [S8].
6.  **Recursion/Iteration:** March the ray through the octants in the determined order [S8]. If a child octant is non-empty, recurse (or push to stack) [S2, unofficial][S8]. If a child is empty or the node is a leaf, process the data (e.g., sample volume) [S2, unofficial].
7.  **Termination:** Stop when the ray encounters an empty block or reaches the minimum voxel size [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_octree(ray_o, ray_d, node, t_enter, t_exit):
    # 1. Check intersection with current node AABB
    if not ray_intersects_aabb(ray_o, ray_d, node.aabb_min, node.aabb_max, t_enter, t_exit):
        return []
    
    # 2. If leaf node, return it
    if node.is_leaf:
        return [node]
    
    # 3. Compute mid-plane intersections
    center = node.aabb_center
    # Handle zero direction components safely [G]
    t_mid_x = float('inf') if ray_d.x == 0 else (center.x - ray_o.x) / ray_d.x
    t_mid_y = float('inf') if ray_d.y == 0 else (center.y - ray_o.y) / ray_d.y
    t_mid_z = float('inf') if ray_d.z == 0 else (center.z - ray_o.z) / ray_d.z
    
    # 4. Sort mid-planes to determine octant order
    mids = sorted([(t_mid_x, 0), (t_mid_y, 1), (t_mid_z, 2)], key=lambda x: x[0])
    
    results = []
    # 5. Determine starting child index using bitwise NAND on signs relative to center [S8]
    sign_x = 1 if ray_o.x > center.x else 0
    sign_y = 1 if ray_o.y > center.y else 0
    sign_z = 1 if ray_o.z > center.z else 0
    child_idx = ~(sign_x | (sign_y << 1) | (sign_z << 2)) & 7
    
    # 6. March through octants in determined order
    for i in range(3):
        axis = mids[i][1]
        # [G] Guard against zero direction to avoid visiting empty octants
        if ray_d[axis] != 0:
            if axis == 0: child_idx ^= 4
            elif axis == 1: child_idx ^= 2
            else: child_idx ^= 1
            
        child = node.children[child_idx]
        if child is None:
            continue
            
        # Update ray bounds for the child
        t_child_enter = max(t_enter, mids[i][0])
        t_child_exit = min(t_exit, mids[i+1][0] if i < 2 else t_exit)
        
        if t_child_enter < t_child_exit:
            results.extend(traverse_octree(ray_o, ray_d, child, t_child_enter, t_child_exit))
            
    return results

def ray_intersects_aabb(ray_o, ray_d, aabb_min, aabb_max, t_enter, t_exit):
    t_min = float('-inf')
    t_max = float('inf')
    for i in range(3):
        if ray_d[i] == 0:
            if ray_o[i] < aabb_min[i] or ray_o[i] > aabb_max[i]:
                return False
        else:
            t1 = (aabb_min[i] - ray_o[i]) / ray_d[i]
            t2 = (aabb_max[i] - ray_o[i]) / ray_d[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    return t_max >= t_enter and t_min <= t_exit
```

**Parameters:**
*   **Subdivision Criteria:** Maximum depth, upper limit for data entries per octant, minimum octant size, or custom conditions [S3].
*   **Tree Depth:** Sparse octrees are best for volumetric terrain as game scenes are rarely fully populated [S3]. Complete octrees of depth $D=10$ consume ~9.14 GiB [S3].

**Edge Cases and Pitfalls:**
*   **GPU Implementation:** Octrees are difficult to implement on GPUs because recursive algorithms are not allowed; a manual stack must be implemented [S2, unofficial].
*   **Unbalanced Trees:** If the tree is unbalanced, traversal time can degrade to $O(n)$ [S4].
*   **Irregular Geometry:** For meshes and unstructured volumes, octrees conform poorly, leading to expensive traversal strategies compared to hierarchical grids [S9, unofficial].
*   **Node Types:** Separate traversal routines are required for interior nodes, scalar leaves, and cap nodes [S8].

## Subtopics

### [Octree-based Volume Rendering](1131-octree-based-volume-rendering.md)
Accelerates visualization by skipping invisible voxels using a one-to-one mapping of bricks to octree nodes, often relying on rasterization of sliced cuboids.

### [Octree Child Index Computation](1807-octree-child-index-computation.md)
Determines the 0–7 octant offset of a child node relative to its parent using precomputed depth masks, avoiding expensive bit shifts.

### [Octree Neighbor Finding](1821-octree-neighbor-finding.md)
Locates adjacent leaf nodes in six cardinal directions by finding the nearest shared ancestor, enabling traversal between non-contiguous nodes.

### [Residency Octree Traversal](3073-residency-octree-traversal.md)
Integrates residency metadata into traversal to decide whether to skip a node, use aggregate values, or request specific voxel data from a server cache.

### [PND3D Octree Rendering](3433-pnd3d-octree-rendering.md)
Splits the screen into tiles based on vanishing points, rendering each tile as an independent job from the octree root to facilitate multithreading and occlusion culling.

### [GigaVoxels Ray Traversal and Rendering](4144-gigavoxels-ray-traversal-and-rendering.md)
Uses an octree for brick-level data management and adaptive LOD selection via cone tracing, skipping empty space and mimicking quadrilinear interpolation.

### [Sparse Voxel Grid Raycasting with Occupancy Grid](4152-sparse-voxel-grid-raycasting-with-occupancy-grid.md)
Uses a hierarchical sparse voxel grid (e.g., VDB) to skip empty space, reducing texture reads by replacing dense lookups with hierarchical occupancy checks.

### [N3-Tree](5193-n3-tree.md)
A GPU-friendly sparse pointer octree where every internal node has exactly $N^3$ children (typically 8), simplifying memory layout and reducing indirections.

### [HashDAG Ray Traversal](6745-hashdag-ray-traversal.md)
Traverses a HashDAG structure to find the ray path, storing the sequence of child indices for use in shadow tracing.

### [Ray-Node Intersection Logic](22847-ray-node-intersection-logic.md)
Low-level logic for determining ray-node intersection and the first child octant entered using parametric $t$-value calculations and stack-based backtracking [G].

### [Stack-based traversal](23146-stack-based-traversal.md)
Replaces recursive calls with an explicit stack to manage traversal state, preventing stack overflow and satisfying GPU hardware constraints.

### Flat Octree with Frozen Parent Parameters
An octree structure storing both current leaves and coarser internal nodes using flat `(octpath, octlevel)` indexing [S10, unofficial]. When a voxel subdivides, its trained parameters are frozen and retained as the parent node, while its eight children become trainable leaves [S10, unofficial]. The parent is not trained further, serving as a valid approximation at the coarser resolution while training continues on the children [S10, unofficial].

## Operating characteristics
*   **Time Complexity:** Theoretically optimal for regularly spaced geometry with fewest traversal steps, assuming uniform containment and no overlap [S9, unofficial]. Average case is $O(\log n)$ for balanced trees, but degrades to $O(n)$ for unbalanced trees [S4].
*   **Memory Complexity:** Sparse octrees save memory by storing only non-empty octants [S3]. Complete octrees of depth $D=10$ require ~9.14 GiB [S3].
*   **Performance:** Significantly faster than dense voxel grids for sparse data due to empty space skipping [S2, unofficial][S7, unofficial].
*   **Strengths:** Efficient empty space skipping; hierarchical indexing allows adaptive resolution; theoretically optimal for regular grids [S9, unofficial].
*   **Limitations:** Difficult to implement on GPUs due to recursion requirements (needs manual stack) [S2, unofficial]; poor fit for irregular geometry/meshes compared to hierarchical grids [S9, unofficial]; unbalanced trees lead to performance degradation [S4].
*   **When to Use:** Volumetric terrain rendering, sparse voxel datasets, scenes with large empty regions [S3].
*   **When Not to Use:** Dense, fully populated volumes (complete octrees are too large); irregular geometry where hierarchical grids perform better [S9, unofficial].

## Background
*   **Origin:** The concept of using trees for address translation and traversal was introduced in early multiresolution volume renderers [S1]. Amanatides and Woo [AW87] introduced the first fast regular grid traversal algorithm [S1]. The original Glassner implementation [32] proposed top-down point location testing [S9, unofficial]. Samet [105] modified this with neighbor-finding for speedups [S9, unofficial]. Sung [120] proposed a DDA traversal, and Gargantini and Atkinson [29] implemented a kd-tree-like traversal with ordered midplane intersections [S9, unofficial].
*   **History:** Stackless methods like kd-restart [FS05] gained attention for GPU suitability [S1]. Gobbetti et al. [GMG08] used rope trees for neighbor information, and Crassin et al. [CN09, CNLE09] used N3 trees for GPU traversal [S1].
*   **Usage:** Used in volumetric rendering applications to perform empty space skipping [S7, unofficial].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] Volume Raycasting mit OpenCL, https://arxiv.org/abs/1609.01317v1, fetched 2026-10-26 (unofficial)
[S3] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S4] A Comparative Study about Data Structures Used for Efficient Management of Voxelised Full-Waveform Airborne LiDAR Data during 3D Polygonal Model Creation, https://doi.org/10.3390/rs13040559, fetched 2026-10-26
[S5] ray casting, https://grokipedia.com/page/Ray_casting, fetched 2026-10-26
[S6] Volume Ray Casting Techniques and Applications using ..., https://halogenica.net/bin/graphics/volume-rendering-using-gpgpu/Thesis.pdf, fetched 2026-10-27 (unofficial)
[S7] Volume ray casting techniques and applications using general purpose computations on graphics processing units, https://repository.rit.edu/cgi/viewcontent.cgi?article=6466&context=theses, fetched 2026-10-28 (unofficial)
[S8] PDF Interactive Isosurface Ray Tracing of Large Octree Volumes, https://pdfs.semanticscholar.org/aef9/6e0dd17920d0c70cbf0dd43f494cab1c0bcc.pdf, fetched 2026-10-28
[S9] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S10] SpaRV: Sparse Radiance Voxels for Scalable Geometrically Consistent LiDAR-Visual Mapping and Rendering, https://doi.org/10.48550/arxiv.2610.25665, fetched 2026-10-26 (unofficial)
