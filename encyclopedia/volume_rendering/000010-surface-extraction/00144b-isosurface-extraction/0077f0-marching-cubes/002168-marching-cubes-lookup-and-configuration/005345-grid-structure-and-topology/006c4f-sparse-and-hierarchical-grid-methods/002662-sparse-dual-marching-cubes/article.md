# Sparse Dual Marching Cubes

Also called: Sparse Dual Marching Cubes from Points

## Overview
Sparse Dual Marching Cubes extracts an iso-surface mesh from sparse voxel Signed Distance Fields (SDFs) or scalar grids, generating a quad-based mesh rather than a triangle mesh [S1, unofficial]. It differs from standard Marching Cubes by placing vertices at voxel centers (dual vertices) and connecting them across shared edges where the isosurface crosses, resulting in a topology that respects the dual grid structure [S1, unofficial]. It builds on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) [G].

## How it works
**Inputs:**
1. `coords`: Integer tensor of shape $[N, 3]$ with $(x, y, z)$ coordinates of active voxels [S1, unofficial].
2. `corners`: Float tensor of shape $[N, 8]$ with scalar values at the 8 corners of each voxel [S1, unofficial].
3. `iso`: Float value representing the iso-level threshold [S1, unofficial].
*Alternative Input:* `sparse_dual_marching_cubes_from_points` accepts `point_values` (shape $[N]$ or $[N, 1]$) and `default_value` (scalar, typically 1.0) to gather corner values on the fly [S1, unofficial].

**Outputs:**
1. `verts`: Float tensor of shape $[V, 3]$ with dual vertex positions [S1, unofficial].
2. `quads`: Integer tensor of shape $[Q, 4]$ with quad indices [S1, unofficial].

**Data Structures:**
* `V3f`: Struct with fields `x`, `y`, `z` (float) representing vertex positions [S1, unofficial].
* `Quad`: Struct with fields `v0`, `v1`, `v2`, `v3` (int) representing a quadrilateral face [S1, unofficial].

**Algorithm Steps:**
1. **Input Validation:** Ensure inputs are contiguous CUDA tensors. Cast `coords` to `int32` and scalar values to `float32` [S1, unofficial].
2. **Corner Gathering:** If using `point_values`, construct the `corners` tensor for each voxel. For a voxel at `c`, the 8 corners are at `c + (dx, dy, dz)` for `dx, dy, dz \in \{0, 1\}`. Look up scalar values in the sparse map; assign `default_value` (1.0) if a corner is missing [S1, unofficial].
3. **Case Index:** For each voxel $i$, compute bit $b_j = 1$ if $v_j < \text{iso}$ else $0$. Compute the marching cubes case index $C_i = \sum_{j=0}^{7} b_j 2^j$ [S1, unofficial].
4. **Dual Vertex Generation:** Place a vertex at each active voxel center: $\mathbf{p}_i = \text{coords}[i] + (0.5, 0.5, 0.5)$ [S1, unofficial].
5. **Quad Formation:** Identify edges where the isosurface crosses (endpoints have different signs relative to `iso`). For each crossing edge, collect the dual vertices of all active voxels sharing that edge. Sort these vertices angularly around the edge direction to form a planar quad [G]. Add the quad to the output [S1, unofficial].
6. **Index Mapping:** Map generated vertices to output arrays and return [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sparse_dual_marching_cubes(coords, corners, iso):
    """
    Performs sparse dual marching cubes.
    
    Args:
        coords: List/tensor of [N, 3] integer voxel coordinates.
        corners: List/tensor of [N, 8] float corner values.
        iso: Float, iso-level threshold.
        
    Returns:
        verts: List of [V, 3] float dual vertex positions.
        quads: List of [Q, 4] int quad indices.
    """
    N = len(coords)
    verts = []
    for i in range(N):
        c = coords[i]
        verts.append([c[0] + 0.5, c[1] + 0.5, c[2] + 0.5])

    # Standard MC edge table: 12 edges, each defined by 2 corner indices (0-7)
    # Corner order: 0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0), 4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1)
    EDGES = [
        (0,1), (1,2), (2,3), (3,0),
        (4,5), (5,6), (6,7), (7,4),
        (0,4), (1,5), (2,6), (3,7)
    ]
    # Edge directions (dx, dy, dz) for angular sorting
    EDGE_DIRS = [
        (1,0,0), (0,1,0), (-1,0,0), (0,-1,0),
        (1,0,0), (0,1,0), (-1,0,0), (0,-1,0),
        (0,0,1), (0,0,1), (0,0,1), (0,0,1)
    ]

    edge_to_voxels = {}
    for i in range(N):
        case = 0
        for j in range(8):
            if corners[i][j] < iso:
                case |= (1 << j)
        if case == 0 or case == 255:
            continue

        for e_idx in range(12):
            c1, c2 = EDGES[e_idx]
            if (corners[i][c1] < iso) != (corners[i][c2] < iso):
                # Determine edge key (min corner + direction)
                min_c = tuple(min(coords[i][k] + ((c1 >> k) & 1), coords[i][k] + ((c2 >> k) & 1)) for k in range(3))
                dir_c = EDGE_DIRS[e_idx]
                edge_key = (min_c[0], min_c[1], min_c[2], dir_c[0], dir_c[1], dir_c[2])
                
                if edge_key not in edge_to_voxels:
                    edge_to_voxels[edge_key] = []
                edge_to_voxels[edge_key].append(i)

    quads = []
    for edge_key, voxel_indices in edge_to_voxels.items():
        if len(voxel_indices) < 4:
            continue
        dir_c = edge_key[3:]
        # Angular sort around dir_c
        ref = [1, 0, 0] if dir_c[0] == 0 else [0, 1, 0]
        right = [dir_c[1]*ref[2] - dir_c[2]*ref[1], dir_c[2]*ref[0] - dir_c[0]*ref[2], dir_c[0]*ref[1] - dir_c[1]*ref[0]]
        up = [right[1]*dir_c[2] - right[2]*dir_c[1], right[2]*dir_c[0] - right[0]*dir_c[2], right[0]*dir_c[1] - right[1]*dir_c[0]]
        
        def angle(v_idx):
            p = verts[v_idx]
            c = verts[voxel_indices[0]]
            v = [p[k] - c[k] for k in range(3)]
            return (v[0]*right[0] + v[1]*right[1] + v[2]*right[2], v[0]*up[0] + v[1]*up[1] + v[2]*up[2])

        sorted_indices = sorted(voxel_indices, key=angle)
        quads.append(sorted_indices[:4])
    return verts, quads
```

**Edge Cases and Pitfalls:**
* **Missing Corners:** When using `sparse_dual_marching_cubes_from_points`, missing corner values must be handled with a `default_value` (default 1.0) to avoid artifacts [S1, unofficial].
* **Topology Consistency:** In sparse grids, ensuring consistent mesh topology across shared edges requires careful handling of neighbor lookups and angular sorting [G].
* **Precision:** Floating point comparisons for `v < iso` should be consistent across all voxels [G].

## Subtopics

### Dual Marching Cuboids
[Link](11163-dual-marching-cuboids.md)

### Hypertree Grid Isocontouring
[Link](18933-hypertree-grid-isocontouring.md)

### Transvoxel (Transition Cell)
[Link](20442-transvoxel-transition-cell.md)

## Operating characteristics
* **Time Complexity:** Linear with respect to the number of active voxels $N$, $O(N)$ [G].
* **Memory Complexity:** $O(N)$ for storing voxel data and $O(V)$ for output vertices, where $V \approx N$ [G].
* **Performance:** Implemented in CUDA for high performance on GPU [S1, unofficial].
* **Strengths:** Generates quad meshes which can be more efficient for rendering and subdivision. Works directly with sparse data without dense grid allocation [S1, unofficial].
* **Limitations:** Quad topology can be complex to handle in some rendering pipelines compared to triangles. Requires careful handling of sparse neighbor lookups [G].
* **When to use:** When quad meshes are desired and the input data is sparse. Ideal for sparse SDF representations [S1, unofficial].
* **When not to use:** When triangle meshes are strictly required (use standard Sparse Marching Cubes). When the grid is dense (use regular Dual Marching Cubes or other methods) [G].

## Background
Sparse Dual Marching Cubes is part of the `spcumc` library, an unofficial implementation by Hwan Huh [S1, unofficial]. It extends the classic Dual Marching Cubes algorithm to sparse voxel grids, allowing for efficient surface extraction from large, sparse datasets without allocating memory for the entire grid volume. The method leverages CUDA for parallel processing [S1, unofficial].

## Sources
[S1] hwanhuh/spcumc, https://github.com/hwanhuh/spcumc, fetched 2026-10-27 (unofficial)
