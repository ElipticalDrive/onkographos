# Fast Dual Contouring

Also called: DC Mesh Extraction, Dual Contouring Plugin, Dual Contouring with Finite Difference Gradients, Fast DC

## Overview
Fast Dual Contouring is a surface extraction technique that generates meshes from voxel grids by minimizing a Quadratic Error Function (QEF) to place vertices within intersecting cells, producing sharper edges than Marching Cubes [S1][S2, unofficial]. It distinguishes itself by using a coarse 16-step intersection search and finite difference gradients for normal estimation, prioritizing implementation speed and CPU-based execution over the robustness of full QEF solvers or GPU acceleration [S1][S2, unofficial].

## How it works
**Inputs:** A scalar field (density/SDF) defined on a regular grid, grid dimensions (`voxelGridSize`), and grid offset/size parameters [S1][S2, unofficial].
**Outputs:** A triangle mesh (vertices, normals, indices) [S2, unofficial].

**Data Structures:**
*   **EdgeInfo:** Stores edge intersection data.
    *   `pos`: `vec4` (x, y, z, unused/winding).
    *   `normal`: `vec4` (nx, ny, nz, unused).
    *   *Note:* Sources suggest packing the `winding` boolean into the unused `w` component of `pos` or `normal` [S2, unofficial].
*   **Voxel ID:** 32-bit integer. Bits 0-9: x, Bits 10-19: y, Bits 20-29: z. Supports coordinates 0-1023 [S2, unofficial].
*   **Axis Edge ID:** 32-bit integer. Bits 0-9: x, Bits 10-19: y, Bits 20-29: z, Bits 30-31: axis (0, 1, or 2) [S2, unofficial].
*   **Active Edges Map:** Maps `Axis Edge ID` to `EdgeInfo` [S2, unofficial].
*   **Active Voxels Set:** Set of `Voxel ID`s sharing at least one active edge [S2, unofficial].
*   **Vertex Buffer:** Flat float array, processed 6 floats at a time. Indices 0-2: position, 3-5: normal [S2, unofficial].

**Parameters:**
*   `voxelGridSize`: Dimension of the cubic grid (e.g., 128) [S2, unofficial].
*   `gridOffset`: World space offset of the grid origin [S2, unofficial].
*   `cellSize`: Physical size of a voxel (e.g., 1m) [S2, unofficial].
*   `intersectionSteps`: Number of coarse steps for intersection search (typically 16) [S2, unofficial].
*   `normalStepH`: Step size for finite difference normal calculation (e.g., 0.001) [S2, unofficial].
*   Simplification parameters (`targetPolygonPercent`, `maxSimplifyIterations`, `edgeFraction`, `maxEdgeSize`, `maxError`, `minAngleCosine`) are passed to a post-processing simplifier, though noted as potentially non-functional in some wrappers [S2, unofficial].

**Steps:**
1.  **Iterate Voxels:** Loop through all voxels $(x, y, z)$ from $0$ to `voxelGridSize`-1 [S2, unofficial].
2.  **Iterate Axes:** For each voxel, iterate through 3 axes ($axis \in \{0, 1, 2\}$) [S2, unofficial].
3.  **Sample Endpoints:**
    *   Calculate world position $p$ for the voxel corner:
        $$ p = \text{vec4}(x - \text{gridOffset} + \text{worldX}, y - \text{gridOffset} + \text{worldY}, z - \text{gridOffset} + \text{worldZ}, 1.0) $$
    *   Calculate neighbor position $q$ by adding the axis offset vector:
        $$ q = p + \text{AXIS\_OFFSET}[axis] $$
    *   Sample densities at $p$ and $q$ [S2, unofficial].
4.  **Check Zero Crossing:** If $(d_p \ge 0 \land d_q < 0) \lor (d_p < 0 \land d_q \ge 0)$, an intersection exists [S2, unofficial].
5.  **Find Intersection:**
    *   Perform a coarse search with `intersectionSteps` (e.g., 16) uniform steps along the segment $pq$ [S2, unofficial].
    *   Parameter $t$ increments by $1/\text{intersectionSteps}$ [S2, unofficial].
    *   Find $t$ that minimizes $|\text{Density}(\text{mix}(p, q, t))|$ [S2, unofficial].
    *   Calculate intersection position:
        $$ \text{pos} = \text{mix}(p, q, t) $$
6.  **Estimate Normal:**
    *   Compute gradient using central differences with step $H = \text{normalStepH}$:
        $$ \text{grad} = \begin{bmatrix} \text{Density}(\text{pos} + H\hat{x}) - \text{Density}(\text{pos} - H\hat{x}) \\ \text{Density}(\text{pos} + H\hat{y}) - \text{Density}(\text{pos} - H\hat{y}) \\ \text{Density}(\text{pos} + H\hat{z}) - \text{Density}(\text{pos} - H\hat{z}) \end{bmatrix} $$
    *   Normalize:
        $$ \text{normal} = \frac{\text{grad}}{\|\text{grad}\|} $$
7.  **Store Edge Info:**
    *   Create `EdgeInfo` with `pos`, `normal`, and `winding` (true if $d_p \ge 0$) [S2, unofficial].
    *   Encode `Axis Edge ID` and store in `Active Edges` map [S2, unofficial].
8.  **Identify Neighboring Voxels:**
    *   Identify the 4 voxels sharing this edge using predefined `EDGE_NODE_OFFSETS` [S2, unofficial].
    *   Encode their `Voxel ID`s and add to `Active Voxels` set [S2, unofficial].
9.  **Solve QEF and Generate Mesh:**
    *   For each voxel in `Active Voxels`, collect all `EdgeInfo` entries from edges it shares [S2, unofficial].
    *   Solve the QEF $Mv = b$ (as defined in [QEF-based vertex placement](23090-qef-based-vertex-placement.md)) to find vertex position $v$ [G].
    *   Clamp $v$ to the voxel boundaries [G].
    *   Generate mesh primitives (triangles) based on the topology of intersecting edges within the cell [S2, unofficial].
10. **Simplify (Optional):** Apply mesh simplification algorithms using the specified parameters [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fast_dual_contouring(density_func, grid_size, grid_offset, cell_size, intersection_steps=16, normal_step_h=0.001):
    active_edges = {}
    active_voxels = set()
    vertices = []
    indices = []

    # Helper: vector operations (pure lists to avoid undefined class attributes)
    def vec_add(a, b): return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]
    def vec_sub(a, b): return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]
    def mix(a, b, t): return [a[i] + t*(b[i]-a[i]) for i in range(3)]
    def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    def normalize(v):
        l = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
        if l < 1e-12: return [0.0, 0.0, 1.0]
        return [v[0]/l, v[1]/l, v[2]/l]

    # Encoding helpers matching evidence bit layouts
    def encode_voxel_id(x, y, z):
        return (x & 0x3FF) | ((y & 0x3FF) << 10) | ((z & 0x3FF) << 20)
    def encode_axis_edge_id(x, y, z, axis):
        return (x & 0x3FF) | ((y & 0x3FF) << 10) | ((z & 0x3FF) << 20) | (axis << 30)

    # Edge voxel offsets from evidence for positive axis directions
    edge_offsets = {
        0: [(0,0,0), (0,0,-1), (0,-1,-1), (0,-1,0)],
        1: [(0,0,0), (0,-1,0), (-1,-1,0), (-1,0,0)],
        2: [(0,0,0), (0,-1,0), (-1,-1,0), (-1,0,0)]
    }

    # Step 1-8: Find intersections and populate maps
    for x in range(grid_size):
        for y in range(grid_size):
            for z in range(grid_size):
                base_pos = [x*cell_size + grid_offset[0], y*cell_size + grid_offset[1], z*cell_size + grid_offset[2]]
                for axis in range(3):
                    offset_vec = [cell_size if i == axis else 0.0 for i in range(3)]
                    p = base_pos
                    q = vec_add(p, offset_vec)
                    dp = density_func(p)
                    dq = density_func(q)

                    if (dp >= 0 and dq < 0) or (dp < 0 and dq >= 0):
                        # Coarse search
                        best_t = 0.0
                        min_val = abs(dp)
                        for step in range(1, intersection_steps + 1):
                            t = step / intersection_steps
                            pos_t = mix(p, q, t)
                            val = abs(density_func(pos_t))
                            if val < min_val:
                                min_val = val
                                best_t = t

                        pos = mix(p, q, best_t)
                        grad = [
                            density_func(vec_add(pos, [normal_step_h, 0, 0])) - density_func(vec_sub(pos, [normal_step_h, 0, 0])),
                            density_func(vec_add(pos, [0, normal_step_h, 0])) - density_func(vec_sub(pos, [0, normal_step_h, 0])),
                            density_func(vec_add(pos, [0, 0, normal_step_h])) - density_func(vec_sub(pos, [0, 0, normal_step_h]))
                        ]
                        normal = normalize(grad)
                        winding = dp >= 0

                        edge_id = encode_axis_edge_id(x, y, z, axis)
                        active_edges[edge_id] = {'pos': pos, 'normal': normal, 'winding': winding}

                        for ox, oy, oz in edge_offsets[axis]:
                            nx, ny, nz = x + ox, y + oy, z + oz
                            if 0 <= nx < grid_size and 0 <= ny < grid_size and 0 <= nz < grid_size:
                                active_voxels.add(encode_voxel_id(nx, ny, nz))

    # Step 9: Solve QEF and Generate Mesh
    for voxel_id in active_voxels:
        x = voxel_id & 0x3FF
        y = (voxel_id >> 10) & 0x3FF
        z = (voxel_id >> 20) & 0x3FF
        cell_min = [x*cell_size + grid_offset[0], y*cell_size + grid_offset[1], z*cell_size + grid_offset[2]]
        cell_max = [cell_min[i] + cell_size for i in range(3)]

        qef_points = []
        # Collect edges belonging to this voxel (12 edges total)
        edge_corners = [
            (0,0,0), (0,0,1), (0,1,1), (0,1,0), # Axis 0
            (0,0,0), (0,1,0), (1,1,0), (1,0,0), # Axis 1
            (0,0,0), (0,0,1), (1,0,1), (1,0,0)  # Axis 2
        ]
        for i, (dx, dy, dz) in enumerate(edge_corners):
            ex, ey, ez = x + dx, y + dy, z + dz
            edge_id = encode_axis_edge_id(ex, ey, ez, i % 3)
            if edge_id in active_edges:
                qef_points.append((active_edges[edge_id]['pos'], active_edges[edge_id]['normal']))

        if len(qef_points) > 0:
            # Solve QEF: Mv = b
            M = [[0.0]*3 for _ in range(3)]
            b = [0.0, 0.0, 0.0]
            for p, n in qef_points:
                for r in range(3):
                    for c in range(3):
                        M[r][c] += n[r] * n[c]
                    b[r] += dot(n, p) * n[r]

            # Gaussian elimination with partial pivoting [G]
            aug = [M[i][:] + [b[i]] for i in range(3)]
            for i in range(3):
                pivot_idx = i + max(range(i, 3), key=lambda k: abs(aug[k][i]))
                aug[i], aug[pivot_idx] = aug[pivot_idx], aug[i]
                pivot = aug[i][i]
                if abs(pivot) < 1e-12:
                    v = [(cell_min[i] + cell_max[i]) / 2.0 for i in range(3)]
                    break
                for j in range(i, 4):
                    aug[i][j] /= pivot
                for k in range(3):
                    if k != i:
                        factor = aug[k][i]
                        for j in range(i, 4):
                            aug[k][j] -= factor * aug[i][j]
                else:
                    v = [aug[i][3] for i in range(3)]

            # Clamp to cell bounds [G]
            v = [max(cell_min[i], min(cell_max[i], v[i])) for i in range(3)]

            # Generate triangles: connect QEF vertex to each active edge intersection [G]
            # Sources do not specify the exact triangle connectivity for mesh generation.
            # Standard Dual Contouring connects the QEF vertex to the intersection points of the active edges in cyclic order.
            vertex_idx = len(vertices)
            vertices.append(v)
            # Triangle generation logic omitted per source limitation; implement cyclic connection of qef_points to vertex_idx

    return vertices, indices
```

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as each voxel and edge is processed once [G]. The coarse intersection search adds a constant factor (16 steps) [S2, unofficial].
*   **Memory Complexity:** $O(N)$ for storing active edges and voxels [G]. The hash maps (`Active Edges`, `Active Voxels`) can consume significant memory for large grids [S2, unofficial].
*   **Performance:** Reported to be significantly faster than prior SDF surface generation methods, reducing runtimes from several minutes to seconds at $512^3$ resolution [S1]. CPU-based implementations can be slower than GPU alternatives [S2, unofficial].
*   **Strengths:** Improved edge sharpness compared to Marching Cubes [S1]. Simple implementation [G].
*   **Limitations:** Coarse intersection search may miss narrow features [G]. Finite difference normals are noisy and computationally expensive [G]. Memory leaks possible in C++ implementations if not managed carefully [S2, unofficial]. Mesh simplification may not work correctly in some wrappers [S2, unofficial].
*   **When to use:** When edge sharpness is prioritized over GPU implementation availability and the input is a SuperSDF output [S1].
*   **When not to use:** Not given in the sources.

## Background
Fast Dual Contouring is an implementation variant of Dual Contouring designed for efficiency, often used in conjunction with SuperSDF (Sparse SDF Super-Resolution) [S1]. It was popularized in the context of Unity game development through C++ plugins and C# wrappers, such as the work by DMeville and nickgildea [S2, unofficial]. The method leverages the fact that SuperSDF produces high-quality SDFs where finite difference gradients provide sufficient normal information for QEF minimization, avoiding the need for more complex normal estimation techniques [S1][S2, unofficial].

## Sources
[S1] SuperSDF: Sparse SDF Super-Resolution for Surface Extraction, https://doi.org/10.1145/3799902.3811176, fetched 2026-10-26
[S2] DMeville/Unity-Fast-Dual-Contouring, https://github.com/DMeville/Unity-Fast-Dual-Contouring, fetched 2026-10-26 (unofficial)
