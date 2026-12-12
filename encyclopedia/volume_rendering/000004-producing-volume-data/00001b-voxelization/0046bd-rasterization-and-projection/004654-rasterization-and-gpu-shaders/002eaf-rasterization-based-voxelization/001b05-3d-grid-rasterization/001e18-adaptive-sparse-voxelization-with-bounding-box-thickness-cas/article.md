# Adaptive Sparse Voxelization with Bounding Box Thickness Cases

Also called: Out-of-Core SVO Builder Voxelization, triangle rasterization via bounding box cases

## Overview
This method rasterizes triangle meshes into a Morton-ordered sparse voxel grid by classifying each triangle into one of nine cases based on the thickness of its axis-aligned bounding box (AABB) in grid coordinates [S1, unofficial][S2, unofficial]. It solves the problem of efficiently determining intersected voxels while minimizing redundant depth tests, setting itself apart from general 3D grid rasterization by explicitly handling "thin" (1-voxel thick) triangles via 2D projection and "thick" triangles via 3D plane and projection tests [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** A list of triangles (vertices $v_0, v_1, v_2$ and optional colors), a partition defined by Morton code range `[morton_start, morton_end)`, a voxel physical size `unitlength`, and a sparseness limit `sparseness_limit` [S1, unofficial][S2, unofficial].
- **Outputs:** A `voxels` array of size `morton_end - morton_start` and an optional `voxel_data` vector. In binary mode, `voxels` stores `EMPTY_VOXEL` or `FULL_VOXEL` [S2, unofficial]. In non-binary mode, `voxels` stores indices into `voxel_data`, which contains normals and colors [S1, unofficial][S2, unofficial].

**Data Structures:**
- `VoxelData`: Struct containing `normal` (vec3) and `color` (vec3). Used only in non-binary mode [S1, unofficial][S2, unofficial].
- `voxels` array: Flat array indexed by `index - morton_start` [S2, unofficial].
  - Binary mode: `uint8_t` or `bool`. Values: `EMPTY_VOXEL` (0) or `FULL_VOXEL` (1) [S2, unofficial].
  - Non-binary mode: `size_t`. Values: Index into `voxel_data` or `EMPTY_VOXEL` [S2, unofficial].
- `p_bbox_grid`: Partition bounding box in grid coordinates, derived from `morton_start` and `morton_end` [S1, unofficial].

**Parameters:**
- `unitlength`: Physical size of one voxel side. Used to convert grid to world coordinates via `unit_div = 1.0f / unitlength` [S1, unofficial][S2, unofficial].
- `sparseness_limit`: Float parameter (default 0.10) used to estimate max data side-array size: `max_bytes_data = ((morton_end - morton_start) * sizeof(char)) * sparseness_limit` [S2, unofficial].

**Steps:**

1. **Initialize Partition:** Iterate `i` from `0` to `morton_end - morton_start - 1`. Set `voxels[i] = EMPTY_VOXEL` [S1, unofficial].
2. **Compute Partition Bounds:** Decode `morton_start` and `morton_end - 1` to get `p_bbox_grid.min` and `p_bbox_grid.max` [S1, unofficial].
3. **Process Each Triangle:**
   a. **Compute Bounding Box:** Calculate world-space AABB `t_bbox_world` [S2, unofficial]. Convert to grid coordinates `t_bbox_grid` by multiplying min/max components by `unit_div` and casting to `int` [S1, unofficial][S2, unofficial].
   b. **Clamp Bounds:** Clamp `t_bbox_grid.min` and `t_bbox_grid.max` to `p_bbox_grid.min` and `p_bbox_grid.max` [S1, unofficial].
   c. **Determine Thickness:** Compute `one_thick` vector where `one_thick[axis] = 1` if `t_bbox_grid.min[axis] == t_bbox_grid.max[axis]`, else `0` [S1, unofficial].
   d. **Compute Geometry:** Calculate edges $e_0 = v_1 - v_0$, $e_1 = v_2 - v_1$, $e_2 = v_0 - v_2$ [S1, unofficial]. Compute normal $n = \text{normalize}(e_0 \times e_1)$ [S1, unofficial].

   e. **Case Classification & Rasterization:**

      - **Case 1-3 (1D Bounding Box):** If `one_thick.sum() >= 2` (thin in at least 2 axes):
        Iterate all voxels in `t_bbox_grid`. For each voxel, compute `index = mortonEncode_LUT(z, y, x)` [S1, unofficial]. If `voxels[index - morton_start] == EMPTY_VOXEL`, mark as filled (`FULL_VOXEL` or store index) and increment `nfilled` [S1, unofficial]. No geometric overlap test is needed [S2, unofficial].

      - **Case 4-6 (2D Bounding Box):** If `one_thick.sum() == 1`:
        Identify the thin axis. Perform a 2D projection test on the plane perpendicular to the thin axis [S2, unofficial]. Iterate voxels in the remaining 2D grid bounds [S2, unofficial].
        Compute edge normals for the projection plane [S1, unofficial]. If the triangle's normal component in the thin axis is negative, negate all edge normal vectors [S1, unofficial].
        Compute edge distance $d_e = (-1.0f \cdot (n_e \cdot v_{proj})) + \max(0.0f, \text{unitlength} \cdot n_e[0]) + \max(0.0f, \text{unitlength} \cdot n_e[1])$ [S2, unofficial].
        For each voxel center $p_{proj}$, check if $(n_e \cdot p_{proj}) + d_e < 0.0f$ for all 3 edges [S2, unofficial]. If true for all edges, mark voxel as filled [S2, unofficial].

      - **Case 7-9 (3D Bounding Box):** If `one_thick.sum() == 0`:
        Compute critical point $c$ where $c[\text{axis}] = \text{unitlength}$ if $n[\text{axis}] > 0$, else $0$ [S1, unofficial].
        Compute $d_1 = n \cdot (c - v_0)$ and $d_2 = n \cdot ((\delta_p - c) - v_0)$ where $\delta_p = (1, 1, 1) \cdot \text{unitlength}$ [S1, unofficial].
        Perform 3D plane test: if $(n \cdot p + d_1) \cdot (n \cdot p + d_2) > 0.0f$, the voxel is entirely on one side of the triangle plane; skip it [S2, unofficial].
        Perform 2D projection tests on all three planes (XY, YZ, XZ) [S2, unofficial]. For each plane, compute edge normals and distances, negating normals if the corresponding normal component is negative [S2, unofficial]. If the voxel center passes all 3 edge tests for a specific plane, it is inside the triangle's projection [S2, unofficial]. All three planes must pass their respective tests [S2, unofficial].
        If a voxel passes the plane test and all three projection tests, mark it as filled [S2, unofficial]. In non-binary mode, compute barycentric coordinates and interpolate vertex colors to store in `voxel_data` [S2, unofficial].

**Pitfalls:**
- **Duplicate Voxel Marking:** Always check if `voxels[index - morton_start]` is already `EMPTY_VOXEL` before processing to prevent double-counting and redundant writes [S1, unofficial][S2, unofficial].
- **Normal Orientation:** Edge normals in projection planes must be flipped if the triangle's main normal component in the perpendicular axis is negative to ensure correct culling [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
EMPTY_VOXEL = 0
FULL_VOXEL = 1

def morton_encode(z, y, x):
    # Standard 10-bit Morton interleaving [G]
    x, y, z = (x & 0x3FF), (y & 0x3FF), (z & 0x3FF)
    x = (x | (x << 16)) & 0x0000FFFF0000FFFF
    x = (x | (x << 8)) & 0x00FF00FF00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F0F0F0F0F
    x = (x | (x << 2)) & 0x3333333333333333
    x = (x | (x << 1)) & 0x5555555555555555
    y = (y | (y << 16)) & 0x0000FFFF0000FFFF
    y = (y | (y << 8)) & 0x00FF00FF00FF00FF
    y = (y | (y << 4)) & 0x0F0F0F0F0F0F0F0F
    y = (y | (y << 2)) & 0x3333333333333333
    y = (y | (y << 1)) & 0x5555555555555555
    z = (z | (z << 16)) & 0x0000FFFF0000FFFF
    z = (z | (z << 8)) & 0x00FF00FF00FF00FF
    z = (z | (z << 4)) & 0x0F0F0F0F0F0F0F0F
    z = (z | (z << 2)) & 0x3333333333333333
    z = (z | (z << 1)) & 0x5555555555555555
    return x | (y << 1) | (z << 2)

def morton_decode(code):
    # Standard 10-bit Morton de-interleaving [G]
    x = code & 0x5555555555555555
    y = (code >> 1) & 0x5555555555555555
    z = (code >> 2) & 0x5555555555555555
    x = (x | (x >> 1)) & 0x3333333333333333
    y = (y | (y >> 1)) & 0x3333333333333333
    z = (z | (z >> 1)) & 0x3333333333333333
    x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0F
    y = (y | (y >> 2)) & 0x0F0F0F0F0F0F0F0F
    z = (z | (z >> 2)) & 0x0F0F0F0F0F0F0F0F
    x = (x | (x >> 4)) & 0x00FF00FF00FF00FF
    y = (y | (y >> 4)) & 0x00FF00FF00FF00FF
    z = (z | (z >> 4)) & 0x00FF00FF00FF00FF
    x = (x | (x >> 8)) & 0x0000FFFF0000FFFF
    y = (y | (y >> 8)) & 0x0000FFFF0000FFFF
    z = (z | (z >> 8)) & 0x0000FFFF0000FFFF
    x = (x | (x >> 16)) & 0x00000000FFFFFFFF
    y = (y | (y >> 16)) & 0x00000000FFFFFFFF
    z = (z | (z >> 16)) & 0x00000000FFFFFFFF
    return (x, y, z)

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def normalize(v):
    l = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return [v[0]/l, v[1]/l, v[2]/l]

def average3Vec(c0, c1, c2):
    return [(c0[i]+c1[i]+c2[i])/3.0 for i in range(3)]

class VoxelData:
    def __init__(self, normal, color):
        self.normal = normal
        self.color = color

def voxelize_partition(triangles, morton_start, morton_end, unitlength, sparseness_limit, binary_mode=True):
    num_voxels = morton_end - morton_start
    voxels = [EMPTY_VOXEL] * num_voxels
    voxel_data = [] if not binary_mode else None
    nfilled = 0

    p_min = morton_decode(morton_start)
    p_max = morton_decode(morton_end - 1)
    p_bbox_grid_min = list(p_min)
    p_bbox_grid_max = list(p_max)

    unit_div = 1.0 / unitlength

    for tri in triangles:
        t_bbox_world_min = [min(tri.v0[i], tri.v1[i], tri.v2[i]) for i in range(3)]
        t_bbox_world_max = [max(tri.v0[i], tri.v1[i], tri.v2[i]) for i in range(3)]

        t_bbox_grid_min = [int(t_bbox_world_min[i] * unit_div) for i in range(3)]
        t_bbox_grid_max = [int(t_bbox_world_max[i] * unit_div) for i in range(3)]

        for i in range(3):
            t_bbox_grid_min[i] = max(t_bbox_grid_min[i], p_bbox_grid_min[i])
            t_bbox_grid_max[i] = min(t_bbox_grid_max[i], p_bbox_grid_max[i])

        one_thick = [1 if t_bbox_grid_min[i] == t_bbox_grid_max[i] else 0 for i in range(3)]

        e0 = [tri.v1[i] - tri.v0[i] for i in range(3)]
        e1 = [tri.v2[i] - tri.v1[i] for i in range(3)]
        e2 = [tri.v0[i] - tri.v2[i] for i in range(3)]
        n = normalize(cross(e0, e1))

        thickness_sum = sum(one_thick)

        if thickness_sum >= 2:
            for z in range(t_bbox_grid_min[2], t_bbox_grid_max[2] + 1):
                for y in range(t_bbox_grid_min[1], t_bbox_grid_max[1] + 1):
                    for x in range(t_bbox_grid_min[0], t_bbox_grid_max[0] + 1):
                        index = morton_encode(z, y, x)
                        offset = index - morton_start
                        if 0 <= offset < num_voxels and voxels[offset] == EMPTY_VOXEL:
                            voxels[offset] = FULL_VOXEL if binary_mode else len(voxel_data)
                            if not binary_mode:
                                voxel_data.append(VoxelData(normal=n, color=average3Vec(tri.v0_color, tri.v1_color, tri.v2_color)))
                            nfilled += 1

        elif thickness_sum == 1:
            thin_axis = next(i for i in range(3) if one_thick[i] == 1)
            proj_axes = [i for i in range(3) if i != thin_axis]

            edge_normals_2d = []
            for edge in [e0, e1, e2]:
                n_2d = [-edge[proj_axes[1]], edge[proj_axes[0]]]
                if n[thin_axis] < 0.0:
                    n_2d = [-v for v in n_2d]
                edge_normals_2d.append(n_2d)

            edge_distances = []
            for i, edge in enumerate([e0, e1, e2]):
                v_proj = [tri.v0[proj_axes[0]], tri.v0[proj_axes[1]]]
                n_e = edge_normals_2d[i]
                d_e = (-1.0 * (n_e[0]*v_proj[0] + n_e[1]*v_proj[1])) + max(0.0, unitlength*n_e[0]) + max(0.0, unitlength*n_e[1])
                edge_distances.append(d_e)

            for y in range(t_bbox_grid_min[proj_axes[0]], t_bbox_grid_max[proj_axes[0]] + 1):
                for z in range(t_bbox_grid_min[proj_axes[1]], t_bbox_grid_max[proj_axes[1]] + 1):
                    p_proj = [y*unitlength, z*unitlength]
                    inside = True
                    for i in range(3):
                        if (edge_normals_2d[i][0]*p_proj[0] + edge_normals_2d[i][1]*p_proj[1] + edge_distances[i]) >= 0.0:
                            inside = False
                            break
                    if inside:
                        index = morton_encode(z, y, t_bbox_grid_min[thin_axis])
                        offset = index - morton_start
                        if 0 <= offset < num_voxels and voxels[offset] == EMPTY_VOXEL:
                            voxels[offset] = FULL_VOXEL if binary_mode else len(voxel_data)
                            if not binary_mode:
                                voxel_data.append(VoxelData(normal=n, color=average3Vec(tri.v0_color, tri.v1_color, tri.v2_color)))
                            nfilled += 1

        else:
            c = [unitlength if n[i] > 0.0 else 0.0 for i in range(3)]
            delta_p = [unitlength, unitlength, unitlength]
            d1 = dot(n, [c[i] - tri.v0[i] for i in range(3)])
            d2 = dot(n, [(delta_p[i] - c[i]) - tri.v0[i] for i in range(3)])

            proj_tests = []
            planes = [(0,1), (1,2), (0,2)]
            plane_normals = [2, 0, 1]

            for plane_idx, (a1, a2) in enumerate(planes):
                edge_normals_2d = []
                edge_distances = []
                for edge in [e0, e1, e2]:
                    n_2d = [-edge[a2], edge[a1]]
                    if n[plane_normals[plane_idx]] < 0.0:
                        n_2d = [-v for v in n_2d]
                    edge_normals_2d.append(n_2d)

                    v_proj = [tri.v0[a1], tri.v0[a2]]
                    n_e = n_2d
                    d_e = (-1.0 * (n_e[0]*v_proj[0] + n_e[1]*v_proj[1])) + max(0.0, unitlength*n_e[0]) + max(0.0, unitlength*n_e[1])
                    edge_distances.append(d_e)
                proj_tests.append((edge_normals_2d, edge_distances))

            for z in range(t_bbox_grid_min[2], t_bbox_grid_max[2] + 1):
                for y in range(t_bbox_grid_min[1], t_bbox_grid_max[1] + 1):
                    for x in range(t_bbox_grid_min[0], t_bbox_grid_max[0] + 1):
                        p = [x*unitlength, y*unitlength, z*unitlength]
                        nDOTp = dot(n, p)

                        if (nDOTp + d1) * (nDOTp + d2) > 0.0:
                            continue

                        inside = True
                        for plane_idx, (edge_normals_2d, edge_distances) in enumerate(proj_tests):
                            a1, a2 = planes[plane_idx]
                            p_proj = [p[a1], p[a2]]
                            for i in range(3):
                                if (edge_normals_2d[i][0]*p_proj[0] + edge_normals_2d[i][1]*p_proj[1] + edge_distances[i]) >= 0.0:
                                    inside = False
                                    break
                            if not inside:
                                break

                        if inside:
                            index = morton_encode(z, y, x)
                            offset = index - morton_start
                            if 0 <= offset < num_voxels and voxels[offset] == EMPTY_VOXEL:
                                voxels[offset] = FULL_VOXEL if binary_mode else len(voxel_data)
                                if not binary_mode:
                                    voxel_data.append(VoxelData(normal=n, color=average3Vec(tri.v0_color, tri.v1_color, tri.v2_color)))
                                nfilled += 1
```

## Subtopics

### [NGLE Triangle Voxelization](1687-ngle-triangle-voxelization.md)
NGLE Triangle Voxelization is a rasterization-based algorithm for converting triangle meshes into a sparse voxel data structure (specifically a Sparse Voxel DAG or Octree) by classifying triangles into nine cases based on the thickness of their axis-aligned bounding box (AABB) in grid coordinates. It solves the problem of efficiently determining which voxels are intersected by a triangle while minimizing redundant depth tests, setting itself apart from general 3D grid rasterization by explicitly handling "thin" (1-voxel thick) triangles via 2D projection and "thick" triangles via 3D plane and projection tests.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** $O(M)$, where $M$ is the number of voxels in the partition (`morton_end - morton_start`). Binary mode uses 1 byte per voxel; non-binary mode uses `sizeof(size_t)` per voxel plus `VoxelData` storage [S2, unofficial].
- **Performance:** Optimized for out-of-core processing by partitioning the grid into Morton-ordered chunks [S1, unofficial].
- **Strengths:** Efficient handling of thin triangles; sparse storage reduces memory usage for large scenes.
- **Limitations:** Not given in the sources.
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
The method originates from the "Out-Of-Core SVO Builder" by Jeroen Baert (Forceflow) [S1, unofficial] and is also referenced in the "High Resolution Sparse Voxel DAGs" project [S2, unofficial]. It is designed for building large-scale sparse voxel structures from triangle meshes, leveraging Morton ordering for efficient spatial indexing and out-of-core processing capabilities [S1, unofficial].

## Sources
[S1] Forceflow/ooc_svo_builder, https://github.com/Forceflow/ooc_svo_builder, fetched 2026-10-26 (unofficial)
[S2] leonzheng2/INF584-High_Resolution_Sparse_Voxel_DAGs, https://github.com/leonzheng2/INF584-High_Resolution_Sparse_Voxel_DAGs, fetched 2026-10-26 (unofficial)
