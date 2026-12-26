# Sparse Voxel DAG Voxelization via Bounding Box Grid and Plane Projections

Also called: Morton-coded Voxel Filling, Schwarz & Seidel Voxelization, Triangle Voxelization with XY/ZX/YZ Projection Tests

## Overview
This method voxelizes a triangle mesh into a Sparse Voxel Octree (SVO) or DAG by iterating over a 2D grid within a triangle's bounding box, determining the Z-range of voxels intersecting the triangle plane, and filling only those voxels that pass containment tests in the XY, ZX, and YZ projections [S2, unofficial]. It is adapted for Morton-code-based subgrids and serves as the core rasterization step within the Sparse Voxel DAG Voxelization via Bounding Box Grid and Plane Projections framework [S1, unofficial]. It sets itself apart from siblings like [Surface Voxelization](1683-surface-voxelization.md) by using explicit plane projection tests rather than ray casting or SDFs, and from [GPU Mesh Voxelization via Plane/Projection Tests](6744-gpu-mesh-voxelization-via-plane-projection-tests.md) by its specific integration with Morton-coded sparse subgrids and side-array sparseness optimization [S2, unofficial].

## How it works
**Inputs:** A triangle mesh (vertices $v_0, v_1, v_2$ with optional colors), a global grid bounding box $p\_bbox\_grid$, a voxel size (`unitlength`), a Morton code offset (`morton_start`), and a sparseness limit [S2, unofficial].
**Outputs:** A sparse voxel structure where occupied cells are marked, optionally storing payload data (normal, color) [S1, unofficial].

**Data Structures:**
* `VoxelData`: Struct containing `morton` (`uint_fast64_t`), `color` (`vec3`), `normal` (`vec3`). Total size: $8 + 2 \times (3 \times 4) = 32$ bytes [S2, unofficial].
* `voxels`: A boolean or index array indexed by `morton_index - morton_start`. Initialized to `EMPTY_VOXEL` (e.g., `None` or `-1`) [S1, unofficial].
* `voxel_data`: A dynamic array of `VoxelData` for non-binary voxelization [S1, unofficial].

**Steps:**
1. **Initialization:**
   * Initialize `voxels` array for the range `(morton_end - morton_start)` to `EMPTY_VOXEL` [S1, unofficial].
   * Clear `voxel_data` vector [S1, unofficial].
   * Compute `data_max_items` for sparseness optimization:
     $$ data\_max\_items = \frac{(morton\_end - morton\_start) \times sizeof(char) \times sparseness\_limit}{sizeof(VoxelData)} $$
     [S1, unofficial].
   * Decode `morton_start` and `morton_end - 1` to compute the partition bounding box in grid coordinates $(x_{min}, y_{min}, z_{min})$ to $(x_{max}, y_{max}, z_{max})$ [S1, unofficial]. Note: The code flips the input order (0,1,2 vs 2,1,0) compared to the Huang method [S1, unofficial].

2. **Triangle Pre-computation:**
   * Compute triangle edges: $e_0 = v_1 - v_0$, $e_1 = v_2 - v_1$, $e_2 = v_0 - v_2$ [S1, unofficial].
   * Compute normal: $n = \text{normalize}(\text{cross}(e_0, e_1))$ [S1, unofficial].
   * Compute critical point $c$: For each axis $i \in \{X, Y, Z\}$, if $n[i] > 0$, set $c[i] = \text{unitlength}$, else $c[i] = 0$ [S1, unofficial].
   * Compute distances: $d_1 = \text{dot}(n, c - v_0)$, $d_2 = \text{dot}(n, (\delta_p - c) - v_0)$, where $\delta_p = (\text{unitlength}, \text{unitlength}, \text{unitlength})$ [S1, unofficial].
   * Compute XY projection test properties:
     * 2D normals: $n_{xy\_e0} = (-e_0[Y], e_0[X])$, etc. [S1, unofficial].
     * If $n[Z] < 0$, negate these normals [S1, unofficial].
     * Distances: $d_{xy\_ei} = -1.0 \times \text{dot}(n_{xy\_ei}, (t.v_i[X], t.v_i[Y])) + \max(0.0, \text{unitlength} \times n_{xy\_ei}[0]) + \max(0.0, \text{unitlength} \times n_{xy\_ei}[1])$ [G].
   * Compute YZ projection test properties:
     * 2D normals: $n_{yz\_e0} = (-e_0[Z], e_0[Y])$, etc. [S1, unofficial].
     * If $n[X] < 0$, negate these normals [S1, unofficial].
     * Distances: $d_{yz\_ei} = -1.0 \times \text{dot}(n_{yz\_ei}, (t.v_i[Y], t.v_i[Z])) + \max(0.0, \text{unitlength} \times n_{yz\_ei}[0]) + \max(0.0, \text{unitlength} \times n_{yz\_ei}[1])$ [G].
   * Compute ZX projection test properties:
     * 2D normals: $n_{zx\_ei} = (-e_i[X], e_i[Z])$ [S2, unofficial].
     * If $n[Y] < 0$, flip these normals [S2, unofficial].
     * Distances: $d_{xz\_ei} = -1.0 \times \text{dot}(n_{zx\_ei}, (t.v_i[Z], t.v_i[X])) + \max(0.0, \text{unitlength} \times n_{zx\_ei}[0]) + \max(0.0, \text{unitlength} \times n_{zx\_ei}[1])$ [G].

3. **Iteration over XY Grid:**
   * Iterate $x$ from $t\_bbox\_grid.min[X]$ to $t\_bbox\_grid.max[X]$ [S2, unofficial].
   * Iterate $y$ from $t\_bbox\_grid.min[Y]$ to $t\_bbox\_grid.max[Y]$ [G].
   * Calculate 2D position: $p_{xy} = (x \times \text{unitlength}, y \times \text{unitlength})$ [S2, unofficial].
   * **XY Containment Test:** For each edge $i \in \{0, 1, 2\}$, if $(n_{xy\_ei} \cdot p_{xy}) + d_{xy\_ei} < 0.0$, continue to next voxel [S2, unofficial].

4. **Z-Range Calculation:**
   * Determine min/max corners in XY plane: $min\_corner = p_{xy}$, $max\_corner = p_{xy} + (\text{unitlength}, \text{unitlength})$ [S2, unofficial].
   * Swap components of $min\_corner$ and $max\_corner$ if $n[X]$ or $n[Y]$ are negative to ensure correct projection bounds [S2, unofficial].
   * Calculate world Z coordinates using the plane equation $n[X]x + n[Y]y + n[Z]z + d = 0$:
     $$ z_{min\_world} = \frac{n[X] \times min\_corner[0] + n[Y] \times min\_corner[1] + d}{-1.0 \times n[Z]} $$
     $$ z_{max\_world} = \frac{n[X] \times max\_corner[0] + n[Y] \times max\_corner[1] + d}{-1.0 \times n[Z]} $$
     [S2, unofficial].
   * Convert to voxel indices: $z_{min} = z_{min\_world} / \text{unitlength}$, $z_{max} = z_{max\_world} / \text{unitlength}$ [S2, unofficial].
   * Clamp $z_{min}$ and $z_{max}$ to $[p\_bbox\_grid.min[Z], p\_bbox\_grid.max[Z]]$ [S2, unofficial].

5. **Iteration over Z and Projection Tests:**
   * Iterate $z$ from $z_{min}$ to $z_{max}$ [S2, unofficial].
   * Calculate Morton index: $index = \text{mortonEncode\_LUT}(z, y, x)$ [S2, unofficial].
   * If `voxels[index - morton_start]` is not `EMPTY_VOXEL`, continue [S2, unofficial].
   * **YZ Projection Test:** Calculate $p_{yz} = (y \times \text{unitlength}, z \times \text{unitlength})$ [S2, unofficial]. If $(n_{yz\_ei} \cdot p_{yz}) + d_{yz\_ei} < 0.0$ for any edge, continue [S2, unofficial].
   * **ZX Projection Test:** Calculate $p_{zx} = (z \times \text{unitlength}, x \times \text{unitlength})$ [S2, unofficial]. If $(n_{zx\_ei} \cdot p_{zx}) + d_{xz\_ei} < 0.0$ for any edge, continue [S2, unofficial].
   * **Mark Voxel:**
     * If BINARY: `voxels[index - morton_start] = true` [S2, unofficial].
     * If NON-BINARY: Push `VoxelData(t.normal, average3Vec(t.v0_color, t.v1_color, t.v2_color))` to `voxel_data`, set `voxels[index - morton_start] = voxel_data.size() - 1` [S2, unofficial].

6. **Sparseness Check:**
   * If `use_data` is true and `voxel_data.size() > data_max_items`, set `use_data = false` and revert to slower method (e.g., binary or no payload) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxelize_triangle(t, morton_start, morton_end, grid_bbox, unitlength, sparseness_limit, use_data):
    EMPTY_VOXEL = None
    SIZEOF_CHAR = 1
    SIZEOF_VOXEL_DATA = 32
    
    voxels = [EMPTY_VOXEL] * (morton_end - morton_start)
    voxel_data = []
    data_max_items = ((morton_end - morton_start) * SIZEOF_CHAR * sparseness_limit) // SIZEOF_VOXEL_DATA
    
    # Decode Morton bounds to partition grid bbox [G]
    def decode_morton_3d(idx):
        x = (idx & 0x49249249) >> 0
        y = (idx & 0x12492492) >> 1
        z = (idx & 0x04924924) >> 2
        return (x, y, z)
    min_grid = decode_morton_3d(morton_start)
    max_grid = decode_morton_3d(morton_end - 1)
    
    e0 = t.v1 - t.v0
    e1 = t.v2 - t.v1
    e2 = t.v0 - t.v2
    n = normalize(cross(e0, e1))
    
    c = vec3(unitlength if n[i] > 0 else 0.0 for i in range(3))
    delta_p = vec3(unitlength)
    d1 = dot(n, c - t.v0)
    d2 = dot(n, (delta_p - c) - t.v0)
    tri_d = -dot(n, t.v0)
    
    # XY Projection Tests [G]
    n_xy = [vec2(-e[1], e[0]) for e in (e0, e1, e2)]
    if n[2] < 0: n_xy = [-v for v in n_xy]
    d_xy = [-dot(v, vec2(t.v[i][0], t.v[i][1])) + max(0.0, unitlength * v[0]) + max(0.0, unitlength * v[1]) for i, v in enumerate(n_xy)]
    
    # YZ Projection Tests [G]
    n_yz = [vec2(-e[2], e[1]) for e in (e0, e1, e2)]
    if n[0] < 0: n_yz = [-v for v in n_yz]
    d_yz = [-dot(v, vec2(t.v[i][1], t.v[i][2])) + max(0.0, unitlength * v[0]) + max(0.0, unitlength * v[1]) for i, v in enumerate(n_yz)]
    
    # ZX Projection Tests [G]
    n_zx = [vec2(-e[0], e[2]) for e in (e0, e1, e2)]
    if n[1] < 0: n_zx = [-v for v in n_zx]
    d_zx = [-dot(v, vec2(t.v[i][2], t.v[i][0])) + max(0.0, unitlength * v[0]) + max(0.0, unitlength * v[1]) for i, v in enumerate(n_zx)]
    
    for x in range(min_grid[0], max_grid[0] + 1):
        for y in range(min_grid[1], max_grid[1] + 1):
            p_xy = vec2(x * unitlength, y * unitlength)
            if any(dot(n_xy[i], p_xy) + d_xy[i] < 0.0 for i in range(3)): continue
            
            min_corner = p_xy
            max_corner = p_xy + vec2(unitlength)
            if n[0] < 0: min_corner[0], max_corner[0] = max_corner[0], min_corner[0]
            if n[1] < 0: min_corner[1], max_corner[1] = max_corner[1], min_corner[1]
            
            if abs(n[2]) < 1e-6: continue
            z_min_world = (n[0] * min_corner[0] + n[1] * min_corner[1] + tri_d) / (-1.0 * n[2])
            z_max_world = (n[0] * max_corner[0] + n[1] * max_corner[1] + tri_d) / (-1.0 * n[2])
            z_min = int(z_min_world / unitlength)
            z_max = int(z_max_world / unitlength)
            
            z_min = max(grid_bbox.min[2], min(z_min, grid_bbox.max[2]))
            z_max = max(grid_bbox.min[2], min(z_max, grid_bbox.max[2]))
            
            for z in range(z_min, z_max + 1):
                index = morton_encode_3d(z, y, x)
                if voxels[index - morton_start] != EMPTY_VOXEL: continue
                
                p_yz = vec2(y * unitlength, z * unitlength)
                if any(dot(n_yz[i], p_yz) + d_yz[i] < 0.0 for i in range(3)): continue
                p_zx = vec2(z * unitlength, x * unitlength)
                if any(dot(n_zx[i], p_zx) + d_zx[i] < 0.0 for i in range(3)): continue
                
                voxels[index - morton_start] = True
                if use_data:
                    voxel_data.append(VoxelData(index, t.normal, average(t.v0_color, t.v1_color, t.v2_color)))
                    voxels[index - morton_start] = len(voxel_data) - 1
                    if len(voxel_data) > data_max_items: use_data = False
    return voxels, voxel_data

def morton_encode_3d(z, y, x):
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
```

**Parameters:**
* `unitlength`: Voxel size in world units [S2, unofficial].
* `morton_start`: Offset for Morton index mapping [S2, unofficial].
* `sparseness_limit`: Float estimating max data array size; if exceeded, `use_data` is disabled [S1, unofficial].
* `use_data`: Boolean flag for sparse data array usage [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Division by Zero:** The Z-range calculation divides by $-1.0 \times n[Z]$ [S2, unofficial]. If $n[Z] = 0$ (triangle parallel to XY plane), this results in infinity or NaN.
* **Clamping Bug:** The reference code contains a bug where $z_{max}$ is clamped using $z_{min}$ as the lower bound argument: `clampval<int>(z_min, ...)` instead of `clampval<int>(z_max, ...)` [S2, unofficial].
* **Morton Order:** The code flips the input order (0,1,2 vs 2,1,0) compared to the Huang method, which must be accounted for when decoding Morton codes [S1, unofficial].

## Subtopics

### [Huang et al. Voxelization Method](1684-huang-et-al-voxelization-method.md)
Tests grid cells for overlap with a triangle using spheres at vertices, cylinders on edges, and a plane test for the triangle interior. It is adapted for morton-code-based subgrids. Choose this when a simpler geometric overlap test is preferred over explicit projection culling, though it serves as the conceptual basis for the projection tests in the parent method.

## Operating characteristics
* **Time Complexity:** Proportional to the number of voxels in the triangle's bounding box, reduced by projection tests [G]. Worst case $O(BB\_size)$, best case $O(1)$ if culling is effective [G].
* **Memory Complexity:** Sparse. Uses Morton codes to index into a flat array, with a side-array for payload data [S1, S2, unofficial]. Memory usage depends on `sparseness_limit` and the number of filled voxels [S1, unofficial].
* **Performance:** Optimized for sparse voxel grids using Morton codes [S2, unofficial]. The explicit projection tests are faster than ray casting for dense grids but require careful handling of edge cases [S2, unofficial].
* **Strengths:** Integrates well with out-of-core SVO building [S1, unofficial].
* **Limitations:** Fails for triangles parallel to projection planes (e.g., $n[Z]=0$ for XY test) without special handling [S2, unofficial].

## Background
This method is part of the out-of-core SVO building pipeline described in the `ooc_svo_builder` repository [S1, unofficial]. It builds on the Huang et al. voxelization method [S1, S2, unofficial] and is adapted for Morton-coded subgrids [S1, unofficial]. It is used in the generation of Sparse Voxel Octrees (SVOs) from triangle meshes, particularly for large-scale geometry [S1, unofficial]. The specific implementation details are found in the `INF584-High_Resolution_Sparse_Voxel_DAGs` repository [S2, unofficial].

## Sources
[S1] Forceflow/ooc_svo_builder, https://github.com/Forceflow/ooc_svo_builder, fetched 2026-10-26 (unofficial)
[S2] leonzheng2/INF584-High_Resolution_Sparse_Voxel_DAGs, https://github.com/leonzheng2/INF584-High_Resolution_Sparse_Voxel_DAGs, fetched 2026-10-26 (unofficial)
