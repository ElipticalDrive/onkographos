# Solid Voxelization via 6-Direction Odd-Even Ray Parity

Also called: 6-direction majority vote, Odd-Even Ray Parity Voxelization, Parity Count Method, Ray Stabbing Method, odd-even ray parity solid voxelization

## Overview
This method converts a normalized, watertight mesh into a solid voxel volume by determining the inside/outside status of each voxel center [S1, unofficial]. It sets itself apart from [Stochastic Ray-Casting Voxelization](1067-stochastic-ray-casting-voxelization.md) by using deterministic, axis-aligned rays instead of random directions, and from [Monte Carlo Voxelization with Ray-Casting Optimization](14300-monte-carlo-voxelization-with-ray-casting-optimization.md) by relying on a strict parity count rather than statistical sampling [S1, unofficial][S2]. It solves the problem of robustly filling the interior of a mesh for downstream assembly or growth operations [S1, unofficial].

## How it works
**Inputs:** A watertight `MeshData` (positions, indices), voxel size `voxelMm`, and a `colorId` [S1, unofficial].
**Outputs:** A map of voxel keys `"i,j,k"` to `colorId`, and a `seed` voxel key [S1, unofficial]. Voxel centers are located at $(i,j,k) \cdot \text{voxelMm}$ [S1, unofficial].

### Data Structures
1. **Per-Axis Uniform Triangle Grids:** Three shared grids are used (one for each axis pair: XY, YZ, ZX) [S1, unofficial]. Each grid maps a 2D cell index (e.g., `ui,vi`) to a list of triangle indices that intersect the projection of that cell along the third axis [S1, unofficial].
2. **Voxel Map:** A dictionary mapping string keys `"i,j,k"` to integer `colorId` [S1, unofficial].

### Steps
1. **Grid Construction:** Build the three per-axis uniform triangle grids [S1, unofficial]. For each axis pair, project triangles onto the 2D plane perpendicular to the ray direction and assign each triangle to the 2D grid cells it overlaps [S1, unofficial]. This accelerates ray-triangle intersection by only checking triangles in relevant cells [S1, unofficial].
2. **Seed Selection:** Identify the lowest-$k$ layer of filled voxels [S1, unofficial]. Find the $(i,j)$ bounding box center of the filled voxels in the lowest-$k$ layer [S1, unofficial]. Select the filled voxel in that layer nearest to this $(i,j)$ center as the seed [S1, unofficial].
3. **Voxelization Loop:** For each voxel $(i,j,k)$ in the target volume:
    a. Calculate the voxel center $C = (i \cdot \text{voxelMm}, j \cdot \text{voxelMm}, k \cdot \text{voxelMm})$ [S1, unofficial].
    b. Cast six rays from $C$ along the axis directions: $+X, -X, +Y, -Y, +Z, -Z$ [S1, unofficial].
    c. For each ray, count the number of intersections with mesh triangles using the corresponding per-axis grid to cull non-intersecting triangles [S1, unofficial]. Use a hand-rolled Möller–Trumbore ray-triangle intersection test [S1, unofficial].
    d. Determine the parity (odd/even) of the intersection count for each direction [S1, unofficial].
    e. Perform a majority vote on the six parity results [S1, unofficial]. A voxel is considered **inside** if the number of "inside" votes is $\ge 3$. Ties (3-3) count as inside [S1, unofficial].
    f. If inside, add the voxel to the output map with `colorId` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solid_voxelize(mesh_positions, mesh_indices, voxel_mm, color_id):
    # mesh_positions: list of [x, y, z]
    # mesh_indices: list of [i, j, k, ...]
    # Returns: { "voxels": dict, "seed": str }

    # 1. Compute bounds and grid parameters
    min_x = min(p[0] for p in mesh_positions)
    max_x = max(p[0] for p in mesh_positions)
    min_y = min(p[1] for p in mesh_positions)
    max_y = max(p[1] for p in mesh_positions)
    min_z = min(p[2] for p in mesh_positions)
    max_z = max(p[2] for p in mesh_positions)

    origin = [min_x, min_y, min_z]
    cell_size = voxel_mm

    def cell_index(coord, origin_axis):
        return int((coord - origin[origin_axis]) / cell_size)

    # 2. Build 3 per-axis triangle grids
    grid_xy = {} # For rays along Z
    grid_yz = {} # For rays along X
    grid_zx = {} # For rays along Y

    tri_count = len(mesh_indices) // 3
    for t in range(tri_count):
        i0, i1, i2 = mesh_indices[t*3], mesh_indices[t*3+1], mesh_indices[t*3+2]
        p0, p1, p2 = mesh_positions[i0], mesh_positions[i1], mesh_positions[i2]

        # XY projection (for Z rays)
        u_min, u_max = min(p0[0], p1[0], p2[0]), max(p0[0], p1[0], p2[0])
        v_min, v_max = min(p0[1], p1[1], p2[1]), max(p0[1], p1[1], p2[1])
        for u in range(cell_index(u_min, 0), cell_index(u_max, 0) + 1):
            for v in range(cell_index(v_min, 1), cell_index(v_max, 1) + 1):
                key = f"{u},{v}"
                grid_xy.setdefault(key, []).append(t)

        # YZ projection (for X rays)
        u_min, u_max = min(p0[1], p1[1], p2[1]), max(p0[1], p1[1], p2[1])
        v_min, v_max = min(p0[2], p1[2], p2[2]), max(p0[2], p1[2], p2[2])
        for u in range(cell_index(u_min, 1), cell_index(u_max, 1) + 1):
            for v in range(cell_index(v_min, 2), cell_index(v_max, 2) + 1):
                key = f"{u},{v}"
                grid_yz.setdefault(key, []).append(t)

        # ZX projection (for Y rays)
        u_min, u_max = min(p0[2], p1[2], p2[2]), max(p0[2], p1[2], p2[2])
        v_min, v_max = min(p0[0], p1[0], p2[0]), max(p0[0], p1[0], p2[0])
        for u in range(cell_index(u_min, 2), cell_index(u_max, 2) + 1):
            for v in range(cell_index(v_min, 0), cell_index(v_max, 0) + 1):
                key = f"{u},{v}"
                grid_zx.setdefault(key, []).append(t)

    voxels = {}
    filled_cells = []

    # 3. Voxelization Loop
    min_i = cell_index(min_x, 0)
    max_i = cell_index(max_x, 0)
    min_j = cell_index(min_y, 1)
    max_j = cell_index(max_y, 1)
    min_k = cell_index(min_z, 2)
    max_k = cell_index(max_z, 2)

    for k in range(min_k, max_k + 1):
        for j in range(min_j, max_j + 1):
            for i in range(min_i, max_i + 1):
                cx, cy, cz = i * cell_size, j * cell_size, k * cell_size
                inside_votes = 0

                def count_intersections(dx, dy, dz, grid):
                    if abs(dx) > 0: u, v, u_axis, v_axis = cy, cz, 1, 2
                    elif abs(dy) > 0: u, v, u_axis, v_axis = cz, cx, 2, 0
                    else: u, v, u_axis, v_axis = cx, cy, 0, 1
                    ui, vi = cell_index(u, u_axis), cell_index(v, v_axis)
                    cell_key = f"{ui},{vi}"
                    triangles = grid.get(cell_key, [])
                    count = 0
                    for t in triangles:
                        i0, i1, i2 = mesh_indices[t*3], mesh_indices[t*3+1], mesh_indices[t*3+2]
                        p0, p1, p2 = mesh_positions[i0], mesh_positions[i1], mesh_positions[i2]
                        if _moller_trumbore(cx, cy, cz, dx, dy, dz, p0, p1, p2):
                            count += 1
                    return count

                if count_intersections(1, 0, 0, grid_yz) % 2 == 1: inside_votes += 1
                if count_intersections(-1, 0, 0, grid_yz) % 2 == 1: inside_votes += 1
                if count_intersections(0, 1, 0, grid_zx) % 2 == 1: inside_votes += 1
                if count_intersections(0, -1, 0, grid_zx) % 2 == 1: inside_votes += 1
                if count_intersections(0, 0, 1, grid_xy) % 2 == 1: inside_votes += 1
                if count_intersections(0, 0, -1, grid_xy) % 2 == 1: inside_votes += 1

                if inside_votes >= 3:
                    voxels[f"{i},{j},{k}"] = color_id
                    filled_cells.append((i, j, k))

    # 4. Seed Selection
    seed = pick_seed(filled_cells)
    return { "voxels": voxels, "seed": seed }

def _moller_trumbore(rx, ry, rz, dx, dy, dz, p0, p1, p2):
    e1 = [p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2]]
    e2 = [p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2]]
    h = [dy*e2[2]-dz*e2[1], dz*e2[0]-dx*e2[2], dx*e2[1]-dy*e2[0]]
    a = e1[0]*h[0] + e1[1]*h[1] + e1[2]*h[2]
    if -1e-8 < a < 1e-8: return False
    f = 1.0 / a
    s = [rx-p0[0], ry-p0[1], rz-p0[2]]
    u = f * (s[0]*h[0] + s[1]*h[1] + s[2]*h[2])
    if u < 0.0 or u > 1.0: return False
    q = [s[1]*e1[2]-s[2]*e1[1], s[2]*e1[0]-s[0]*e1[2], s[0]*e1[1]-s[1]*e1[0]]
    v = f * (dx*q[0] + dy*q[1] + dz*q[2])
    if v < 0.0 or u + v > 1.0: return False
    t = f * (e1[0]*q[0] + e1[1]*q[1] + e1[2]*q[2])
    return t > 1e-8

def pick_seed(filled_cells):
    if not filled_cells:
        return None
    min_k = min(c[2] for c in filled_cells)
    min_k_cells = [c for c in filled_cells if c[2] == min_k]
    is_vals = [c[0] for c in min_k_cells]
    js_vals = [c[1] for c in min_k_cells]
    cx = (min(is_vals) + max(is_vals)) / 2
    cy = (min(js_vals) + max(js_vals)) / 2
    best = None
    best_d = float('inf')
    for c in min_k_cells:
        d = (c[0] - cx)**2 + (c[1] - cy)**2
        if d < best_d:
            best_d = d
            best = c
    return f"{best[0]},{best[1]},{best[2]}"
```

### Parameters
- **Majority Threshold:** 3. A voxel is inside if $\ge 3$ of the 6 axis-aligned rays have odd intersection parity [S1, unofficial].
- **Voxel Size:** `voxelMm`. Determines the resolution [S1, unofficial].

### Pitfalls
- **Axis-Aligned Ray Degeneracy:** Rays aligned with mesh features can cause degenerate intersections. Mitigation: Place the mesh or sphere off-origin to avoid this known issue [S1, unofficial].
- **Watertight Assumption:** The method assumes a normalized, watertight mesh [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(V \cdot T_{avg})$, where $V$ is the number of voxels and $T_{avg}$ is the average number of triangles checked per ray [G]. Accelerated by per-axis uniform triangle grids, reducing $T_{avg}$ significantly [S1, unofficial].
- **Memory Complexity:** $O(T + V)$, where $T$ is the number of triangles (for grid storage) and $V$ is the number of voxels (for output map) [G].
- **Measured Performance:** ~75ms for a 40³-equivalent icosphere (20,480 faces, 32,764 voxels) [S1, unofficial]. Spike measured 85–103ms [S1, unofficial].
- **Accuracy:** Sphere error rate 1.44% (r=20mm, 1280 faces). Box error rate 0.0047%. Criterion was $\le 2\%$ [S1, unofficial].
- **Strengths:** Deterministic, robust for watertight meshes, fast with grid acceleration [S1, unofficial].
- **Limitations:** Requires watertight mesh, sensitive to axis-aligned degeneracies if not mitigated [S1, unofficial].

## Background
Described by Fakir Nooruddin and Greg Turk in "Simplification and Repair of Polygonal Models Using Volumetric Techniques", GVU technical report 99-37, later published in IEEE Trans. on Visualization and Computer Graphics, vol. 9, nr. 2, April 2003, pages 191-205 [S2]. The method is used by binvox [S2].

## Sources
[S1] feat: solid voxelization of normalized meshes (issue 0010), https://github.com/fumito-ito/Clothespin-Studio/pull/6, fetched 2026-10-26 (unofficial)
[S2] binvox 3D mesh voxelizer, keywords: voxelization, voxelisation, 3D model, https://www.patrickmin.com/binvox/, fetched 2026-10-29
