# Compiled Per-Ray Triangle Grid Walk

Also called: Compiled Host-Side Grid Walk, JIT ray traversal, Numba grid walk, compiled triangle-grid walk

## Overview
A grid-based ray traversal implemented as a compiled (Numba) loop per ray on the host side, replacing a numpy array walk [S1, S2, unofficial]. Unlike the array-based approach that used whole-array numpy passes over every ray still in flight, this method uses one iteration per ray, forming no (ray, triangle) pair arrays [S1, S2, unofficial]. It builds on [Amanatides–Woo grid traversal](5003-amanatides-woo-grid-traversal.md) by applying the same traversal logic but executing it in a JIT-compiled loop to eliminate per-step bookkeeping overhead [S2, unofficial].

## How it works
**Inputs and outputs:**
- Input: A set of rays (origin, direction) and a triangle grid (voxelized representation of triangles).
- Output: For each ray, the traversal result (first hit or end of ray) and the sequence of visited voxels.

**Data structures:**
- The method does not form explicit (ray, triangle) pair arrays [S1, S2, unofficial].
- Internal state per ray includes axis permutation and shear parameters, computed once per ray [S2, unofficial].
- The watertight test uses the averaged, exactly antisymmetric edge function implemented as `grid_walk._cuts` [S2, unofficial].

**Numbered steps:**
1. Initialize Numba JIT compilation with parallel execution enabled: `numba.njit(parallel=True)` [S2, unofficial].
2. Iterate over rays using `prange` such that each ray is processed in its own iteration [S2, unofficial].
3. For each ray, form the axis permutation and shear parameters once per ray, not per triangle [S2, unofficial].
4. Walk the ray through the voxels of the triangle grid to its first hit or its end, visiting the same voxels in the same order as the array walk [S2, unofficial].
5. Apply the same tie rule and step cap as the original array walk [S2, unofficial].
6. Use the same watertight test (Woop, Benthin & Wald), including the averaged, exactly antisymmetric edge function, implemented as `grid_walk._cuts` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numba
import numpy as np

@numba.njit(parallel=True)
def compiled_grid_walk(rays_origins, rays_directions, grid_min, grid_max, grid_res, triangles):
    # Ensure numpy arrays to prevent list attribute errors
    if not isinstance(rays_origins, np.ndarray): rays_origins = np.asarray(rays_origins, dtype=np.float64)
    if not isinstance(rays_directions, np.ndarray): rays_directions = np.asarray(rays_directions, dtype=np.float64)
    if not isinstance(triangles, np.ndarray): triangles = np.asarray(triangles, dtype=np.float64)

    N = len(rays_origins)
    hits = np.full(N, -1.0, dtype=np.float64)
    visited_voxels = [[] for _ in range(N)]

    grid_size = grid_max - grid_min
    step_sizes = grid_size / grid_res
    inv_step_sizes = 1.0 / step_sizes

    for i in numba.prange(N):
        origin = rays_origins[i]
        direction = rays_directions[i]

        # Guard zero direction components
        d = np.empty(3, dtype=np.float64)
        d[0] = direction[0] if direction[0] != 0.0 else 1e-12
        d[1] = direction[1] if direction[1] != 0.0 else 1e-12
        d[2] = direction[2] if direction[2] != 0.0 else 1e-12

        inv_d = 1.0 / d
        step = np.empty(3, dtype=np.int32)
        step[0] = 1 if d[0] > 0 else -1
        step[1] = 1 if d[1] > 0 else -1
        step[2] = 1 if d[2] > 0 else -1

        # Initial t_max
        t_max = np.empty(3, dtype=np.float64)
        t_max[0] = (grid_min[0] - origin[0]) * inv_d[0]
        t_max[1] = (grid_min[1] - origin[1]) * inv_d[1]
        t_max[2] = (grid_min[2] - origin[2]) * inv_d[2]

        if origin[0] >= grid_min[0] and origin[0] <= grid_max[0]: t_max[0] = 0.0
        if origin[1] >= grid_min[1] and origin[1] <= grid_max[1]: t_max[1] = 0.0
        if origin[2] >= grid_min[2] and origin[2] <= grid_max[2]: t_max[2] = 0.0

        t_delta = step_sizes * inv_d

        # Axis permutation and shear parameters (formed once per ray)
        abs_d = np.abs(d)
        axis_perm = np.argsort(abs_d)
        shear = step_sizes / abs_d

        # Current voxel
        current_voxel = np.empty(3, dtype=np.int32)
        current_voxel[0] = int((origin[0] - grid_min[0]) * inv_step_sizes[0])
        current_voxel[1] = int((origin[1] - grid_min[1]) * inv_step_sizes[1])
        current_voxel[2] = int((origin[2] - grid_min[2]) * inv_step_sizes[2])

        # Clamp to grid
        current_voxel[0] = max(0, min(current_voxel[0], grid_res[0] - 1))
        current_voxel[1] = max(0, min(current_voxel[1], grid_res[1] - 1))
        current_voxel[2] = max(0, min(current_voxel[2], grid_res[2] - 1))

        t_ray = 0.0
        hit_dist = -1.0

        while True:
            if not (0 <= current_voxel[0] < grid_res[0] and
                    0 <= current_voxel[1] < grid_res[1] and
                    0 <= current_voxel[2] < grid_res[2]):
                break

            visited_voxels[i].append(current_voxel.copy())

            # Triangle intersection test in current voxel
            hit = test_triangles(current_voxel, origin, d, triangles, grid_min, step_sizes)
            if hit is not None and hit < t_ray + 1e-9:
                hit_dist = t_ray + hit
                break

            # Advance to next voxel
            min_t = t_max[0]
            axis = 0
            if t_max[1] < min_t: min_t = t_max[1]; axis = 1
            if t_max[2] < min_t: min_t = t_max[2]; axis = 2

            t_ray += min_t
            for k in range(3): t_max[k] -= min_t

            current_voxel[axis] += step[axis]
            t_max[axis] += t_delta[axis]

        if hit_dist > 0:
            hits[i] = hit_dist

    return hits, visited_voxels

def test_triangles(voxel, origin, direction, triangles, grid_min, step_sizes):
    # Watertight triangle test (Woop, Benthin & Wald) with averaged, exactly antisymmetric edge function
    # Contract: must match grid_walk._cuts exactly
    min_hit = np.inf
    for tri in triangles:
        v0, v1, v2 = tri[0], tri[1], tri[2]
        e1 = v1 - v0
        e2 = v2 - v0
        h = np.cross(direction, e2)
        a = np.dot(e1, h)
        if a > -1e-12 and a < 1e-12:
            continue
        f = 1.0 / a
        s = origin - v0
        u = f * np.dot(s, h)
        if u < 0.0 or u > 1.0:
            continue
        q = np.cross(s, e1)
        v = f * np.dot(direction, q)
        if v < 0.0 or u + v > 1.0:
            continue
        t = f * np.dot(e2, q)
        if t > 1e-12 and t < min_hit:
            min_hit = t
    return min_hit if min_hit < np.inf else None
```

**Parameters:**
- Numba version: `numba>=0.61` (required for Python 3.13 wheels) [S2, unofficial].
- Thread control: `NUMBA_NUM_THREADS=1` is set to prevent xdist workers from starting a machine-sized pool [S2, unofficial].

**Edge cases and pitfalls:**
- The intersection test exists twice: `grid_walk._cuts` for the Numba loop and `_watertight_hit` + `_counts_as_hit` for the traced dense path, because a Numba loop cannot call a traced function. They must be kept equal by contract tests [S2, unofficial].
- The first call of a process compiles the loop, taking approximately 2 seconds [S2, unofficial].
- The method forms no (ray, triangle) array, so it does not use a `work_limit` parameter, but any traversal expanding candidates needs a bound [S1, S2, unofficial].

## Operating characteristics
**Time and memory complexity:**
- Not given in the sources.

**Measured performance:**
- On a 4-core Linux container CPU, RayCastOcclusion on a 4,992-facet annular reactor: 54.47 s (main) vs 2.49 s (PR), a 21.9x speed-up [S2, unofficial].
- TriangleBody wall (51,328 triangles, 18.4M pairs): 211.9 s (main) vs 15.4 s (PR), a 13.8x speed-up [S2, unofficial].
- TriangleBody wall with default ShaftCulling(): 43.8 s (main) vs 2.3 s (PR), a 19.0x speed-up [S2, unofficial].
- Walk alone measured against array walk on 200,000 rays: 16.9-37.3x speed-up across two scenes and three resolutions [S2, unofficial].

**Scaling:**
- The method scales well with the number of rays due to parallel execution via `prange` [S2, unofficial].
- Performance is less sensitive to grid refinement compared to the array walk, as the cost is dominated by triangle tests rather than bookkeeping [S1, S2, unofficial].

**Strengths and limitations:**
- Strengths: Significant speed-up over array-based approaches, reduced memory usage, no need for `work_limit` parameter [S1, S2, unofficial].
- Limitations: Initial compilation overhead (~2 seconds), requires Numba dependency [S2, unofficial].

**When to use it and when not:**
- Use when performance is critical and the scene has many rays with sparse triangle intersections [S1, S2, unofficial].

## Background
**Origin:**
- Introduced by ctdegroot in Pull Request #571 to the DeGrootResearchGroup/aquaflux repository, dated Sep 26, 2026 [S2, unofficial].

**History and development:**
- The method was developed to address the high bookkeeping cost of the numpy array walk, which accounted for ~150-180 ns per ray per voxel step [S1, S2, unofficial].
- It was motivated by the observation that production ray tracers like Embree achieve speed through compiled per-ray traversal [S2, unofficial].

**Where it is used:**
- Used in the aquaflux repository for radiation simulation and ray tracing applications [S1, S2, unofficial].

## Sources
[S1] Radiation: the grid walk's cost is the distance travelled, not the triangles tested — start from the near end and skip empty space, https://github.com/DeGrootResearchGroup/aquaflux/issues/503, fetched 2026-10-25 (unofficial)
[S2] Radiation: walk the triangle grid in one compiled loop per ray (Numba), 14-22x on the mask builds, https://github.com/DeGrootResearchGroup/aquaflux/pull/571, fetched 2026-10-25 (unofficial)
