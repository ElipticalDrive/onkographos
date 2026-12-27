# Sparse Multi-Scale Grid

Also called: nested backend, nested multi-resolution backend

## Overview
The Sparse Multi-Scale Grid is a volume rendering and projection algorithm for Smoothed Particle Hydrodynamics (SPH) data that assigns particles to a hierarchy of grid levels based on their kernel smoothing length, deposits contributions onto coarser grids, and collapses the hierarchy coarse-to-fine via upsampling to bound per-particle cost [S1, unofficial]. It builds on [Multi-level Grid Structures](6354-multi-level-grid-structures.md) and sets itself apart from single-resolution backends by providing large speedups for simulations with a wide range of smoothing lengths, such as zoom-ins or cosmological boxes including the intergalactic medium (IGM) [S1, unofficial].

## How it works
**Inputs:** SPH particle data (positions, smoothing lengths $h$, and physical quantities to render), target output resolution $R$, hierarchy depth $n_{levels}$, and target cells per kernel diameter $n_{target}$ [S1, unofficial].
**Outputs:** A rendered volume (3D voxel grid) or 2D projection (pixel grid) [S1, unofficial].

**Data Structures:**
The method uses a hierarchical grid structure where Level 0 is the coarsest and Level $n_{levels}-1$ is the finest [G]. Each level is a uniform axis-aligned grid [G]. The hierarchy is represented explicitly via arrays of grids, with bounding boxes tracking occupied regions to skip empty areas during the collapse phase [S1, unofficial].

**Parameters:**
- $n_{target}$: Target number of cells per kernel diameter. Default: 6 [S1, unofficial].
- $n_{levels}$: Depth of the grid hierarchy. Default: 4 [S1, unofficial].
- $R$: Output resolution. Must be divisible by $2^{n_{levels}}$ [S1, unofficial].

**Steps:**
1. **Level Assignment:** For each particle, determine the grid level it belongs to based on its smoothing length $h$. The level is chosen such that the kernel spans approximately $n_{target}$ cells at that level [S1, unofficial].
2. **Deposit:** Deposit the particle's contribution onto the assigned coarser grid level. This involves scattering the particle's value to the grid cells covering its kernel support at that specific level [S1, unofficial].
3. **Bounding Box Tracking:** Track the bounding boxes of occupied regions at each level to identify which parts of the grid hierarchy contain data [S1, unofficial].
4. **Hierarchy Collapse (Upsampling):** Collapse the hierarchy from coarse to fine. This involves upsampling the data from coarser levels to finer levels. For 3D volume rendering, use trilinear interpolation during upsampling. For 2D projection, use bilinear interpolation during upsampling. Only visited regions within the tracked bounding boxes are processed [S1, unofficial].
5. **Final Output:** The finest level grid constitutes the final rendered output [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sparse_multi_scale_grid(particles, resolution, n_levels=4, n_target=6, mode='3d'):
    if resolution % (2 ** n_levels) != 0:
        raise ValueError(f"Resolution {resolution} must be divisible by 2**{n_levels}")

    grids = []
    for level in range(n_levels):
        size = resolution // (2 ** (n_levels - 1 - level))
        if mode == '3d':
            grids.append([[[0.0] * size for _ in range(size)] for _ in range(size)])
        else:
            grids.append([[0.0] * size for _ in range(size)])

    bboxes = [None] * n_levels
    dim = 3 if mode == '3d' else 2

    # Wendland-C2 kernel [G]
    def wendland_c2(r, h):
        q = r / h
        if q < 1.0:
            return (1.0 - q) ** 2 * (1.0 + 2.0 * q)
        return 0.0

    for particle in particles:
        h = particle['h']
        pos = particle['pos']
        val = particle['value']

        target_size = n_target * resolution / (2 * h)
        best_level = 0
        min_diff = float('inf')
        for l in range(n_levels):
            size_l = resolution // (2 ** (n_levels - 1 - l))
            diff = abs(size_l - target_size)
            if diff < min_diff:
                min_diff = diff
                best_level = l

        level = best_level
        grid = grids[level]
        size = len(grid) if dim == 2 else len(grid[0])
        voxel_size = resolution / size
        grid_pos = [p / voxel_size for p in pos]
        kernel_radius_cells = h / voxel_size

        min_idx = [max(0, math.floor(grid_pos[d] - kernel_radius_cells)) for d in range(dim)]
        max_idx = [min(size - 1, math.ceil(grid_pos[d] + kernel_radius_cells)) for d in range(dim)]

        if bboxes[level] is None:
            bboxes[level] = (min_idx, max_idx)
        else:
            bboxes[level] = (
                [min(bboxes[level][0][d], min_idx[d]) for d in range(dim)],
                [max(bboxes[level][1][d], max_idx[d]) for d in range(dim)]
            )

        if dim == 3:
            for i in range(min_idx[0], max_idx[0] + 1):
                for j in range(min_idx[1], max_idx[1] + 1):
                    for k in range(min_idx[2], max_idx[2] + 1):
                        cell_center = [(idx + 0.5) * voxel_size for idx in [i, j, k]]
                        dist = math.sqrt(sum((pos[d] - cell_center[d])**2 for d in range(3)))
                        weight = wendland_c2(dist, h)
                        grid[i][j][k] += val * weight
        else:
            for i in range(min_idx[0], max_idx[0] + 1):
                for j in range(min_idx[1], max_idx[1] + 1):
                    cell_center = [(idx + 0.5) * voxel_size for idx in [i, j]]
                    dist = math.sqrt(sum((pos[d] - cell_center[d])**2 for d in range(2)))
                    weight = wendland_c2(dist, h)
                    grid[i][j] += val * weight

    for level in range(1, n_levels):
        coarse_grid = grids[level-1]
        fine_grid = grids[level]
        coarse_bbox = bboxes[level-1]
        if coarse_bbox is None:
            continue

        factor = 2
        coarse_min, coarse_max = coarse_bbox
        fine_min = [c * factor for c in coarse_min]
        fine_max = [(c + 1) * factor - 1 for c in coarse_max]
        size = len(fine_grid) if dim == 2 else len(fine_grid[0])
        fine_min = [max(0, c) for c in fine_min]
        fine_max = [min(size - 1, c) for c in fine_max]

        for i in range(fine_min[0], fine_max[0] + 1):
            if dim == 3:
                for j in range(fine_min[1], fine_max[1] + 1):
                    for k in range(fine_min[2], fine_max[2] + 1):
                        ci, cj, ck = i // factor, j // factor, k // factor
                        fx, fy, fz = (i % factor) / factor, (j % factor) / factor, (k % factor) / factor
                        w000 = coarse_grid[ci][cj][ck]
                        w100 = coarse_grid[min(ci+1, size-1)][cj][ck]
                        w010 = coarse_grid[ci][min(cj+1, size-1)][ck]
                        w001 = coarse_grid[ci][cj][min(ck+1, size-1)]
                        w110 = coarse_grid[min(ci+1, size-1)][min(cj+1, size-1)][ck]
                        w101 = coarse_grid[min(ci+1, size-1)][cj][min(ck+1, size-1)]
                        w011 = coarse_grid[ci][min(cj+1, size-1)][min(ck+1, size-1)]
                        w111 = coarse_grid[min(ci+1, size-1)][min(cj+1, size-1)][min(ck+1, size-1)]
                        fine_grid[i][j][k] += (
                            (1-fx)*(1-fy)*(1-fz)*w000 +
                            fx*(1-fy)*(1-fz)*w100 +
                            (1-fx)*fy*(1-fz)*w010 +
                            fx*fy*(1-fz)*w110 +
                            (1-fx)*(1-fy)*fz*w001 +
                            fx*(1-fy)*fz*w101 +
                            (1-fx)*fy*fz*w011 +
                            fx*fy*fz*w111
                        )
            else:
                for j in range(fine_min[1], fine_max[1] + 1):
                    ci, cj = i // factor, j // factor
                    fx, fy = (i % factor) / factor, (j % factor) / factor
                    w00 = coarse_grid[ci][cj]
                    w10 = coarse_grid[min(ci+1, size-1)][cj]
                    w01 = coarse_grid[ci][min(cj+1, size-1)]
                    w11 = coarse_grid[min(ci+1, size-1)][min(cj+1, size-1)]
                    fine_grid[i][j] += (
                        (1-fx)*(1-fy)*w00 +
                        fx*(1-fy)*w10 +
                        (1-fx)*fy*w01 +
                        fx*fy*w11
                    )

        if bboxes[level] is None:
            bboxes[level] = (fine_min, fine_max)
        else:
            bboxes[level] = (
                [min(bboxes[level][0][d], fine_min[d]) for d in range(dim)],
                [max(bboxes[level][1][d], fine_max[d]) for d in range(dim)]
            )

    return grids[n_levels - 1]
```

**Edge Cases and Pitfalls:**
- If $n_{target}$ or $n_{levels}$ are set while using a backend other than 'nested', a `UserWarning` is raised [S1, unofficial].
- Resolution must be divisible by $2^{n_{levels}}$; otherwise, a `ValueError` is raised [S1, unofficial].
- Periodic wrapping is handled per image, but only for images where the kernel overlaps the region [S1, unofficial].

## Operating characteristics
- **Time Complexity:** The per-particle cost is bounded at $O(n_{target}^3)$ for 3D volume rendering and $O(n_{target}^2)$ for 2D projection, regardless of the smoothing length [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Measured Performance:** Projecting 200k particles with smoothing lengths spread over ~3 decades at $1024^2$ resolution on 32 threads takes 0.12 s with the nested backend versus 1.2 s with the fast backend [S1, unofficial].
- **Strengths:** Large speedups for simulations with a wide range of smoothing lengths (e.g., zoom-ins, cosmological boxes including the IGM) compared to single-resolution backends [S1, unofficial].
- **Limitations:** Requires a hierarchy depth $n_{levels}$ and target cells $n_{target}$ to be tuned. Resolution constraints apply [S1, unofficial].

## Background
The Sparse Multi-Scale Grid algorithm was implemented as a "nested" backend for the `swiftsimio` library, based on the work by Benítez-Llambay (2025) [S1, unofficial]. It is designed for SPH data visualization, specifically addressing the challenge of rendering particles with widely varying smoothing lengths efficiently [S1, unofficial].

## Sources
[S1] Add nested multi-resolution backend for volume rendering and projection, https://github.com/SWIFTSIM/swiftsimio/pull/337, fetched 2026-10-26 (unofficial)
