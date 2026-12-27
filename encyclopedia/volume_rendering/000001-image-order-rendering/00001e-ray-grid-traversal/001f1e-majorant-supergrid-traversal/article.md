# Majorant Supergrid Traversal

Also called: Majorant Supergrid for Medium Traversal, Supergrid DDA

## Overview
Majorant Supergrid Traversal is a medium traversal technique that uses a supergrid to allow empty and thin regions to be crossed in far fewer null collisions than paying for the densest voxel in the volume [S1, unofficial]. It builds on [Ray-grid traversal](17-ray-grid-traversal.md) by replacing a single global majorant extinction bound with a spatially varying one on a coarse grid, reducing the overhead of null-collision sampling in heterogeneous media [S1, unofficial]. Unlike [Woodcock Tracking with Macrocell Majorant](986-woodcock-tracking-with-macrocell-majorant.md), which may use fixed macrocells, this method uses a downsampled supergrid with a configurable resolution factor to bound local extinction [S1, unofficial].

## How it works
The method combines a Digital Differential Analyzer (DDA) traversal with a null-collision sampling loop, fused into a single iteration when a supergrid is active [S1, unofficial]. It requires a majorant extinction field defined on a supergrid, which is a downsampled version of the high-resolution medium grid [S1, unofficial]. Exact construction and storage details of the supergrid are not given in the sources.

**Inputs and Outputs:**
- Input: Ray origin $\mathbf{o}$, direction $\mathbf{d}$, high-resolution extinction/scattering data, supergrid resolution factor $R$, majorant safety factor $M$ [S1, unofficial].
- Output: Sequence of interaction points or null collisions along the ray [G].

**Data Structures:**
- **Supergrid:** A downsampled grid providing a spatially varying majorant bound for the null-collision method [S1, unofficial].
- **Majorant:** The local sampling bound is derived from the supergrid value scaled by the safety factor [S1, unofficial].

**Parameters:**
- `majorant_resolution_factor` ($R$): Controls supergrid resolution. Default value is 8 [S1, unofficial].
- `majorant_factor` ($M$): Safety factor for the majorant. Default value is 1.2 [S1, unofficial].

**Algorithm Steps:**
1. **Initialize DDA state:** Compute step directions, distance deltas per voxel, and initial distances to the next boundaries using standard DDA logic [G].
2. **Fused Loop:** While the ray remains within grid bounds, determine the current supergrid cell, retrieve the local majorant bound, and sample a null collision distance [G].
3. **Event Comparison:** Compare the sampled null collision distance with the distance to the next DDA boundary. If the collision occurs inside the current DDA cell, advance the ray by the sampled distance, sample a real interaction with probability $\sigma_s / \sigma_{t,\text{local}}$, record the event, and update the entry parameter [G]. If the collision distance exceeds the cell exit, advance the ray to the next DDA boundary, update the current supergrid cell, and repeat [S1, unofficial].
4. **Precision Handling:** To preserve exact ties and avoid drift, $t_{\max}$ is recomputed from the new boundary coordinate rather than using incremental additions .

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def majorant_supergrid_traversal(ray_origin, ray_direction, supergrid, majorant_factor, voxel_size, bounds_min, bounds_max, resolution_factor, max_steps):
    # 1. DDA Initialization
    step = []
    t_delta = []
    for i in range(3):
        if ray_direction[i] > 0:
            step.append(1)
            t_delta.append(voxel_size / ray_direction[i])
        elif ray_direction[i] < 0:
            step.append(-1)
            t_delta.append(-voxel_size / ray_direction[i])
        else:
            step.append(0)
            t_delta.append(float('inf'))

    # Initial voxel index, clamped to grid dimensions
    grid_dims = [int(math.ceil((bounds_max[i] - bounds_min[i]) / voxel_size)) for i in range(3)]
    voxel = []
    for i in range(3):
        idx = int(math.floor((ray_origin[i] - bounds_min[i]) / voxel_size))
        voxel.append(max(0, min(idx, grid_dims[i] - 1)))

    # Initial t_max: distance to first boundary
    t_max = []
    for i in range(3):
        if step[i] != 0:
            boundary = bounds_min[i] + (voxel[i] + step[i]) * voxel_size
            t_max.append((boundary - ray_origin[i]) / ray_direction[i])
        else:
            t_max.append(float('inf'))

    t_entry = 0.0
    visited = []

    for _ in range(max_steps):
        # Check bounds
        if not all(bounds_min[i] <= ray_origin[i] + t_entry * ray_direction[i] <= bounds_max[i] for i in range(3)):
            break

        # Map voxel to supergrid cell
        sg_cell = tuple(v // resolution_factor for v in voxel)
        mu_local = supergrid[sg_cell] * majorant_factor

        # Find axis to advance
        min_idx = t_max.index(min(t_max))
        t_cell_exit = t_max[min_idx]

        # Sample null collision
        u = random.uniform(0.0, 1.0)
        t_null = -math.log(u) / mu_local

        if t_null < t_cell_exit - t_entry:
            # Event inside current DDA cell
            t_event = t_entry + t_null
            visited.append((tuple(voxel), t_entry, t_event))
            t_entry = t_event
            # Recompute voxel and supergrid cell after advancement
            new_voxel = []
            for i in range(3):
                idx = int(math.floor((ray_origin[i] + t_entry * ray_direction[i] - bounds_min[i]) / voxel_size))
                new_voxel.append(max(0, min(idx, grid_dims[i] - 1)))
            voxel = new_voxel
            sg_cell = tuple(v // resolution_factor for v in voxel)
            mu_local = supergrid[sg_cell] * majorant_factor
        else:
            # Advance to DDA boundary
            visited.append((tuple(voxel), t_entry, t_cell_exit))
            voxel[min_idx] += step[min_idx]
            # Recompute t_max from new boundary to avoid precision drift
            if step[min_idx] != 0:
                boundary = bounds_min[min_idx] + (voxel[min_idx] + step[min_idx]) * voxel_size
                t_max[min_idx] = (boundary - ray_origin[min_idx]) / ray_direction[min_idx]
            t_entry = t_cell_exit
            sg_cell = tuple(v // resolution_factor for v in voxel)
            mu_local = supergrid[sg_cell] * majorant_factor

    return visited
```

**Edge Cases:**
- **Homogeneous Medium:** The 'homogeneous' medium type explicitly rejects the supergrid parameter because it cannot honour the spatially varying majorant [S1, unofficial].
- **Zero Extinction:** Stability issues may arise if $\sigma_t$ approaches zero without proper handling of the $\sigma_s / \sigma_t$ ratio [S1, unofficial].

## Subtopics

### [Progressive Null-Tracking with Super-Voxel Grid](23124-progressive-null-tracking-with-super-voxel-grid.md)
A variant that progressively estimates and updates spatially varying bounding extinctions during rendering, making null-tracking resilient to non-bounding extinctions. It builds on [Majorant Supergrid Traversal](1967-majorant-supergrid-traversal.md) by allowing the bounding extinction to adapt to local density variations rather than relying on a single global worst-case bound. Unlike progressive photon mapping or many-light methods, which introduce bias in every iteration (e.g., from blurring or loss of short-range transport), this approach's individual passes become unbiased once a bounding extinction is reached.

## Operating characteristics
- **Performance:** Supergrid traversal is faster than the global majorant approach because it avoids paying `optixTrace` for every null collision, which `prbvolpath` does in its symbolic-loop iteration [S1, unofficial]. In measurements, rendering the same frame at 64 spp with no AD graph, `prbvolpath` took 104.5 s while the supergrid plugin took 72.1 s [S1, unofficial].
- **Memory:** The supergrid adds memory overhead proportional to the downsampled grid size. The archived branch notes that a slot per segment costs about 4.6 GB more than `prbvolpath` at a specific wavefront, while one slot per lane costs 32 MiB more [S1, unofficial].
- **Limitations:** Not applicable to homogeneous media [S1, unofficial]. Stability issues may arise if $\sigma_t$ approaches zero without proper handling of the $\sigma_s / \sigma_t$ ratio [S1, unofficial].

## Background
Implemented in Mitsuba 3 to optimize null-collision sampling in heterogeneous media by fusing the DDA traversal with the null-collision walk in C++ [S1, unofficial]. The integrators always query $\sigma_s$; what is differentiable depends on the parameterization, with the DRT implementation pairing albedo with $\sigma_t$ to decouple the two and keep optimization gradients stable [S1, unofficial].

## Sources
[S1] Sample matching for extinction gradients (review branch), https://github.com/AuroraRyan0301/mitsuba3/pull/1, fetched 2026-10-26 (unofficial)
