# Sparse Multi-Scale Grid

Also called: nested backend, nested multi-resolution backend

## Overview
The Sparse Multi-Scale Grid is a volume rendering and projection algorithm for Smoothed Particle Hydrodynamics (SPH) data that assigns particles to a hierarchy of grid levels based on their kernel smoothing length, deposits contributions onto coarser grids, and collapses the hierarchy coarse-to-fine via upsampling to bound per-particle cost [S1, unofficial]. It sets itself apart from single-resolution backends by providing large speedups for simulations with a wide range of smoothing lengths, such as zoom-ins or cosmological boxes including the intergalactic medium (IGM) [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** SPH particle data (positions, masses, smoothing lengths $h$), target output resolution $R$, target cells per kernel diameter $n_{target}$, and hierarchy depth $n_{levels}$ [S1, unofficial].
*   **Outputs:** A rendered volume (3D) or projected image (2D) where the per-particle cost is bounded regardless of $h$ [S1, unofficial].

**Data Structures:**
The method uses a hierarchical grid structure [G]. The root grid (Level 0) has a resolution determined by the global bounds and $n_{levels}$ [G]. Each level $l$ has a cell size $s_l$ [G]. The hierarchy is collapsed from coarse to fine [S1, unofficial]. Bounding boxes of occupied regions are tracked to skip empty areas during the collapse phase [S1, unofficial].

**Parameters:**
*   $n_{target}$: Target number of cells per kernel diameter. Default: 6 [S1, unofficial].
*   $n_{levels}$: Depth of the grid hierarchy. Default: 4 [S1, unofficial].
*   $R$: Output resolution. Must be divisible by $2^{n_{levels}}$; otherwise, a `ValueError` is raised [S1, unofficial].

**Algorithm Steps:**
1.  **Level Assignment:** For each particle with smoothing length $h$, determine the grid level $l$ such that the kernel spans approximately $n_{target}$ cells at that level [S1, unofficial].
2.  **Deposit:** Deposit particle contributions onto the assigned grid level using the Wendland-C2 kernel [S1, unofficial].
3.  **Collapse:** Collapse the hierarchy from coarse to fine by upsampling the data [S1, unofficial]. For each level $l$ from $0$ to $n_{levels}-1$, upsample the data from level $l$ to level $l+1$ [S1, unofficial]. Use trilinear interpolation for 3D volume rendering and bilinear interpolation for 2D projection [S1, unofficial]. Bounding boxes ensure only occupied regions are visited [S1, unofficial].
4.  **Final Readout:** Read the final data from the finest level ($n_{levels}$) to produce the output [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sparse_multi_scale_grid(particles, resolution, n_target=6, n_levels=4, domain_size=1.0):
    """
    Renders SPH data using a sparse multi-scale grid.
    
    Args:
        particles: List of dicts/objects with keys: pos (x,y,z), h, mass.
        resolution: Integer, output resolution. Must be divisible by 2**n_levels.
        n_target: Target cells per kernel diameter.
        n_levels: Depth of the hierarchy.
        domain_size: Physical size of the normalized domain [0, domain_size].
        
    Returns:
        Rendered grid (3D) or image (2D).
    """
    # Validate resolution
    if resolution % (2 ** n_levels) != 0:
        raise ValueError(f"Resolution {resolution} must be divisible by 2**{n_levels}")

    # Initialize hierarchy grids: level 0 is coarsest, level n_levels is finest
    grids = []
    for l in range(n_levels + 1):
        res_l = resolution * (2 ** l)
        grids.append([[0.0] * res_l for _ in range(res_l * res_l)])  # Flattened 3D array

    # Track occupied bounding boxes per level: list of (min_idx, max_idx) tuples
    occupied = [None] * (n_levels + 1)

    # Step 1 & 2: Assign level and deposit
    for p in particles:
        h = p.h
        pos = p.pos
        mass = p.mass

        # Determine level l such that h corresponds to ~n_target cells
        # Cell size at level l = domain_size / (resolution * 2^l)
        # We want h / cell_size_l ≈ n_target  =>  l ≈ log2((h * resolution * n_target) / domain_size)
        l = int(round(math.log2((h * resolution * n_target) / domain_size)))
        l = max(0, min(l, n_levels))

        # Deposit particle onto grid[l] using Wendland-C2 kernel
        cell_size_l = domain_size / (resolution * (2 ** l))
        kernel_radius = h
        min_idx = max(0, int(math.floor((pos[0] - kernel_radius) / cell_size_l)))
        max_idx = min(len(grids[l]), int(math.ceil((pos[0] + kernel_radius) / cell_size_l)))
        
        for i in range(min_idx, max_idx):
            for j in range(min_idx, max_idx):
                for k in range(min_idx, max_idx):
                    dx = (i + 0.5) * cell_size_l - pos[0]
                    dy = (j + 0.5) * cell_size_l - pos[1]
                    dz = (k + 0.5) * cell_size_l - pos[2]
                    dist = math.sqrt(dx*dx + dy*dy + dz*dz)
                    if dist < h:
                        q = dist / h
                        w = (1 - q)**2 * (1 + 2*q)  # Wendland-C2
                        grids[l][i * res_l * res_l + j * res_l + k] += mass * w / (cell_size_l ** 3)

        # Update bounding box for this level
        if occupied[l] is None:
            occupied[l] = (min_idx, max_idx)
        else:
            occupied[l] = (min(occupied[l][0], min_idx), max(occupied[l][1], max_idx))

    # Step 3: Collapse hierarchy coarse-to-fine
    for l in range(n_levels):
        if occupied[l] is None:
            continue
        min_i, max_i = occupied[l]
        coarse_data = [grids[l][i] for i in range(min_i, max_i)]
        
        # Upsample to finer resolution (trilinear interpolation)
        fine_data = [[0.0] * (len(coarse_data) * 2) for _ in range(len(coarse_data) * 2 * len(coarse_data[0]) * 2)]
        for i in range(len(coarse_data)):
            for j in range(len(coarse_data[0])):
                for k in range(len(coarse_data[0])):
                    val = coarse_data[i][j]
                    # Trilinear upsampling accumulation
                    fine_data[(i*2)*stride + (j*2)*stride + (k*2)] += val
                    fine_data[(i*2+1)*stride + (j*2)*stride + (k*2)] += val
                    fine_data[(i*2)*stride + (j*2+1)*stride + (k*2)] += val
                    fine_data[(i*2)*stride + (j*2)*stride + (k*2+1)] += val
                    fine_data[(i*2+1)*stride + (j*2+1)*stride + (k*2)] += val
                    fine_data[(i*2+1)*stride + (j*2)*stride + (k*2+1)] += val
                    fine_data[(i*2)*stride + (j*2+1)*stride + (k*2+1)] += val
                    fine_data[(i*2+1)*stride + (j*2+1)*stride + (k*2+1)] += val
        stride = len(coarse_data[0]) * 2
        
        # Add to existing data in grids[l+1] (accumulation)
        for i in range(len(fine_data)):
            grids[l+1][min_i*2*stride + i] += fine_data[i]

    # Step 4: Return finest grid
    return grids[n_levels]
```

**Edge Cases and Pitfalls:**
*   If $n_{target}$ or $n_{levels}$ are set while using a backend other than 'nested', a `UserWarning` is raised [S1, unofficial].
*   Periodic wrapping is handled per image, but only for images where the kernel overlaps the region [S1, unofficial].
*   Resolution must be divisible by $2^{n_{levels}}$; otherwise, a `ValueError` is raised [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The per-particle cost is bounded at $O(n_{target}^3)$ for 3D volume rendering and $O(n_{target}^2)$ for 2D projection, regardless of the smoothing length $h$ [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Projecting 200k particles with smoothing lengths spread over ~3 decades at $1024^2$ resolution on 32 threads takes 0.12 s with the nested backend versus 1.2 s with the fast backend [S1, unofficial].
*   **Strengths:** Large speedups for simulations with a wide range of smoothing lengths (e.g., zoom-ins, cosmological boxes including the IGM) compared to single-resolution backends [S1, unofficial].
*   **Limitations:** Requires resolution to be divisible by $2^{n_{levels}}$ and limits periodic wrapping to kernel overlaps [S1, unofficial].

## Background
The Sparse Multi-Scale Grid algorithm was implemented as a new "nested" backend for both 3D volume rendering and 2D projection of SPH data in the `swiftsimio` library [S1, unofficial]. It is based on the work of Benítez-Llambay (2025) [S1, unofficial]. The implementation includes serial and parallel (Numba prange, per-thread private hierarchies) versions [S1, unofficial].

## Sources
[S1] Add nested multi-resolution backend for volume rendering and projection, https://github.com/SWIFTSIM/swiftsimio/pull/337, fetched 2026-10-26 (unofficial)
