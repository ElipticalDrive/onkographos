# Sparse Multi-Scale Grid

Also called: nested backend, nested multi-resolution backend

## Overview
The Sparse Multi-Scale Grid is a volume rendering and projection algorithm for Smoothed Particle Hydrodynamics (SPH) data that assigns particles to a hierarchy of grid levels based on their kernel smoothing length, deposits contributions onto coarser grids, and collapses the hierarchy coarse-to-fine via upsampling to bound per-particle cost [S1, unofficial]. It sets itself apart from single-resolution backends by providing large speedups for simulations with a wide range of smoothing lengths, such as zoom-ins or cosmological boxes including the intergalactic medium (IGM) [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** SPH particle data (positions, masses, smoothing lengths $h$), target output resolution $R$, target cells per kernel diameter $n_{target}$, and hierarchy depth $n_{levels}$ [S1, unofficial].
*   **Outputs:** A rendered volume (3D) or projected image (2D) with density values [S1, unofficial].

**Data Structures:**
The method uses a hierarchical grid structure where occupied cells in a coarse grid point to finer sub-grids, while empty cells are skipped [S1, unofficial]. Bounding boxes of occupied regions are tracked at each level to skip empty areas during the hierarchy collapse [S1, unofficial].

**Parameters:**
*   $n_{target}$: Target number of cells per kernel diameter. Default: 6 [S1, unofficial].
*   $n_{levels}$: Depth of the grid hierarchy. Default: 4 [S1, unofficial].
*   $R$: Output resolution. Must be divisible by $2^{n_{levels}}$; otherwise, a `ValueError` is raised [S1, unofficial].

**Algorithm Steps:**
1.  **Level Assignment:** For each particle, determine the grid level it belongs to based on its smoothing length $h$ [S1, unofficial]. The level is chosen such that the kernel spans approximately $n_{target}$ cells at that level [S1, unofficial].
2.  **Deposit:** Deposit particle contributions (e.g., density) onto the assigned coarser grid level using the appropriate kernel (Wendland-C2) [S1, unofficial].
3.  **Collapse (Upsampling):** Collapse the hierarchy from coarse to fine [S1, unofficial].
    *   For 3D volume rendering, use trilinear interpolation during upsampling [S1, unofficial].
    *   For 2D projection, use bilinear interpolation during upsampling [S1, unofficial].
    *   Only visit cells within the tracked bounding boxes of occupied regions [S1, unofficial].
4.  **Periodic Wrapping:** Handle periodic boundary conditions per image, but only for images where the kernel overlaps the region [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def sparse_multi_scale_grid(particles, resolution, n_target=6, n_levels=4, dimension=3):
    """
    Render SPH data using the Sparse Multi-Scale Grid method.
    
    Args:
        particles: List of particle data (pos, mass, h).
        resolution: Output resolution R.
        n_target: Target cells per kernel diameter.
        n_levels: Hierarchy depth.
        dimension: 2 for projection, 3 for volume rendering.
        
    Returns:
        Rendered grid (3D) or image (2D).
    """
    if resolution % (2 ** n_levels) != 0:
        raise ValueError("Resolution must be divisible by 2**n_levels")

    # Initialize hierarchy grids (coarsest to finest)
    # Level L cell size: C_L = resolution / 2^(n_levels - 1 - L)
    grid_levels = []
    for L in range(n_levels):
        cells = int(resolution / (2 ** (n_levels - 1 - L)))
        grid_levels.append(np.zeros((cells,) * dimension))

    occupied_bboxes = [None] * n_levels

    # Step 1 & 2: Assign level and deposit
    for p in particles:
        h = p.smoothing_length
        # Diameter = 2h. Target cells spanned = n_target.
        # C_L approx 2h / n_target => resolution / 2^(n_levels-1-L) approx 2h / n_target
        # L = n_levels - 1 - log2(n_target * resolution / (2 * h))
        L = int(round(n_levels - 1 - math.log2(n_target * resolution / (2 * h))))
        L = max(0, min(n_levels - 1, L))

        # Deposit particle mass/density to grid_levels[L]
        cell_size = resolution / (2 ** (n_levels - 1 - L))
        idx = [int(pos / cell_size) for pos in p.position]
        grid_levels[L][tuple(idx)] += p.mass

        # Update bounding box
        if occupied_bboxes[L] is None:
            occupied_bboxes[L] = (idx, idx)
        else:
            occupied_bboxes[L] = (
                tuple(min(a, b) for a, b in zip(occupied_bboxes[L][0], idx)),
                tuple(max(a, b) for a, b in zip(occupied_bboxes[L][1], idx))
            )

    # Step 3: Collapse coarse-to-fine via upsampling
    for L in range(n_levels - 1):
        coarse = grid_levels[L]
        fine = grid_levels[L + 1]
        bbox = occupied_bboxes[L]
        if bbox is None:
            continue

        # Upsample coarse grid to fine grid within bbox
        # 3D uses trilinear, 2D uses bilinear
        if dimension == 3:
            # Standard trilinear interpolation from coarse to fine within bbox [G]
            upsample_3d(coarse, fine, bbox)
        else:
            # Standard bilinear interpolation from coarse to fine within bbox [G]
            upsample_2d(coarse, fine, bbox)

        # Update fine level bbox from upsampled data
        occupied_bboxes[L + 1] = expand_bbox(coarse_bbox=bbox, factor=2)

    return grid_levels[n_levels - 1]

def upsample_3d(coarse, fine, bbox):
    # Standard trilinear interpolation [G]
    pass

def upsample_2d(coarse, fine, bbox):
    # Standard bilinear interpolation [G]
    pass

def expand_bbox(coarse_bbox, factor):
    # Expand bounding box coordinates by upsampling factor
    return (tuple(i * factor for i in coarse_bbox[0]), tuple(i * factor + (factor - 1) for i in coarse_bbox[1]))
```

**Edge Cases and Pitfalls:**
*   If $n_{target}$ or $n_{levels}$ are set while using a backend other than 'nested', a `UserWarning` is raised [S1, unofficial].
*   Periodic wrapping is handled per image, but only for images where the kernel overlaps the region [S1, unofficial].
*   Resolution must be divisible by $2^{n_{levels}}$; otherwise, a `ValueError` is raised [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The per-particle cost is bounded at $O(n_{target}^3)$ for 3D volume rendering and $O(n_{target}^2)$ for 2D projection, regardless of the smoothing length [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Projecting 200k particles with smoothing lengths spread over ~3 decades at $1024^2$ resolution on 32 threads takes 0.12 s with the nested backend versus 1.2 s with the fast backend [S1, unofficial].
*   **Strengths:** Large speedups for simulations with a wide range of smoothing lengths (e.g., zoom-ins, cosmological boxes including the IGM) compared to single-resolution backends [S1, unofficial].
*   **Limitations:** Requires resolution to be divisible by $2^{n_{levels}}$. Periodic wrapping is limited to images where the kernel overlaps the region [S1, unofficial].
*   **When to use:** Use for SPH data with a wide dynamic range in smoothing lengths [S1, unofficial].
*   **When not to use:** Use single-resolution backends if smoothing lengths are uniform or if resolution constraints cannot be met [S1, unofficial].

## Background
The Sparse Multi-Scale Grid algorithm was implemented by Benítez-Llambay in 2025 as a new "nested" backend for the `swiftsimio` library for both 3D volume rendering and 2D projection of SPH data [S1, unofficial]. It builds on the principles of hierarchical uniform subdivision and ray-grid traversal shared by its parent family [G].

## Sources
[S1] Add nested multi-resolution backend for volume rendering and projection, https://github.com/SWIFTSIM/swiftsimio/pull/337, fetched 2026-10-26 (unofficial)
