# TSDF-to-Opacity Pruning


## Overview
TSDF-to-Opacity Pruning converts Signed Distance Field (SDF) values into volumetric opacity and removes voxels with low opacity to reduce memory usage and rendering cost [S1, unofficial]. It solves the problem of excessive voxel density in surface reconstruction by retaining only voxels contributing significantly to the visual appearance [S1, unofficial]. It differs from density-based pruning by using a geometric prior (TSDF) to determine occupancy, making it suitable for surface-centric representations rather than homogeneous volume data [S2].

## How it works
**Inputs:** A 3D grid of TSDF values ($F$), where negative values indicate inside the surface and positive values outside [S1, unofficial].
**Outputs:** A pruned sparse voxel structure (e.g., Octree) containing only voxels with opacity above a threshold [S1, unofficial].

**Data Structures:**
The input is a regular grid. The output is a sparse structure where nodes are created only for voxels passing the opacity test [S1, unofficial].

**Steps:**
1. **Map TSDF to Opacity:** Convert each voxel's signed distance $F$ to an opacity value $\alpha$ using either a sigmoid mapping ($\phi_{sig}$) or a bell mapping ($\phi_{bell}$) [S1, unofficial].
   * Sigmoid mapping: $\alpha = \frac{1}{1 + \exp(F/\beta)}$ [S1, unofficial].
   * The parameter $\beta$ controls the transition sharpness [S1, unofficial]. It is calibrated such that a voxel at a specific distance $-a$ (inside the surface) reaches a prescribed opacity $p$, yielding $\beta = -a / \ln(1 - p)$ [S1, unofficial].
   * The bell mapping concentrates opacity more tightly around the surface than $\phi_{sig}$ [S1, unofficial].
2. **Rescale Opacity:** Rescale the resulting $\alpha$ values to a specified range $[\alpha_{min}, \alpha_{max}]$ [S1, unofficial].
3. **Threshold Comparison:** Compare each voxel's rescaled opacity against a predefined threshold $\alpha_{thresh}$ [S1, unofficial].
4. **Prune:** Remove (do not store) any voxel where $\alpha < \alpha_{thresh}$ [S1, unofficial].

**Parameters:**
* $\alpha_{thresh}$: The opacity threshold. The specific value is not given in the sources, but it determines the sparsity of the resulting octree [S1, unofficial].
* $\beta$: Transition sharpness parameter [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Precision:** The choice of mapping function affects sparsity. $\phi_{bell}$ typically produces fewer above-threshold voxels (a thinner band) than $\phi_{sig}$ at the same threshold, leading to a sparser octree [S1, unofficial].
* **Boundaries:** Voxels exactly on the zero-crossing ($F=0$) will have an opacity of 0.5 in the sigmoid function (if $\beta > 0$) [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def tsdf_to_opacity_pruning(tsdf_grid, beta, alpha_min, alpha_max, alpha_thresh):
    """
    Prunes a TSDF grid based on opacity threshold.
    
    Args:
        tsdf_grid: 3D array of signed distance values.
        beta: Sharpness parameter for sigmoid mapping.
        alpha_min: Minimum opacity value after rescaling.
        alpha_max: Maximum opacity value after rescaling.
        alpha_thresh: Pruning threshold.
        
    Returns:
        List of voxel coordinates (x, y, z) that are kept.
    """
    kept_voxels = []
    
    # Iterate over all voxels in the grid
    for x in range(tsdf_grid.shape[0]):
        for y in range(tsdf_grid.shape[1]):
            for z in range(tsdf_grid.shape[2]):
                f = tsdf_grid[x, y, z]
                
                # Step 1: Map TSDF to Opacity using Sigmoid
                opacity = 1.0 / (1.0 + math.exp(f / beta))
                
                # Step 2: Rescale opacity to [alpha_min, alpha_max]
                # Linear rescaling from the natural [0, 1] range of the sigmoid
                opacity_rescaled = alpha_min + opacity * (alpha_max - alpha_min)
                
                # Step 3 & 4: Compare and Prune
                if opacity_rescaled >= alpha_thresh:
                    kept_voxels.append((x, y, z))
                    
    return kept_voxels
```

## Subtopics

### Density Threshold Pruning
This variant thresholds raw density values rather than TSDF-derived opacity [S2]. It is used for aggressive pruning in bounded scenes with solid surfaces [S2]. A typical density threshold is $\alpha = 0.3$ with a grid resolution of $1024^3$ [S2]. It is less suitable for complex real-world scenes with transparency or reflection, as it can cause box-like artifacts in VR [S2].

## Operating characteristics
* **Time Complexity:** Linear with respect to the number of voxels in the input grid $O(N)$, as each voxel is processed once [G].
* **Memory Complexity:** Proportional to the number of voxels with opacity above the threshold. The sparsity depends heavily on the threshold and mapping function [G].
* **Performance:** Aggressive pruning (e.g., density threshold 0.3) can approximately double FPS by reducing the number of rendered pixels/voxels, though per-frame overhead may limit gains at very low resolutions [S2].
* **Strengths:** Effective for surface reconstruction; reduces memory footprint significantly for solid objects [S1, unofficial][S2].
* **Limitations:** Aggressive pruning fails on complex scenes (reflective, transparent, unbounded) and introduces artifacts in VR [S2]. The choice of mapping function ($\phi_{sig}$ vs $\phi_{bell}$) impacts the resulting sparsity and visual quality [S1, unofficial].

## Background
This method is derived from sparse-voxel surface reconstruction techniques, specifically those utilizing structured priors for TSDF integration [S1, unofficial][S2]. It is commonly used in NeRF-based and implicit surface reconstruction pipelines to optimize the storage and rendering of high-resolution volumetric data [S2].

## Sources
[S1] Advancing Structured Priors for Sparse-Voxel Surface Reconstruction, https://doi.org/10.48550/arxiv.2601.17720, fetched 2026-10-26 (unofficial)
[S2] VR-NeRF: High-Fidelity Virtualized Walkable Spaces, https://doi.org/10.1145/3610548.3618139, fetched 2026-10-28
