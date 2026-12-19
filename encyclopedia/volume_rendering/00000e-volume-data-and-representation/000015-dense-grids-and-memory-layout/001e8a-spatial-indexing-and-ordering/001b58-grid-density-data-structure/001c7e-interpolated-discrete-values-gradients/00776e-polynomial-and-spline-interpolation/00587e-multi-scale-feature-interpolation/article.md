# Multi-scale Feature Interpolation

Also called: HexPlaneField Interpolation

## Overview
Multi-scale feature interpolation combines feature representations from multiple resolution levels to provide a continuous feature field for a query point [S1, unofficial]. It addresses the limitations of single-resolution grids by aggregating information across a hierarchy of grid densities [S1, unofficial]. The method builds on [Polynomial and Spline Interpolation](11104-polynomial-and-spline-interpolation.md) but extends it to a hierarchical scale structure.

## How it works
**Inputs:**
*   `pts`: Tensor of query points with shape $[N, D]$ [S1, unofficial].
*   `ms_grids`: List of feature grids at different scales [S1, unofficial].
*   `num_levels`: Integer specifying the number of scales to combine [S1, unofficial].
*   `concat_features`: Boolean flag determining if features from different scales are concatenated (True) or summed (False) [S1, unofficial].

**Outputs:**
*   Combined feature tensor [S1, unofficial].

**Data Structures:**
The implementation relies on a list of grids `ms_grids` and a list or tensor `multi_scale_interp` to store intermediate scale outputs [S1, unofficial].

**Steps:**
1.  **Coordinate Combinations:** Generate all combinations of coordinates of size `grid_dimensions` from the input point dimensions (`range(pts.shape[-1])`) [S1, unofficial].
2.  **Loop over Scales:** Iterate through `ms_grids` up to `num_levels` [S1, unofficial]. For each scale, initialize `interp_space` to 1.0 [S1, unofficial].
3.  **Combine Scales:** If `concat_features` is True, append `interp_space` to `multi_scale_interp` list [S1, unofficial]. Else, add `interp_space` to the accumulated `multi_scale_interp` tensor [S1, unofficial].
4.  **Final Concatenation:** If `concat_features` is True, concatenate all `multi_scale_interp` tensors along the last dimension (`dim=-1`) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interpolate_ms_features(pts, ms_grids, num_levels, concat_features=True):
    multi_scale_interp = []
    accumulated = None
    # Coordinate Combinations: Generate all combinations of coordinates of size grid_dimensions
    # from the input point dimensions (range(pts.shape[-1])) [S1, unofficial].
    for l in range(num_levels):
        # Loop over Scales: Iterate through ms_grids up to num_levels.
        # For each scale, initialize interp_space to 1.0 [S1, unofficial].
        interp_space = 1.0
        # The source notes do not specify the exact grid sampling and weight computation step.
        # Standard interpolation (e.g., trilinear or Gaussian weighting) updates interp_space here [G].
        if concat_features:
            multi_scale_interp.append(interp_space)
        else:
            if accumulated is None:
                accumulated = interp_space
            else:
                accumulated = accumulated + interp_space
    # Final Concatenation: If concat_features is True, concatenate all multi_scale_interp tensors
    # along the last dimension (dim=-1) [S1, unofficial].
    if concat_features:
        return torch.cat(multi_scale_interp, dim=-1)
    else:
        return accumulated
```

**Parameters:**
*   `num_levels`: Number of scales to process [S1, unofficial].
*   `concat_features`: Controls combination strategy (concatenation vs. summation) [S1, unofficial].
Typical values: Not given in the sources.

**Edge Cases:**
*   Boundary conditions and precision handling: Not given in the sources.

## Subtopics

### 3D Gaussian Feature Interpolation
This variant interpolates features using pre-computed 3D Gaussian parameters rather than a dense grid [S2, unofficial]. It is chosen when the scene representation is sparse or explicitly modeled as Gaussians rather than a voxel grid [S2, unofficial].
*   **Definition:** Interpolates features at query points using Gaussian centers, covariance, and feature vectors [S2, unofficial].
*   **Method:** For each query point, compute Gaussian weights based on the distance to Gaussian centers and the inverse covariance matrix [S2, unofficial]. The interpolated feature is the weighted sum of the features at the Gaussian centers [S2, unofficial].
*   **Data Layout:** Features are stored in `feats_dict['gs_params']` with structure: `feats` $[B, C, K]$, `offsets` $[B, K, 3]$, `det` $[B, K]$, `inv` $[B, K, 3, 3]$ [S2, unofficial].
*   **Comparison:** Unlike Multi-scale Feature Interpolation which aggregates grid cells, this method aggregates Gaussian primitives [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S2] xmed-lab/DIF-Gaussian, https://github.com/xmed-lab/DIF-Gaussian, fetched 2026-10-27 (unofficial)
