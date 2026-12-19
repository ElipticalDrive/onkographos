# Depth Structural Consistency Regularization
Also called: RDSC
## Overview
Depth Structural Consistency Regularization (RDSC) is a geometric regularization term applied during Neural Radiance Field (NeRF) training to enforce continuity constraints on rendered depth maps, leveraging external depth priors such as those from DepthAnythingV2 [S1]. It distinguishes itself from sibling methods by explicitly modeling structural consistency through k-nearest neighbor (KNN) depth comparisons with a boundary tolerance, rather than relying solely on bilateral filtering or pixel-wise smoothness [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $\hat{\mathbf{D}}$: Rendered depth map from the NeRF [S1].
    *   $\mathbf{D}^{V2}$: Prior depth map (e.g., from DepthAnythingV2) [S1].
    *   $k$: Number of nearest neighbors. Not given in the sources.
    *   $m_{ar'}$: Boundary value for minor depth variations. Not given in the sources.
*   **Output:**
    *   $R_{DSC}$: Scalar regularization loss [S1].

**Data Structures:**
*   Depth maps are treated as 2D arrays of floating-point values [G].

**Algorithm:**
1. For each pixel $k_1$ in the rendered depth map $\hat{\mathbf{D}}$:
    a. Identify the corresponding spatial location in the prior depth map $\mathbf{D}^{V2}$ [G].
    b. Define a small local spatial region around $k_1$ in $\mathbf{D}^{V2}$ [S1].
    c. Find the $k$-nearest neighbors $d^{V2}_{k_2}$ based on depth values within this region [S1].
    d. For each neighbor $k_2$, compute the hinge loss: $\max(|d^{r}_{k_1} - d^{V2}_{k_2}| - m_{ar'}, 0)$ [S1].
    e. Sum the hinge losses for all neighbors in the region [S1].
2. Sum the results from step 1 over all pixels $k_1$ to obtain $R_{DSC}$ [S1].

**Formula:**
$$
R_{DSC} = \sum_{k_1} \sum_{d^{V2}_{k_2} \in KNN(\cdot)} \max(|d^{r}_{k_1} - d^{V2}_{k_2}| - m_{ar'}, 0)
$$
Where:
*   $k_1$ indexes pixels in the rendered depth map [S1].
*   $d^{r}_{k_1}$ is the rendered depth value at pixel $k_1$ [S1].
*   $KNN(\cdot)$ returns the $k$-nearest neighbors based on depth values within a small region [S1].
*   $d^{V2}_{k_2}$ is the depth value of a neighbor in the prior map [S1].
*   $m_{ar'}$ is a small boundary value accounting for minor depth variations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_rdsc_loss(rendered_depth, prior_depth, k_neighbors, boundary_value, region_radius):
    # region_radius not given in sources [G]
    if not rendered_depth or not rendered_depth[0]:
        return 0.0
    loss = 0.0
    h = len(rendered_depth)
    w = len(rendered_depth[0])
    
    for i in range(h):
        for j in range(w):
            current_rendered_depth = rendered_depth[i][j]
            
            # Define local region bounds in prior_depth
            y_min = max(0, i - region_radius)
            y_max = min(h, i + region_radius + 1)
            x_min = max(0, j - region_radius)
            x_max = min(w, j + region_radius + 1)
            
            # Collect depth values in the local window
            local_prior_depths = []
            for yi in range(y_min, y_max):
                for xi in range(x_min, x_max):
                    local_prior_depths.append(prior_depth[yi][xi])
            
            # Find k-nearest neighbors based on depth value similarity
            # Sort by absolute difference from current rendered depth
            diffs = [abs(d - current_rendered_depth) for d in local_prior_depths]
            sorted_indices = sorted(range(len(diffs)), key=lambda idx: diffs[idx])
            k_indices = sorted_indices[:k_neighbors]
            k_neighbors_depths = [local_prior_depths[idx] for idx in k_indices]
            
            # Compute hinge loss for each neighbor and accumulate
            for neighbor_depth in k_neighbors_depths:
                diff = abs(current_rendered_depth - neighbor_depth)
                hinge = diff - boundary_value
                if hinge > 0.0:
                    loss += hinge
                    
    return loss
```

**Parameters:**
*   $k$: Number of nearest neighbors. Not given in the sources.
*   $m_{ar'}$: Boundary value. Not given in the sources.
*   Region size for KNN search: Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **Precision:** Depth values must be consistent in scale between rendered and prior maps [G].
*   **Boundaries:** Pixels near image borders may have fewer neighbors; the local window bounds are clamped to the image dimensions [G].
*   **Degenerate Input:** If the prior depth map is noisy, KNN may select outliers; robust KNN or filtering may be needed [G].

## Subtopics

### [Patch-Based Depth Regularization](10369-patch-based-depth-regularization.md)
Uses bilateral or joint bilateral filters to smooth depth maps while preserving edges, differing from RDSC's KNN-based structural consistency.

## Operating characteristics
*   **Time Complexity:** Depends on the number of pixels, $k$, and the region size for KNN search [G]. Not given in the sources.
*   **Memory Complexity:** Requires storage for rendered and prior depth maps [G]. Not given in the sources.
*   **Measured Performance:** Enhances overall scene reconstruction quality by clarifying depth information [S1].
*   **Strengths:** Enforces structural continuity and accounts for minor depth variations using a boundary value [S1].
*   **Limitations:** Relies on the quality of the external depth prior [G].
*   **When to Use:** NeRF training where depth continuity constraints are needed [G].
*   **When Not to Use:** When high-quality dense depth priors are unavailable [G].

## Background
*   **Origin:** Introduced in DASNeRF as a depth consistency optimization term [S1].
*   **History:** Developed to address the loss of structure in 3D reconstruction by leveraging modern depth estimation models like DepthAnythingV2 [S1].
*   **Usage:** Applied in NeRF training pipelines to improve geometric accuracy and depth consistency [S1].

## Sources
[S1] DASNeRF: depth consistency optimization, adaptive sampling, and hierarchical structural fusion for sparse view neural radiance fields., https://doi.org/10.1371/journal.pone.0321878, fetched 2026-10-27
