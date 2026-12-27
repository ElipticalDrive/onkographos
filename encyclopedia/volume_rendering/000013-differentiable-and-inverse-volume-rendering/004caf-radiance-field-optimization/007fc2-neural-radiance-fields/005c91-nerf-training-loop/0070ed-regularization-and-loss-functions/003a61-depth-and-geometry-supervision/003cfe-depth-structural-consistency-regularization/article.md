# Depth Structural Consistency Regularization
Also called: RDSC
## Overview
Depth Structural Consistency Regularization (RDSC) is a geometric regularization term applied during Neural Radiance Field (NeRF) training to enforce continuity constraints on depth pixels, leveraging external depth priors such as those from DepthAnythingV2 [S1]. It distinguishes itself from sibling methods by explicitly modeling structural consistency through k-nearest neighbor (KNN) depth comparisons with a boundary tolerance, rather than relying solely on bilateral filtering or pixel-wise smoothness [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** NeRF depth pixels, an external prior depth map (e.g., DepthAnythingV2), a neighbor count parameter, and a boundary value for minor depth variations [S1].
*   **Output:** A scalar regularization loss $R_{DSC}$ [S1].

**Data Structures:**
*   Depth maps are treated as 2D arrays of floating-point values [G].

**Algorithm:**
1. Iterate over each pixel index $k_1$ in the NeRF depth map [S1].
2. For each $k_1$, identify a small spatial region in the prior depth map [S1].
3. Use $KNN(\cdot)$ to select $k$-nearest neighbors based on depth values within this region [S1].
4. For each selected neighbor $k_2$, retrieve the corresponding rendered depth value $d^{r}_{k_2}$ at the neighbor's spatial location [S1].
5. Compute the hinge loss $\max(|d^{r}_{k_1} - d^{r}_{k_2}| - m_{ar'}, 0)$ and sum over all neighbors and all pixels $k_1$ to obtain $R_{DSC}$ [S1].

**Formula:**
$$
R_{DSC} = \sum_{k_1} \sum_{d^{V2}_{k_2} \in KNN(d^{V2}_{k_2})} \max(|d^{r}_{k_1} - d^{r}_{k_2}| - m_{ar'}, 0)
$$
Where:
*   $k_1$ indexes the pixels in the NeRF depth map [S1].
*   $d^{r}_{k_1}$ and $d^{r}_{k_2}$ are the rendered depth values at pixel indices $k_1$ and $k_2$ [S1].
*   $KNN(\cdot)$ returns the $k$-nearest neighbors based on depth values within a small region [S1].
*   $d^{V2}_{k_2}$ denotes the depth value of a neighbor in the prior map used for neighbor selection [S1].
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
            
            # Collect prior depth values and their coordinates in the local window
            candidates = []
            for yi in range(y_min, y_max):
                for xi in range(x_min, x_max):
                    candidates.append((yi, xi, prior_depth[yi][xi]))
            
            # Find k-nearest neighbors based on depth value similarity in prior map
            # Sort by absolute difference from current rendered depth
            candidates.sort(key=lambda c: abs(c[2] - current_rendered_depth))
            k_candidates = candidates[:k_neighbors]
            
            # Compute hinge loss for each neighbor using their corresponding rendered depth
            for yi, xi, _ in k_candidates:
                neighbor_rendered_depth = rendered_depth[yi][xi]
                diff = abs(current_rendered_depth - neighbor_rendered_depth)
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
