# Parallel Grid Sorting Algorithm

Also called: 3DGS densification sorting

## Overview
The Parallel Grid Sorting Algorithm is a post-densification optimization step used in 3D Gaussian Splatting (3DGS) to reorder 2D attribute grids (position, color, opacity, scaling, rotation) to facilitate efficient compression [S1]. It solves the problem of spatial locality in Gaussian attributes, which is required for high-ratio compression without significant visual degradation [S1]. Unlike sibling methods that may rely on MCMC sampling or heuristic voxel selection, this method uses a parallelizable sorting heuristic guided by attribute-specific weights to iteratively minimize the relative L2 distance between grid configurations until convergence [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A set of 2D grids representing 3DGS attributes. Each grid has dimensions $H \times W$. The attributes are: Position ($\mathbf{p}$), Color/Spherical Harmonics DC ($\mathbf{c}$), Opacity ($\alpha$), Scaling ($\mathbf{s}$), and Rotation ($\mathbf{r}$) [S1].
*   **Output:** A permuted configuration of the grids that minimizes the relative L2 distance between the current and previous iteration, subject to a convergence threshold [S1].

**Data Structures**
*   **Grid:** A 2D array of size $H \times W$. For the largest tested scene (Garden), $H=W=2091$ [S1].
*   **Sorting Weights:** A vector of scalars $w \in \mathbb{R}^5$, one for each attribute type (position, color, opacity, scaling, rotation) [S1].
*   **Break Threshold:** A scalar $\tau \in \mathbb{R}$ controlling convergence [S1].

**Parameters**
*   **Break Threshold ($\tau$):** Fixed to $10^{-4}$ in training experiments [S1].
*   **Sorting Weights:** Separate multipliers for each attribute; position, color, and scale have large effects on PSNR and are selected as primary sorting keys, while opacity and rotation have smaller effects [S1].

**Algorithm Steps**
1.  Perform parallel sorting operations on the 2D attribute grids, guided by the sorting weights [S1].
2.  Compute the relative reduction in L2 distance between the current grid configuration $G_t$ and the previous configuration $G_{t-1}$:
    $$ \Delta = \frac{\| G_t - G_{t-1} \|_2}{\| G_{t-1} \|_2} $$
3.  Compare $\Delta$ to the break threshold $\tau$ [S1].
4.  If $\Delta < \tau$, stop sorting with the current configuration or proceed to the next permutation/level [S1].
5.  If $\Delta \ge \tau$, continue to the next iteration [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_grid_sorting(grids, weights, threshold=1e-4):
    # grids: list of 2D arrays [H, W] for each attribute
    # weights: list of floats, one per attribute
    # threshold: relative L2 reduction threshold (1e-4)
    prev_grids = [grid[:] for grid in grids]
    while True:
        # 1. Perform parallel sorting operations on the 2D attribute grids
        # [Comment] The exact parallel sorting kernel is not detailed in the source.
        # It reorders grid elements in parallel, prioritized by weights.
        current_grids = grids[:] # [Comment] Parallel sort kernel not detailed; reorders elements guided by weights

        # 2. Compute relative reduction in L2 distance
        diff_norm = 0.0
        prev_norm = 0.0
        for curr, prev in zip(current_grids, prev_grids):
            diff_sq = sum((c - p) ** 2 for row_c, row_p in zip(curr, prev) for c, p in zip(row_c, row_p))
            prev_sq = sum(p ** 2 for row_p in prev for p in row_p)
            diff_norm += diff_sq ** 0.5
            prev_norm += prev_sq ** 0.5

        if prev_norm == 0:
            break
        relative_reduction = diff_norm / prev_norm

        # 3. Compare reduction to break threshold
        if relative_reduction < threshold:
            break

        prev_grids = [grid[:] for grid in current_grids]
        grids = current_grids
    return grids
```

**Edge Cases and Pitfalls**
*   **Visual Quality Degradation:** Applying sorting and compression only after vanilla 3DGS training (without smoothing regularization) drastically reduces visual quality [S1]. The smoothing regularization during training is significant for efficient compression [S1].
*   **Precision:** The algorithm relies on L2 distance calculations. Floating-point precision may affect convergence near the threshold [G].
*   **Boundary Conditions:** The grid dimensions must be handled correctly during parallel sorting, especially for non-power-of-two sizes like 2091 [S1].

## Operating characteristics
*   **Time Complexity:** Not explicitly given, but runtime scales with grid side length [S1].
*   **Memory Complexity:** Requires storage for the 2D grids [S1].
*   **Measured Performance:** On an Nvidia RTX 4090, sorting a $512 \times 512 \times 3$ grid takes 5.7 seconds after 8015 reorders, achieving a VAD of 4.02 [S1]. On an AMD Ryzen Threadripper PRO 5955WX CPU, FLAS takes 131 seconds for the same grid, achieving a VAD of 3.53 [S1].
*   **Scaling:** Runtime increases with grid side length [S1].
*   **Strengths:** High parallelism leads to significantly reduced runtime compared to CPU-based state-of-the-art methods like FLAS [S1]. Achieves comparable sorting quality (VAD 4.02 vs 3.53) [S1].
*   **Limitations:** Requires smoothing regularization during training to maintain visual quality after compression [S1].
*   **When to use:** When compressing 3DGS models for efficient storage or transmission, and when GPU resources are available [S1].
*   **When not to use:** When training vanilla 3DGS without smoothing regularization, as compression quality will be poor [S1].

## Background
The Parallel Grid Sorting Algorithm is part of the "Compact 3D Scene Representation via Self-Organizing Gaussian Grids" work [S1]. It was developed to address the need for efficient compression of 3D Gaussian Splatting models [S1]. The method builds on the observation that spatial locality in Gaussian attributes can be exploited for compression [S1]. It compares favorably to FLAS, a state-of-the-art sorting algorithm, in terms of runtime while maintaining comparable quality [S1].

## Sources
[S1] Compact 3D Scene Representation via Self-Organizing Gaussian Grids, https://doi.org/10.1007/978-3-031-73013-9_2, fetched 2026-10-26
