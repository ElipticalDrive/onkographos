# Parallel Grid Sorting Algorithm

Also called: 3DGS densification sorting, Self-Organizing Gaussian Grids sorting

## Overview
The Parallel Grid Sorting Algorithm is a post-densification step in 3D Gaussian Splatting that reorders 2D attribute grids (position, color, opacity, scaling, rotation) to enable efficient compression [S1]. It distinguishes itself from sibling methods by using a parallel, iterative reordering heuristic guided by attribute-specific weights and a relative L2 convergence threshold [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 2D grids, one for each 3DGS attribute (position, color/SH DC, opacity, scaling, rotation) [S1].
*   **Output:** A permutation of Gaussian indices that reorders grid entries to minimize the variance of absolute differences between neighboring cells [S1].

**Data Structures:**
*   **Grids:** 2D arrays of size $W \times H$, where $W \times H \ge N$ (number of Gaussians) [S1]. For multi-channel attributes, the grid stores $C$ channels per cell [S1].
*   **Permutation Array:** An array of integers mapping current grid positions to original Gaussian IDs [S1].

**Parameters:**
*   **Break Threshold ($\tau$):** A real number controlling convergence; fixed to $10^{-4}$ in all training experiments [S1].
*   **Sorting Weights ($\mathbf{w}$):** Separate multipliers for each attribute type (position, color, opacity, scaling, rotation) [S1]. Position, color, and scale receive higher weights due to their larger effect on PSNR, while opacity and rotation receive lower weights [S1].

**Algorithm Steps:**
1. Perform parallel sorting operations on the 2D attribute grids [S1].
2. After each iteration, compute the relative reduction in L2 distance between the current and previous grid configurations [S1].
3. Compare the reduction to the break threshold; if the reduction falls below the threshold, stop sorting with the current configuration or proceed to the next permutation/level [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_grid_sorting(grids, weights, threshold=1e-4):
    """
    Sorts 2D attribute grids for 3DGS densification.
    
    Args:
        grids: Dictionary mapping attribute name to 2D numpy array (W, H, C).
        weights: Dictionary mapping attribute name to float multiplier.
        threshold: Break threshold for convergence.
        
    Returns:
        permutation: List of integers mapping grid index to Gaussian ID.
    """
    W, H = grids['position'].shape[:2]
    N = W * H
    permutation = list(range(N))
    current_cost = compute_weighted_vad(grids, permutation, weights)
    
    while True:
        # [Comment] The exact parallel reordering heuristic is not detailed in the sources.
        new_permutation = permutation[:]
        new_cost = compute_weighted_vad(grids, new_permutation, weights)
        
        if current_cost == 0:
            break
        relative_reduction = abs(new_cost - current_cost) / current_cost
        
        if relative_reduction < threshold:
            break
            
        permutation = new_permutation
        current_cost = new_cost
        
    return permutation

def compute_weighted_vad(grids, permutation, weights):
    """
    Computes the Variance of Absolute Differences (VAD) for the permuted grids.
    """
    total_vad = 0.0
    for attr, grid in grids.items():
        flat_grid = grid.reshape(-1, grid.shape[2])
        permuted_flat = [flat_grid[i] for i in permutation]
        
        diffs = []
        for i in range(len(permuted_flat)):
            if (i + 1) % W != 0:
                diffs.append(abs(permuted_flat[i] - permuted_flat[i+1]))
            if i + W < len(permuted_flat):
                diffs.append(abs(permuted_flat[i] - permuted_flat[i+W]))
                
        if diffs:
            mean_d = sum(diffs) / len(diffs)
            vad = sum((d - mean_d)**2 for d in diffs) / len(diffs)
            total_vad += weights[attr] * vad
            
    return total_vad
```

**Edge Cases and Pitfalls:**
*   Applying sorting and compression only after vanilla 3DGS training without smoothing regularization drastically reduces visual quality [S1].
*   The algorithm relies on floating-point comparisons for the threshold, requiring careful handling when cost changes are negligible [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not explicitly defined in Big-O notation [S1]. Memory requires storage for the 2D grids and permutation array [S1].
*   **Measured Performance:** On an Nvidia RTX 4090, sorting a random $512 \times 512 \times 3$ grid takes 5.7 seconds after 8015 reorders, achieving a VAD of 4.02 (shuffled data VAD: 3607.45) [S1]. On an AMD Ryzen Threadripper PRO 5955WX CPU, FLAS takes 131 seconds for the same grid, achieving a VAD of 3.53 [S1]. The largest tested scene (Garden) contains 4.37M Gaussians requiring a grid side length of 2091, which sorts in well below one minute [S1].
*   **Scaling:** Runtime increases with grid side length [S1].
*   **Strengths and Limitations:** The method achieves comparable sorting quality to FLAS (VAD 4.02 vs 3.53) but with significantly reduced runtime due to high parallelism [S1]. It requires smoothing regularization during training to maintain visual quality after compression [S1].

## Background
The Parallel Grid Sorting Algorithm is introduced in "Compact 3D Scene Representation via Self-Organizing Gaussian Grids" [S1]. It is part of a pipeline that includes smoothing regularization and compression, developed to address the inefficiency of storing 3D Gaussian attributes in unstructured lists [S1].

## Sources
[S1] Compact 3D Scene Representation via Self-Organizing Gaussian Grids, https://doi.org/10.1007/978-3-031-73013-9_2, fetched 2026-10-26
