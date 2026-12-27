# L1 Time Plane Regularization

Also called: L1TimePlanes

## Overview
L1 Time Plane Regularization is a loss term that penalizes spatiotemporal grid values for deviating from 1, encouraging temporal consistency in dynamic scene reconstruction [S1, unofficial][S2, unofficial]. It differs from general residual grid regularization by specifically targeting the time-plane components of the deformation representation [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A list of grid tensors from the model's parameter set [S1, unofficial][S2, unofficial].
*   **Output:** A scalar regularization loss value [S1, unofficial][S2, unofficial].

**Data Structures:**
The method operates on a list of grid tensors provided by the model's parameter set [S1, unofficial][S2, unofficial].

**Steps:**
1.  **Identify Spatiotemporal Grids:**
    *   If the length of the grid list is exactly 3, skip the regularization step [S1, unofficial][S2, unofficial].
    *   Otherwise, select the grids at indices `[2, 4, 5]` from the list [S1, unofficial][S2, unofficial].
2.  **Compute L1 Penalty:**
    *   For each selected grid, compute the mean of the absolute difference from 1 [S1, unofficial][S2, unofficial].
    *   Sum these means across all selected grids to obtain the total regularization loss [S1, unofficial][S2, unofficial].

**Formula:**
Let $\mathcal{I} = \{2, 4, 5\}$ be the set of selected indices. The regularization loss $L_{reg}$ is:
$$ L_{reg} = \sum_{i \in \mathcal{I}} \frac{1}{N_i} \sum_{j=1}^{N_i} |1 - G_{i,j}| $$
Where $G_i$ is the grid tensor at index $i$, $N_i$ is the number of elements in $G_i$, and $G_{i,j}$ is the $j$-th element of $G_i$ [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def l1_time_plane_regularization(grids):
    """
    Computes the L1 Time Plane regularization loss.
    
    Args:
        grids: A list of array-like objects representing the model's grid parameters.
        
    Returns:
        A scalar float representing the regularization loss.
    """
    # Step 1: Identify spatiotemporal grids
    if len(grids) == 3:
        return 0.0
    
    total_loss = 0.0
    
    # Step 2: Compute L1 penalty for each selected grid
    for idx in [2, 4, 5]:
        if idx < len(grids):
            grid = grids[idx]
            # Compute mean of abs(1 - grid) [S1, unofficial][S2, unofficial]
            n = len(grid)
            if n > 0:
                total_loss += sum(abs(1.0 - x) for x in grid) / n
                
    return total_loss
```

**Parameters:**
*   **Indices:** `[2, 4, 5]` [S1, unofficial][S2, unofficial].
*   **Target Value:** `1.0` [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Grid Count:** If the model has exactly 3 grids, the regularization is skipped [S1, unofficial][S2, unofficial].
*   **Index Bounds:** If the model structure changes and has fewer than 6 grids, the code must check `idx < len(grids)` before accessing to avoid out-of-bounds errors [G].
*   **Precision:** The operation is numerically stable, but if grids contain NaN values, the loss will propagate NaNs [G].

## Subtopics

### HexPlane
A spatiotemporal factorization method used in dynamic Gaussian Splatting that produces the grid parameters targeted by this regularization [S1, unofficial][S2, unofficial]. It decomposes 4D space into 2D planes, distinguishing it from full 4D or purely 3D factorizations [G]. Choose it when explicit spatiotemporal decomposition is required for dynamic scenes [G].

## Operating characteristics
*   **Time Complexity:** $O(N)$, where $N$ is the total number of elements in the selected grids, as it requires a single pass through the elements [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory, as it computes the mean on the fly [G].
*   **Strengths:** Simple to compute and effective at preventing large deviations in temporal deformation fields [S1, unofficial][S2, unofficial].
*   **Limitations:** Only applicable to architectures that use spatiotemporal grids with a target value of 1 [S1, unofficial][S2, unofficial].
*   **When to Use:** When training dynamic Gaussian Splatting models using spatiotemporal factorizations and temporal stability is needed [S1, unofficial][S2, unofficial].
*   **When Not to Use:** When the model does not use spatiotemporal grids or uses a different target value [S1, unofficial][S2, unofficial].

## Background
L1 Time Plane Regularization originates from the 4D Gaussian Splatting framework for dynamic scene reconstruction [S1, unofficial][S2, unofficial]. It was introduced to regularize deformation fields by encouraging time planes to remain close to 1, ensuring temporal consistency [S1, unofficial][S2, unofficial].

## Sources
[S1] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S2] 1lmao/4DGaussians, https://github.com/1lmao/4DGaussians, fetched 2026-11-16 (unofficial)
