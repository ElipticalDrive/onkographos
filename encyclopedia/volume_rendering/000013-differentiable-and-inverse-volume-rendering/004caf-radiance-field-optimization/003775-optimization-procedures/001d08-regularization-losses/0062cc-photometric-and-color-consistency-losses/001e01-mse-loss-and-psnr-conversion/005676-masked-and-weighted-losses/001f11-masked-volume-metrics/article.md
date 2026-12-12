# Masked Volume Metrics

Also called: Effective Region of Interest (ROI) Calculation, Masked MSE and PSNR Computation, Masked Volume MSE/PSNR Computation, ROI Calculation, Region of Interest (ROI) Calculation

## Overview
Masked Volume Metrics compute performance and quality measures (such as MSE or PSNR) for volumetric data by excluding empty froxels from the evaluation [S1, unofficial]. It solves the problem of noise and bias introduced by evaluating metrics in regions where no light transport occurs or where the ground truth is zero [G]. It sets itself apart from standard MSE by dynamically defining a Region of Interest (ROI) based on radiance presence, ensuring that only froxels participating in light transport contribute to the error calculation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volumetric grid containing predicted values $P$ and ground truth values $G$, where each froxel stores RGB channels [S1, unofficial].
*   **Output:** A scalar metric value (e.g., Masked MSE) and the set of valid froxels $ROI_{effective}$.

**Data Structures:**
*   **Volumetric Grid:** A 3D array of size $D_x \times D_y \times D_z$ where each element contains RGB channels [S1, unofficial].
*   **Mask ($M$):** A binary 3D array of the same dimensions, where $M_{i,j,k} = 1$ if the froxel is in the ROI, and $0$ otherwise [G].

**Steps:**
1.  **Identify Scenario ROI ($ROI_{scenario}$):** Iterate through all froxels in the predicted volume $P$. A froxel at index $(i,j,k)$ is marked as active if any of its RGB channels contains a non-zero value at any point during the test scenario [S1, unofficial].
    *   Condition: $\exists t \in \text{scenario}, \exists c \in \{R,G,B\} : P_{i,j,k,c}(t) \neq 0$.
2.  **Identify Truth ROI ($ROI_{truth}$):** Iterate through all froxels in the ground truth volume $G$. A froxel is marked as active if it contains non-zero values [S1, unofficial].
    *   Condition: $\exists c \in \{R,G,B\} : G_{i,j,k,c} \neq 0$.
3.  **Compute Effective ROI:** Calculate the union of the two sets to ensure only relevant froxels are included while excluding completely empty regions [S1, unofficial].
    $$ ROI_{effective} = ROI_{scenario} \cup ROI_{truth} $$
4.  **Compute Masked Metric:** Calculate the chosen metric (e.g., MSE) only over froxels where $M_{i,j,k} = 1$ [S1, unofficial].
    $$ MSE_{masked} = \frac{1}{N_{valid}} \sum_{i,j,k \in ROI_{effective}} \| P_{i,j,k} - G_{i,j,k} \|^2 $$
    Where $N_{valid}$ is the count of froxels in $ROI_{effective}$ [G].

**Parameters:**
*   Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Zero Valid Froxels:** If $ROI_{effective}$ is empty (no froxels have non-zero values in either prediction or truth), the denominator $N_{valid}$ is zero. The metric should be defined as 0.0 to prevent division by zero and NaN gradients [G].
*   **Temporal Consistency:** For dynamic scenes, the ROI must be computed over the entire test scenario duration, not just a single frame, to capture transient light transport [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_masked_mse(predicted_volume, ground_truth_volume):
    """
    predicted_volume: 3D array of shape (Dx, Dy, Dz, 3) representing aggregated radiance over the test scenario
    ground_truth_volume: 3D array of shape (Dx, Dy, Dz, 3)
    Returns: masked_mse, roi_count
    """
    Dx, Dy, Dz = len(predicted_volume), len(predicted_volume[0]), len(predicted_volume[0][0])
    roi_mask = [[[False] * Dz for _ in range(Dy)] for _ in range(Dx)]
    
    # Step 1 & 2: Identify Scenario and Truth ROIs
    for x in range(Dx):
        for y in range(Dy):
            for z in range(Dz):
                pred_active = any(predicted_volume[x][y][z][c] != 0.0 for c in range(3))
                truth_active = any(ground_truth_volume[x][y][z][c] != 0.0 for c in range(3))
                roi_mask[x][y][z] = pred_active or truth_active
                
    roi_count = sum(1 for x in range(Dx) for y in range(Dy) for z in range(Dz) if roi_mask[x][y][z])
    
    # Edge case: Zero valid froxels
    if roi_count == 0:
        return 0.0, 0
        
    total_error = 0.0
    for x in range(Dx):
        for y in range(Dy):
            for z in range(Dz):
                if roi_mask[x][y][z]:
                    err = sum((predicted_volume[x][y][z][c] - ground_truth_volume[x][y][z][c])**2 for c in range(3))
                    total_error += err
                    
    masked_mse = total_error / roi_count
    return masked_mse, roi_count
```

## Subtopics

### One-Sided RMSE for Feature Evaluation
A variant used to evaluate feature difference at a specific scale [S2]. It computes the Root Mean Square Error (RMSE) only for voxels where the approximation $A_f$ falls within a given intensity range of interest [S2]. This focuses the metric on specific feature scales rather than the entire volume [S2]. Formula: $E = \sqrt{\frac{1}{m} \sum_{i,j,k} (A[i,j,k] - A_f[i,j,k])^2}$, where the sum is over $m$ voxels where $A_f[i,j,k]$ is within the intensity range of interest [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Eliminates bias from empty space; provides a more accurate representation of visual quality in participating media [S1, unofficial].
*   **Limitations:** Not given in the sources. [G]
*   **When to use:** When evaluating volumetric rendering algorithms where empty space dominates the grid and would skew MSE/PSNR metrics [S1, unofficial].

## Background
Originated in the context of real-time froxel-based volumetric rendering, specifically for evaluating Temporal Anti-Aliasing (TAA) algorithms in production environments like the Frostbite engine [S1, unofficial]. The method was introduced to ensure that performance and quality metrics reflect only the regions affected by radiance, excluding froxels that remain completely empty throughout the test scenario [S1, unofficial].

## Sources
[S1] Temporal Anti-Aliasing for Real-Time Froxel-Based Volumetric Rendering - Advances in volumetric temporal anti-aliasing for real-time ren dering of participating media, https://openalex.org/W7218067689, fetched 2026-11-01 (unofficial)
[S2] Application of Tensor Approximation to Multiscale Volume Feature Representations, https://doi.org/10.2312/pe/vmv/vmv10/203-210, fetched 2026-10-26
