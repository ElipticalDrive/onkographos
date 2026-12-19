# Masked Volume Metrics

Also called: Effective Region of Interest (ROI) Calculation, Masked MSE and PSNR Computation, Masked Volume MSE/PSNR Computation, ROI Calculation, Region of Interest (ROI) Calculation

## Overview
Masked Volume Metrics compute photometric error and quality metrics for volumetric data by restricting evaluation to a specific "Region of Interest" (ROI) rather than the entire grid [S1, unofficial]. This method solves the problem of noise and empty space skewing performance metrics by excluding froxels that are completely unaffected by radiance or ground truth content [S1, unofficial]. It sets itself apart from standard MSE by dynamically defining the valid domain based on the union of visible regions in the test scenario and the ground truth, ensuring that only froxels participating in light transport are evaluated [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Volumetric prediction data $\hat{V}$, ground truth data $V_{gt}$, and a test scenario definition [S1, unofficial].
- Output: A scalar metric value computed only over the effective ROI [S1, unofficial].

**Data Structures:**
- The volumetric data is represented as a 3D grid of froxels [S1, unofficial].
- A binary mask $M$ is derived where $M_{ijk} = 1$ if froxel $(i,j,k)$ is in the ROI, and $0$ otherwise [G].

**Steps:**
1. **Identify Scenario ROI ($ROI_{scenario}$):** Iterate through the prediction data $\hat{V}$ for the test scenario [S1, unofficial]. A froxel is marked as part of $ROI_{scenario}$ if any of its RGB channels contains a non-zero value at any point during the test scenario [S1, unofficial]. This identifies froxels affected by radiance (emission or in-scattering) [S1, unofficial].
2. **Identify Ground Truth ROI ($ROI_{truth}$):** Identify froxels in the ground truth data $V_{gt}$ that contain non-zero values [S1, unofficial].
3. **Compute Effective ROI:** Calculate the union of the two sets:
   $$ ROI_{effective} = ROI_{scenario} \cup ROI_{truth} $$
   This ensures that froxels relevant to either the algorithm's output or the ground truth are included, while completely empty regions are excluded [S1, unofficial].
4. **Compute Metric:** Calculate the base loss $l_i$ for each froxel $i$ in $ROI_{effective}$ [S1, unofficial]. The aggregated metric is computed by averaging the loss over the included froxels, following the shared principle of masked loss aggregation [S1, unofficial].

**Formula:**
For MSE, the masked metric $MSE_{masked}$ is:
$$ MSE_{masked} = \frac{1}{|ROI_{effective}|} \sum_{(i,j,k) \in ROI_{effective}} \| \hat{V}_{ijk} - V_{gt,ijk} \|^2 $$
where $|ROI_{effective}|$ is the number of froxels in the effective region [S1, unofficial].

**Parameters:**
- Threshold for "non-zero": Typically strictly greater than 0.0 [S1, unofficial].

**Edge Cases:**
- If $ROI_{effective}$ is empty, the metric is defined as 0.0 to prevent NaN gradients [G].
- Different algorithms may produce non-zero contributions in different regions; therefore, the ROI must be computed separately for each tested algorithm before unioning with the ground truth [S1, unofficial].

## Subtopics

### One-Sided RMSE for Feature Evaluation
A variant used to evaluate feature difference at a specific scale by computing RMSE only for voxels where the approximation $A_f$ falls within a given intensity range of interest [S2]. This focuses the metric on specific features rather than the entire volume [S2]. The error $E$ is computed as:
$$ E = \sqrt{ \frac{1}{m} \sum_{i,j,k} (A[i,j,k] - A_f[i,j,k])^2 } $$
where the sum is over $m$ voxels where $A_f[i,j,k]$ is within the intensity range of interest [S2].

## Operating characteristics
- **Time and memory complexity:** Not given in the sources.
- **Measured performance:** Performance measurements are conducted in the Frostbite engine, reporting GPU frame times over a one-minute interval, including mean, minimum, maximum, and Relative Standard Deviation [S1, unofficial].
- **Scaling:** Not given in the sources.
- **Strengths:** Excludes irrelevant empty space, providing a more accurate measure of visual quality for participating media [S1, unofficial].
- **Limitations:** Requires access to both prediction and ground truth to define the ROI [S1, unofficial].
- **When to use it and when not:** Not given in the sources.

## Background
The method was introduced in the context of evaluating temporal anti-aliasing for real-time froxel-based volumetric rendering, where performance was measured in the Frostbite engine [S1, unofficial]. It addresses the issue that froxels unaffected by in-scattering do not contribute meaningful information to evaluation metrics [S1, unofficial].

## Sources
[S1] Temporal Anti-Aliasing for Real-Time Froxel-Based Volumetric Rendering - Advances in volumetric temporal anti-aliasing for real-time ren dering of participating media, https://openalex.org/W7218067689, fetched 2026-11-01 (unofficial)
[S2] Application of Tensor Approximation to Multiscale Volume Feature Representations, https://doi.org/10.2312/pe/vmv/vmv10/203-210, fetched 2026-10-26
