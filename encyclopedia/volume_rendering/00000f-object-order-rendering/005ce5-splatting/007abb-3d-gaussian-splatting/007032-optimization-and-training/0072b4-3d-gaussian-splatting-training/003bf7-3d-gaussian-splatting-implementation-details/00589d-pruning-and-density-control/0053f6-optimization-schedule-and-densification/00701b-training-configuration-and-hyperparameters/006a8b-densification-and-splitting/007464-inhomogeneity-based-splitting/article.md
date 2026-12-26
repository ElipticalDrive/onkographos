# Inhomogeneity-Based Splitting

Also called: Inhomogeneity-Based Splitting for Training, Splitting during 3D Gaussian Learning

## Overview
Inhomogeneity-Based Splitting is a densification technique for 3D Gaussian Splatting that addresses the formation of "needle-like" artifacts and sparse point clouds in large, flat, untextured regions [S1, unofficial]. It sets itself apart from standard densification by explicitly measuring the ratio of principal scale eigenvalues to determine split necessity, rather than relying solely on position or opacity gradients [S1, unofficial].

## How it works
**Inputs:** A trained or partially trained set of 3D Gaussians, where each Gaussian $k$ is defined by center $\mu_k$, rotation $R_k$, scale $S_k$, opacity $\alpha_k$, and spherical harmonics coefficients [S1, unofficial]. The method operates on the diagonalized scale/rotation matrix components, denoted as $\text{Tri}[i]$ for $i \in \{0, 1, 2\}$, which correspond to the squared scales along the principal axes [S1, unofficial].

**Outputs:** A modified set of Gaussians where those exceeding the inhomogeneity threshold are replaced by two new Gaussians [S1, unofficial].

**Data Structures:**
*   **Gaussian:** Standard 3DGS representation containing center $\mu$, rotation matrix $R$, scale vector $S$, opacity $\alpha$, and spherical harmonics coefficients [S1, unofficial].
*   **Tri:** A vector of size 3 containing the diagonal elements of the covariance matrix's scale/rotation component, indexed by principal direction magnitude [S1, unofficial].

**Parameters:**
*   $\gamma_{th}$: Splitting threshold for the inhomogeneity ratio $\gamma$. Default value: 5 [S1, unofficial].
*   $\gamma_{th\_ij}$: Inhomogeneity threshold for pairwise eigenvalue ratios $y_{ij}$. Default value: 2 [S1, unofficial].
*   $R_m$: Regularization term in $y_{ij}$. Value not given in the sources [S1, unofficial].
*   Iteration schedule: Check for splitting every 5000 iterations, starting from iteration 9999 and ending at iteration 24999 [S1, unofficial].

**Steps:**
1.  **Compute Inhomogeneity Ratio ($\gamma$):**
    For each Gaussian, identify the maximum and second-maximum diagonal elements of the scale/rotation matrix:
    $$pd_m = \max_{i \in \{0,1,2\}} (\text{Tri}[i])$$
    $$pd_s = \text{second\_max}_{i \in \{0,1,2\}} (\text{Tri}[i])$$
    Calculate the ratio:
    $$\gamma = \frac{pd_m}{pd_s}$$
    [S1, unofficial]

2.  **Check Primary Threshold:**
    If $\gamma > \gamma_{th}$ (default 5), the Gaussian is a candidate for splitting [S1, unofficial].

3.  **Compute Pairwise Inhomogeneity ($y_{ij}$):**
    Calculate the degree of inhomogeneity between the $i$-th and $j$-th largest eigenvalues ($i < j$):
    $$y_{ij} = \frac{\text{Tri}[i]}{\text{Tri}[j] + R_m}$$
    where $(i, j) \in \{(0, 1), (1, 2), (0, 2)\}$ [S1, unofficial].

4.  **Check Pairwise Threshold:**
    If any $y_{ij} > \gamma_{th\_ij}$ (default 2), the Gaussian should be split at principal component $i$ [S1, unofficial].

5.  **Determine Split Plane Normal ($\mathbf{n}$):**
    Assume the split plane normal is parallel to the principal direction of the maximum eigenvalue:
    $$\mathbf{n} = R[\operatorname{argmax}(\operatorname{Tri}[i])]$$
    [S1, unofficial]

6.  **Generate New Gaussians:**
    Simplify the split by setting the split plane to pass through the Gaussian center ($\mu_0 = 0$ relative offset) [S1, unofficial]. Set the scaling factors for the new Gaussians to $\sigma_0 = \sigma_1 = 0.5$ and the opacity weight $\alpha = 1/\sqrt{2}$ [S1, unofficial]. This sets the first term of the new covariance matrices $\Sigma_0$ and $\Sigma_1$ to 0 to speed up calculation [S1, unofficial].
    
    To ensure the new Gaussians are sufficiently separated and avoid overlapping positions, set the position offset parameter $\mu_0$ as:
    $$\mu_0 = 2 \cdot \text{Tri}[i]$$
    where $i$ is the principal component index identified in Step 4 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def copy_gaussian(g):
    """Creates a shallow copy of a Gaussian object."""
    g_copy = type(g)()
    g_copy.mu = g.mu.copy()
    g_copy.R = g.R.copy()
    g_copy.scale = g.scale.copy()
    g_copy.alpha = g.alpha
    g_copy.sh = g.sh.copy()
    return g_copy

def inhomogeneity_based_splitting(gaussians, gamma_th=5, gamma_th_ij=2, R_m=0.0):
    """
    Splits Gaussians based on inhomogeneity of their principal scales.
    gaussians: List of Gaussian objects with attributes:
               .tri: list of 3 floats (diagonal scale/rotation elements)
               .R: 3x3 rotation matrix
               .mu: 3D center position
               .alpha: opacity
               .scale: scale parameters
               .sh: spherical harmonics coefficients
    """
    new_gaussians = []
    gaussians_to_split = []

    for g in gaussians:
        tri = g.tri
        # Step 1: Compute pd_m and pd_s
        indexed_tri = sorted(enumerate(tri), key=lambda x: x[1], reverse=True)
        sorted_tri = [tri[idx] for idx, _ in indexed_tri]
        pd_m = sorted_tri[0]
        pd_s = sorted_tri[1]
        
        # Guard against division by zero
        if pd_s == 0:
            new_gaussians.append(g)
            continue

        gamma = pd_m / pd_s
        
        # Step 2: Check primary threshold
        if gamma <= gamma_th:
            new_gaussians.append(g)
            continue
            
        # Step 3 & 4: Compute pairwise inhomogeneity and check threshold
        split_component = -1
        for i in range(3):
            for j in range(i + 1, 3):
                val_i = sorted_tri[i]
                val_j = sorted_tri[j]
                y_ij = val_i / (val_j + R_m)
                
                if y_ij > gamma_th_ij:
                    split_component = i
                    break
            if split_component != -1:
                break
        
        if split_component != -1:
            gaussians_to_split.append((g, split_component))
        else:
            new_gaussians.append(g)

    # Step 5 & 6: Perform splits
    for g, comp_idx in gaussians_to_split:
        tri = g.tri
        indexed_tri = sorted(enumerate(tri), key=lambda x: x[1], reverse=True)
        sorted_tri = [tri[idx] for idx, _ in indexed_tri]
        pd_val = sorted_tri[comp_idx]
        
        # Determine normal direction
        original_idx = indexed_tri[comp_idx][0]
        n = g.R[:, original_idx]
        
        # Offset calculation: mu_0 = 2 * Tri[i]
        offset_mag = 2.0 * pd_val
        offset_vec = offset_mag * n
        
        # Create two new Gaussians
        g1 = copy_gaussian(g)
        g2 = copy_gaussian(g)
        
        # Centers: mu +/- offset/2
        g1.mu = g.mu + offset_vec / 2.0
        g2.mu = g.mu - offset_vec / 2.0
        
        # Scale and Opacity adjustments: sigma_0 = sigma_1 = 0.5, alpha = 1/sqrt(2)
        g1.scale = g.scale * 0.5
        g2.scale = g.scale * 0.5
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        g1.alpha = g.alpha * inv_sqrt2
        g2.alpha = g.alpha * inv_sqrt2
        
        new_gaussians.append(g1)
        new_gaussians.append(g2)

    return new_gaussians
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If $pd_s$ is zero, the ratio $\gamma$ is undefined [G]. The implementation must handle this, typically by skipping the split or treating it as non-inhomogeneous [G].
*   **Needle Artifacts:** Using a threshold of 10 results in fewer needles than 5, but 5 is chosen to balance densification and artifact removal [S1, unofficial].
*   **Position Overlap:** Failing to set the offset $\mu_0$ appropriately (e.g., setting it to 0) causes new Gaussians to overlap, leading to redundancy [S1, unofficial]. The source specifies $\mu_0 = 2 \cdot \text{Tri}[i]$ to prevent this [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The method is computed in parallel and "hardly increases the training time" compared to original 3D Gaussian Splatting [S1, unofficial].
*   **Memory Complexity:** Increases memory usage by replacing single Gaussians with pairs, effectively doubling the count for split candidates [G].
*   **Performance:** On the NeRF synthetic dataset (ship object), the method achieves PSNR 37.1908, SSIM 0.9839, and LPIPS 0.0216, compared to baseline 3D GS PSNR 36.9356, SSIM 0.9825, LPIPS 0.0236 [S1, unofficial].
*   **Strengths:** Reduces "needle-like bugles" and blurring in flat untextured regions; produces more uniform and denser point clouds for downstream tasks like normal extraction [S1, unofficial].
*   **Limitations:** Requires careful tuning of $\gamma_{th}$; may introduce artifacts if thresholds are too high (e.g., 10 still leaves some needles) [S1, unofficial].

## Background
The method was proposed in "A New Split Algorithm for 3D Gaussian Splatting" [S1, unofficial]. It addresses limitations in standard 3D Gaussian Splatting where structural inhomogeneity leads to uneven point clouds and artifacts [S1, unofficial]. The approach integrates with the 3D Gaussian learning process, specifically targeting the extraction of uniform point clouds for downstream applications [S1, unofficial].

## Sources
[S1] A New Split Algorithm for 3D Gaussian Splatting, https://arxiv.org/abs/2403.09143v1, fetched 2026-10-26 (unofficial)
