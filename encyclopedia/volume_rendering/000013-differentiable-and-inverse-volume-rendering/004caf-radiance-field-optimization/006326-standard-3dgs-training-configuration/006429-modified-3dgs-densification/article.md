# Modified 3DGS Densification

Also called: Parameter-tuned 3DGS Densification

## Overview
Modified 3DGS Densification is a parameter-tuning strategy for the 3D Gaussian Splatting (3DGS) training pipeline that reduces the total number of generated Gaussians and minimizes sorting time during optimization [S1]. Unlike the default configuration, which performs regular pruning every 3,000 steps and generates a high volume of splats, this method deactivates opacity resets and relies on stricter thresholds for splitting and cloning to maintain scene fidelity with fewer primitives [S1].

## How it works
The method modifies five specific parameters within the densification phase of the 3DGS training loop [S1]. The densification process is triggered periodically based on the `Densification interval` [S1]. When triggered, the algorithm evaluates each Gaussian in the scene to determine if it should be split, cloned, or filtered [S1].

### Inputs and Outputs
*   **Inputs:** The current set of 3D Gaussians $\mathcal{G}$, accumulated gradient magnitudes for positions, current opacities, and the scene extent [S1].
*   **Outputs:** A modified set of Gaussians $\mathcal{G}'$ with adjusted positions, covariances, opacities, and colors [S1].

### Data Structures
Each Gaussian primitive stores the following fields:
*   **Position:** $\mu \in \mathbb{R}^3$
*   **Covariance:** $\Sigma \in \mathbb{R}^{3 \times 3}$ (often represented via rotation $R$ and scale $s$)
*   **Opacity:** $\alpha \in [0, 1]$
*   **Color:** Spherical Harmonics coefficients
*   **Accumulated Gradient:** $g_{xyz} \in \mathbb{R}$ (scalar magnitude of the gradient w.r.t position) [S1].

### Parameters
The following parameters define the behavior of the modified densification [S1]. Values are taken directly from [S1].

| Parameter | Symbol | Default (3DGS) | Modified Value | Description |
| :--- | :--- | :--- | :--- | :--- |
| Densification Interval | $N_{\text{dens}}$ | 100 | 1000 | Frequency (in steps) of densification execution [S1]. |
| Densify Grad Threshold | $\tau_{\text{grad}}$ | $2 \times 10^{-4}$ | $7 \times 10^{-5}$ | Accumulated gradient threshold for xyz position [S1]. |
| Densify Min Opacity | $\tau_{\text{op}}$ | 0.005 | 0.1 | Opacity threshold filtering Gaussians during densification [S1]. |
| Opacity Reset Interval | $N_{\text{reset}}$ | 3000 | $\infty$ | Steps after which opacities are reset. $\infty$ deactivates it [S1]. |
| Percent Dense | $\tau_{\text{dense}}$ | 0.01 | 0.1 | Threshold (0 to 1) multiplied by scene extent to classify size [S1]. |

### Algorithm Steps
The densification process executes every $N_{\text{dens}}$ steps [S1]. Let $\mathcal{G}$ be the set of Gaussians [G].

1.  **Filter by Opacity:** Gaussians with opacity $\alpha < \tau_{\text{op}}$ are filtered out during densification [S1].
2.  **Classify Size:** For each remaining Gaussian, calculate its spatial extent [G]. The `Percent dense` parameter $\tau_{\text{dense}}$ is multiplied by the scene extent $E$ to create a threshold distance $D_{\text{thresh}} = \tau_{\text{dense}} \times E$ [S1]. If the Gaussian's size $> D_{\text{thresh}}$, it is classified as **Large**; otherwise, it is classified as **Small** [S1].
3.  **Evaluate Gradient Threshold:** Check the accumulated gradient magnitude for the position, $g_{xyz}$ [S1]. If $g_{xyz} < \tau_{\text{grad}}$, the Gaussian is not densified further in this step [S1]. If $g_{xyz} \ge \tau_{\text{grad}}$, proceed to splitting/cloning based on size classification [S1].
4.  **Split or Clone:** If **Large**, split the Gaussian into two new Gaussians, each with a size of 80% of the original [S1]. If **Small**, clone the Gaussian identically (same position, covariance, opacity, color) [S1].
5.  **Opacity Reset (Conditional):** If $N_{\text{reset}} < \infty$, every $N_{\text{reset}}$ steps, set all Gaussian opacities $\alpha$ to 0.01 [S1]. In the modified configuration, $N_{\text{reset}} = \infty$, so this step is skipped [S1].
6.  **Pruning (Conditional):** The default 3DGS performs pruning every 3,000 steps to remove Gaussians with low opacity [S1]. The modified configuration explicitly avoids regular pruning [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Gaussian:
    """Minimal Gaussian primitive structure [G]."""
    def __init__(self, mu, cov, alpha, color):
        self.mu = mu
        self.cov = cov
        self.alpha = alpha
        self.color = color

def copy_gaussian(g):
    """Returns a deep copy of a Gaussian object [G]."""
    return Gaussian(mu=g.mu.copy(), cov=g.cov.copy(), alpha=g.alpha, color=g.color)

def get_spatial_extent(cov):
    """Returns a scalar measure of the Gaussian's spatial extent [G]."""
    return np.trace(cov)

def modified_densification_step(Gaussians, accumulated_gradients, scene_extent, params, current_step):
    """
    Executes one densification step for Modified 3DGS.
    
    Args:
        Gaussians: List of Gaussian objects with attributes:
                   - mu: position (3,)
                   - cov: covariance matrix (3,3)
                   - alpha: opacity (float)
                   - color: SH coefficients
        accumulated_gradients: Current accumulated gradient values for all Gaussians.
        scene_extent: Total extent of the scene (float).
        params: Dictionary containing:
                - densify_grad_threshold: float (7e-5)
                - densify_min_opacity: float (0.1)
                - percent_dense: float (0.1)
                - opacity_reset_interval: int (inf)
        current_step: Current training step counter.
    
    Returns:
        New list of Gaussians.
    """
    new_gaussians = []
    tau_grad = params['densify_grad_threshold']
    tau_op = params['densify_min_opacity']
    tau_dense = params['percent_dense']
    N_reset = params['opacity_reset_interval']
    D_thresh = tau_dense * scene_extent

    for i, g in enumerate(Gaussians):
        # Step 1: Filter by Opacity
        if g.alpha < tau_op:
            continue  # Filtered out during densification [S1]

        # Step 2: Evaluate Gradient Threshold
        if accumulated_gradients[i] < tau_grad:
            new_gaussians.append(g)
            continue

        # Step 3: Classify Size
        size = get_spatial_extent(g.cov)
        is_large = size > D_thresh

        if is_large:
            # Split into two 80% size copies [S1]
            child1 = copy_gaussian(g)
            child2 = copy_gaussian(g)
            # Scale covariance by 0.8^2 = 0.64 [G]
            cov_scale = 0.8 ** 2
            child1.cov = g.cov * cov_scale
            child2.cov = g.cov * cov_scale
            # Opacity redistribution after split is not specified in the sources [S1]
            new_gaussians.append(child1)
            new_gaussians.append(child2)
        else:
            # Clone identically [S1]
            clone = copy_gaussian(g)
            new_gaussians.append(g)
            new_gaussians.append(clone)

    # Step 4: Opacity Reset (Conditional)
    if N_reset != float('inf') and current_step % N_reset == 0:
        for g in new_gaussians:
            g.alpha = 0.01  # Reset to 0.01 [S1]

    # Step 5: Pruning is explicitly avoided in this configuration [S1]
    return new_gaussians
```

### Edge Cases and Pitfalls
*   **Precision:** The gradient threshold $\tau_{\text{grad}} = 7 \times 10^{-5}$ is lower than the default $2 \times 10^{-4}$, meaning more Gaussians will qualify for splitting, potentially increasing the count if not for the higher opacity threshold [S1].
*   **Boundaries:** The `Percent dense` threshold depends on `scene_extent`, which is multiplied by $\tau_{\text{dense}}$ to form the classification boundary [S1].
*   **Degenerate Input:** With `Opacity reset interval` set to $\infty$, Gaussians that become very low opacity will never be reset to 0.01 [S1]. If the default pruning mechanism is also disabled, these Gaussians may persist in memory, increasing sorting time without contributing to rendering [S1]. The method relies on the higher `Densify min opacity` (0.1) to prevent splitting these primitives [S1].

## Subtopics

### 3D Shape-Aware Splitting
A splitting strategy that introduces shape-awareness into the optimization process by using the spectral entropy of 3D Gaussians to trigger splits, addressing loss sensitivity and shape unawareness in densification [S2]. It checks if the spectral entropy $H(\Sigma)$ of a Gaussian exceeds a threshold $\tau_{\text{spectral}}$ [S2]. If met, it samples $K$ points based on the PDF of the old Gaussian distribution $G^{3D}(x; \mu, \Sigma)$ and creates new Gaussian mixture distributions $G^{3D}(x; \mu_{\text{split}}, \Sigma_{\text{split}})$ to fit the old distribution, preserving high-frequency details while increasing spectral entropy [S2]. The covariance reduction is anisotropic, reducing the spectral radius by the maximum extent: $\Sigma_{\text{split}} = R \operatorname{diag}(s_1^2, s_2^2, s_3^2) R^\top$, where $s_i = k \sqrt{\rho(\Sigma) + k_0}$ [S2]. The threshold $\tau_{\text{spectral}}$ is used in ablation studies but no specific typical value is given in the sources [S2].

## Operating characteristics
*   **Time Complexity:** The primary benefit is reduced sorting time [S1]. By generating fewer Gaussians overall, the cost of sorting Gaussians per pixel (a dominant cost in 3DGS rendering) is reduced [S1]. The densification step itself is less frequent (every 1000 steps vs 100), further reducing optimization overhead [S1].
*   **Memory Complexity:** Lower memory usage due to the reduced total number of Gaussian splats [S1].
*   **Performance:** The method creates fewer Gaussian splats than the default 3DGS configuration [S1]. It avoids regular pruning, which simplifies the training loop but may lead to a less optimal final distribution if the initial densification is insufficient [S1].
*   **Strengths:** Reduced training time (sorting and densification overhead); lower memory footprint [S1].
*   **Limitations:** May require careful tuning of scene extent for `Percent dense`; lack of opacity resets and pruning might leave low-quality Gaussians in the scene if the gradient/opacity thresholds are not perfectly balanced [S1].
*   **When to use:** When training time and memory are constrained, and the scene geometry is well-covered by the initial point cloud [S1].
*   **When not to use:** For scenes with complex, high-frequency details that require aggressive densification and pruning to resolve, as the default 3DGS strategy is more robust in such cases [S1].

## Background
The standard 3DGS densification process was introduced in the original 3D Gaussian Splatting paper [S1]. The modified configuration was proposed in "Compact 3D Scene Representation via Self-Organizing Gaussian Grids" to address the high computational cost of sorting and the large number of Gaussians generated by the default parameters [S1]. The 3D Shape-Aware Splitting variant was introduced in "Spectral-GS: Taming 3D Gaussian Splatting with Spectral Entropy" to address shape unawareness in the standard splitting process [S2].

## Sources
[S1] Compact 3D Scene Representation via Self-Organizing Gaussian Grids, https://doi.org/10.1007/978-3-031-73013-9_2, fetched 2026-10-26
[S2] Spectral-GS: Taming 3D Gaussian Splatting with Spectral Entropy, https://doi.org/10.1145/3757377.3763907, fetched 2026-10-29
