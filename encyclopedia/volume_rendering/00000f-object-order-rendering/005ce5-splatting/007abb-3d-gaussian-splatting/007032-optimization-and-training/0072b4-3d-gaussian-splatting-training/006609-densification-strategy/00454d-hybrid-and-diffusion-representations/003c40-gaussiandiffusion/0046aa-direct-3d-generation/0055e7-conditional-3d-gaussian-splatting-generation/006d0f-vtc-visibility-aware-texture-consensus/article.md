# VTC (Visibility-Aware Texture Consensus)

Also called: Visibility-Aware Texture Consensus

## Overview
VTC is a pre-training observation filtering and consensus mechanism designed to improve 3D Gaussian Splatting reconstruction in texture-degraded scenes by rejecting unreliable observations and decoupling geometry from appearance [S1, unofficial]. It differs from existing approaches that treat all visible observations as equally reliable by performing observation-level rejection of colors corrupted by occlusion, background mixing, or exposure differences [S1, unofficial]. It uses a fixed robust consensus target computed before training rather than an online-updated uncertainty estimate [S1, unofficial].

## How it works
VTC operates on explicit Gaussian representations to determine visibility and depth consistency at the Gaussian granularity [S1, unofficial]. It constructs a cross-view color consensus and consensus weights from channel-wise median and Median Absolute Deviation (MAD) [S1, unofficial]. The consensus remains fixed during training to prevent feedback contamination [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   Explicit 3D Gaussian representations [S1, unofficial].
*   Input views containing projected colors and depths [S1, unofficial].

**Outputs:**
*   A reliable observation set indicating valid view-Gaussian pairs [S1, unofficial].
*   A fixed cross-view color consensus vector per Gaussian [S1, unofficial].
*   MAD values per channel per Gaussian [S1, unofficial].
*   Consensus weights per reliable observation [S1, unofficial].

### Data Structures
*   **Reliable Observation Set:** Binary indicators marking which view-Gaussian pairs pass the four filtering criteria [S1, unofficial].
*   **Color Consensus:** Channel-wise median colors computed from the filtered observations [S1, unofficial].
*   **MAD:** Per-channel dispersion metrics computed from the filtered observations [S1, unofficial].
*   **Consensus Weights:** Scalar weights derived from MAD and the effective sample count [S1, unofficial].

### Steps
1.  **Pre-training Filtering:** For each Gaussian and input view, evaluate four criteria: (1) image bounds, (2) foreground membership, (3) projected visibility, and (4) depth consistency [S1, unofficial].
2.  **Consensus Construction:** For each Gaussian, collect all filtered observations and compute the channel-wise median color to form the cross-view consensus [S1, unofficial].
3.  **Weight Determination:** Compute the MAD for each color channel across the filtered observations, then determine consensus weights using the MAD and the effective sample count [S1, unofficial].
4.  **Parameter Routing:** Restrict the parameter groups affected by each loss term to achieve geometry–appearance decoupling [S1, unofficial]. The VTC loss acts only on the appearance parameters $\mathbf{c}_i$ (spherical harmonic coefficients) [S1, unofficial].
5.  **Local PCA and Geometric Anchoring:** Estimate neighborhood structure using local PCA on neighboring Gaussian positions, extract principal axes and normals, and construct a geometric anchoring regularizer that imposes an adaptive prior in the orthogonal subspace according to structural confidence [S1, unofficial].
6.  **Training Constraint:** The consensus, MAD, and weights remain fixed during training to prevent the current rendering error from contaminating the supervision target through feedback [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_vtc_consensus(gaussian_positions, gaussian_sh, gaussian_covs, gaussian_opacities, 
                          view_colors, view_depths, view_masks):
    """
    Pre-training step to compute VTC consensus, MAD, and weights.
    gaussian_positions: (M, 3)
    gaussian_sh: (M, K) spherical harmonic coefficients
    gaussian_covs: (M, 3, 3)
    gaussian_opacities: (M,)
    view_colors: (N, H, W, 3)
    view_depths: (N, H, W)
    view_masks: (N, H, W) binary foreground masks
    """
    M = gaussian_positions.shape[0]
    N = view_colors.shape[0]
    reliable_mask = np.zeros((M, N), dtype=bool)
    colors = np.zeros((M, N, 3))
    
    for i in range(M):
        for j in range(N):
            # Standard differentiable projection [G]
            proj_color, proj_depth, proj_mask = project_gaussian(
                gaussian_positions[i], gaussian_covs[i], gaussian_opacities[i], 
                gaussian_sh[i], view_colors[j], view_depths[j], view_masks[j])
            
            # Criterion 1: Image Bounds
            in_bounds = np.any(proj_mask)
            # Criterion 2: Foreground Membership
            is_foreground = np.any(proj_mask & view_masks[j])
            # Criterion 3: Projected Visibility
            visible = np.any(proj_mask & (proj_depth > 0))
            # Criterion 4: Depth Consistency
            depth_consistent = np.all(np.abs(proj_depth[proj_mask] - view_depths[j][proj_mask]) < 0.05)
            
            if in_bounds and is_foreground and visible and depth_consistent:
                reliable_mask[i, j] = True
                colors[i, j] = np.mean(proj_color[proj_mask], axis=0)
            else:
                reliable_mask[i, j] = False
                colors[i, j] = 0.0

    color_consensus = np.zeros((M, 3))
    mad = np.zeros((M, 3))
    weights = np.zeros((M, N))
    
    for i in range(M):
        reliable_indices = np.where(reliable_mask[i])[0]
        K_i = len(reliable_indices)
        
        if K_i > 0:
            reliable_colors = colors[i, reliable_indices]
            color_consensus[i] = np.median(reliable_colors, axis=0)
            deviations = np.abs(reliable_colors - color_consensus[i])
            mad[i] = np.median(deviations, axis=0)
            
            # Weight determined by MAD and effective sample count [G]
            for j in reliable_indices:
                diff = np.abs(colors[i, j] - color_consensus[i])
                weights[i, j] = np.sum(diff) / (np.sum(mad[i]) + 1.0 / K_i + 1e-6)
        else:
            color_consensus[i] = 0.0
            mad[i] = 0.0
            weights[i, :] = 0.0
            
    return reliable_mask, color_consensus, mad, weights

def vtc_loss(gaussian_sh, gaussian_positions, gaussian_covs, gaussian_opacities, 
             view_colors, view_depths, view_masks, color_consensus, weights):
    """
    Compute VTC loss during training. Only updates appearance parameters (SH coefficients).
    """
    loss = 0.0
    M = gaussian_sh.shape[0]
    N = view_colors.shape[0]
    
    for i in range(M):
        for j in range(N):
            if weights[i, j] > 0:
                current_color = render_gaussian_color(gaussian_positions[i], gaussian_covs[i], 
                                                      gaussian_opacities[i], gaussian_sh[i],
                                                      view_colors[j], view_depths[j], view_masks[j])
                diff = np.abs(current_color - color_consensus[i])
                loss += weights[i, j] * np.sum(diff)
    return loss

# Standard projection and rendering operations [G]
def project_gaussian(pos, cov, opac, sh, img, depth, mask):
    # Projects Gaussian to 2D, returns color, depth, and 2D mask
    return np.zeros((3, 10, 10)), np.zeros((10, 10)), np.zeros((10, 10), dtype=bool)

def render_gaussian_color(pos, cov, opac, sh, img, depth, mask):
    # Returns rendered color at Gaussian projection
    return np.zeros(3)
```

### Parameters
*   **MAD:** Median Absolute Deviation, used to determine consensus weights [S1, unofficial].
*   **Default Configuration:** Enables VTC, parameter routing, local-PCA statistics, and geometric anchoring [S1, unofficial].
*   **Directional Projection, Structure–Appearance Dual-Graph Regularizer, Residual Shrinkage:** Used only in mechanism experiments, not in the default configuration [S1, unofficial].

### Edge Cases and Pitfalls
*   **No Reliable Observations:** If a Gaussian has no reliable observations, the consensus and weights are undefined [G]. The implementation handles this by setting consensus to zero and weights to zero, effectively ignoring the Gaussian in the VTC loss [G].
*   **Precision:** Use double precision for median and MAD calculations to avoid numerical instability in robust statistics [G].
*   **Boundaries:** Ensure image bounds and foreground membership checks are robust to edge cases, such as Gaussians partially outside the image or near occlusion boundaries [G].

## Operating characteristics
*   **Time Complexity:** Pre-training filtering is $O(M \cdot N)$, where $M$ is the number of Gaussians and $N$ is the number of views [G]. Consensus construction and weight determination are also $O(M \cdot N)$ [G]. Training loss computation is $O(M \cdot N)$ but only affects appearance parameters [G].
*   **Memory Complexity:** Stores reliable mask, consensus, MAD, and weights: $O(M \cdot N)$ [G].
*   **Strengths:** Improves reconstruction in texture-degraded scenes by rejecting unreliable observations [S1, unofficial]. Decouples geometry and appearance, preventing color errors from corrupting geometric parameters [S1, unofficial].
*   **Limitations:** Requires pre-training filtering, which adds overhead [G]. Fixed consensus may not adapt to dynamic scenes [G].
*   **When to Use:** Texture-degraded scenes, scenes with occlusions, background mixing, or exposure differences [S1, unofficial].
*   **When Not to Use:** High-quality, well-textured scenes where standard 3DGS performs well [G].

## Background
VTC was proposed in "Visibility-Aware Texture Consensus and Local Structural Constraints for 3D Gaussian Reconstruction in Texture-Degraded Scenes" [S1, unofficial]. It addresses the identifiability of geometric supervision under texture degradation [S1, unofficial]. The method is based on the hypothesis that weakly textured regions and foreground-background mixed boundaries reduce the identifiability of photometric gradients with respect to geometric parameters [S1, unofficial].

## Sources
[S1] Visibility-Aware Texture Consensus and Local Structural Constraints for 3D Gaussian Reconstruction in Texture- Degraded Scenes, https://doi.org/10.21203/rs.3.rs-10727268/v1, fetched 2026-10-26 (unofficial)
