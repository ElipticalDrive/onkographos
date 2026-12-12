# Atomized Proliferation

Also called: Atom Gaussian Densification, AtomGS, Atomizing Gaussian Splatting for High-Fidelity Radiance Field

## Overview
Atomized Proliferation (AtomGS) is a scene representation and densification strategy that enhances geometric precision in 3D Gaussian Splatting by constraining fine-detail Gaussians into uniformly-sized "Atom Gaussians" [S2, unofficial]. Unlike standard 3DGS, which allows anisotropic Gaussians to drift and split freely, AtomGS prioritizes the proliferation of isotropic primitives to align closely with scene geometry, while merging large anisotropic Gaussians to cover smooth surfaces [S2, unofficial]. It distinguishes itself from sibling methods like [Pruning and Reduction](14909-pruning-and-reduction.md) by actively managing Gaussian size distribution through atomization rather than solely removing low-opacity primitives, and from [Directed Distance Field (DDF) for Gaussian Splatting](12854-directed-distance-field-ddf-for-gaussian-splatting.md) by relying on gradient-guided densification rather than explicit distance field constraints [S2, unofficial].

## How it works
Atomized Proliferation operates as an iterative densification and refinement loop applied to the standard 3D Gaussian Splatting representation [S2, unofficial]. It combines a specific atomization criterion with a geometry-guided optimization loss to ensure Gaussians align with underlying geometry [S2, unofficial].

### Inputs and Outputs
**Inputs:**
*   Initial set of $N$ 3D Gaussians $\{G_i\}$ with means $\boldsymbol{\mu}_i$, covariances $\boldsymbol{\Sigma}_i$, colors $\mathbf{c}_i$, and opacities $\alpha_i$ [G].
*   Input Structure-from-Motion (SfM) points to compute the Atom Scale [S2, unofficial].
*   Ground truth RGB images for rendering loss and edge map computation [S1][S2, unofficial].

**Outputs:**
*   Refined set of Gaussians where fine details are represented by isotropic Atom Gaussians and smooth surfaces by merged anisotropic Gaussians [S2, unofficial].

### Data Structures
The method maintains the standard Gaussian attributes:
*   $\boldsymbol{\mu}_i \in \mathbb{R}^3$: Mean position [G].
*   $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix, derived from rotation $\mathbf{R}_i$ and scale $\mathbf{S}_i$ [G].
*   $\mathbf{c}_i$: View-dependent color (typically SH coefficients) [G].
*   $\alpha_i \in [0, 1]$: Opacity [G].

### Parameters
*   $\tau_c$: Clone Threshold. Typical value: $0.002$ [S2, unofficial].
*   $\tau_s$: Base Split Threshold. Typical value: $0.002$ [S2, unofficial].
*   $\epsilon$: Prune Threshold (opacity). Typical value: $0.005$ (or $0.5$ for DTU dataset) [S2, unofficial].
*   $S$: Atom Scale. Defined as the $i$-th percentile of distances from input SfM points, $S = P_i(d)$. Typically $P_1(d)$ (1st percentile) [S2, unofficial].
*   $t_a$: Atomized Proliferation Duration (iteration limit for atomization). Typical value: $7000$ [S2, unofficial].
*   $t_w$: Warm-Up Duration (iteration limit for dynamic split threshold). Typical value: $7000$ [S2, unofficial].
*   $p$: Final proportion of Atom Scale relative to initial $S$ [S2, unofficial].

### Algorithm Steps

1.  **Initialize Atom Scale:** Calculate $S$ from the input SfM points. $S = P_i(d)$, where $d$ are ordered distances between SfM points [S2, unofficial].
2.  **Iterate Training Steps:** For each iteration $i$ from $1$ to total iterations:
    3.  **Compute Losses:** Calculate the rendering loss and the Edge-Aware Normal Loss (see Geometry-Guided Optimization below) [S1][S2, unofficial].
    4.  **Process Each Gaussian:** For each Gaussian $G_j$ in the set:
        5.  **Pruning:** If $\alpha_j < \epsilon$ or $\|\boldsymbol{\Sigma}_j\|_{\text{max}}$ is excessively large, prune the Gaussian [S2, unofficial].
        6.  **Cloning:** If the positional gradient of the loss $\|\nabla_{\boldsymbol{\mu}} \mathcal{L}\| \ge \tau_c$, clone the Gaussian [S2, unofficial].
        7.  **Splitting:** If $\|\nabla_{\boldsymbol{\mu}} \mathcal{L}\| \ge \min\left(\frac{i}{t_w}\tau_s, \tau_s\right)$ AND $\|\boldsymbol{\Sigma}_j\|_{\text{max}} > S$, split the Gaussian. This condition uses a linear warm-up for the split threshold during $i < t_w$ [S2, unofficial].
        8.  **Atomization:** If $\|\boldsymbol{\Sigma}_j\|_{\text{min}} \le S$ AND $i < t_a$, designate the Gaussian as an Atom Gaussian [S2, unofficial].
            *   Set its size to $s = \sqrt[3]{S}$ (isotropic) [S2, unofficial].
            *   Fix the scale optimization: Do not backpropagate through the scale. Instead, update the scale geometrically: $S_n = S_{n-1} \cdot r^{n-1}$, where $r = p^{1/t_a}$ [S2, unofficial].
    9.  **Merge:** During pruning phases, merge Gaussians covering large, simple surfaces instead of eliminating noisy ones near the camera [S2, unofficial].

### Geometry-Guided Optimization
To align Gaussians with geometry, AtomGS introduces an **Edge-Aware Normal Loss** [S1].
*   **Normal Map:** Derived from the current 3DGS scene by rendering depth and computing normals via finite differences [S2, unofficial].
*   **Edge Map:** Derived from the gradient magnitude of the ground truth RGB image [S1].
*   **Loss Calculation:**
    $$ \mathcal{L}_{\text{normal}} = \text{normal\_map} \times \text{edge\_map} $$
    This integrates weights derived from a 2D edge detector into the curvature map, imposing stricter constraints on Gaussians aligned with flat surfaces while allowing flexibility for irregularly shaped areas [S2, unofficial].
*   **Total Loss:** Combines MS-SSIM and Normal Loss with weights $\lambda_{\text{ms-ssim}}$ and $\lambda_{\text{normal}}$ (typically $0.1$ each) [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import copy

def atomized_proliferation_step(gaussians, iteration, ta, tw, tau_c, tau_s, eps, S, p):
    """
    Performs one step of Atomized Proliferation on a set of Gaussians.
    
    Args:
        gaussians: List of Gaussian objects with attributes:
                   - mu: mean position (np.array)
                   - sigma: covariance matrix (np.array)
                   - alpha: opacity (float)
                   - color: color coefficients
                   - grad_norm: magnitude of positional gradient of loss (float)
                   - is_atom: boolean flag
                   - scale: scale vector (np.array)
        iteration: Current training iteration index (1-based).
        ta: Atomized Proliferation Duration (iteration limit for atomization).
        tw: Warm-Up Duration (iteration limit for dynamic split threshold).
        tau_c: Clone Threshold.
        tau_s: Base Split Threshold.
        eps: Prune Threshold (opacity).
        S: Atom Scale threshold.
        p: Final proportion of Atom Scale relative to initial S.
        
    Returns:
        Updated list of Gaussians.
    """
    new_gaussians = []
    r = p ** (1.0 / ta)  # Geometric progression factor
    
    for g in gaussians:
        # 1. Pruning
        # IsTooLarge is not explicitly defined in sources; use spectral norm threshold [G]
        max_cov_norm = np.linalg.norm(g.sigma, ord=2)
        if g.alpha < eps or max_cov_norm > 10 * S:
            continue  # Pruned
            
        # 2. Cloning
        if g.grad_norm >= tau_c:
            clone = copy.deepcopy(g)
            new_gaussians.append(clone)
            
        # 3. Splitting
        if tw > 0:
            split_threshold = min((iteration / tw) * tau_s, tau_s)
        else:
            split_threshold = tau_s
            
        if g.grad_norm >= split_threshold and max_cov_norm > S:
            # Standard 3DGS split: duplicate with offset and halved scale [G]
            split1 = copy.deepcopy(g)
            split2 = copy.deepcopy(g)
            split1.mu = g.mu + g.scale * 0.5
            split2.mu = g.mu - g.scale * 0.5
            split1.scale = g.scale * 0.5
            split2.scale = g.scale * 0.5
            new_gaussians.extend([split1, split2])
            
        # 4. Atomization
        eigenvalues = np.linalg.eigvalsh(g.sigma)
        min_eigenvalue = np.min(eigenvalues)
        
        if min_eigenvalue <= S and iteration < ta:
            # Designate as Atom Gaussian
            atom_size = S ** (1.0 / 3.0)
            g.scale = np.array([atom_size, atom_size, atom_size])
            g.is_atom = True
            # Fix scale optimization: update geometrically instead of via backprop [S2, unofficial]
            # In practice, this modifies the optimizer state or scale attribute directly
            g.scale = g.scale * r
            
        new_gaussians.append(g)
        
    return new_gaussians

def compute_edge_aware_normal_loss(rendered_normals, gt_rgb):
    """
    Computes the Edge-Aware Normal Loss.
    
    Args:
        rendered_normals: Normal map rendered from the current Gaussian scene.
        gt_rgb: Ground truth RGB image.
        
    Returns:
        Loss value.
    """
    # Edge map from gradient magnitude of GT RGB [S1]
    # Simple Sobel approximation for self-containment [G]
    gx = np.abs(gt_rgb[:, 1:, :] - gt_rgb[:, :-1, :])
    gy = np.abs(gt_rgb[:, :, 1:] - gt_rgb[:, :, :-1])
    edge_map = np.sqrt(gx**2 + gy**2)
    edge_map = edge_map / (edge_map.max() + 1e-6)  # Normalize
    
    # Loss calculation: normal_map * edge_map [S1][S2, unofficial]
    # The source specifies the loss term is the product of the normal map and edge map.
    # We compute the L1 difference between rendered normals and a target (e.g., depth-derived normals),
    # weighted by the edge map. If no explicit target is provided, the product acts as a mask for normal consistency.
    # Here we assume a target normal map `target_normals` is available from depth rendering [G].
    target_normals = rendered_normals  # Placeholder for depth-derived normals in a full pipeline
    normal_diff = np.abs(rendered_normals - target_normals)
    loss = np.sum(normal_diff * edge_map)
    
    return loss
```

### Edge Cases and Pitfalls
*   **Atom Scale Selection:** If $S$ is too small, too many Gaussians become atoms, increasing memory usage. If $S$ is too large, fine details are not resolved [S2, unofficial].
*   **Warm-Up Phase:** If $t_w$ is too short, the split threshold rises too quickly, preventing the formation of small Atom Gaussians [S2, unofficial].
*   **DTU Dataset:** For object-centered datasets, the prune threshold $\epsilon$ should be increased to $0.5$ to avoid over-pruning [S2, unofficial].
*   **Scale Learning Rate:** For object-centered datasets, set scale learning rate $\eta_s = 0$ to maximize geometric accuracy [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Similar to 3DGS, but with additional overhead for atomization checks and edge-aware loss computation [S2, unofficial].
*   **Memory Complexity:** Can result in a similar or even reduced number of Gaussians compared to original 3DGS due to merging of large surfaces, while retaining competitive rendering quality [S2, unofficial].
*   **Performance:** On Mip-NeRF360, AtomGS achieves an average training time of 0.28 hours and a model size of 749MB, compared to 3DGS's 0.40 hours and 869MB [S2, unofficial].
*   **Strengths:** Better geometric accuracy, faster convergence, and more stable densification trend (declining and stabilizing Gaussian count) [S2, unofficial].
*   **Limitations:** Requires rendering normal maps from the current Gaussians and computing edge maps from ground truth RGB images during training, adding minor pipeline steps [S1][S2, unofficial].

## Background
Atomized Proliferation (AtomGS) was introduced by Liu et al. in 2024 [S2, unofficial]. It addresses the issue of standard 3DGS Gaussians drifting and splitting freely, leading to noisy 3D meshes and blurry artifacts [S2, unofficial]. The method builds on the standard 3DGS representation but introduces specific constraints on Gaussian size and orientation to better align with scene geometry [S2, unofficial].

## Sources
[S1] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S2] AtomGS: Atomizing Gaussian Splatting for High-Fidelity Radiance Field, https://core.ac.uk/works/391753628, fetched 2026-10-30 (unofficial)
