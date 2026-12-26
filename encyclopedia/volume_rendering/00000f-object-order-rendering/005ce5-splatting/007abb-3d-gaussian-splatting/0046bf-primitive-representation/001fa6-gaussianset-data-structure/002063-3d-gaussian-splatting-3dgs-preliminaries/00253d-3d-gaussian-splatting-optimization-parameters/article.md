# 3D Gaussian Splatting Optimization Parameters

Also called: 25 Things Every Principal Must Know, 3DGS Training Hyperparameters, Densification and Opacity Reset Settings, Principal Knowledge Points

## Overview
This method defines the hyperparameters and procedural rules for optimizing a set of 3D Gaussians to reconstruct a scene from images [S2, unofficial]. It sets apart from NeRF-based methods by replacing MLP+ray-marching with explicit anisotropic Gaussians and tile rasterization [S2, unofficial]. Adaptive density control (clone, split, prune, opacity reset) and periodic opacity resets are the key training tricks that drive convergence [S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:** Initial set of $N$ 3D Gaussians, training images with known camera poses, and optimization hyperparameters [S2, unofficial].
**Outputs:** Optimized set of Gaussians with updated parameters $(\boldsymbol{\mu}, q, s, \alpha, \mathrm{SH})$ [S2, unofficial].

### Data Structures
Each Gaussian $g_i$ stores center $\boldsymbol{\mu}_i \in \mathbb{R}^3$, orientation $q_i \in \mathbb{R}^4$ (normalized quaternion), scale $s_i \in \mathbb{R}^3$, opacity $\alpha_i \in [0, 1]$, and spherical harmonics coefficients $\mathrm{SH}_i$ [S2, unofficial]. The covariance matrix is reconstructed as $\Sigma_i = R_i \, \mathrm{diag}(s_i)^2 \, R_i^\top$, where $R_i$ is the rotation matrix derived from $q_i$ [S2, unofficial].

### Optimization Steps
The training process alternates between rendering, loss computation, and density control [S2, unofficial].
1. **Initialization**: Place initial Gaussians using Structure-from-Motion (SfM) points and set initial scales based on nearest-neighbor distances [G]. Initialize opacities to a small value [G].
2. **Rendering**: Project each Gaussian to 2D using EWA splatting, which linearizes the perspective projection at $\boldsymbol{\mu}_c$ to obtain $\Sigma_{2D}$ [S2, unofficial]. Render the image via alpha compositing of 2D Gaussian footprints [S2, unofficial].
3. **Loss Computation**: Compute photometric loss (e.g., L1 + SSIM) between rendered and ground-truth images [G].
4. **Gradient Accumulation**: Accumulate gradients for $\boldsymbol{\mu}_i$ and other parameters, tracking the magnitude $\|\nabla_{\boldsymbol{\mu}_i} \mathcal{L}\|$ [G].
5. **Adaptive Density Control**: Performed periodically during training [S2, unofficial].
   - **Clone**: For Gaussians with high gradient magnitude, clone the Gaussian [S2, unofficial].
   - **Split**: For Gaussians with high gradient magnitude, split the Gaussian into two [S2, unofficial].
   - **Prune**: Remove Gaussians with low opacity or small scale [S2, unofficial].
   - **Opacity Reset**: Reset opacities of all Gaussians periodically to prevent saturation and allow further densification [S2, unofficial].

### Parameters
- **Densification Gradient Threshold ($\tau$)**: Approximately $2 \times 10^{-4}$ [S2, unofficial].
- **Opacity Reset Interval ($K_{\text{reset}}$)**: Every 3000 iterations [S2, unofficial].
- **Clone/Split/Prune Thresholds**: Specific scale and opacity thresholds for clone, split, and prune operations are not given in the sources.
- **Opacity Reset Value**: The exact value to which opacities are reset is not given in the sources.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Gaussian:
    def __init__(self, mu, q, scale, alpha, SH):
        self.mu = np.array(mu, dtype=np.float32)
        self.q = np.array(q, dtype=np.float32)
        self.scale = np.array(scale, dtype=np.float32)
        self.alpha = float(alpha)
        self.SH = np.array(SH, dtype=np.float32)
        self.to_remove = False

def optimize_gaussians(gaussians, images, poses, num_iterations,
                       grad_threshold=2e-4,
                       opacity_reset_interval=3000,
                       densify_interval=100,
                       lr=1.0):
    def render(gs, ps):
        # EWA splatting: linearize perspective at mu_c to get Sigma_2D, then alpha composite footprints [S2, unofficial]
        # Standard tile rasterization and alpha blending [G]
        return np.zeros_like(images[0])

    def compute_loss(rendered, target):
        # Photometric loss (L1 + SSIM) [G]
        return np.mean(np.abs(rendered - target))

    def compute_gradients(loss, gs):
        # Backpropagate through the differentiable rasterizer [G]
        return {g: np.zeros_like(g.mu) for g in gs}

    def update_parameters(gs, grads, lr):
        for g in gs:
            g.mu -= lr * grads[g].mu
            g.alpha -= lr * grads[g].alpha
            g.scale -= lr * grads[g].scale
            g.q -= lr * grads[g].q
            g.SH -= lr * grads[g].SH

    def reset_opacities(gs):
        # Reset all opacities to a small value [S2, unofficial]
        # Exact reset value not given in sources. [G]
        for g in gs:
            g.alpha = 0.01

    def clone_gaussian(g):
        # Create copy at mu with perturbation, copy q, s, alpha, SH [G]
        new_mu = g.mu + np.random.normal(0, 0.01, 3)
        new = Gaussian(new_mu, g.q.copy(), g.scale.copy(), g.alpha, g.SH.copy())
        gaussians.append(new)

    def split_gaussian(g):
        # Create two copies with reduced scale (e.g., /1.6) [G]
        new1 = Gaussian(g.mu.copy(), g.q.copy(), g.scale.copy() / 1.6, g.alpha, g.SH.copy())
        new2 = Gaussian(g.mu.copy(), g.q.copy(), g.scale.copy() / 1.6, g.alpha, g.SH.copy())
        gaussians.extend([new1, new2])

    def prune_gaussian(g):
        # Mark for removal from list [G]
        g.to_remove = True

    for it in range(num_iterations):
        rendered_image = render(gaussians, poses)
        loss = compute_loss(rendered_image, images[it % len(images)])
        gradients = compute_gradients(loss, gaussians)
        update_parameters(gaussians, gradients, lr)

        if it % densify_interval == 0:
            to_clone, to_split, to_prune = [], [], []
            for g in gaussians:
                grad_mag = np.linalg.norm(gradients[g].mu)
                # Clone: high gradient magnitude. Exact opacity threshold not given. [S2, unofficial]
                if grad_mag > grad_threshold:
                    to_clone.append(g)
                # Split: high gradient magnitude. Exact scale threshold not given. [S2, unofficial]
                if grad_mag > grad_threshold:
                    to_split.append(g)
                # Prune: low opacity. Exact threshold not given. [S2, unofficial]
                if g.alpha < 0.01:
                    to_prune.append(g)
            for g in to_clone: clone_gaussian(g)
            for g in to_split: split_gaussian(g)
            for g in to_prune: prune_gaussian(g)
            gaussians = [g for g in gaussians if not g.to_remove]

        if it % opacity_reset_interval == 0:
            reset_opacities(gaussians)
```

### Edge Cases and Pitfalls
- **Popping Artifacts**: Arise from per-tile center-depth sort; use StopThePop, GOF, or exact pixel sort to fix them [S2, unofficial].
- **Precision**: Using log-space for scales prevents negative values and improves optimization stability [G].
- **Boundaries**: Low thresholds cause Gaussian explosion; monitor memory usage [G].
- **Degenerate Input**: Low-texture scenes yield small gradients, causing insufficient densification; adjust thresholds or add priors [G].

## Subtopics

### Mip-Splatting
Fixes scale-aliasing via 3D smoothing + 2D Mip filter [S2, unofficial]. Use when high-frequency details cause aliasing artifacts.

### 2DGS
Replaces 3D ellipsoids with oriented disks for better surface reconstruction [S2, unofficial]. Use when geometry/mesh extraction is the primary goal.

### Scaffold-GS / Octree-GS
Uses voxel anchors + tiny MLP for compression and far-view extrapolation [S2, unofficial]. Use when model size is a constraint.

### Hierarchical 3DGS
Provides Level-of-Detail (LoD) from city-scale to centimeter close-ups [S2, unofficial]. Use for large-scale scenes.

## Operating characteristics
- **Time Complexity**: Rendering is $O(N)$ where $N$ is the number of Gaussians. Densification adds sparse overhead [G].
- **Memory Complexity**: $O(N)$ per Gaussian [G]. Vanilla 3DGS uses 1–3 M Gaussians for room-scale scenes, occupying 200–800 MB on disk [S2, unofficial].
- **Performance**: Real-time rendering is achievable with tile-based rasterization. Optimization speed scales with $N$ and iteration count [G].
- **Strengths**: High-quality novel view synthesis, real-time rendering, explicit representation [G].
- **Limitations**: Large model size, potential for popping artifacts due to per-tile center-depth sort (mitigated by StopThePop, GOF, exact pixel sort) [S2, unofficial].
- **When to Use**: Photorealistic novel view synthesis, room-scale scenes with plenty of views [S2, unofficial].
- **When Not to Use**: When surface mesh quality is critical (use 2DGS), or when model size is extremely constrained (use LightGaussian, SOG, EAGLES, RDO-Gaussian) [S2, unofficial].
- **Benchmarking**: Report compression, FPS, and memory alongside quality metrics; numbers without them are misleading [S2, unofficial].

## Background
3D Gaussian Splatting (3DGS) replaces NeRF's MLP+ray-march with explicit anisotropic Gaussians and tile rasterization [S2, unofficial]. The optimization parameters described here are based on the original implementation and its refinements [S2, unofficial]. The method has become a standard for radiance-field optimization, with variants addressing compression, dynamic scenes, and geometry extraction [S2, unofficial].

## Sources
[S1] Learning Heterogeneous Mixture of Scene Experts for Large-Scale Neural Radiance Fields., https://doi.org/10.1109/tpami.2025.3603305, fetched 2026-10-26
[S2] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
