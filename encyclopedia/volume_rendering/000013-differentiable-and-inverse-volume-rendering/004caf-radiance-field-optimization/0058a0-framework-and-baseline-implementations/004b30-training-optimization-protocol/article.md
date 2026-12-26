# Training & Optimization Protocol

Also called: Splatfacto Training Protocol

## Overview
This protocol defines the training loop for decomposed Gaussian splatting, optimizing static scene geometry alongside a set of distractor Gaussians to model unmodeled background elements [S1]. It builds on [Framework and Baseline Implementations](16220-framework-and-baseline-implementations.md) by introducing distinct learning rates and densification schedules for distractor points.

## How it works
**Inputs:** Training images, camera poses, initial static point cloud (from COLMAP), and hyperparameters [S1].
**Outputs:** Optimized static and distractor Gaussian parameters [S1].

**Data Structures:**
1.  **Static Gaussians:** Initialized from COLMAP point cloud [S1]. Parameters include mean $\mu$, opacity $\alpha$, scale $s$, rotation $q$ (quaternion), and spherical harmonic coefficients $c_{lm}$ [G].
2.  **Distractor Gaussians:** Initialized as 1000 points per training image [S1]. Parameters include mean $\mu$, opacity $\alpha$, scale $s$, rotation $q$, and RGB color $C$ [G]. No spherical harmonics are used for distractors in the base protocol [G].

**Steps:**
1.  **Initialization:** Initialize static Gaussians using the standard COLMAP point cloud method [S1]. Initialize 1000 distractor points per training image [S1].
2.  **Optimization Loop:** Optimize all static and distractor parameters using the Adam optimizer [S1].
3.  **Learning Rates:** Apply distinct learning rates for distractor parameters: quaternions $q=0.01$, scales $s=0.05$, RGB colors $C=0.025$ [S1]. Means $\mu$ and opacities $\alpha$ use Splatfacto defaults [S1].
4.  **Densification:** Apply densification to distractor Gaussians. Stop densification after 15,000 iterations [S1].
5.  **Pruning:** Apply pruning based on opacity threshold $T_\epsilon = 0.003$ [S1].
6.  **Iteration Limits:** Train for 30,000 iterations on RobustNeRF, On-the-go, and Mip-NeRF-360 datasets [S1]. Train for 200,000 iterations on Photo Tourism datasets [S1]. For Photo Tourism, employ appearance modeling from WildGaussians using an MLP with 2 hidden layers of size 128, per-image embedding dimension $d_e=32$, and per-Gaussian embedding dimension $d_z=24$ initialized with Fourier frequencies of 4 components [S1].

**Parameters:**
*   **Optimizer:** Adam [S1].
*   **Scheduler:** Exponential decay scheduler with rates 0.0001, 0.0002, and 0.00001 [S1].
*   **Regularization Weights:** $\lambda_s = 0$, $\lambda_d = 0.01$, $\lambda_{bg} = 0.15$ [S1].
*   **Alpha-head Regularization:** 0.002 [S1].
*   **Remaining SH Orders Regularization:** 0.0001 [S1].
*   **Opacity Threshold ($T_\epsilon$):** 0.003 [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_protocol(static_gaussians, distractor_gaussians, images, cameras, max_iter=30000):
    # Initialize Adam optimizer states for all parameters
    adam_states = {p: {'m': 0.0, 'v': 0.0} for p in static_gaussians.params + distractor_gaussians.params}
    decay_rates = [0.0001, 0.0002, 0.00001]
    
    for k in range(max_iter):
        # Standard differentiable rasterization and loss computation
        batch_imgs, batch_cams = sample_batch(images, cameras)
        rendered_imgs = render(static_gaussians, distractor_gaussians, batch_cams)
        loss = compute_loss(rendered_imgs, batch_imgs)
        grads = compute_gradients(loss, static_gaussians.params + distractor_gaussians.params)
        
        for i, p in enumerate(static_gaussians.params + distractor_gaussians.params):
            # Determine learning rate based on parameter type
            if p in distractor_gaussians.quaternions: lr = 0.01
            elif p in distractor_gaussians.scales: lr = 0.05
            elif p in distractor_gaussians.rgb: lr = 0.025
            elif p in distractor_gaussians.means: lr = 0.00016  # Splatfacto default [G]
            elif p in distractor_gaussians.opacities: lr = 0.05  # Splatfacto default [G]
            else: lr = decay_rates[k % len(decay_rates)]
            
            # Adam update step
            adam_states[p]['m'] = 0.9 * adam_states[p]['m'] + 0.1 * grads[i]
            adam_states[p]['v'] = 0.999 * adam_states[p]['v'] + 0.001 * grads[i]**2
            p -= lr * adam_states[p]['m'] / (adam_states[p]['v']**0.5 + 1e-8)
            
        # Densification stops after 15k iterations
        if k < 15000:
            distractor_gaussians.densify()
            
        # Pruning with threshold T_epsilon = 0.003
        threshold = 0.003
        static_gaussians.prune(threshold)
        distractor_gaussians.prune(threshold)
```

## Subtopics

### Perceptual Loss Weighting
Uses a combined photometric and perceptual loss for training: $L = \sum_{m=1}^{M} (L_{MSE}(I_{render}^{(m)}, I_{gt}^{(m)}) + \lambda L_{LPIPS}(I_{render}^{(m)}, I_{gt}^{(m)}))$, where $M$ is the number of novel views rendered in a single pass [S2]. The weight $\lambda$ for the perceptual loss $L_{LPIPS}$ is set to 0.05 [S2].

### Symmetric View Mirroring
A data augmentation technique for single-view reconstruction of roughly symmetric real-world objects (e.g., shoes) [S3, unofficial]. It generates mirrored versions of input images to simulate opposite viewpoints, training on the combined dataset to reconstruct the full 3D mesh despite lacking back-side samples [S3, unofficial]. The problem is highly ill-posed, and reconstruction quality for unseen parts remains lower compared to multi-view training [S3, unofficial].

### Long-Sequence Stress Test Protocol
Evaluates stability over extended sequence lengths by scaling training iterations and densification/pruning schedules proportionally [S4]. Tested on sequence lengths {300, 600, 900, 1200} frames using the `flame_salmon` scene from N3DV [S4]. CC-4DGS PSNR degrades from 29.62 dB (300f) to 29.12 dB (1200f, Δ = -0.50 dB), while Swift4D degrades from 29.48 dB to 28.24 dB (Δ = -1.25 dB), retaining a +0.88 dB advantage at 1200 frames [S4]. The test indicates frequency-based time encoding with depth-3 TimeMLP avoids disproportionate long-sequence failure modes compared to 4D hash-grid baselines [S4]. A single-scene stress test does not prove general long-duration scalability [S4].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per iteration for rendering and gradient computation, where $N$ is the number of Gaussians [G].
*   **Memory Complexity:** Scales with the number of static and distractor Gaussians. Distractor Gaussians add 1000 points per training image initially [S1].
*   **Strengths:** Explicitly models distractors to remove background artifacts. Distinct learning rates allow separate optimization of distractor parameters [S1].
*   **Limitations:** Requires tuning of distractor learning rates and densification schedules. Specific to decomposed splatting methods [S1].
*   **When to use:** Scenes with complex, unmodeled backgrounds requiring distractor-free rendering [S1].
*   **When not to use:** Not given in the sources.

## Background
The protocol originates from the DeSplat method, which introduces decomposed Gaussian splatting for distractor-free rendering [S1]. It builds on the Splatfacto baseline, adopting its default hyperparameters for static points while introducing specific settings for distractor points [S1]. The method was evaluated on RobustNeRF, On-the-go, Mip-NeRF-360, and Photo Tourism datasets [S1]. The long-sequence stress test protocol was introduced in CC-4DGS to evaluate dynamic Gaussian Splatting stability [S4]. The symmetric view mirroring technique was proposed in Pix2Vex for single-view reconstruction [S3, unofficial].

## Sources
[S1] DeSplat: Decomposed Gaussian Splatting for Distractor-Free Rendering, https://doi.org/10.1109/CVPR52734.2025.00076, fetched 2026-11-03
[S2] VolSplat: Rethinking Feed-Forward 3D Gaussian Splatting with Voxel-Aligned Prediction, https://doi.org/10.1007/978-3-032-37232-1_1, fetched 2026-10-26
[S3] Pix2Vex: Image-to-Geometry Reconstruction using a Smooth Differentiable Renderer, https://doi.org/10.48550/arxiv.1903.11149, fetched 2026-10-26 (unofficial)
[S4] CC-4DGS: Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3721136, fetched 2026-10-27
