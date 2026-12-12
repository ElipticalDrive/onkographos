# Training & Optimization Protocol

Also called: Splatfacto Training Protocol

## Overview
This protocol defines the standard training loop and hyperparameter configuration for decomposed Gaussian splatting methods, specifically targeting distractor-free rendering by optimizing static scene geometry alongside learnable distractor points [S1]. It solves the problem of background clutter and dynamic artifacts in static scene reconstruction by explicitly modeling distractors as Gaussian primitives [S1]. It differs from general radiance field optimization by maintaining a dual-structure of static (COLMAP-initialized) and distractor (randomly initialized) Gaussians with distinct learning rate schedules and densification limits [S1]. It builds on [Optimization Loops and Training Procedures](5622-optimization-loops-and-training-procedures.md).

## How it works

### Inputs and Outputs
**Inputs:**
*   Training images and corresponding camera poses [G].
*   Dataset type (e.g., RobustNeRF, On-the-go, Mip-NeRF-360, or Photo Tourism) [S1].
*   Optional: Single-view images for symmetric object reconstruction [S3, unofficial].

**Outputs:**
*   Optimized parameters for static Gaussians (means, opacities, scales, rotations, spherical harmonics) [S1].
*   Optimized parameters for distractor Gaussians (means, opacities, scales, rotations, RGB) [S1].
*   Optional: Appearance embeddings (MLP weights and per-image/per-Gaussian embeddings) [S1].

### Data Structures
The method maintains two sets of Gaussian primitives:
1.  **Static Gaussians:** Initialized from a COLMAP point cloud [S1]. Parameters include mean $\mu$, opacity $\alpha$, scale $s$, rotation quaternion $q$, and spherical harmonics coefficients $c_{lm}$ [S1].
2.  **Distractor Gaussians:** Initialized randomly [G]. Parameters include mean $\mu$, opacity $\alpha$, scale $s$, rotation quaternion $q$, and RGB color $C$ [S1].

### Steps
1.  **Initialization:**
    *   Initialize static Gaussians using the standard COLMAP point cloud method [S1].
    *   Initialize 1000 distractor points per training image [S1].
    *   If using appearance modeling (e.g., WildGaussians style), initialize an MLP with 2 hidden layers of size 128, per-image embedding $e_j \in \mathbb{R}^{32}$, and per-Gaussian embedding $z_i \in \mathbb{R}^{24}$ initialized with Fourier frequencies with 4 components [S1].

2.  **Optimization Loop:**
    *   For each iteration $t$:
        *   Render the scene using the current static and distractor Gaussians [G].
        *   Compute the loss function. For standard training, this is typically photometric MSE. If perceptual loss is enabled, use the combined loss:
            $$ L = \sum_{m=1}^{M} \left( L_{MSE}(I_{render}^{(m)}, I_{gt}^{(m)}) + \lambda L_{LPIPS}(I_{render}^{(m)}, I_{gt}^{(m)}) \right) $$
            where $M$ is the number of novel views rendered in a single pass, and $\lambda = 0.05$ [S2].
        *   Backpropagate and update parameters using the Adam optimizer [S1].
        *   Apply exponential decay scheduler to the learning rate with decay rates of 0.0001, 0.0002, and 0.00001 [S1].

3.  **Learning Rate Configuration:**
    *   **Distractor Points:**
        *   Quaternions ($q$): 0.01 [S1].
        *   Scales ($s$): 0.05 [S1].
        *   RGB ($C$): 0.025 [S1].
        *   Means ($\mu$) and Opacities ($\alpha$): Use Splatfacto defaults [S1].
    *   **Static Points:**
        *   Use Splatfacto defaults for all parameters [S1].
        *   Regularization on alpha-heads: 0.002 [S1].
        *   Learning rate for remaining SH orders: 0.0001 [S1].

4.  **Regularization:**
    *   Apply regularization weights: $\lambda_s = 0$, $\lambda_d = 0.01$, $\lambda_{bg} = 0.15$ [S1].
    *   Apply threshold $T_\epsilon = 0.003$ for regularization [S1].

5.  **Densification Control:**
    *   Densification of distractor Gaussians stops after 15,000 iterations [S1].
    *   Static Gaussians follow standard densification/pruning schedules [G].

6.  **Termination:**
    *   **RobustNeRF/On-the-go/Mip-NeRF-360:** Train for 30,000 iterations [S1].
    *   **Photo Tourism:** Train for 200,000 iterations [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

# Constants from evidence
DEFAULT_LR = 1e-3  # [G] Standard Splatfacto default learning rate
LAMBDA_LPIPS = 0.05  # [S2] Perceptual loss weight
DENSIFY_STOP_ITER = 15000  # [S1]

def initialize_from_colmap(colmap_points):
    """Initialize static Gaussians from COLMAP point cloud."""
    return GaussianSet(colmap_points)

def initialize_random(images, count_per_image):
    """Initialize distractor Gaussians randomly per image."""
    return GaussianSet(np.random.randn(len(images) * count_per_image, 10))

class GaussianSet:
    def __init__(self, params):
        self.params = params
        self.quaternions = params[:, 0:4]
        self.scales = params[:, 4:7]
        self.rgb = params[:, 7:10]
        self.means = params[:, 10:13]
        self.opacities = params[:, 13:14]
    def parameters(self):
        return [self.quaternions, self.scales, self.rgb, self.means, self.opacities]
    def regularization(self):
        return np.mean(self.scales)  # [G] Placeholder for actual reg term

class MLP:
    def __init__(self, hidden_sizes):
        self.hidden_sizes = hidden_sizes
    def parameters(self):
        return []  # [G] MLP weights

class Adam:
    def __init__(self, params_groups, lr):
        self.params_groups = params_groups
        self.lr = lr
    def zero_grad(self): pass
    def step(self): pass  # [G] Standard Adam update step

class ExponentialDecay:
    def __init__(self, decay_rates):
        self.decay_rates = decay_rates
    def step(self): pass  # [G] Standard exponential decay step

def render(static_gaussians, distractor_gaussians, cameras):
    """Render scene using 3D Gaussian splatting."""
    return np.zeros_like(cameras.images)  # [G] Standard rasterization output

def mse(pred, target):
    return np.mean((pred - target) ** 2)

def lpips(pred, target):
    return np.mean(np.abs(pred - target))  # [G] Simplified perceptual metric

def densify_distractor_gaussians(gaussians):
    pass  # [G] Standard densification logic

def densify_static_gaussians(gaussians):
    pass  # [G] Standard densification logic

def train_desplat(dataset, iterations, distractor_count_per_image=1000):
    # 1. Initialization
    static_gaussians = initialize_from_colmap(dataset.colmap_points)
    distractor_gaussians = initialize_random(dataset.images, distractor_count_per_image)

    # Appearance modeling setup (if applicable)
    appearance_mlp = MLP([128, 128])
    per_image_embeddings = np.random.randn(len(dataset.images), 32)
    per_gaussian_embeddings = np.random.randn(static_gaussians.params.shape[0], 24)

    # Optimizer setup with specific learning rates [S1]
    static_optimizer = Adam([
        {'params': static_gaussians.parameters(), 'lr': DEFAULT_LR}
    ], lr=DEFAULT_LR)
    distractor_optimizer = Adam([
        {'params': distractor_gaussians.quaternions, 'lr': 0.01},
        {'params': distractor_gaussians.scales, 'lr': 0.05},
        {'params': distractor_gaussians.rgb, 'lr': 0.025},
        {'params': distractor_gaussians.means, 'lr': DEFAULT_LR},
        {'params': distractor_gaussians.opacities, 'lr': DEFAULT_LR}
    ], lr=DEFAULT_LR)
    scheduler = ExponentialDecay([0.0001, 0.0002, 0.00001])

    # 2. Training Loop
    for t in range(1, iterations + 1):
        # Sample batch of images
        images, cameras = dataset.sample_batch()

        # Render
        rendered_images = render(static_gaussians, distractor_gaussians, cameras)

        # Compute Loss
        loss = 0.0
        for m in range(len(images)):
            mse_loss = mse(rendered_images[m], images[m])
            lpips_loss = lpips(rendered_images[m], images[m])
            loss += mse_loss + LAMBDA_LPIPS * lpips_loss

        # Regularization [S1]
        reg_loss = 0.01 * distractor_gaussians.regularization() + 0.15 * background_reg()
        loss += reg_loss

        # Backprop
        static_optimizer.zero_grad()
        distractor_optimizer.zero_grad()
        loss.backward()
        static_optimizer.step()
        distractor_optimizer.step()
        scheduler.step()

        # Densification Control [S1]
        if t < DENSIFY_STOP_ITER:
            densify_distractor_gaussians(distractor_gaussians)
            densify_static_gaussians(static_gaussians)
        else:
            # Stop densifying distractors
            pass

    return static_gaussians, distractor_gaussians
```

### Edge Cases and Pitfalls
*   **Distractor Densification:** Must be stopped at 15,000 iterations to prevent overfitting to noise or distractors [S1].
*   **Symmetric Object Reconstruction:** When using single-view images for symmetric objects (e.g., shoes), the problem is highly ill-posed. Reconstruction quality for unseen parts remains lower compared to multi-view training [S3, unofficial].
*   **Silhouette Losses:** Using silhouette losses can improve or worsen results depending on internal representation consistency; shifts or scaling factors between images may cause accuracy drops [S3, unofficial].

## Subtopics

### Perceptual Loss Weighting
A variant where the training objective includes a perceptual loss term ($L_{LPIPS}$) weighted by $\lambda = 0.05$ [S2]. This is applied alongside photometric MSE loss when rendering $M$ novel views in a single pass [S2]. It is chosen when perceptual quality is prioritized over strict pixel-wise accuracy, particularly in feed-forward or novel-view synthesis contexts [S2].

### Symmetric View Mirroring
A data augmentation technique for single-view reconstruction of roughly symmetric real-world objects (e.g., shoes) [S3, unofficial]. It involves generating mirrored versions of input images to simulate opposite viewpoints, allowing the model to reconstruct the full 3D mesh despite lacking actual back-side training samples [S3, unofficial]. It is chosen when only single-view data is available for symmetric objects. The pitfall is that the problem remains highly ill-posed, and results may still be improved with better datasets or higher resolutions [S3, unofficial].

### Long-Sequence Stress Test Protocol
A protocol for evaluating method stability and degradation over extended sequence lengths by scaling training iterations and densification/pruning schedules proportionally to the sequence length [S4]. It is used to test scalability of dynamic Gaussian splatting methods (e.g., CC-4DGS vs. Swift4D) on long sequences (300 to 1200 frames) [S4]. The pitfall is that single-scene stress tests do not prove general long-duration scalability, though they indicate that frequency-based time encoding with depth-3 TimeMLP avoids disproportionate failure modes compared to 4D hash-grid baselines [S4].

## Operating characteristics

### Time and Memory Complexity
*   **Time:** Training time scales with the number of iterations (30k for standard datasets, 200k for Photo Tourism) [S1]. For long sequences, iterations scale proportionally with frame count [S4].
*   **Memory:** Memory usage depends on the number of static and distractor Gaussians. Distractor initialization adds 1000 points per image [S1]. Appearance modeling adds MLP and embedding memory [S1].

### Measured Performance
*   **Standard Datasets:** Trained for 30k iterations on RobustNeRF, On-the-go, and Mip-NeRF-360 [S1].
*   **Photo Tourism:** Trained for 200k iterations [S1].
*   **Long-Sequence Stress Test (Flame Salmon Scene, N3DV):**
    *   CC-4DGS: PSNR 29.62 dB (300f) → 29.12 dB (1200f), $\Delta = -0.50$ dB [S4].
    *   Swift4D: PSNR 29.48 dB (300f) → 28.24 dB (1200f), $\Delta = -1.25$ dB [S4].
    *   CC-4DGS retains up to +0.88 dB advantage at 1200 frames [S4].

### Strengths and Limitations
*   **Strengths:** Explicitly handles distractors, improving static scene reconstruction quality [S1]. Proven stability in long sequences with appropriate time encoding [S4].
*   **Limitations:** Single-view symmetric reconstruction is ill-posed [S3, unofficial]. Long-sequence scalability is not guaranteed beyond tested scenes [S4].

### When to Use
*   Use for static scene reconstruction where distractors (e.g., moving people, dynamic elements) are present [S1].
*   Use for long-sequence dynamic scenes when using frequency-based time encoding [S4].
*   Do not use for single-view reconstruction of non-symmetric objects without additional data [S3, unofficial].

## Background

### Origin
The protocol originates from the DeSplat method, which decomposes Gaussian splatting into static and distractor components for distractor-free rendering [S1]. It builds on the Splatfacto baseline [S1].

### History and Development
*   **DeSplat:** Introduced the dual-structure optimization with specific learning rates for distractors [S1].
*   **Symmetric View Mirroring:** Proposed in Pix2Vex for single-view reconstruction of symmetric objects [S3, unofficial].
*   **Long-Sequence Stress Test:** Developed in CC-4DGS to evaluate dynamic Gaussian splatting scalability [S4].

### Applications
*   Distractor-free static scene reconstruction [S1].
*   Single-view reconstruction of symmetric objects [S3, unofficial].
*   Long-sequence dynamic scene modeling [S4].

## Sources

[S1] DeSplat: Decomposed Gaussian Splatting for Distractor-Free Rendering, https://doi.org/10.1109/CVPR52734.2025.00076, fetched 2026-11-03
[S2] VolSplat: Rethinking Feed-Forward 3D Gaussian Splatting with Voxel-Aligned Prediction, https://doi.org/10.1007/978-3-032-37232-1_1, fetched 2026-10-26
[S3] Pix2Vex: Image-to-Geometry Reconstruction using a Smooth Differentiable Renderer, https://doi.org/10.48550/arxiv.1903.11149, fetched 2026-10-26 (unofficial)
[S4] CC-4DGS: Computational Deformation and Point-Cloud Compression for Storage-Efficient Dynamic Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3721136, fetched 2026-10-27
