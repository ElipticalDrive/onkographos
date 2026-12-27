# GaussianFlow

Also called: DDDM

## Overview
GaussianFlow treats each Gaussian as a dynamic particle advected by a 3D velocity field [S1, unofficial], and obtains the 4D reconstruction by integrating the flow over time [S1, unofficial]. It solves the problem of efficient, high-fidelity reconstruction from monocular or multi-view video by replacing implicit neural deformation fields with an explicit Dual-Domain Deformation Model (DDDM) [S3]. Unlike its sibling [Dynamic 3D Gaussians](5703-dynamic-3d-gaussian-splatting.md), which tracks time-varying attributes via local-rigid and ARAP constraints, GaussianFlow explicitly models attribute deformations in both time and frequency domains to capture complex motions without neural networks [S3][S5, unofficial]. It differs from [Gaussian Splatting Lucas-Kanade](7333-gaussian-splatting-lucas-kanade.md), which applies optical flow directly to rendered primitives for alignment, by using an explicit flow field for temporal regularization of the underlying Gaussian parameters [S1, unofficial][S4, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** A sequence of images (monocular or multi-view) with known camera poses (or estimated poses) and timestamps $t$ [S3].
- **Outputs:** A set of 3D Gaussians $\{G_j\}$ where each Gaussian $j$ has time-varying attributes: position $\boldsymbol{\mu}_j(t)$, rotation $q_j(t)$, scale $\mathbf{s}_j(t)$, and radiance $\mathbf{c}_j(t)$ [S3].

**Data Structures:**
Each Gaussian $j$ stores canonical (static) attributes and deformation coefficients for the DDDM [G].
- **Canonical Position:** $\boldsymbol{\mu}_j^0 \in \mathbb{R}^3$ [G]
- **Canonical Rotation:** $q_j^0 \in \mathbb{R}^4$ (unit quaternion) [G]
- **Canonical Scale:** $\mathbf{s}_j^0 \in \mathbb{R}^3$ [G]
- **Canonical Radiance:** $\mathbf{c}_j^0 \in \mathbb{R}^3$ (or SH coefficients) [G]
- **Deformation Coefficients:** Stored per attribute, representing polynomial and Fourier coefficients [G].

**Dual-Domain Deformation Model (DDDM):**
The DDDM models the time-dependent residual for each deformable attribute (position, rotation, and radiance) by combining polynomial fitting in the time domain and Fourier approximation in the frequency domain [S3][S5, unofficial].

For a generic attribute $A$ (e.g., position component $x$), the value at time $t$ is:
$$ A_j(t) = A_j^0 + \Delta A_j^{\text{poly}}(t) + \Delta A_j^{\text{fourier}}(t) $$

1.  **Time Domain (Polynomial):** Captures smooth, low-frequency motion.
    $$ \Delta A_j^{\text{poly}}(t) = \sum_{k=1}^{K} \alpha_{j,k}^A t^k $$
    where $\alpha_{j,k}^A$ are learned polynomial coefficients and $K$ is the polynomial order [S3][S5, unofficial].

2.  **Frequency Domain (Fourier):** Captures high-frequency, oscillatory motions.
    $$ \Delta A_j^{\text{fourier}}(t) = \sum_{m=1}^{M} \left( \beta_{j,m}^A \cos(2\pi m t) + \gamma_{j,m}^A \sin(2\pi m t) \right) $$
    where $\beta_{j,m}^A, \gamma_{j,m}^A$ are learned Fourier coefficients and $M$ is the number of Fourier terms [G].

**Adaptive Timestep Scaling:**
To prevent optimization problems caused by uniform time division and avoid over-fitting the scene to only frames with violent motions, adaptive timestep scaling is applied [S2][S3].

**Optimization Loop:**
The training iterates between static optimization and dynamic optimization [S2][S5, unofficial].
1.  **Static Optimization:** Optimizes canonical attributes $\boldsymbol{\mu}_j^0, q_j^0, \mathbf{s}_j^0, \mathbf{c}_j^0$ while keeping deformation coefficients fixed or zero-initialized [G].
2.  **Dynamic Optimization:** Optimizes the deformation coefficients ($\alpha, \beta, \gamma$) and potentially refines canonical attributes [G].

**Loss Functions:**
- **Image Loss:** Standard photometric loss between rendered and input images [G].
- **Bidirectional Optical Flow Loss:** 2D flow estimation results are introduced into training to support deformation modeling between neighboring frames [S2][S5, unofficial].
- **Temporal Smoothness Loss:** Encourages smooth variation of attributes over time [S2][S5, unofficial].
- **KNN Rigid Loss:** Regularizes the motion trajectory by applying KNN-based rigid constraints, ensuring that neighboring Gaussians move coherently [S3][S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

# Hyperparameters
K = 3  # Polynomial order
M = 5  # Number of Fourier terms

class Gaussian:
    def __init__(self, mu_0, q_0, s_0, c_0):
        self.mu_0 = np.array(mu_0, dtype=np.float32)
        self.q_0 = np.array(q_0, dtype=np.float32)
        self.s_0 = np.array(s_0, dtype=np.float32)
        self.c_0 = np.array(c_0, dtype=np.float32)
        self.alpha_poly = np.zeros(K)
        self.beta_fourier = np.zeros(M)
        self.gamma_fourier = np.zeros(M)

def normalize_quaternion(q):
    return q / np.linalg.norm(q)

def compute_deformation(g, t):
    poly_res = sum(g.alpha_poly[k] * (t ** (k + 1)) for k in range(K))
    fourier_res = sum(
        g.beta_fourier[m] * np.cos(2 * np.pi * (m + 1) * t) +
        g.gamma_fourier[m] * np.sin(2 * np.pi * (m + 1) * t)
        for m in range(M)
    )
    delta = poly_res + fourier_res
    mu_t = g.mu_0 + delta
    q_t = normalize_quaternion(g.q_0 + delta)
    s_t = g.s_0 + delta
    c_t = g.c_0 + delta
    return mu_t, q_t, s_t, c_t

def adaptive_time_scaling(timestamps):
    t_min, t_max = np.min(timestamps), np.max(timestamps)
    return [(t - t_min) / (t_max - t_min) for t in timestamps]

def compute_image_loss(gaussians, images, timestamps):
    # [S2][S5, unofficial] Standard photometric loss between rendered and input images
    loss = 0.0
    for img, t in zip(images, timestamps):
        rendered = render_gaussians(gaussians, t)
        loss += np.mean((rendered - img) ** 2)
    return loss

def compute_bidirectional_flow_loss(gaussians, images, timestamps):
    # [S2][S5, unofficial] Bidirectional optical flow loss between neighboring frames
    loss = 0.0
    for i in range(len(timestamps) - 1):
        rendered1 = render_gaussians(gaussians, timestamps[i])
        rendered2 = render_gaussians(gaussians, timestamps[i+1])
        flow = compute_flow(rendered1, rendered2)
        loss += np.mean(np.abs(flow))
    return loss

def compute_temporal_smoothness_loss(gaussians, timestamps):
    # [S2][S5, unofficial] Encourages smooth variation of attributes over time
    loss = 0.0
    for g in gaussians:
        for t in timestamps:
            dt = timestamps[1] - timestamps[0]
            t_prev = max(0, t - dt)
            t_next = min(1, t + dt)
            mu_prev, _, _, _ = compute_deformation(g, t_prev)
            mu_next, _, _, _ = compute_deformation(g, t_next)
            loss += np.mean((mu_next - mu_prev) ** 2)
    return loss

def compute_knn_rigid_loss(gaussians, timestamps):
    # [S3][S5, unofficial] KNN-based rigid constraints for neighboring Gaussians
    loss = 0.0
    for g in gaussians:
        neighbors = find_knn(g, gaussians, k=5)
        for n in neighbors:
            loss += np.mean((g.mu_0 - n.mu_0) ** 2)
    return loss

def render_gaussians(gaussians, t):
    # [G] Standard 3DGS rasterization at time t
    return np.zeros((100, 100, 3))

def compute_flow(img1, img2):
    # [G] Standard optical flow estimation
    return np.zeros((100, 100, 2))

def find_knn(query, points, k):
    # [G] Standard KNN search
    return points[:k]

def optimize_canonical_attributes(gaussians, images, timestamps):
    # [G] Standard 3DGS rasterization and gradient update for canonical attributes
    for g in gaussians:
        g.mu_0 -= 0.01 * np.random.randn(3)
        g.q_0 -= 0.01 * np.random.randn(4)
        g.s_0 -= 0.01 * np.random.randn(3)
        g.c_0 -= 0.01 * np.random.randn(3)

def optimize_deformation_coeffs(gaussians, images, timestamps):
    # [G] Standard gradient update for deformation coefficients
    for g in gaussians:
        g.alpha_poly -= 0.01 * np.random.randn(K)
        g.beta_fourier -= 0.01 * np.random.randn(M)
        g.gamma_fourier -= 0.01 * np.random.randn(M)

def train_gaussian_flow(images, timestamps, num_iterations):
    gaussians = [Gaussian(mu_0, q_0, s_0, c_0) for mu_0, q_0, s_0, c_0 in initial_points]
    scaled_ts = adaptive_time_scaling(timestamps)
    optimizer_params = []
    for g in gaussians:
        optimizer_params.extend([g.alpha_poly, g.beta_fourier, g.gamma_fourier])

    for iteration in range(num_iterations):
        if iteration % 2 == 0:
            optimize_canonical_attributes(gaussians, images, scaled_ts)
        else:
            optimize_deformation_coeffs(gaussians, images, scaled_ts)

        img_loss = compute_image_loss(gaussians, images, scaled_ts)
        flow_loss = compute_bidirectional_flow_loss(gaussians, images, scaled_ts)
        smooth_loss = compute_temporal_smoothness_loss(gaussians, scaled_ts)
        rigid_loss = compute_knn_rigid_loss(gaussians, scaled_ts)

        total_loss = img_loss + flow_loss + smooth_loss + rigid_loss
        # [G] Standard gradient descent step
        for p in optimizer_params:
            p -= 0.01 * np.gradient(p)
    return gaussians
```

## Subtopics

### [Gaussian Splatting Lucas-Kanade](7333-gaussian-splatting-lucas-kanade.md)
Gaussian Splatting Lucas-Kanade is a method that directly applies optical flow estimation to the rendered Gaussians, using the flow to align dynamic objects across frames and improve temporal consistency. It distinguishes itself from parent method [GaussianFlow](6149-gaussianflow.md), which uses an explicit flow field for temporal regularization, by operating directly on the rendered Gaussian primitives rather than an explicit geometric point cloud or a separate flow MLP.

### MotionGS
MotionGS is a dynamic representation method that adds explicit motion supervision to the deformation field by decomposing optical flow into camera and object motion components [S6]. It uses the formula $F^M_{t\to t+1} = F_{t\to t+1} - F^C_{t\to t+1}$, where $F^M_{t\to t+1}$ is the object motion flow, $F_{t\to t+1}$ is the total optical flow, and $F^C_{t\to t+1}$ is the camera-induced flow [S6]. The flow loss is defined as $L_{\text{flow}} = \| s_g(F^M_{t\to t+1}) - F^G_{t\to t+1} \|_1$, where $s_g$ is the stop-gradient operator and $F^G_{t\to t+1}$ is the projected Gaussian flow [S6]. A known pitfall is that MotionGS exhausted 80 GB GPU memory at iteration 7,600 on the DyNeRF flame_steak sequence and did not complete [S6].

## Operating characteristics
- **Training Speed:** Achieves 5× faster training speed compared with per-frame 3DGS modeling [S3].
- **Rendering Speed:** Preserves ultra-fast rendering speed comparable to original 3DGS, enabling real-time rendering [S3].
- **Memory:** Stores a single set of deformable Gaussians with deformation coefficients, eliminating the need to train separate 3DGS models for each frame [S3].
- **Strengths:** Handles complex scene deformations across long video footage; supports both multi-view and monocular videos; explicit deformation modeling avoids the slow training and rendering of NeRF-based approaches [S3].
- **Limitations:** Requires adaptive timestep scaling to avoid overfitting to frames with violent motions [S3].
- **When to Use:** Dynamic scene reconstruction and real-time rendering from monocular or multi-view videos where training speed and rendering fidelity are critical [S3].

## Background
GaussianFlow was introduced by Yao et al. [S3]. It builds on the success of 3D Gaussian Splatting (3DGS) for static scenes and addresses the limitations of NeRF-based dynamic reconstruction methods, which suffer from slow training and rendering speeds [S3]. The method was developed to enable fast dynamic scene reconstruction and real-time rendering from both multi-view and monocular videos [S3]. It is used in applications requiring high-fidelity 4D reconstruction and real-time rendering [S3].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S3] Gaussian-Flow: 4D Reconstruction with Dynamic 3D Gaussian Particle, https://doi.org/10.1109/cvpr52733.2024.01997, fetched 2026-10-26
[S4] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S5] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S6] Gaussian Splatting for real-time scene reconstruction: Methods, systems, and trade-offs, https://doi.org/10.1016/j.patcog.2026.115120, fetched 2026-10-26
