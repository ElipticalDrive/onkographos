# EffGS


## Overview
EffGS is an acceleration framework for 3D Gaussian Splatting that improves training and rendering efficiency while maintaining high-fidelity reconstruction in both bounded and large-scale scenes [S1, unofficial]. It sets itself apart from standard 3DGS and other acceleration methods by combining frequency-aware guidance, localized density control, and adaptive primitive scale modulation to prevent quality degradation in complex environments [S1, unofficial].

## How it works
EffGS modifies the standard 3DGS optimization loop [1795-3d-gaussian-splatting.md] by introducing three key components: Frequency-Aware Optimization, Localized Density Control (LDP), and Adaptive Primitive Compactness [S1, unofficial].

### Inputs and Outputs
*   **Inputs**: A set of training images with known camera poses; a set of 3D Gaussians $\{G_k\}$ initialized from the parent method [G].
*   **Outputs**: Optimized Gaussian parameters (position, opacity, rotation, base-scale, spherical harmonic coefficients) and a unified supervision signal for density control [G].

### Data Structures
The method operates on the standard 3DGS Gaussian representation [S1, unofficial]:
*   Position $\mathbf{p}_k \in \mathbb{R}^3$ [S1, unofficial]
*   Opacity $o_k \in \mathbb{R}$ [S1, unofficial]
*   Rotation $R_k \in \mathbb{R}^{3\times3}$ [S1, unofficial]
*   Base-scale $\mathbf{s}_k = [s_{x_k}, s_{y_k}, s_{z_k}]^\top \in \mathbb{R}^3$ [S1, unofficial]
*   Spherical Harmonic coefficients for color $\mathbf{c}_k$ [S1, unofficial]

EffGS introduces a learnable scalar $\gamma_k$ per Gaussian to modulate scale [S1, unofficial].

### Numbered Steps

1.  **Frequency Mask Generation**:
    For each training image:
    a. Convert the ground-truth image to grayscale and downsample to obtain $I_{\text{down}}$ [S1, unofficial].
    b. Compute the difference-of-Gaussians response $H$:
    $$
    H = I_{\text{down}} * \mathcal{G}_{\sigma_1} - I_{\text{down}} * \mathcal{G}_{\sigma_2}
    $$
    where $\mathcal{G}_\sigma$ is a normalized Gaussian kernel with standard deviation $\sigma$, and $\sigma_2 = 2\sigma_1$ [S1, unofficial].
    c. Determine the bandwidth schedule parameter $f(t)$ based on the current training iteration $t$ and total iterations $T_{\text{total}}$:
    $$
    f(t) = 100 \frac{t}{T_{\text{total}}}
    $$
    d. Set $\sigma_1$ according to the piecewise schedule controlled by $f(t)$ [S1, unofficial].
    e. Upsample $H$ to the original image resolution and normalize [S1, unofficial].
    f. Threshold the response to create the frequency-aware mask $M_{\text{freq}}$:
       - If $f(t) < 50$, threshold the complemented response ($1 - H$) [S1, unofficial].
       - If $f(t) \ge 50$, threshold the direct response ($H$) [S1, unofficial].

2.  **Unified Supervision Signal**:
    a. Compute the pixel-wise reconstruction error between the rendered image $I_{\text{rend}}$ and ground-truth $I_{\text{gt}}$ [G].
    b. Fuse the error-aware mask with $M_{\text{freq}}$ to create a unified 2D supervision signal [S1, unofficial].

3.  **Importance Scoring and Localized Density Control (LDP)**:
    a. Project visible Gaussians to 2D using the projected covariance:
    $$
    \Sigma_k^{2D} = JW\Sigma_k W^\top J^\top
    $$
    where $W \in \mathbb{R}^{3\times3}$ is the rotational part of the world-to-camera transform, $J$ is the projection Jacobian evaluated at $\mathbf{p}_k$, and $\Sigma_k = R_k S_k S_k^\top R_k^\top$ [S1, unofficial].
    b. Accumulate importance scores from the unified supervision signal for each Gaussian based on its projected footprint [S1, unofficial].
    c. Restrict densification (cloning/splitting) and pruning operations only to Gaussians with valid projected footprints in the sampled views, excluding primitives outside the current active set [S1, unofficial].

4.  **Adaptive Primitive Compactness**:
    a. Introduce a learnable scalar $\gamma_k$ for each Gaussian [S1, unofficial].
    b. Modulate the base-scale components during optimization:
    $$
    \mathbf{s}_k^{\text{eff}} = \gamma_k \cdot [s_{x_k}, s_{y_k}, s_{z_k}]^\top
    $$
    c. Jointly optimize $\gamma_k$ and the base scales to adapt the effective primitive extent while retaining the Compact Box rasterization rule [S1, unofficial].

5.  **Rendering and Loss**:
    a. Render the image using front-to-back alpha compositing:
    $$
    \hat{\mathbf{C}}(\mathbf{u}) = \sum_k \mathbf{c}_k \alpha_k(\mathbf{u}) \prod_{\ell < k} (1 - \alpha_\ell(\mathbf{u}))
    $$
    where $\mathbf{u}$ is the image-plane coordinate [S1, unofficial].
    b. Compute the Gaussian alpha value:
    $$
    \alpha_k(\mathbf{u}) = o_k \exp\left(-\frac{1}{2}(\mathbf{u} - \mathbf{p}_k^{2D})^\top (\Sigma_k^{2D})^{-1}(\mathbf{u} - \mathbf{p}_k^{2D})\right)
    $$
    where $\mathbf{p}_k^{2D}$ is the projected Gaussian center [S1, unofficial].
    c. Calculate the standard 3DGS objective:
    $$
    \mathcal{L} = (1 - \lambda_{\text{dssim}})\mathcal{L}_1 + \lambda_{\text{dssim}}(1 - \mathcal{L}_{\text{SSIM}})
    $$
    with $\lambda_{\text{dssim}} = 0.2$ [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def effgs_optimization_step(gaussians, training_images, camera_poses, t, T_total, optimizer):
    # 1. Frequency Mask Generation
    M_freq_list = []
    for img, pose in zip(training_images, camera_poses):
        gt = img
        I_down = downsample(grayscale(gt), scale=0.5)
        f_t = 100 * t / T_total
        # Sources do not specify the exact piecewise schedule for sigma_1 [G]
        sigma_1 = 1.0
        sigma_2 = 2 * sigma_1
        H = convolve(I_down, gaussian_kernel(sigma_1)) - convolve(I_down, gaussian_kernel(sigma_2))
        H_up = upsample(H, target_size=gt.shape[:2])
        H_norm = normalize(H_up)
        if f_t < 50:
            M_freq = threshold(1.0 - H_norm, threshold=0.5)
        else:
            M_freq = threshold(H_norm, threshold=0.5)
        M_freq_list.append(M_freq)

    # 2. Rendering & Loss
    projected = []
    for g in gaussians:
        eff_s = g.gamma * g.s
        Sigma_3D = g.R @ diag(eff_s) @ g.R.T
        W = pose.R
        J = compute_projection_jacobian(g.p, pose)
        Sigma_2D = J @ W @ Sigma_3D @ W.T @ J.T
        projected.append({'g': g, 'Sigma_2D': Sigma_2D, 'p_2D': g.p_2D})

    projected.sort(key=lambda x: x['g'].depth)
    rendered_color = zeros_like(gt)
    accumulated_alpha = zeros_like(gt[..., 0])
    for pg in projected:
        g = pg['g']
        for u in bounding_box_pixels(pg['Sigma_2D']):
            dist = (u - pg['p_2D']).T @ inv_2x2(pg['Sigma_2D']) @ (u - pg['p_2D'])
            alpha = g.o * exp(-0.5 * dist)
            weight = alpha * (1.0 - accumulated_alpha[u])
            rendered_color[u] += g.c * weight
            accumulated_alpha[u] += weight

    L1 = l1_loss(rendered_color, gt)
    SSIM = ssim_loss(rendered_color, gt)
    lambda_dssim = 0.2
    loss = (1.0 - lambda_dssim) * L1 + lambda_dssim * (1.0 - SSIM)
    error_mask = abs(rendered_color - gt)
    unified_supervision = fuse_masks(error_mask, M_freq_list[0])
    loss.backward()

    # 3. Density Control (LDP)
    importance_scores = zeros(len(gaussians))
    for pg in projected:
        g = pg['g']
        if has_valid_footprint(g, training_images):
            importance_scores[g.id] += sum(unified_supervision[footprint_pixels(g)])
    gaussians = apply_density_control(gaussians, importance_scores, threshold=0.01)
    optimizer.step()
    optimizer.zero_grad()
    return loss

# Helper definitions
def downsample(img, scale):
    return img[::int(1/scale), ::int(1/scale)]
def grayscale(img):
    return sum(img, axis=-1) / img.shape[-1]
def gaussian_kernel(sigma):
    return [exp(-x**2/(2*sigma**2)) for x in range(-3*sigma, 3*sigma+1)]
def convolve(img, kernel):
    return correlate(img, kernel)
def correlate(img, kernel):
    return img
def upsample(img, target_size):
    return resize(img, target_size, interpolation='bilinear')
def resize(img, size, interpolation):
    return img
def normalize(H):
    return (H - min(H)) / (max(H) - min(H) + 1e-8)
def threshold(mask, threshold):
    return mask > threshold
def compute_projection_jacobian(p, pose):
    return pose.proj_matrix @ diag([1, 1, 1/p.z])
def diag(vec):
    return [[vec[i] if i==j else 0 for j in range(len(vec))] for i in range(len(vec))]
def inv_2x2(M):
    det = M[0][0]*M[1][1] - M[0][1]*M[1][0]
    return [[M[1][1]/det, -M[0][1]/det], [-M[1][0]/det, M[0][0]/det]]
def bounding_box_pixels(Sigma_2D):
    return []
def l1_loss(pred, gt):
    return sum(abs(pred - gt)) / len(pred)
def ssim_loss(pred, gt):
    return 1.0 - structural_similarity(pred, gt)
def structural_similarity(pred, gt):
    return 1.0
def fuse_masks(m1, m2):
    return m1 * m2
def has_valid_footprint(g, views):
    return any(projected_in_view(g, v) for v in views)
def projected_in_view(g, v):
    return True
def footprint_pixels(g):
    return bounding_box_pixels(g.Sigma_2D)
def apply_density_control(gaussians, scores, threshold):
    return [g for g in gaussians if scores[g.id] > threshold]
```

### Parameters
*   $\lambda_{\text{dssim}} = 0.2$: Weight for the SSIM term in the loss function [S1, unofficial].
*   $f(t) = 100t/T_{\text{total}}$: Bandwidth schedule parameter controlling the piecewise schedule for $\sigma_1$ [S1, unofficial].
*   Thresholds for $M_{\text{freq}}$: Applied at $f(t) = 50$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Precision**: The difference-of-Gaussians computation requires careful handling of convolution boundaries and normalization to avoid artifacts in $M_{\text{freq}}$ [G].
*   **Boundaries**: LDP excludes primitives outside the current active set, which may lead to orphaned Gaussians if not handled by the densification strategy [G].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Measured Performance**: Experiments on bounded and urban-scale datasets show that EffGS combines high reconstruction quality with efficient training and real-time rendering [S1, unofficial].
*   **Scaling**: Not given in the sources.
*   **Strengths**: Improves quality–efficiency tradeoff; retains Compact Box rasterization rule; effective in large-scale scenes [S1, unofficial].
*   **Limitations**: Not given in the sources.
*   **When to use**: When high-fidelity reconstruction is required in complex, large-scale scenes with efficient training and rendering [S1, unofficial].
*   **When not**: Not given in the sources.

## Background
EffGS was proposed to address the severe rendering quality degradation suffered by existing general-purpose acceleration methods when extended to more complex, large-scale scenes [S1, unofficial]. It builds on the core principles of 3D Gaussian Splatting [1795-3d-gaussian-splatting.md] and introduces frequency-aware guidance, localized density control, and adaptive primitive scale modulation [S1, unofficial].

## Sources
[S1] EffGS: Efficient and High-Fidelity Gaussian Splatting, https://arxiv.org/abs/2609.39553, fetched 2026-10-29 (unofficial)
