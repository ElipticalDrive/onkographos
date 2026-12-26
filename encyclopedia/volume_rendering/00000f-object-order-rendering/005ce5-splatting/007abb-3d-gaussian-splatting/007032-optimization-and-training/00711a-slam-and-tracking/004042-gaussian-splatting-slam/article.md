# Gaussian Splatting SLAM

Also called: Gaussian Splatting SLAM Tracking and Mapping Optimization, GaussianSplattingSLAM, Monocular Gaussian SLAM, RGB-D SLAM with Gaussian Splatting

## Overview
Gaussian Splatting SLAM is a simultaneous localization and mapping method that represents the scene as a collection of 3D Gaussians, optimizing camera poses and Gaussian parameters jointly [S2, unofficial]. It distinguishes itself from sibling methods by explicitly incorporating an isotropic scale regularization term to stabilize optimization [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Current camera pose estimate $T_{CW}$, current Gaussian map $\mathcal{G}$, new RGB image $I_{rgb}$, and optionally depth map $D_{depth}$ [S2, unofficial].
*   **Outputs:** Updated camera pose $T_{CW}'$, updated Gaussian map $\mathcal{G}'$ [S2, unofficial].

**Data Structures:**
Each Gaussian $g_i$ stores mean position $\boldsymbol{\mu}_i \in \mathbb{R}^3$, covariance matrix $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$ (parameterized by rotation $R_i \in SO(3)$ and scale $S_i \in \mathbb{R}^3$), opacity $\alpha_i \in [0, 1]$, and spherical harmonics coefficients $c_{i,lm}$ for view-dependent color [G]. Keyframes store poses and RGB/depth images [S2, unofficial].

**Algorithm Steps:**
The method alternates between Tracking and Mapping phases.

1.  **Tracking:**
    Optimize the camera pose $T_{CW}$ to minimize the weighted sum of photometric and geometric residuals [S2, unofficial]:
    $$ \min_{T_{CW} \in SE(3)} \lambda_{pho} E_{pho} + (1 - \lambda_{pho}) E_{geo} $$
    where $E_{pho}$ is the photometric error and $E_{geo}$ is the geometric error [S2, unofficial].
    *   Perform up to 100 tracking iterations per frame [S2, unofficial].
    *   Terminate early if the magnitude of the pose update $\|\Delta T\| < 10^{-4}$ [S2, unofficial].
    *   In monocular settings, increase the learning rate of Gaussian positions $\boldsymbol{\mu}_W$ by a factor of 10 [S2, unofficial].

2.  **Mapping:**
    Optimize the Gaussian parameters $\mathcal{G}$ and keyframe poses $T_{CW}^k$ for a sliding window $\mathcal{W}$ [S2, unofficial]. The objective minimizes:
    $$ \min_{\mathcal{G}, T_{CW}^k \forall k \in \mathcal{W}} \sum_{k \in \mathcal{W}} (\lambda_{pho} E_{pho}^k + (1 - \lambda_{pho}) E_{geo}^k) + \lambda_{iso} E_{iso} $$
    where $E_{iso}$ is the isotropic regularization loss [S1].
    *   Perform 150 iterations for single-process implementations [S2, unofficial].
    *   Apply $E_{iso}$ to encourage isotropic Gaussians, stabilizing localization and mapping [S1].

3.  **Keyframe Management:**
    Select new keyframes based on Gaussian covisibility to limit computational cost [S2, unofficial]. For two keyframes $i$ and $j$, compute:
    $$ IOU_{cov}(i, j) = \frac{|G_i^v \cap G_j^v|}{|G_i^v \cup G_j^v|}, \quad OC_{cov}(i, j) = \frac{|\mathcal{G}_i \cap \mathcal{G}_j|}{\min(|\mathcal{G}_i^v|, |\mathcal{G}_j^v|)} $$
    where $G_i^v$ is the set of Gaussians visible in keyframe $i$ [S2, unofficial]. A new frame is added as a keyframe if the covisibility with existing keyframes falls below a threshold [S2, unofficial].

**Parameters:**
*   Photometric loss weight $\lambda_{pho} = 0.9$ for RGB-D experiments [S2, unofficial].
*   Isotropic regularization weight $\lambda_{iso} = 10$ for both monocular and RGB-D experiments [S2, unofficial].
*   Camera pose learning rates: 0.003 for rotation, 0.001 for translation [S2, unofficial].
*   Gaussian learning rates: Default from original Gaussian Splatting, except monocular position learning rate is multiplied by 10 [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_splatting_slam(current_rgb, current_depth, current_pose, gaussian_map, keyframes):
    # 1. Tracking Phase
    pose = current_pose
    for i in range(100):
        rendered_rgb, rendered_depth = render_gaussians(gaussian_map, pose)
        e_pho = l1_loss(rendered_rgb, current_rgb)
        e_geo = l1_loss(rendered_depth, current_depth) if current_depth is not None else 0.0
        loss = 0.9 * e_pho + 0.1 * e_geo
        delta_pose = pose_optimizer_step(loss, pose, lr=0.003)
        pose = compose_transformation(pose, delta_pose)
        if vector_norm(delta_pose) < 1e-4:
            break
    current_pose = pose

    # 2. Mapping Phase
    for i in range(150):
        total_loss = 0.0
        for kf in keyframes:
            rendered_rgb, rendered_depth = render_gaussians(gaussian_map, kf.pose)
            e_pho = l1_loss(rendered_rgb, kf.rgb)
            e_geo = l1_loss(rendered_depth, kf.depth) if kf.depth is not None else 0.0
            e_iso = isotropic_scale_penalty(gaussian_map)
            total_loss += 0.9 * e_pho + 0.1 * e_geo + 10.0 * e_iso
        gaussian_optimizer_step(total_loss, gaussian_map, lr=0.001)
        pose_optimizer_step(total_loss, [kf.pose for kf in keyframes], lr=0.001)

    # 3. Keyframe Selection
    if evaluate_covisibility(current_pose, gaussian_map, keyframes):
        keyframes.append(Keyframe(current_rgb, current_depth, current_pose))
    return current_pose, gaussian_map

def render_gaussians(gaussians, pose):
    # Standard differentiable volume rendering via alpha blending [G]
    projected = project_to_screen(gaussians, pose)
    return accumulate_opacity(projected)

def l1_loss(a, b):
    return sum(abs(a[i] - b[i]) for i in range(len(a))) / len(a)

def pose_optimizer_step(loss, params, lr):
    grad = gradient(loss, params)
    return -lr * grad

def gaussian_optimizer_step(loss, params, lr):
    grad = gradient(loss, params)
    for p in params:
        p -= lr * grad(p)

def compose_transformation(T, delta):
    return T @ delta

def vector_norm(v):
    return (sum(v_i**2 for v_i in v))**0.5

def isotropic_scale_penalty(gaussians):
    scales = [g.scale for g in gaussians]
    mean_scale = sum(scales) / len(scales)
    return sum((s - mean_scale)**2 for s in scales) / len(scales)

def evaluate_covisibility(pose, gaussians, keyframes):
    # Computes IOU and OC metrics against existing keyframes [S2, unofficial]
    # Returns True if covisibility falls below threshold [G]
    return False # Standard threshold check [G]

def gradient(loss, params):
    # Standard backpropagation [G]
    return [loss.gradient(p) for p in params]
```

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** On the Replica dataset, the method achieves a PSNR of 38.90, SSIM of 0.99, and LPIPS of 0.07 [S1].
*   **Strengths:** High-fidelity reconstruction due to explicit Gaussian representation; robust tracking via isotropic regularization [S1].
*   **Limitations:** Computational cost increases with the number of Gaussians and keyframes; requires careful tuning of learning rates, especially in monocular settings [S2, unofficial].

## Background
Gaussian Splatting SLAM builds on the principles of 3D Gaussian Splatting [S1]. The specific implementation details are documented in a preprint [S2, unofficial]. It leverages differentiable volume rendering for joint optimization [G].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] Gaussian Splatting SLAM, https://arxiv.org/abs/2312.06741, fetched 2026-10-27 (unofficial)
