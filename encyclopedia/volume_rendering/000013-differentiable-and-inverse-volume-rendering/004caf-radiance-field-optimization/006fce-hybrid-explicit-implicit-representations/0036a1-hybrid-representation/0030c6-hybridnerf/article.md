# HybridNeRF

Also called: Hybrid Surface-Volume NeRF

## Overview
HybridNeRF is a radiance field optimization method that combines explicit surface representations with implicit volumetric modeling to achieve high-fidelity novel-view synthesis at real-time frame rates [S1]. It addresses the computational expense of pure implicit NeRFs and the reconstruction limitations of pure surface-based methods by rendering most of the scene as thin surfaces while modeling challenging regions (thin structures, semi-opaque areas) volumetrically using spatially-varying surfaceness parameters $\beta(\mathbf{x})$ [S1]. Unlike prior work that treats surfaceness as a global parameter, HybridNeRF learns $\beta$ in a spatially adaptive manner, allowing it to improve error rates by 15–30% compared to state-of-the-art baselines while achieving at least 36 FPS for 2K×2K virtual-reality resolutions [S1].

## How it works
**Inputs:** A set of calibrated images with known camera poses [G].
**Outputs:** A rendered image for a target camera pose, and trained model parameters (SDF MLP, color MLP, feature grids, surfaceness grid) [G].

**Data Structures:**
1. **SDF and Color Networks:** Two separate multi-layer perceptrons (MLPs) [S1]. The SDF network takes 3D coordinates and features as input and outputs a signed distance value $f(\mathbf{x})$ [S1]. The color network takes 3D coordinates, features, and viewing direction as input and outputs color $\mathbf{c}$ [S1].
2. **Feature Grids:** Dense multi-resolution 3D feature grids in combination with multi-resolution triplanes [S1]. These structures featurize 3D sample locations for the SDF and color networks [S1].
3. **Surfaceness Grid:** A 3D grid of size $512^3$ storing scalar values for $\beta(\mathbf{x})$ [S1].
4. **Proposal Network:** A small network similar to Nerfacto used to improve sampling efficiency by predicting likely surface locations [S1].

**Parameters:**
* $\beta(\mathbf{x})$: Surfaceness parameter. Initially uniform, then spatially varying [S1].
* $\eta_i$: Per-sample loss weight for Eikonal regularization, typically set to 1 [S1].

**Algorithm Steps:**
1. **Initialization:** Initialize the SDF network, color network, feature grids, and the surfaceness grid [G]. Set all values in the surfaceness grid to a uniform constant $\beta$ [G].
2. **Phase 1: Global Surfaceness Training:** Train the model using a VolSDF-like approach [S1]. Sample points along rays [G]. Compute the Eikonal loss to regularize the SDF gradient magnitude to 1: $\mathcal{L}_{\text{Eik}}(\mathbf{r}) := \sum_{i=0}^{N-1} \eta_i (\|\nabla f(\mathbf{x}_i)\| - 1)^2$, where $\mathbf{x}_i$ are sample points along ray $\mathbf{r}$, and $\eta_i = 1$ [S1]. Convert SDF $f(\mathbf{x})$ to density $\sigma_{\text{SDF}}(\mathbf{x})$ using the global $\beta$: $\sigma_{\text{SDF}}(\mathbf{x}) := \beta \Psi(f(\mathbf{x})\beta)$ [S1]. Render the image using standard volume rendering integration [S1]. Optimize network weights and feature grids using the combined loss [S1].
3. **Phase 2: Spatially-Varying Surfaceness Transition:** Transition from the global $\beta$ to position-dependent $\beta(\mathbf{x})$ values [S1]. Initialize the $512^3$ surfaceness grid with the converged global $\beta$ value [S1]. Enable gradient updates for the surfaceness grid values [G]. Continue training with the same loss functions, but now $\beta$ is queried from the grid at each sample location $\mathbf{x}_i$: $\beta(\mathbf{x}_i) = \text{GridQuery}(\mathbf{x}_i)$ [S1]. The surfaceness grid is queried via nearest-neighbor interpolation [S1]. Lower $\beta$ values allow the occupancy field to remain flexible, preserving quality near fine and semi-opaque structures [S1].
4. **Rendering:** For a given camera ray, use sphere tracing to identify sample locations, leveraging the fact that the model behaves as a valid SDF in >95% of the scene [S1]. At each sample point $\mathbf{x}_i$: Fetch features from the multi-resolution 3D feature grids and triplanes [S1]. Query $\beta(\mathbf{x}_i)$ from the $512^3$ grid using nearest-neighbor interpolation [S1]. Compute density: $\sigma_{\text{SDF}}(\mathbf{x}_i) = \beta(\mathbf{x}_i) \Psi(f(\mathbf{x}_i)\beta(\mathbf{x}_i))$ [S1]. Compute color $\mathbf{c}(\mathbf{x}_i)$ from the color network [S1]. Perform volume rendering integration using the computed densities and colors [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def laplace_cdf(s):
    """Computes the CDF of a standard Laplace distribution."""
    return 0.5 * np.exp(-s) if s > 0 else 1.0 - 0.5 * np.exp(s)

def compute_density(sdf_val, beta):
    """Converts SDF value and surfaceness to density."""
    return beta * laplace_cdf(sdf_val * beta)

def query_surfaceness_grid(x, grid, bounds=1.0):
    """Queries the 512x512x512 surfaceness grid via nearest-neighbor interpolation."""
    idx = np.round((x + bounds) / (2 * bounds) * 511).astype(int)
    idx = np.clip(idx, 0, 511)
    return grid[idx[0], idx[1], idx[2]]

def compute_gradient(network, x):
    """[G] Compute spatial gradient of the SDF network at x."""
    eps = 1e-4
    grad = np.zeros(3)
    for d in range(3):
        x_p = x.copy(); x_p[d] += eps
        x_m = x.copy(); x_m[d] -= eps
        grad[d] = (network(x_p) - network(x_m)) / (2 * eps)
    return grad

def generate_rays(pose, width=1024, height=1024, fov=60.0):
    """[G] Generates camera rays from a pose and intrinsic parameters."""
    origins = np.zeros((height, width, 3))
    dirs = np.zeros((height, width, 3))
    y, x = np.meshgrid(np.arange(height), np.arange(width))
    y = (y - height/2) / (height/2) * np.tan(np.radians(fov/2))
    x = (x - width/2) / (width/2) * np.tan(np.radians(fov/2))
    dirs = np.stack([x, y, -np.ones_like(x)], axis=-1)
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    R = pose[:3, :3]
    T = pose[:3, 3]
    dirs = (R @ dirs.reshape(-1, 3).T).T.reshape(height, width, 3)
    origins = np.broadcast_to(T, (height, width, 3))
    return origins, dirs

def proposal_sample(rays_origin, rays_dir, num_near=16, num_far=16):
    """[G] Samples points near the estimated surface and uniformly along the ray."""
    near_pts = rays_origin + rays_dir * 0.1
    far_pts = rays_origin + rays_dir * 10.0
    pts_near = np.linspace(near_pts, far_pts, num_near, axis=-1)
    pts_far = np.linspace(near_pts, far_pts, num_far, axis=-1)
    return np.concatenate([pts_near, pts_far], axis=0)

def volume_render_ray(ray_origin, ray_dir, points, densities):
    """Standard alpha compositing volume rendering integration."""
    step_sizes = np.linalg.norm(np.diff(points, axis=0), axis=1)
    alphas = 1.0 - np.exp(-densities * step_sizes)
    T = np.cumprod(1.0 - alphas + 1e-10)[:-1]
    contrib = alphas * T
    return contrib

def train_phase1(images, poses, sdf_net, color_net, feat_grids, beta_global, epochs, lr=1e-3):
    """Phase 1: Train with globally uniform surfaceness."""
    for _ in range(epochs):
        for img, pose in zip(images, poses):
            origins, dirs = generate_rays(pose)
            pts = proposal_sample(origins, dirs)
            sdf_vals = sdf_net(pts, feat_grids)
            colors = color_net(pts, feat_grids, dirs)
            dens = compute_density(sdf_vals, beta_global)
            rendered = np.sum(volume_render_ray(origins, dirs, pts, dens)[:, None] * colors, axis=0)
            loss_rgb = np.mean((rendered - img)**2)
            eik = np.mean((np.linalg.norm(compute_gradient(sdf_net, pts), axis=-1) - 1)**2)
            total = loss_rgb + eik
            # [G] Standard backpropagation update step
            sdf_net.update(lr * total)
            color_net.update(lr * total)
            feat_grids.update(lr * total)

def train_phase2(images, poses, sdf_net, color_net, feat_grids, surf_grid, beta_global, epochs, lr=1e-3):
    """Phase 2: Transition to spatially-varying surfaceness."""
    surf_grid[:] = beta_global
    for _ in range(epochs):
        for img, pose in zip(images, poses):
            origins, dirs = generate_rays(pose)
            pts = proposal_sample(origins, dirs)
            sdf_vals = sdf_net(pts, feat_grids)
            colors = color_net(pts, feat_grids, dirs)
            betas = np.array([query_surfaceness_grid(p, surf_grid) for p in pts])
            dens = compute_density(sdf_vals, betas)
            rendered = np.sum(volume_render_ray(origins, dirs, pts, dens)[:, None] * colors, axis=0)
            loss_rgb = np.mean((rendered - img)**2)
            eik = np.mean((np.linalg.norm(compute_gradient(sdf_net, pts), axis=-1) - 1)**2)
            total = loss_rgb + eik
            sdf_net.update(lr * total)
            color_net.update(lr * total)
            feat_grids.update(lr * total)
            surf_grid.update(lr * total)

def render(camera_pose, surf_grid, sdf_net, color_net, feat_grids, max_dist=10.0, eps=1e-4):
    """Renders an image using sphere tracing."""
    origins, dirs = generate_rays(camera_pose)
    img = np.zeros_like(origins)
    for i in range(origins.shape[0]):
        for j in range(origins.shape[1]):
            t = 0.0
            samples = []
            while t < max_dist:
                p = origins[i, j] + t * dirs[i, j]
                sdf_val = sdf_net(p, feat_grids)
                if abs(sdf_val) < eps:
                    samples.append(p)
                    break
                beta = query_surfaceness_grid(p, surf_grid)
                samples.append((p, compute_density(sdf_val, beta)))
                t += max(sdf_val, eps)
            pts = np.array([s[0] for s in samples])
            dens = np.array([s[1] for s in samples])
            colors = color_net(pts, feat_grids, dirs[i, j])
            img[i, j] = np.sum(volume_render_ray(origins[i, j], dirs[i, j], pts, dens)[:, None] * colors, axis=0)
    return img
```

**Edge Cases and Pitfalls:**
* **Precision:** Sphere tracing relies on the SDF property $\|\nabla f(\mathbf{x})\| \approx 1$ [S1].
* **Boundaries:** The surfaceness grid is finite ($512^3$) [S1]. Points outside the grid bounds must be handled, typically by clamping or assuming a default $\beta$ [G].
* **Flexible Occupancy:** Lower $\beta$ values allow the occupancy field to remain flexible, preserving quality near fine and semi-opaque structures [S1].

## Subtopics

### VolSDF
A method that interprets MLP outputs as a signed distance field (SDF) and regularizes the gradient norm to 1 using Eikonal loss [S1]. It serves as the foundation for the SDF representation in HybridNeRF [S1]. Choose it when a pure surface baseline is needed without spatially-adaptive surfaceness [G]. [VolSDF](vol-sdf.md)

### Nerfacto
A method that uses a proposal network to improve sampling efficiency in neural radiance fields [S1]. HybridNeRF uses a similar proposal network [S1]. Choose it when fast uniform sampling is required without SDF-based sphere tracing [G]. [Nerfacto](nerfacto.md)

### Multi-resolution Triplanes
A representation using multi-resolution 2D planes to encode 3D features [S1]. HybridNeRF combines them with 3D grids to featurize sample locations [S1]. Choose it when memory-efficient 3D feature storage is needed alongside volumetric or surface decoders [G]. [Triplane NeRF](triplane-nerf.md)

## Operating characteristics
* **Time Complexity:** Rendering is accelerated by sphere tracing, which requires far fewer samples per ray than uniform volumetric sampling, as the model behaves as a valid SDF in >95% of the scene [S1].
* **Memory Complexity:** The model uses dense multi-resolution 3D feature grids, multi-resolution triplanes, and a $512^3$ surfaceness grid [S1].
* **Measured Performance:** HybridNeRF improves error rates by 15–30% compared to state-of-the-art baselines, including rasterization-based approaches, while achieving real-time framerates (at least 36 FPS) for virtual-reality resolutions (2K×2K) [S1].
* **Strengths:** High rendering efficiency due to surface-like behavior in most of the scene; high fidelity in challenging regions (thin structures, semi-opaque areas) due to volumetric modeling; real-time performance [S1].
* **Limitations:** Requires careful tuning of the surfaceness grid and Eikonal loss [S1].
* **When to use:** When real-time rendering is required and the scene contains a mix of solid surfaces and thin/semi-opaque structures [S1].
* **When not to use:** For scenes that are entirely volumetric (e.g., smoke, fire) or entirely solid without thin structures, pure volumetric or pure surface methods may be more appropriate [G].

## Background
HybridNeRF was proposed by Haithem Turki et al. in 2024 [S1]. It builds on previous work in surface-based neural fields, such as VolSDF [S1], which interprets MLP outputs as SDFs. The key innovation is the introduction of spatially-varying surfaceness parameters $\beta(\mathbf{x})$, replacing the global $\beta$ used in prior work [S1]. The method was evaluated on the Eyeful Tower dataset [S1] and other commonly used view synthesis datasets [S1].

## Sources
[S1] HybridNeRF: Efficient Neural Rendering via Adaptive Volumetric Surfaces, https://doi.org/10.1109/cvpr52733.2024.01858, fetched 2026-10-26
