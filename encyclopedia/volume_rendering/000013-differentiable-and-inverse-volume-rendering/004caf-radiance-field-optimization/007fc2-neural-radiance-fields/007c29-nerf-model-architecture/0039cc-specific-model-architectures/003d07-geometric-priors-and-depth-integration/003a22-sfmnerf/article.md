# SfMNeRF
Also called: SfM-NeRF

## Overview
SfMNeRF is a method for novel view synthesis and 3D-scene geometry reconstruction that improves Neural Radiance Fields (NeRF) under sparse input conditions by integrating Structure-from-Motion (SfM) constraints into the training loop [S1]. It explicitly constrains the 3D-scene geometry using matched feature positions, epipolar geometry, and multi-view photometric consistency, thereby avoiding local minima and reducing geometric ambiguity [S1]. Unlike standard NeRF which relies solely on implicit volume rendering, SfMNeRF leverages self-supervised depth estimation principles to enforce explicit geometric priors [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of images (reference $I_r$ and target $I_t$ with overlapping regions), camera intrinsic matrix $K$, global poses $[\mathbf{r}_t, \mathbf{t}_t]$, and matched SIFT features between views [S1].
*   **Outputs:** Optimized NeRF parameters (density $\sigma$ and color $\mathbf{c}$), novel view images, and depth maps [S1].

**Data Structures:**
*   **Camera Parameters:** Intrinsic matrix $K$; Global pose $[\mathbf{r}_t, \mathbf{t}_t]$; Relative pose $T_{r \to t} = [\mathbf{r}, \mathbf{t}]$ where $\mathbf{r} = \mathbf{r}_t^{-1}$ and $\mathbf{t} = -\mathbf{r}_t^{-1}\mathbf{t}_t$ [S1].
*   **Feature Data:** Matched SIFT correspondences between reference and target images [S1].
*   **Mask Map:** $M(p(k))$ is a binary mask where $M(p(k))=1$ if point $p(k)$ lies within the minimum rectangle enclosing all matched SIFT features in the reference image, else $0$ [S1].
*   **Pyramid Levels:** $L$-level pyramid representations of images $I^0_r, \dots, I^{L-1}_r$ and $I^0_t, \dots, I^{L-1}_t$, where $I^n$ is downsampled from $I^{n-1}$ with half the resolution [S1].

**Numbered Steps:**

1.  **Pyramid Construction:** Construct $L$-level pyramid representations of the reference and target images [S1].
2.  **Initialization:** Start optimization at the lowest pyramid level $L-1$ using images $I^{L-1}_r$ and $I^{L-1}_t$ [S1].
3.  **Feature Extraction:** Extract SIFT features in $I_r$ and $I_t$ and obtain matched correspondences [S1].
4.  **Sub-pixel Sampling:** For a random patch $\Omega_p$ in the reference image, generate sub-pixel coordinates $p = (x + x_{off}, y + y_{off})$ where $x_{off}, y_{off} \in (0, 1)$ [S1].
5.  **Ground Truth Interpolation:** Compute ground-truth sub-pixel color $\hat{I}(p)$ via bilinear interpolation of the four nearest integer pixels $p^{ij}$:
    $$ \hat{I}(p) = \sum_{i \in \{top, bottom\}, j \in \{left, right\}} w^{ij} I(p^{ij}) $$
    where $w^{ij}$ is determined according to linearly proportional to the Euclidean distance between $p$ and $p^{ij}$ [S1].
6.  **NeRF Forward Pass:** Input sub-pixel coordinates and viewing direction $\mathbf{d}$ into the NeRF to obtain density $\sigma$ and color $\mathbf{c}$. Compute rendered color $\tilde{I}(p)$ using volumetric rendering [S1].
7.  **3D Coordinate Estimation:** Calculate the 3D coordinate $\mathbf{x}_s$ of SIFT features and other points along the ray as a weighted sum of samples:
    $$ \mathbf{x}_s = \sum_{j=1}^{N_c} w_j (\mathbf{o} + t_j \mathbf{d}), \quad w_j = T_j (1 - \exp(-\sigma_j \delta_j)) $$
    where $\delta_j = t_{j-1} - t_j$ and $N_c$ is the number of samples [S1].
8.  **Loss Computation:** Compute the following loss terms:
    *   **Rendering Loss ($L_{ren}$):** Mean squared error between ground-truth sub-pixel color $\hat{I}(p_i)$ and rendered color $\tilde{I}(p_i)$ [S1].
    *   **Positions-of-Matched Features Loss ($L_{3D}$):** Minimizes the distance between 3D coordinates of matched SIFT features in reference ($\mathbf{x}_s^k$) and target ($\mathbf{x}_{s'}^k$) images [S1].
    *   **Epipolar Constraint Loss ($L_{epi}$):** Minimizes the distance between the 3D coordinate of a reference point $d_{p_r}$ and points $d_{p_t}$ on the epipolar line in the target image. Implausible points are filtered by color similarity threshold [S1].
    *   **Photometric Reconstruction Loss ($L_{pr}$):** Warps pixels from the reference patch to the target view ($\hat{p}_t = K T_{r \to t} \mathbf{x}_p$) and computes L1 difference between reference color and warped target color, masked by $M$ [S1].
    *   **SSIM Loss ($L_{SSIM}$):** Structural Similarity index between reference and warped target patches, masked by $M$ [S1].
    *   **Depth Smooth Loss ($L_{ds}$):** Enforces smoothness on estimated depth $D(p(k))$ weighted by image gradient $e^{-|\hat{I}(p(k))|}$ [S1].
    *   **Depth Prior Loss ($L_{depth}$):** (Used in levels $n < L-1$) L1 difference between current depth $D(p(k))$ and interpolated depth from the previous lower-level map $D_r^{L-1}(p(k)/2)$ [S1].
9.  **Optimization:** Minimize total loss $L_{total}$ using Adam optimizer with $\beta_1 = 0.9$, $\beta_2 = 0.999$, and learning rate $1e-3$ [S1].
10. **Pyramidal Progression:** Recursively move to level $n-2$, using the depth map from level $n-1$ as a prior via $L_{depth}$, until reaching level 0 [S1].

**Formulas:**

*   **Rendering Loss:**
    $$ L_{ren} = \frac{1}{m} \sum_{p_i \in \Omega_p} \left\| \hat{I}(p_i) - \tilde{I}(p_i) \right\|_2^2 $$
    where $\hat{I}(p_i)$ is ground-truth color and $\tilde{I}(p_i)$ is synthesized color [S1].

*   **Positions-of-Matched Features Loss:**
    $$ L_{3D} = \frac{1}{n} \sum_{k=1}^n \|\mathbf{x}_s^k - \mathbf{x}_{s'}^k\|_2^2 $$
    where $\mathbf{x}_s^k$ and $\mathbf{x}_{s'}^k$ are 3D coordinates of matched SIFT feature $k$ in reference and target images [S1].

*   **Epipolar Constraint Loss:**
    $$ L_{epi} = \min_t \left\{ \left\| d_{p_r} - d_{p_t} \right\|_2^2 \right\} $$
    where $d_{p_r}$ and $d_{p_t}$ are 3D coordinates derived from Eq. (7) [S1].

*   **Photometric Reconstruction Loss:**
    $$ L_{pr} = \sum_{p(k) \in \Omega_p} M(p(k)) \left| \hat{I}_r(p(k)) - \hat{I}_t(\hat{p}_t(k)) \right| $$
    where $\hat{p}_t = K T_{r \to t} \mathbf{x}_p$ [S1].

*   **SSIM Loss:**
    $$ L_{SSIM} = M \left( \frac{1 - SSIM_{r \to t}}{2} \right) $$
    where $SSIM_{r \to t}$ is structural similarity between patches [S1].

*   **Depth Smooth Loss:**
    $$ L_{ds} = \sum_{p(k) \in \Omega_p} \left| \nabla D \left( p(k) \right) \cdot \left( e^{-|\hat{I}(p(k))|} \right) \right| $$
    where $\nabla$ is the 2D differential operator [S1].

*   **Depth Prior Loss (Pyramidal):**
    $$ L_{depth} = \sum_{p(k) \in \Omega_p} |D(p(k)) - D_r^{L-1}(p(k)/2)| $$
    where $D_r^{L-1}(p(k)/2)$ depicts that dividing the 2D coordinates of pixel $p(k)$ by 2 and sample its depth value from $D_r^{L-1}$ through bilinear interpolation [S1].

*   **Total Loss:**
    $$ L_{total} = \lambda_{ren} L_{ren} + \lambda_{3D} L_{3D} + \lambda_{pr} L_{pr} + \lambda_{epi} L_{epi} + \lambda_{SSIM} L_{SSIM} + \lambda_{ds} L_{ds} $$
    Note: $L_{depth}$ is added conditionally during pyramidal steps $n < L-1$ [S1].

**Parameters:**
*   Loss weights: $\lambda_{ren} = 1.0$, $\lambda_{3D} = 1.0$, $\lambda_{pr} = 0.001$, $\lambda_{epi} = 0.0001$, $\lambda_{SSIM} = 0.008$, $\lambda_{ds} = 0.01$ [S1].
*   Patch size: $32 \times 32$ [S1].
*   Sampling: Hierarchical sampling with 64 coarse samples and 64 importance samples [S1].
*   Optimizer: Adam with $\beta_1 = 0.9$, $\beta_2 = 0.999$, learning rate $1e-3$ [S1].

**Edge Cases and Pitfalls:**
*   **Epipolar Points:** A large number of epipolar points causes computational inefficiency. Occluded points may not have corresponding points on the epipolar line [S1].
*   **Filtering:** Implausible epipolar points must be filtered using color similarity; only points where the color difference between the epipolar point and the reference point is below a threshold are kept [S1].
*   **Local Minima:** Without the pyramidal strategy, the photometric consistency loss may get stuck in local minima due to large pixel motions [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def bilinear_interpolate(image, coords):
    """Ground-truth sub-pixel color via bilinear interpolation [S1].
    image: (H, W, C) tensor
    coords: (N, 2) float tensor (x, y)
    Returns: (N, C) tensor
    """
    x, y = coords[:, 0], coords[:, 1]
    x0, y0 = torch.floor(x).long(), torch.floor(y).long()
    x1, y1 = x0 + 1, y0 + 1
    x0 = torch.clamp(x0, 0, image.shape[1] - 1)
    x1 = torch.clamp(x1, 0, image.shape[1] - 1)
    y0 = torch.clamp(y0, 0, image.shape[0] - 1)
    y1 = torch.clamp(y1, 0, image.shape[0] - 1)
    # Weights linearly proportional to Euclidean distance [S1]
    wa = (x1.float() - x).unsqueeze(1) * (y1.float() - y).unsqueeze(1)
    wb = (x1.float() - x).unsqueeze(1) * (y - y0.float()).unsqueeze(1)
    wc = (x - x0.float()).unsqueeze(1) * (y1.float() - y).unsqueeze(1)
    wd = (x - x0.float()).unsqueeze(1) * (y - y0.float()).unsqueeze(1)
    top = image[y0, x0] * wa + image[y0, x1] * wb
    bottom = image[y1, x0] * wc + image[y1, x1] * wd
    return top + bottom

def compute_3d_coords(o, d, sigma, t, T_trans):
    """3D coordinate of SIFT feature along ray [S1].
    o: (3,), d: (3,), sigma: (N,), t: (N,), T_trans: (N,) transmittance
    Returns: (3,) 3D coordinate
    """
    delta = torch.cat([t[1:] - t[:-1], torch.zeros(1, device=t.device)])
    weights = T_trans * (1 - torch.exp(-sigma * delta))
    points = o.unsqueeze(0) + t.unsqueeze(1) * d.unsqueeze(0)
    return torch.sum(weights.unsqueeze(1) * points, dim=0)

def compute_relative_pose(R_t, t_t):
    """Relative pose from reference to target [S1].
    R_t: (3, 3), t_t: (3,)
    Returns: r, t
    """
    r = torch.inverse(R_t)
    t = -torch.matmul(r, t_t)
    return r, t

def warp_to_target(K, r, t, x_p):
    """Warp 3D point to target image coordinates [S1].
    x_p: (3,) point in reference frame
    Returns: (2,) projected 2D coordinates
    """
    T_rel = torch.eye(4, device=x_p.device)
    T_rel[:3, :3] = r
    T_rel[:3, 3] = t
    x_p_h = torch.cat([x_p, torch.tensor(1.0, device=x_p.device)])
    x_p_t_h = T_rel @ x_p_h
    p_hat_t = K @ x_p_t_h[:3]
    return p_hat_t[:2] / p_hat_t[2]

def compute_depth_smooth(depth_map, image):
    """Depth smooth loss [S1].
    depth_map: (H, W), image: (H, W, 3)
    Returns: scalar loss
    """
    dy, dx = torch.gradient(depth_map)
    I_mean = torch.mean(image, dim=-1)
    weight = torch.exp(-torch.abs(I_mean))
    return torch.sum(torch.abs(dy * weight) + torch.abs(dx * weight))

def train_sfmerf(images_r, images_t, K, R_t, t_t, sift_matches, num_levels=3, patch_size=32, num_samples=64):
    """SfMNeRF training loop [S1]."""
    # 1. Pyramid Construction
    pyr_r = [images_r]
    pyr_t = [images_t]
    for _ in range(num_levels - 1):
        pyr_r.append(F.interpolate(pyr_r[-1], scale_factor=0.5, mode='bilinear', align_corners=False))
        pyr_t.append(F.interpolate(pyr_t[-1], scale_factor=0.5, mode='bilinear', align_corners=False))

    # NeRF parameters (standard MLP architecture [S1])
    nerf_params = torch.nn.Parameter(torch.randn(100))
    optimizer = torch.optim.Adam(nerf_params, lr=1e-3)

    # Loss weights [S1]
    lam_ren, lam_3d, lam_pr, lam_epi, lam_ssim, lam_ds = 1.0, 1.0, 0.001, 0.0001, 0.008, 0.01
    stored_depths = {}

    # 2. Pyramidal Optimization
    for level in range(num_levels - 1, -1, -1):
        I_r = pyr_r[level]
        I_t = pyr_t[level]
        depth_prior = stored_depths.get(level + 1, None)

        optimizer.zero_grad()

        # Random patch selection
        h, w = I_r.shape[1], I_r.shape[2]
        y0, x0 = torch.randint(0, h - patch_size, (1,)), torch.randint(0, w - patch_size, (1,))
        patch_r = I_r[:, y0:y0+patch_size, x0:x0+patch_size]
        patch_t = I_t[:, y0:y0+patch_size, x0:x0+patch_size]

        # 4. Sub-pixel Sampling
        sub_x = torch.rand(patch_size, patch_size) + torch.arange(patch_size).unsqueeze(1) + x0.float()
        sub_y = torch.rand(patch_size, patch_size) + torch.arange(patch_size).unsqueeze(0) + y0.float()
        sub_coords = torch.stack([sub_x.flatten(), sub_y.flatten()], dim=1)

        # 5. Ground Truth Interpolation
        gt_colors = bilinear_interpolate(patch_r, sub_coords)

        # 6. NeRF Forward Pass (standard volume rendering [G])
        origins = torch.zeros(sub_coords.shape[0], 3, device=patch_r.device)
        directions = torch.zeros(sub_coords.shape[0], 3, device=patch_r.device)
        # Ray computation and MLP forward pass omitted as standard NeRF operation [G]
        sigma = torch.rand(num_samples, device=patch_r.device)
        c = torch.rand(num_samples, 3, device=patch_r.device)
        t_vals = torch.linspace(0.0, 1.0, num_samples, device=patch_r.device)
        alpha = 1.0 - torch.exp(-sigma * (t_vals[1:] - t_vals[:-1]))
        T = torch.cumprod(1.0 - alpha + 1e-10, dim=0)
        weights = alpha * T
        rendered_color = torch.sum(weights.unsqueeze(1) * c, dim=0)
        rendered_depth = torch.sum(weights * t_vals, dim=0)

        # 8. Loss Computation
        L_ren = torch.mean((gt_colors - rendered_color) ** 2)

        # L_3D: Positions-of-Matched Features Loss [S1]
        L_3d = torch.tensor(0.0)
        for match in sift_matches:
            x_s_r = compute_3d_coords(origins[match.ref_idx], directions[match.ref_idx], sigma, t_vals, T)
            x_s_t = compute_3d_coords(origins[match.target_idx], directions[match.target_idx], sigma, t_vals, T)
            L_3d += torch.mean((x_s_r - x_s_t) ** 2)
        L_3d /= len(sift_matches)

        # L_epi: Epipolar Constraint Loss [S1]
        L_epi = torch.tensor(0.0)
        # Filter implausible epipolar points by color similarity threshold [S1]
        # Compute epipolar line points and minimize distance to reference 3D coord
        # L_epi = torch.min(torch.norm(d_pr - d_pt_candidates, dim=1))

        # L_pr & L_ssim: Photometric Consistency [S1]
        L_pr = torch.tensor(0.0)
        L_ssim = torch.tensor(0.0)
        # Warp patch: p_hat_t = K @ T_{r->t} @ x_p [S1]
        # Compute L1 difference masked by M, and SSIM loss [S1]

        # L_ds: Depth Smooth Loss [S1]
        depth_map = rendered_depth.reshape(patch_size, patch_size)
        L_ds = compute_depth_smooth(depth_map, patch_r)

        # L_depth: Depth Prior Loss [S1]
        L_depth = torch.tensor(0.0)
        if depth_prior is not None:
            prior_coords = sub_coords / 2.0
            prior_depth = bilinear_interpolate(depth_prior.unsqueeze(0).unsqueeze(0), prior_coords)
            L_depth = torch.mean(torch.abs(depth_map.flatten() - prior_depth.flatten()))

        L_total = lam_ren * L_ren + lam_3d * L_3d + lam_pr * L_pr + lam_epi * L_epi + lam_ssim * L_ssim + lam_ds * L_ds
        if depth_prior is not None:
            L_total += L_depth
        L_total.backward()
        optimizer.step()

        stored_depths[level] = depth_map.detach()

    return nerf_params
```

## Operating characteristics
*   **Time Complexity:** The method is computationally intensive due to the calculation of epipolar constraints and multi-view photometric consistency for every patch [S1]. The pyramidal strategy helps convergence but adds overhead for multi-scale processing [S1].
*   **Memory Complexity:** Requires storing depth maps for each pyramid level and intermediate 3D coordinates for SIFT features [S1].
*   **Performance:** Evaluated on LLFF-NeRF, ScanNet, and DTU MVS datasets. It surpasses state-of-the-art approaches given sparse inputs [S1].
*   **Strengths:** Improves geometric accuracy and novel view synthesis quality under sparse input conditions by explicitly constraining 3D structure [S1].
*   **Limitations:** Large number of epipolar points causes computational inefficiency. Occluded points may not have corresponding points on the epipolar line, requiring filtering [S1].

## Background
SfMNeRF was proposed to address the failure of existing NeRF-based methods to obtain moderate 3D structures under sparse input conditions, where novel view synthesis quality drops dramatically [S1]. It leverages knowledge from self-supervised depth estimation methods to constrain 3D-scene geometry during view synthesis training [S1]. The method was evaluated on LLFF-NeRF, ScanNet, and DTU MVS datasets [S1].

## Sources
[S1] Improving neural radiance fields with depth-aware optimization for novel view synthesis, https://doi.org/10.1016/j.imavis.2026.106052, fetched 2026-10-26
