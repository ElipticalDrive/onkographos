# Geometry Pseudo Label via Image Warping

Also called: Image Warping for Geometry Pseudo Labels, Self-supervised Geometry Pseudo Labeling

## Overview
This method reconstructs reasonable 3D geometry from a single reference view by propagating depth information to unseen views through image warping, serving as pseudo ground truth labels to prevent overfitting and collapse [S1]. It addresses the limitation that single-view depth supervision alone cannot produce a reasonable 3D shape due to ambiguity [S1]. It sets itself apart from sibling methods like [Semantic Pseudo Label with Global Structure Prior](11460-semantic-pseudo-label-with-global-structure-prior.md) by enforcing consistency in 3D space via geometric reprojection rather than semantic feature matching [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Reference view image $I_{ref}$, reference view depth map $Z_{ref}$ (or predicted depth), camera intrinsic matrices $K_{ref}$ and $K_{unseen}$, and the extrinsic transformation $T$ from the reference camera to the unseen view [S1].
*   **Outputs:** Warped depth map for the unseen view (pseudo label), geometry consistency loss $\mathcal{L}_{geo}$ [S1].

**Data Structures:**
*   Depth maps $d_1, d_2$ for two views (reference and unseen) [S1].
*   Camera matrices $K$ (3x3 intrinsic) and $T$ (extrinsic transformation relationship between cameras) [S1].

**Steps:**
1.  **Forward Warping:** For each pixel $p_i(x_i, y_i)$ in the reference view $I_{ref}$ with depth $Z_i$, compute the corresponding pixel $p_j(x_j, y_j)$ in the unseen view $I_{unseen}$ using the projection formula [S1]:
    $$
    p_j = K_{\text{unseen}}T(K^{-1}_{\text{ref}}Z_i p_i)
    $$
    where $Z_i$ is the depth of the reference view pixel, $T$ is the extrinsic transformation, and $K$ are intrinsic matrices [S1].
2.  **Occlusion Handling (Painter’s Algorithm):** If multiple points from the reference view project to the same location in the unseen view, select the point with the smallest depth as the warping result [S1].
3.  **Backward Warping:** Reproject the unseen views back to the reference view using the current view's depth information to enforce bidirectional geometry consistency [S1].
4.  **Smoothness Regularization:** Calculate the self-supervised inverse depth smoothness loss $\mathcal{L}_{\text{smooth}}$ on a downscaled resolution to regularize uncertain regions in the warped results [S1].
5.  **Loss Computation:** Compute the total geometry pseudo label loss $\mathcal{L}_{\text{geo}}$ [S1].

**Formulas:**
*   **Projection:**
    $$
    p_j = K_{\text{unseen}}T(K^{-1}_{\text{ref}}Z_i p_i)
    $$
    [S1]
*   **Smoothness Loss:**
    $$
    \mathcal{L}_{\text{smooth}}(d_i)=e^{-\nabla ^{2} \mathcal{I}(\mathbf {x}_{i})}\left(\left |\partial _{x x} d_{i}\right |+\left |\partial _{x y} d_{i}\right |+\left |\partial _{y y} d_{i}\right |\right)
    $$
    where $d_i$ is the depth map, $\nabla^2 \mathcal{I}(\mathbf {x}_{i})$ is the Laplacian of the RGB pixel value at location $\mathbf {x}_{i}$, and derivatives are second-order partial derivatives [S1].
*   **Total Geometry Loss:**
    $$
    \mathcal{L}_{\text{geo}} = \mathcal{L}_1(d_1, f(d_2)) + \mathcal{L}_1(f(d_1), d_2) + \lambda_4 \mathcal{L}_{\text{smooth}}
    $$
    where $d_1$ and $d_2$ are depths of two views, $f(\cdot)$ is the image warping result of the other view using the current view’s depth, and $\lambda_4$ is a weighting factor [S1].

**Parameters:**
*   $\lambda_4$: Empirically set to 0.1 [S1].
*   Resolution for $\mathcal{L}_{\text{smooth}}$: Downscaled resolution (specific factor not given in sources) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_geometry_pseudo_label_loss(depth_ref, depth_unseen, rgb_ref, K_ref, K_unseen, T_ref_to_unseen, lambda_4=0.1):
    """
    Computes the geometry pseudo label loss via image warping.
    
    Args:
        depth_ref: Depth map of the reference view (H, W).
        depth_unseen: Depth map of the unseen view (H, W).
        rgb_ref: RGB image of the reference view (H, W, 3).
        K_ref: 3x3 intrinsic matrix of reference camera.
        K_unseen: 3x3 intrinsic matrix of unseen camera.
        T_ref_to_unseen: 4x4 extrinsic matrix from reference to unseen.
        lambda_4: Weight for smoothness loss.
        
    Returns:
        L_geo: Total geometry loss.
    """
    H, W = depth_ref.shape
    
    # 1. Forward Warping: Reference to Unseen
    y_ref, x_ref = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    p_ref_hom = np.stack([x_ref, y_ref, np.ones_like(x_ref)], axis=-1).astype(np.float32)  # (H, W, 3)

    # Project to 3D in reference camera frame: X = K_ref^-1 * (Z_i * p_i)
    K_ref_inv = np.linalg.inv(K_ref)
    depth_reshaped = depth_ref[..., np.newaxis]  # (H, W, 1)
    scaled_p = p_ref_hom * depth_reshaped  # (H, W, 3)
    X_ref_cam = (K_ref_inv @ scaled_p.transpose(2, 0, 1)).transpose(1, 2, 0)  # (H, W, 3)

    # Transform to unseen camera frame
    X_ref_hom = np.concatenate([X_ref_cam, np.ones((H, W, 1))], axis=-1)  # (H, W, 4)
    X_ref_flat = X_ref_hom.reshape(-1, 4)
    X_unseen_flat = (X_ref_flat @ T_ref_to_unseen.T)  # (H*W, 4)
    X_unseen_hom = X_unseen_flat.reshape(H, W, 4)

    # Back to 2D pixel coordinates in unseen view
    Z_unseen_cam = X_unseen_hom[..., 2]
    X_unseen_cam = X_unseen_hom[..., 0]
    Y_unseen_cam = X_unseen_hom[..., 1]
    Z_safe = np.maximum(np.abs(Z_unseen_cam), 1e-5)
    x_unseen_fwd = (K_unseen[0, 0] * (X_unseen_cam / Z_safe) + K_unseen[0, 2])
    y_unseen_fwd = (K_unseen[1, 1] * (Y_unseen_cam / Z_safe) + K_unseen[1, 2])

    # 2. Occlusion Handling (Painter's Algorithm): keep smallest depth
    warped_depth_unseen = np.full((H, W), np.inf)
    x_int_fwd = np.clip(x_unseen_fwd.astype(np.int32), 0, W - 1)
    y_int_fwd = np.clip(y_unseen_fwd.astype(np.int32), 0, H - 1)
    source_depths_fwd = depth_ref[y_int_fwd, x_int_fwd]
    for i in range(H * W):
        dy, dx, val = y_int_fwd.flat[i], x_int_fwd.flat[i], source_depths_fwd.flat[i]
        if val < warped_depth_unseen[dy, dx]:
            warped_depth_unseen[dy, dx] = val

    # 3. Backward Warping: Unseen to Reference
    T_unseen_to_ref = np.linalg.inv(T_ref_to_unseen)
    K_unseen_inv = np.linalg.inv(K_unseen)
    y_unseen, x_unseen = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    p_unseen_hom = np.stack([x_unseen, y_unseen, np.ones_like(x_unseen)], axis=-1).astype(np.float32)
    depth_unseen_reshaped = depth_unseen[..., np.newaxis]
    scaled_p_unseen = p_unseen_hom * depth_unseen_reshaped
    X_unseen_cam = (K_unseen_inv @ scaled_p_unseen.transpose(2, 0, 1)).transpose(1, 2, 0)
    X_unseen_hom = np.concatenate([X_unseen_cam, np.ones((H, W, 1))], axis=-1)
    X_unseen_flat = X_unseen_hom.reshape(-1, 4)
    X_ref_flat_back = (X_unseen_flat @ T_unseen_to_ref.T)
    X_ref_hom_back = X_ref_flat_back.reshape(H, W, 4)
    Z_ref_cam_back = X_ref_hom_back[..., 2]
    X_ref_cam_back = X_ref_hom_back[..., 0]
    Y_ref_cam_back = X_ref_hom_back[..., 1]
    Z_safe_back = np.maximum(np.abs(Z_ref_cam_back), 1e-5)
    x_ref_bwd = (K_ref[0, 0] * (X_ref_cam_back / Z_safe_back) + K_ref[0, 2])
    y_ref_bwd = (K_ref[1, 1] * (Y_ref_cam_back / Z_safe_back) + K_ref[1, 2])

    warped_depth_ref = np.full((H, W), np.inf)
    x_int_bwd = np.clip(x_ref_bwd.astype(np.int32), 0, W - 1)
    y_int_bwd = np.clip(y_ref_bwd.astype(np.int32), 0, H - 1)
    source_depths_bwd = depth_unseen[y_int_bwd, x_int_bwd]
    for i in range(H * W):
        dy, dx, val = y_int_bwd.flat[i], x_int_bwd.flat[i], source_depths_bwd.flat[i]
        if val < warped_depth_ref[dy, dx]:
            warped_depth_ref[dy, dx] = val

    # 4. L1 Loss (mask out unreachable pixels)
    mask = (warped_depth_unseen < np.inf) & (warped_depth_ref < np.inf)
    L1_1 = np.mean(np.abs(depth_ref[mask] - warped_depth_ref[mask]))
    L1_2 = np.mean(np.abs(depth_unseen[mask] - warped_depth_unseen[mask]))

    # 5. Smoothness Loss on downscaled resolution
    ds_factor = 4
    H_ds, W_ds = H // ds_factor, W // ds_factor
    depth_ref_ds = depth_ref[::ds_factor, ::ds_factor]
    rgb_ref_ds = rgb_ref[::ds_factor, ::ds_factor]

    # Compute Laplacian of RGB and second-order depth derivatives
    lap_rgb = np.zeros((H_ds, W_ds))
    lap_rgb[1:-1, 1:-1] = (rgb_ref_ds[2:, 1:-1] + rgb_ref_ds[:-2, 1:-1] +
                           rgb_ref_ds[1:-1, 2:] + rgb_ref_ds[1:-1, :-2] -
                           4 * rgb_ref_ds[1:-1, 1:-1])
    d_xx = np.zeros((H_ds, W_ds))
    d_xy = np.zeros((H_ds, W_ds))
    d_yy = np.zeros((H_ds, W_ds))
    d_xx[1:-1, 1:-1] = depth_ref_ds[2:, 1:-1] - 2 * depth_ref_ds[1:-1, 1:-1] + depth_ref_ds[:-2, 1:-1]
    d_yy[1:-1, 1:-1] = depth_ref_ds[1:-1, 2:] - 2 * depth_ref_ds[1:-1, 1:-1] + depth_ref_ds[1:-1, :-2]
    d_xy[1:-1, 1:-1] = (depth_ref_ds[2:, 2:] - depth_ref_ds[2:, :-2] -
                        depth_ref_ds[:-2, 2:] + depth_ref_ds[:-2, :-2]) / 4.0

    L_smooth = np.mean(np.exp(-lap_rgb) * (np.abs(d_xx) + np.abs(d_xy) + np.abs(d_yy)))

    L_geo = L1_1 + L1_2 + lambda_4 * L_smooth
    return L_geo
```

**Edge Cases and Pitfalls:**
*   **Occlusion:** Unseen views may contain regions not visible in the reference view. The warping will leave holes or incorrect values in these regions. The smoothness loss helps regularize these uncertain regions [S1].
*   **Depth Discontinuities:** Small misalignments in predicted depth can cause large errors when projected to other views [S1].
*   **Precision:** Division by zero in projection if depth is zero or near-zero. Guard against this [G].

## Subtopics

### Self-supervised Visibility Task
A self-supervised task to classify points as visible or occluded along a ray to enhance 3D geometry prediction, without requiring multi-view geometry ground truth [S2]. It sets itself apart by using the agreement between SRDF and SDF predictions to generate ground truth labels, omitting points where they diverge [S2]. Choose this when you have a network predicting both SRDF and SDF and want to enforce visibility consistency [S2].

**Definition:**
Classify points along a camera ray as visible (1) or occluded (0) based on the intersection of the ray with the scene geometry [S2].

**Steps:**
1.  Compute the product of SRDF values between adjacent sampled points along a ray: $\tilde{d}_{\Omega}^i \cdot \tilde{d}_{\Omega}^{i+1}$ [S2].
2.  Identify the first surface interval where the product of adjacent SRDF values is $\le 0$ [S2]. Specifically, find $m$ such that $\tilde{d}_{\Omega}^m \cdot \tilde{d}_{\Omega}^{m+1} \le 0$ [S2].
3.  Label points before this interval ($[p_1, p_i]$) as visible (1) and points after ($[p_{i+1}, p_N]$) as occluded (0) [S2].
4.  Repeat the process for SDF predictions [S2].
5.  Only assign labels if SRDF and SDF agree on the visibility classification; omit points with divergent classifications [S2].
6.  Predict visibility probability $V_{pred}$ from the SRDF branch [S2].
7.  Compute binary cross-entropy loss $L_{vis}$ between $V_{pred}$ and $V_{gt}$ [S2].

**Formulas:**
*   **Visibility Ground Truth:**
    $$
    V_{gt}= \begin{cases} 1, & \text { if } (V^{\text{SRDF}} = 1) \& (V^{\text{SDF}} = 1) \\ 0, & \text { if } (V^{\text{SRDF}} = 0) \& (V^{\text{SDF}} = 0) \end{cases}
    $$
    where $V^{\text{SRDF}}$ and $V^{\text{SDF}}$ are visibility labels determined based on SRDF and SDF predictions respectively [S2].

**Parameters:**
*   Not given in the sources.

**Pitfalls:**
*   Points where SRDF and SDF diverge are omitted, potentially reducing the number of training samples [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales with image resolution. Smoothness loss is computed on downscaled resolution to save computation [S1].
*   **Strengths:** Provides geometric supervision from a single view, preventing collapse. Uses self-supervised smoothness to handle occlusions [S1].
*   **Limitations:** Relies on accurate camera calibration ($K$ and $T$). Sensitive to depth misalignment [S1].
*   **When to use:** Single-view NeRF training where multi-view geometry is unavailable [S1].
*   **When not to use:** When multi-view ground truth depth is available, as the method is specifically designed for single-view settings [S1].

## Background
Originated in the paper "SinNeRF: Training NeRF from Single Image" [S1]. The method was developed to address the difficulty of reconstructing satisfactory actual surfaces from a single image using NeRF, which typically suffers from overfitting and geometry collapse [S1]. It builds on the idea of using image warping to propagate depth information from a reference view to unseen views [S1].

## Sources
[S1] SinNeRF: Training Neural Radiance Fields on Complex Scenes from a Single Image, https://doi.org/10.1007/978-3-031-20047-2_42, fetched 2026-10-26
[S2] Ray-Distance Volume Rendering for Neural Scene Reconstruction, https://doi.org/10.1007/978-3-031-72630-9_22, fetched 2026-10-26
