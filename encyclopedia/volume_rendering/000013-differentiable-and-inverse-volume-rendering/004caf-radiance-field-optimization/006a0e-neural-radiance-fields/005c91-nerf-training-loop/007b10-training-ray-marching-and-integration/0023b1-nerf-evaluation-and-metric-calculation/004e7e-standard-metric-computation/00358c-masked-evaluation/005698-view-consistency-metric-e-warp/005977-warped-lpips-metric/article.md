# Warped LPIPS Metric

Also called: E_warp (LPIPS variant), Warped LPIPS Consistency Metric, Warped View Consistency with LPIPS

## Overview
The Warped LPIPS Metric is a no-reference evaluation method used to assess consistency across viewpoints in novel view synthesis [S1, S2]. It quantifies consistency by computing the Learned Perceptual Image Patch Similarity (LPIPS) between a target rendered view and a source view warped into the target's coordinate system using estimated depth [S1, S2]. Unlike standard metrics that require ground truth, it measures how well the underlying 3D structure supports consistent appearance from nearby angles [S1]. It distinguishes itself from the base View-Consistency Metric (E_warp) by using LPIPS instead of MSE, making it more sensitive to perceptual artifacts [S1, S2].

## How it works
**Inputs:**
- $I_v$: Rendered image from target viewpoint $v$ [G].
- $I_{v'}$: Rendered image from source viewpoint $v'$ (a nearby viewpoint) [G].
- $D_{v'}$: Predicted depth map corresponding to $I_{v'}$ [S1].
- $K_v, K_{v'}$: Intrinsic camera matrices for viewpoints $v$ and $v'$ [G].
- $T_{v \to v'}$: Extrinsic transformation matrix from $v$ to $v'$ [G].

**Outputs:**
- $E_{warp}$: Scalar LPIPS score representing inconsistency; lower values indicate higher consistency [S2].

**Data Structures:**
- Depth map $D_{v'}$: 2D array of floats, shape $(H, W)$, where each element represents the distance from the camera center to the surface along the ray [G].
- Warping mask $M_{v,v'}$: 2D binary array, shape $(H, W)$, where 1 indicates a valid pixel and 0 indicates an occluded or invalid region [G].

**Steps:**

1. **Select Source Viewpoint:**
   Select $v'$ as the 3rd nearest test pose from $v$ [S1]. For short-range consistency, pairs with a gap of 5 indices are used; for long-range, a gap of 15 is used [S2].

2. **Backproject to World Space:**
   Use predicted depths to backproject pixels in $I_{v'}$ to a point cloud in world space [S1].

3. **Reproject and Rasterize:**
   Apply a point cloud rasterizer to render the warped image $W(I_{v'})$ in viewpoint $v$ [S1].

4. **Compute Warping Mask $M_{v,v'}$:**
   Identify pixels in the target view $v$ that correspond to valid, non-occluded regions in $v'$ [G]. The mask ensures LPIPS is only computed on geometrically consistent regions [S2].

5. **Compute LPIPS Score:**
   Calculate the LPIPS score between the masked target image $M_{v,v'} \cdot I_v$ and the warped image $W(I_{v'})$ [S1, S2].
   Formula:
   $$ E_{warp}(I_v, I_{v'}) = \text{LPIPS}(M_{v,v'} \cdot I_v, W(I_{v'})) $$
   Only pixels where $M_{v,v'} = 1$ contribute to the LPIPS calculation [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_warped_lpips(I_v, I_v_prime, D_v_prime, K_v, K_v_prime, T_v_to_v_prime):
    """
    Compute the Warped LPIPS metric between view v and v'.
    
    Args:
        I_v: Target rendered image (H, W, 3)
        I_v_prime: Source rendered image (H, W, 3)
        D_v_prime: Depth map for source view (H, W)
        K_v, K_v_prime: Camera intrinsics (3x3)
        T_v_to_v_prime: Extrinsics transforming points from v to v' (4x4)
        
    Returns:
        E_warp: Scalar LPIPS score
    """
    H, W = I_v.shape[:2]
    
    # 1. Backproject source pixels to world space
    u, vy = np.meshgrid(np.arange(W), np.arange(H))
    fx, fy = K_v_prime[0, 0], K_v_prime[1, 1]
    cx, cy = K_v_prime[0, 2], K_v_prime[1, 2]
    x_cam = (u - cx) / fx
    y_cam = (vy - cy) / fy
    Z_cam = D_v_prime
    X_cam = x_cam * Z_cam
    Y_cam = y_cam * Z_cam
    P_v_prime_homo = np.stack([X_cam, Y_cam, Z_cam, np.ones_like(Z_cam)], axis=0)
    
    # Transform to target view v
    T_inv = np.linalg.inv(T_v_to_v_prime)
    P_v_homo = T_inv @ P_v_prime_homo
    X_v = P_v_homo[0] / P_v_homo[2]
    Y_v = P_v_homo[1] / P_v_homo[2]
    Z_v = P_v_homo[2]
    
    # 2. Project to target image coordinates
    fx_v, fy_v = K_v[0, 0], K_v[1, 1]
    cx_v, cy_v = K_v[0, 2], K_v[1, 2]
    u_warped = X_v * fx_v + cx_v
    v_warped = Y_v * fy_v + cy_v
    
    # 3. Rasterize warped image W(I_v_prime)
    # Initialize target image and depth buffer
    W_I_v_prime = np.zeros_like(I_v)
    depth_buffer = np.full((H, W), np.inf)
    
    # Flatten coordinates for vectorized processing
    valid_mask = (Z_v > 0) & (u_warped >= 0) & (u_warped < W) & (v_warped >= 0) & (v_warped < H)
    valid_u = u[valid_mask].astype(int)
    valid_v = vy[valid_mask].astype(int)
    valid_z = Z_v[valid_mask]
    valid_colors = I_v_prime[valid_mask]
    
    # Simple point cloud rasterization: assign color if depth is valid and closer
    closer = valid_z < depth_buffer[valid_v, valid_u]
    W_I_v_prime[valid_v[closer], valid_u[closer]] = valid_colors[closer]
    depth_buffer[valid_v[closer], valid_u[closer]] = valid_z[closer]
    
    # 4. Compute Warping Mask M_v,v'
    M_v_v_prime = (depth_buffer < np.inf).astype(float)
    
    # 5. Compute LPIPS Score
    I_v_masked = I_v * M_v_v_prime[..., np.newaxis]
    # Compute LPIPS using a standard pretrained perceptual network (e.g., VGG or AlexNet) [G]
    # The sources do not specify the exact network architecture or feature extraction steps.
    E_warp = 0.0  # Placeholder for standard LPIPS computation
    return E_warp
```

**Parameters:**
- **View Selection:** $v'$ is the 3rd nearest test pose [S1].
- **Consistency Range:** Short-range uses view pairs with a gap of 5; long-range uses a gap of 15 [S2].
- **LPIPS Model:** Standard LPIPS network (typically VGG or AlexNet based) [G].

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Pixels near image borders may not have valid correspondences, requiring careful handling of the mask [G].
- **Depth Estimation Errors:** Inaccurate depth maps cause incorrect backprojection and warping, degrading the metric's reliability [G].

## Subtopics

### Short-Range Consistency
Measures consistency between view pairs with a gap of 5 [S2]. Use when evaluating geometric stability across closely spaced viewpoints [S2].

### Long-Range Consistency
Measures consistency between view pairs with a gap of 15 [S2]. Use when evaluating structural coherence across widely spaced viewpoints [S2].

## Operating characteristics
- **Time Complexity:** Dominated by backprojection and rasterization steps, which are $O(H \times W)$ per view pair [G]. LPIPS computation is also $O(H \times W)$ but involves neural network inference [G].
- **Memory Complexity:** $O(H \times W)$ for storing depth maps, warped images, and masks [G].
- **Measured Performance:** On the LLFF dataset, scores range from 0.0018 (Trex) to 0.0037 (Orchids) for short-range consistency [S2]. For long-range, scores range from 0.0049 (Fern) to 0.0140 (Trex) [S2].
- **Strengths:** No-reference; perceptually relevant; measures short- and long-term consistency [S1, S2].
- **Limitations:** Requires predicted depth maps; sensitive to depth estimation errors [G].
- **When to Use:** Evaluating novel view synthesis methods where ground truth is unavailable, especially for stylized or super-resolved NeRFs [S1, S2].

## Background
The Warped LPIPS Metric was introduced as a no-reference evaluator for assessing view consistency in NeRF-based super-resolution and stylization tasks [S1, S2]. It builds on the concept of warping views using depth to detect inconsistencies [S1, S2]. It is used in evaluating methods like DiSR-NeRF [S1] and stylization pipelines [S2].

## Sources
[S1] DiSR-NeRF: Diffusion-Guided View-Consistent Super-Resolution NeRF, https://doi.org/10.1109/cvpr52733.2024.01943, fetched 2026-10-26
[S2] Instant Photorealistic Neural Radiance Fields Stylization, https://doi.org/10.1109/icassp48485.2024.10446082, fetched 2026-10-26
