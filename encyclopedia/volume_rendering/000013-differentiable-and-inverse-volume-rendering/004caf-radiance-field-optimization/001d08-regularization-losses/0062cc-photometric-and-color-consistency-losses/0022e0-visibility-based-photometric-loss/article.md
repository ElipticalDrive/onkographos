# Visibility-Based Photometric Loss
Also called: Visibility Masking for Photometric Loss

## Overview
Visibility-Based Photometric Loss restricts the photometric error computation to pixels that are geometrically consistent across views, thereby preventing optimization artifacts caused by occlusions, parallax errors, or transient objects [S1]. It distinguishes itself from standard photometric losses by explicitly filtering out unreliable pixels using a depth-difference visibility mask before applying the L1 error metric [S1].

## How it works
**Inputs:**
- Source view color image $C_{src}$ and depth map $D_{src}$ [G].
- Target view color image $C_{tgt}$ and rendered depth map $D_{tgt}$ [G].
- Camera poses for source and target views [G].
- Ray origins and directions for the target view [G].

**Outputs:**
- Scalar photometric loss value $L_{vis}$ [S1].
- (Optional) Visibility mask $M_{vis}$ for debugging or further processing [G].

**Data Structures:**
- $C_{src}, C_{tgt}$: 2D arrays of shape $(H, W, 3)$, values in $[0, 1]$ [G].
- $D_{src}, D_{tgt}$: 2D arrays of shape $(H, W)$, depth values in meters [G].
- $M_{vis}$: 2D boolean array of shape $(H, W)$ [G].

**Steps:**
1. **Reprojection:** For each pixel $r=(u,v)$ in the source view, compute the corresponding ray [G]. Obtain the source depth value $d_{src}(r)$ from the source depth map $D_{src}$ [G]. Transform the 3D point $P_{src} = \text{Ray}(r) \cdot d_{src}(r)$ from the source camera frame to the target camera frame using the relative pose [G]. Project $P_{tgt}$ onto the target image plane to obtain coordinates $(u', v')$ [G].
2. **Interpolation:** Sample the target depth $d_{tgt}(u', v')$ and target color $C_{tgt}(u', v')$ using bilinear interpolation [G].
3. **Depth Difference:** Compute the absolute depth difference $\Delta d = |d_{tgt}(u', v') - d_{src}(r)|$ [S1].
4. **Visibility Masking:** Mark pixel $r$ as visible if $\Delta d^2 < \tau$, where $\tau$ is a small threshold [S1]. In standard implementations, $\tau = 0.001$ [S1]. Let $M_{vis}(r) = 1$ if visible, else $0$ [S1].
5. **Photometric Error:** Compute the L1 error only for visible pixels:
   $$ L_{vis} = \frac{1}{N} \sum_{r \in \text{Visible}} \| C_{tgt}(u', v') - C_{src}(r) \|_1 $$
   where $N$ is the number of visible pixels [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def visibility_based_photometric_loss(C_tgt, D_tgt, C_src, D_src, K_tgt, K_src, pose_src_to_tgt, threshold=0.001):
    """
    C_tgt: (H, W, 3) target color
    D_tgt: (H, W) target depth
    C_src: (H, W, 3) source color
    D_src: (H, W) source depth
    K_tgt, K_src: 3x3 camera intrinsic matrices
    pose_src_to_tgt: 4x4 transformation matrix from source to target camera
    threshold: float, squared depth difference threshold
    """
    H, W = C_src.shape[:2]
    visible_sum = 0.0
    visible_count = 0
    for row in range(H):
        for col in range(W):
            # 1. Unproject source depth to 3D point in source camera frame
            x_cam = (col - K_src[0][2]) / K_src[0][0]
            y_cam = (row - K_src[1][2]) / K_src[1][1]
            z_cam = 1.0
            P_src_cam = [x_cam * D_src[row][col], y_cam * D_src[row][col], z_cam * D_src[row][col]]
            
            # 2. Transform to target camera frame
            P_src_hom = P_src_cam + [1.0]
            P_tgt_hom = [sum(pose_src_to_tgt[i][j] * P_src_hom[j] for j in range(4)) for i in range(4)]
            P_tgt_cam = [P_tgt_hom[0]/P_tgt_hom[3], P_tgt_hom[1]/P_tgt_hom[3], P_tgt_hom[2]/P_tgt_hom[3]]
            
            # 3. Project to target image plane
            u_tgt = K_tgt[0][0] * P_tgt_cam[0] / P_tgt_cam[2] + K_tgt[0][2]
            v_tgt = K_tgt[1][1] * P_tgt_cam[1] / P_tgt_cam[2] + K_tgt[1][2]
            
            # 4. Bilinear interpolation for target depth and color
            u0, v0 = int(u_tgt), int(v_tgt)
            u1, v1 = u0 + 1, v0 + 1
            du, dv = u_tgt - u0, v_tgt - v0
            u0, u1 = max(0, min(W-1, u0)), max(0, min(W-1, u1))
            v0, v1 = max(0, min(H-1, v0)), max(0, min(H-1, v1))
            
            d_tgt = (1-du)*(1-dv)*D_tgt[v0][u0] + du*(1-dv)*D_tgt[v0][u1] + (1-du)*dv*D_tgt[v1][u0] + du*dv*D_tgt[v1][u1]
            C_tgt_interp = [(1-du)*(1-dv)*C_tgt[v0][u0][c] + du*(1-dv)*C_tgt[v0][u1][c] + (1-du)*dv*C_tgt[v1][u0][c] + du*dv*C_tgt[v1][u1][c] for c in range(3)]
            
            # 5. Depth difference and visibility mask
            delta_d = abs(d_tgt - D_src[row][col])
            if delta_d**2 < threshold:
                # 6. Photometric error
                diff = sum(abs(C_tgt_interp[c] - C_src[row][col][c]) for c in range(3))
                visible_sum += diff
                visible_count += 1
    loss = visible_sum / max(visible_count, 1)
    return loss
```

**Parameters:**
- $\tau$: Depth difference threshold. Typical value: $0.001$ [S1].
- Loss type: L1 is standard [S1].

**Edge Cases:**
- **Disocclusions:** If a pixel becomes visible in the target view but was occluded in the source view, the reprojection will point to background or invalid data [G]. The depth difference will likely be large, masking it out [G]. However, if the depth is similar (e.g., flat background), it may pass the mask, causing ghosting [G].
- **Precision:** Floating-point errors in reprojection can cause false negatives. A small epsilon might be needed [G].
- **Boundaries:** Pixels near image borders may fail reprojection. These should be excluded or handled via padding [G].

## Subtopics

### [Transient Object Handling via Visibility Map](3789-transient-object-handling-via-visibility-map.md)
This method mitigates artifacts caused by transient objects (e.g., moving people, cars) in static scene reconstruction by using a 2D visibility map to weight the photometric loss. It prevents the model from attempting to reconstruct transient geometry, which typically leads to floating artifacts or depth map inconsistencies. Unlike methods that explicitly model transient appearance in 3D space, this approach operates by suppressing the influence of transient regions in the 2D image plane during optimization. It builds on [Visibility-Based Photometric Loss](2917-visibility-based-photometric-loss.md) by introducing a learnable or pre-computed mask to dynamically exclude unreliable pixels.

### Motion-Aware Photometric Loss
This variant introduces a motion mask $M(r)$ to distinguish between static and dynamic regions [S2]. The photometric loss is computed only on static regions by multiplying the error by $(1 - M(r))$ [S2]. This prevents the optimization from being misled by moving objects [S2]. The loss is formulated as $L^s_c = \| (\hat{C}^s(r) - C(r)) \cdot (1 - M(r)) \|_2^2$ [S2].

### Dynamic Photometric Loss
This variant computes the photometric loss specifically for the dynamic part of the scene, denoted as $L^d_c$ [S2]. It measures the error between the predicted dynamic color $\hat{C}^d(r)$ and the captured image $C(r)$ [S2]. The loss is formulated as $L^d_c = \| \hat{C}^d(r) - C(r) \|_2^2$ [S2].

## Operating characteristics
- **Time Complexity:** $O(HW)$ per view pair, dominated by reprojection and interpolation [G].
- **Memory Complexity:** $O(HW)$ for storing masks and intermediate depth maps [G].
- **Strengths:** Filters out pixels with large reprojection depth differences, reducing errors from occlusions and parallax [G].
- **Limitations:** Requires accurate depth estimation; fails if depth errors exceed the threshold $\tau$; does not handle large motions well without additional motion masking [G].
- **When to use:** Multi-view shape reconstruction and static scene optimization where reprojection consistency can be verified [S1].

## Background
Originated in differentiable rendering frameworks for implicit surface reconstruction [G]. The method was detailed in "DIST: Rendering Deep Implicit Signed Distance Function With Differentiable Sphere Tracing" [S1] and further adapted for dynamic scenes in "Robust Dynamic Radiance Fields" [S2]. It enforces geometric consistency across views by restricting photometric supervision to reliably reprojected pixels [S1].

## Sources
[S1] DIST: Rendering Deep Implicit Signed Distance Function With Differentiable Sphere Tracing, https://doi.org/10.1109/cvpr42600.2020.00209, fetched 2026-10-26
[S2] Robust Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00010, fetched 2026-10-26
