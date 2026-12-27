# MAC-Splat

## Overview
MAC-Splat is a training framework for sparse-view 3D Gaussian Splatting that resolves depth and correspondence ambiguities by enforcing direct 3D consistency supervision [S1]. Unlike methods relying on 2D photometric losses or proxy geometry, it uses semantically informed 2D correspondences to anchor and jointly regularize the position, shape, and appearance of matched Gaussians in a shared world coordinate frame [S1].

## How it works
**Inputs:** Sparse-view image set, initial 3D Gaussian primitives (centroids, covariances, opacities, colors), and camera poses [G].
**Outputs:** Optimized 3D Gaussian scene representation [G].

**Data Structures:**
*   **Gaussian Primitives:** Standard 3DGS attributes: centroid $\mathbf{c}$, covariance matrix $\mathbf{\Sigma}$ (parameterized by rotation $\mathbf{R}$ and scale $\mathbf{s}$), opacity $\alpha$, and spherical harmonic coefficients for color $\mathbf{c}_{sh}$ [G].
*   **Correspondence Anchors:** Pairs of 2D pixel coordinates $(u_1, v_1)$ and $(u_2, v_2)$ from different views, associated with a confidence score and semantic feature vector [S1].

**Steps:**
1.  **Geometric Correspondence Extraction:** Use the MASt3R geometric backbone to extract sparse 2D correspondences between image pairs [S1].
2.  **Semantic Enrichment:** Enrich the geometric matches with part-level features from a frozen DINOv3 encoder via a lightweight Residual Semantic Fusion module to improve correspondence reliability and confidence estimation [S1].
3.  **3D Lifting:** Lift the 2D anchor pairs into 3D space using the provided camera poses [S1]. During training, use ground-truth camera poses [S1]. At test time, use MASt3R-estimated poses [S1].
4.  **Multi-Attribute Consistency (MAC) Loss Calculation:** Match the lifted 3D anchor points to the nearest Gaussian primitives in the shared world coordinate frame [S1]. Enforce direct, confidence-weighted consistency on these matched Gaussians [S1]. The loss jointly regularizes positional consistency (centroid distance), shape consistency (covariance alignment), and appearance consistency (opacity and color agreement) [S1]. The formulation is robust to outliers [S1].

**Formulas:**
The MAC loss is computed as:
$$L_{\text{MAC}} = \sum_{k} w_k \left( \lambda_p \|\mathbf{c}_1^{(k)} - \mathbf{c}_2^{(k)}\|^2 + \lambda_s \|\mathbf{\Sigma}_1^{(k)} - \mathbf{\Sigma}_2^{(k)}\|_F^2 + \lambda_a (\|\alpha_1^{(k)} - \alpha_2^{(k)}\|^2 + \|\mathbf{I}_1^{(k)} - \mathbf{I}_2^{(k)}\|^2) \right)$$
where $k$ indexes matched Gaussian pairs, $w_k$ is the correspondence confidence score, $\mathbf{c}$ denotes the centroid, $\mathbf{\Sigma}$ denotes the covariance matrix, $\alpha$ denotes opacity, $\mathbf{I}$ denotes the color/intensity vector, and $\lambda_p, \lambda_s, \lambda_a$ are balancing weights [G]. The covariance difference respects matrix geometry via the Frobenius norm [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_mac_loss(gaussians, matches, poses, ref_depth=1.0):
    """
    Computes the Multi-Attribute Consistency loss for matched Gaussians.
    gaussians: list of dicts with keys 'centroid', 'covariance', 'opacity', 'color'
    matches: list of tuples (view_id_1, u1, v1, view_id_2, u2, v2, confidence)
    poses: dict mapping view_id to 4x4 camera-to-world transformation matrix
    ref_depth: reference depth for backprojection [G]
    """
    pos_loss = 0.0
    shape_loss = 0.0
    app_loss = 0.0
    total_weight = 0.0

    for v1, u1, v1, v2, u2, v2, conf in matches:
        # [Comment: MASt3R backbone extracts sparse 2D correspondences and confidence scores.]
        # [Comment: Residual Semantic Fusion enriches matches with DINOv3 part-level features.]
        
        # Lift 2D anchors to 3D points in world coordinates
        p1_3d = backproject_to_world(u1, v1, poses[v1], ref_depth)
        p2_3d = backproject_to_world(u2, v2, poses[v2], ref_depth)
        
        # Find corresponding Gaussians in 3D space
        g1 = find_nearest_gaussian_3d(gaussians, p1_3d)
        g2 = find_nearest_gaussian_3d(gaussians, p2_3d)
        
        if g1 is None or g2 is None:
            continue
            
        # Positional Consistency: Euclidean distance between centroids
        delta_pos = g1['centroid'] - g2['centroid']
        pos_term = np.dot(delta_pos, delta_pos)
        
        # Shape Consistency: Covariance alignment respecting geometry
        delta_cov = g1['covariance'] - g2['covariance']
        shape_term = np.sum(delta_cov ** 2)
        
        # Appearance Consistency: Opacity and color agreement
        delta_alpha = g1['opacity'] - g2['opacity']
        delta_color = g1['color'] - g2['color']
        app_term = delta_alpha ** 2 + np.dot(delta_color, delta_color)
        
        # Weight by confidence
        pos_loss += conf * pos_term
        shape_loss += conf * shape_term
        app_loss += conf * app_term
        total_weight += conf
        
    if total_weight > 0:
        pos_loss /= total_weight
        shape_loss /= total_weight
        app_loss /= total_weight
        
    # [G] Combines positional, shape, and appearance terms with equal weighting.
    loss = pos_loss + shape_loss + app_loss
    return loss

def backproject_to_world(u, v, cam_to_world, ref_depth):
    # [G] Standard pinhole camera inverse projection to a 3D point at ref_depth.
    fx, fy = 1.0, 1.0  # [G] Normalized coordinates assumed for simplicity
    cx, cy = 0.0, 0.0  # [G] Principal point assumed at center
    z = ref_depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    point_cam = np.array([x, y, z, 1.0])
    point_world = cam_to_world @ point_cam
    return point_world[:3]

def find_nearest_gaussian_3d(gaussians, target_point):
    # [G] Brute-force nearest neighbor search in 3D space.
    best_g = None
    min_dist = float('inf')
    for g in gaussians:
        dist = np.sum((g['centroid'] - target_point) ** 2)
        if dist < min_dist:
            min_dist = dist
            best_g = g
    return best_g
```

**Parameters:**
*   **Encoder:** DINOv3, kept frozen during training [S1].
*   **Backbone:** MASt3R, used for geometric matching [S1].
*   **Camera Poses:** Ground-truth during training; MASt3R-estimated at test time [S1].

**Edge Cases and Pitfalls:**
*   **Outliers:** The MAC loss formulation is designed to be robust to outliers in correspondences [S1].
*   **Pose Accuracy:** Performance depends on the quality of camera poses, as the method uses ground-truth poses during training but must rely on MASt3R-estimated poses at test time [S1].
*   **Sparse View Ambiguity:** The method specifically targets sparse-view settings where 2D photometric losses are insufficient [S1].

## Operating characteristics
*   **Performance:** On ScanNet++, MAC-Splat improves average PSNR over Splatt3R by more than 4.5 dB [S1]. It also reduces LPIPS and maintains performance as the camera pose gap increases [S1].
*   **Strengths:** Resolves geometric ambiguities in sparse-view reconstruction, produces geometrically coherent and semantically plausible reconstructions, and is robust to outliers [S1].
*   **Limitations:** Relies on external geometric backbones (MASt3R) and semantic encoders (DINOv3), increasing computational overhead during the correspondence extraction phase [S1].
*   **When to use:** Sparse-view 3D reconstruction where standard 3DGS fails due to depth ambiguity [S1].
*   **When not to use:** Dense-view settings where photometric losses are sufficient, or real-time applications where the overhead of MASt3R/DINOv3 inference is prohibitive [G].

## Background
*   **Origin:** MAC-Splat was introduced to address geometric artifacts in sparse-view 3D Gaussian Splatting caused by the inability of 2D photometric losses to resolve depth and correspondence ambiguities [S1].
*   **Development:** It builds on the MASt3R geometric backbone and a frozen DINOv3 encoder to obtain semantically informed 2D correspondences [S1]. The core contribution is the Multi-Attribute Consistency (MAC) loss, which enforces holistic 3D consistency [S1].
*   **Usage:** Applied to sparse-view reconstruction tasks, with experiments conducted on ScanNet++ [S1].

## Sources
[S1] MAC-Splat: Multi-Attribute Consistency for High-Fidelity Sparse-View Reconstruction, https://doi.org/10.1007/978-3-032-37023-5_36, fetched 2026-10-26
