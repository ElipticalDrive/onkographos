# Occlusion-Aware Masking

Also called: Depth-based Visibility Mask Generation, Invisible Mask Computation, Invisible Region Detection via Depth Warping

## Overview
Occlusion-Aware Masking generates a consistency mask $M_l$ to ignore regions with geometric inconsistencies (such as artifacts or self-occlusion) during feature-level regularization in NeRF optimization [S1, unofficial]. It sets apart from its siblings by explicitly comparing rendered depth maps between a target view and a warped source view to identify invalid warps, rather than relying solely on pixel-space optical flow consistency [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Rendered depth map of the target (unseen) view $D_j$, rendered depth map of the source (seen) view $D_i$, camera intrinsic matrix $K$, relative rotation $R_{j \to i}$ between views, and a distance threshold $\tau$ [S1, unofficial].
*   **Outputs:** A binary consistency mask $M_l$ aligned with the feature map of layer $l$ [S1, unofficial].

**Data Structures:**
*   $D_j, D_i$: 2D arrays of depth values, resolution $H \times W$, matching the image dimensions.
*   $M$: Binary mask (0 or 1) of resolution $H \times W$.
*   $M_l$: Downsampled mask matching the spatial dimensions of the $l$-th layer feature map.

**Steps:**
1.  **Reprojection:** For each pixel $p_j$ in the target view $j$, compute its corresponding coordinate $p_{j \to i}$ in the source view $i$ using the camera parameters and the depth of the target view: $p_{j \to i} \sim K R_{j \to i} D_j(p_j) K^{-1} p_j$, where $\sim$ indicates approximate equality and the result is a continuous coordinate [S1, unofficial].
2.  **Depth Sampling:** Sample the depth value $D_i(p_{j \to i})$ from the source view's depth map at the reprojected coordinate [S1, unofficial].
3.  **Mask Generation:** Compute the binary mask $M$ for each pixel $p_j$ using the Iverson bracket: $M(p_j) = [ || D_j(p_j) - D_i(p_{j \to i}) || < \tau ]$. If the Euclidean distance between the target depth and the reprojected source depth exceeds $\tau$, the pixel is considered occluded or inconsistent and is masked out (0); otherwise, it is valid (1) [S1, unofficial].
4.  **Downsampling:** Apply nearest-neighbor downsampling to $M$ to produce $M_l$, matching the dimensions of the $l$-th layer feature map outputs [S1, unofficial].

**Formulas:**
*   **Reprojection:** $p_{j \to i} \sim K R_{j \to i} D_j(p_j) K^{-1} p_j$, where $p_j$ is a homogeneous pixel coordinate, $D_j(p_j)$ is the scalar depth at $p_j$, and $K^{-1}$ is the inverse intrinsic matrix [S1, unofficial].
*   **Mask Generation:** $M(p_j) = [ || D_j(p_j) - D_i(p_{j \to i}) || < \tau ]$, where $[\cdot]$ is the Iverson bracket and $\tau$ is the depth distance threshold [S1, unofficial].
*   **Masked Consistency Loss:** $L^M_{cons} = \sum_{l=1}^{L} \frac{1}{m_l} M_l \frac{1}{C_l} || f_{\phi_l}(I_{i \to j}) - f_{\phi_l}(I_j) ||_1$, where $m_l$ is the sum of non-zero values in $M_l$, $C_l$ is the number of channels in layer $l$, $f_{\phi_l}$ is the feature extractor, and $I_{i \to j}$ is the warped source image [S1, unofficial].

**Parameters:**
*   $\tau$: Threshold for depth difference. If the distance between two rays' rendered depths is greater than $\tau$, the pixel is masked out [S1, unofficial]. Typical values are not specified in the sources. [S1, unofficial]

**Edge Cases and Pitfalls:**
*   **Precision:** The reprojection formula uses approximate equality ($\sim$), implying floating-point precision issues may arise during coordinate transformation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_occlusion_mask(D_j, D_i, K, R_j_to_i, tau):
    """
    Generate occlusion-aware mask by comparing target depth D_j with 
    reprojected source depth D_i.
    
    Args:
        D_j: 2D list, depth of target view j.
        D_i: 2D list, depth of source view i.
        K: 3x3 list of lists, camera intrinsic matrix.
        R_j_to_i: 3x3 list of lists, rotation matrix from j to i.
        tau: float, depth distance threshold.
        
    Returns:
        M: 2D list, binary mask same shape as D_j.
    """
    H, W = len(D_j), len(D_j[0])
    M = [[0.0] * W for _ in range(H)]
    K_inv = inverse_3x3(K)
    
    for y in range(H):
        for x in range(W):
            # Unproject pixel to normalized camera coordinates
            p_j = [float(x), float(y), 1.0]
            cam_j = mat_vec_mul(K_inv, p_j)
            
            # Scale by depth to get 3D point in camera j frame
            depth_j = D_j[y][x]
            point_j = [cam_j[0] * depth_j, cam_j[1] * depth_j, cam_j[2] * depth_j]
            
            # Rotate to source camera frame i
            point_i = mat_vec_mul(R_j_to_i, point_j)
            
            # Project to image plane of i
            p_i_hom = mat_vec_mul(K, point_i)
            
            # Normalize to 2D coordinates
            if p_i_hom[2] > 1e-5:
                u = p_i_hom[0] / p_i_hom[2]
                v = p_i_hom[1] / p_i_hom[2]
                # Sample depth from source view
                depth_i_sampled = bilinear_sample_2d(D_i, u, v)
                # Generate mask
                if abs(depth_j - depth_i_sampled) < tau:
                    M[y][x] = 1.0
    return M

def bilinear_sample_2d(grid, u, v):
    """Standard bilinear interpolation for 2D array."""
    h, w = len(grid), len(grid[0])
    u = max(0.0, min(float(w) - 1.0, u))
    v = max(0.0, min(float(h) - 1.0, v))
    x0, y0 = int(u), int(v)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    du, dv = u - x0, v - y0
    top = grid[y0][x0] * (1 - du) + grid[y0][x1] * du
    bottom = grid[y1][x0] * (1 - du) + grid[y1][x1] * du
    return top * (1 - dv) + bottom * dv

def mat_vec_mul(M, v):
    """Multiply 3x3 matrix by 3-vector."""
    return [M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2],
            M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2],
            M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2]]

def inverse_3x3(M):
    """Standard 3x3 matrix inversion."""
    inv_det = 1.0 / (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - 
                     M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) + 
                     M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
    return [[(M[1][1]*M[2][2]-M[1][2]*M[2][1])*inv_det, (M[0][2]*M[2][1]-M[0][1]*M[2][2])*inv_det, (M[0][1]*M[1][2]-M[0][2]*M[1][1])*inv_det],
            [(M[1][2]*M[2][0]-M[1][0]*M[2][2])*inv_det, (M[0][0]*M[2][2]-M[0][2]*M[2][0])*inv_det, (M[0][2]*M[1][0]-M[0][0]*M[1][2])*inv_det],
            [(M[1][0]*M[2][1]-M[1][1]*M[2][0])*inv_det, (M[0][1]*M[2][0]-M[0][0]*M[2][1])*inv_det, (M[0][0]*M[1][1]-M[0][1]*M[1][0])*inv_det]]
```

## Subtopics

### [Optical Flow Masking](17223-optical-flow-masking.md)
Distinguishes valid/invalid optical flow areas to handle occlusion and lighting errors. It sets itself apart by using pixel-space flow consistency rather than just depth-based visibility.

## Operating characteristics
*   **Strengths:** Effectively filters out regions with geometric inconsistencies, artifacts, and self-occlusion, preventing them from corrupting feature-level regularization [S1, unofficial].
*   **Limitations:** Relies on accurate depth estimation; erroneous geometry in the source or target view can lead to incorrect masking [S1, unofficial].
*   **When to use:** When performing feature-level consistency regularization in NeRF training, especially in few-shot settings where geometric errors are prominent [S1, unofficial].

## Background
Originated in GeCoNeRF (Geometric Consistency NeRF), a method for few-shot Neural Radiance Fields [S1, unofficial]. The technique addresses the issue of imperfect and distorted warping caused by erroneous geometry degrading reconstruction quality [S1, unofficial].

## Sources
[S1] GeCoNeRF: Few-Shot Neural Radiance Fields via Geometric Consistency, https://core.ac.uk/works/309257742, fetched 2026-11-01 (unofficial)
