# Multi-view Regularization

Also called: Cycle Reprojection Regularizer, Geometric Multi-View Term, PGSR Multi-view Regularization

## Overview
Multi-view Regularization is a training-time regularization term that penalizes cycle reprojection error to enforce multi-view geometric consistency during radiance field optimization [S1, unofficial]. It is applied alongside photometric and geometric losses to boost reconstruction accuracy, particularly on datasets like DTU, though it yields only marginal gains when integrated with formulations that already enforce strong view consistency [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Reference image $I_r$, neighboring image $I_n$, camera intrinsics $\mathbf{K}_r, \mathbf{K}_n$, relative pose $(\mathbf{R}_{rn}, \mathbf{T}_{rn})$ from reference to neighbor, rendered depth map $D_r$, rendered normal map $\mathbf{N}_r$ for the reference view, and optionally rendered depth $D_n$ and normal $\mathbf{N}_n$ for the neighboring view [S1, unofficial].
*   **Outputs:** Regularization loss $L_{mv}$ and its gradients with respect to the scene parameters [S1, unofficial].

**Data Structures:**
*   **Images:** $I_r, I_n \in \mathbb{R}^{H \times W \times 3}$ (RGB) [S1, unofficial].
*   **Depth:** $D_r, D_n \in \mathbb{R}^{H \times W}$ (depth along the ray) [S1, unofficial].
*   **Normals:** $\mathbf{N}_r, \mathbf{N}_n \in \mathbb{R}^{H \times W \times 3}$ (surface normal in camera space, sampled per pixel as $\mathbf{n}_r, \mathbf{n}_n$) [S1, unofficial].
*   **Homography:** $\mathbf{H}_{rn}, \mathbf{H}_{rr} \in \mathbb{R}^{3 \times 3}$ matrices [S1, unofficial].

**Parameters:**
*   $w_{pc}$: Weight for photometric consistency. Typical value: $0.6$ [S1, unofficial].
*   $w_{gc}$: Weight for geometric consistency. Typical value: $0.02$ [S1, unofficial].
*   Cycle error threshold: $1.0$ (pixel units) [S1, unofficial].

**Steps:**

1.  **Back-project to 3D:** For each pixel $\mathbf{u}_r = (u, v)$ in the reference image, retrieve the rendered depth $d_r = D_r(\mathbf{u}_r)$ and normal $\mathbf{n}_r = \mathbf{N}_r(\mathbf{u}_r)$ [S1, unofficial]. Compute the 3D point $\mathbf{p}_r$ in the reference camera frame:
    $$ \mathbf{p}_r = d_r \cdot \mathbf{K}_r^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} $$
    [S1, unofficial]

2.  **Compute Plane Homography:** Approximate the local surface as a plane defined by $\mathbf{p}_r$ and $\mathbf{n}_r$ [S1, unofficial]. Compute the homography $\mathbf{H}_{rn}$ that maps points from the reference view to the neighboring view:
    $$ \mathbf{H}_{rn} = \mathbf{K}_n \left( \mathbf{R}_{rn} + \frac{\mathbf{T}_{rn} \mathbf{n}_r^\top}{\mathbf{p}_r^\top \mathbf{n}_r} \right) \mathbf{K}_r^{-1} $$
    where $\mathbf{R}_{rn}, \mathbf{T}_{rn}$ are the rotation and translation from reference to neighbor [S1, unofficial].

3.  **Compute Forward-Backward Cycle Error:** Compute the homography $\mathbf{H}_{rr}$ mapping from the neighboring view back to the reference view using neighbor depth/normal or an inverse pose approximation [S1, unofficial]. Calculate the cycle reprojection error $\phi(\mathbf{u}_r)$:
    $$ \phi(\mathbf{u}_r) = \|\mathbf{u}_r - \mathbf{H}_{rr} \mathbf{H}_{rn} \mathbf{u}_r\|_2 $$
    [S1, unofficial]

4.  **Compute Confidence Weight:** Discard pixels with large cycle errors (likely occluded or mismatched) [S1, unofficial]:
    $$ w(\mathbf{u}_r) = \begin{cases} \exp(-\phi(\mathbf{u}_r)) & \text{if } \phi(\mathbf{u}_r) < 1 \\ 0 & \text{otherwise} \end{cases} $$
    [S1, unofficial]

5.  **Compute Photometric Consistency Loss ($L_{pc}$):** Warp the neighboring image $I_n$ to the reference frame using $\mathbf{H}_{rn}$ and enforce patch-level photometric consistency via Normalized Cross-Correlation (NCC) [S1, unofficial]:
    $$ L_{pc} = \sum_{\mathbf{u}_r} w(\mathbf{u}_r) \left( 1 - \text{NCC}(I_r(\mathbf{u}_r), I_n(\mathbf{H}_{rn}\mathbf{u}_r)) \right) $$
    [S1, unofficial]

6.  **Compute Geometric Consistency Loss ($L_{gc}$):** Penalize the cycle reprojection error directly to encourage view-consistent geometry [S1, unofficial]:
    $$ L_{gc} = \sum_{\mathbf{u}_r} w(\mathbf{u}_r) \phi(\mathbf{u}_r) $$
    [S1, unofficial]

7.  **Combine Losses:** The total multi-view regularization loss is:
    $$ L_{mv} = w_{pc} L_{pc} + w_{gc} L_{gc} $$
    [S1, unofficial]

8.  **Gradient Accumulation:** Accumulate gradients using a custom CUDA kernel for efficiency [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def multi_view_regularization(I_r, I_n, K_r, K_n, R_rn, T_rn, D_r, N_r, D_n=None, N_n=None, w_pc=0.6, w_gc=0.02):
    """
    Computes the multi-view regularization loss.
    
    Args:
        I_r: Reference image (H, W, 3)
        I_n: Neighboring image (H, W, 3)
        K_r: Reference camera intrinsics (3, 3)
        K_n: Neighbor camera intrinsics (3, 3)
        R_rn: Rotation matrix from ref to neighbor (3, 3)
        T_rn: Translation vector from ref to neighbor (3,)
        D_r: Rendered depth map (H, W)
        N_r: Rendered normal map (H, W, 3)
        D_n: Rendered neighbor depth map (H, W), optional
        N_n: Rendered neighbor normal map (H, W, 3), optional
        w_pc: Weight for photometric consistency
        w_gc: Weight for geometric consistency
        
    Returns:
        L_mv: Scalar loss value
    """
    H, W = I_r.shape[:2]
    
    # 1. Back-project to 3D
    u, v = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
    ones = np.ones((H, W))
    pixel_coords = np.stack([u, v, ones], axis=-1).astype(np.float32) # (H, W, 3)
    
    K_r_inv = np.linalg.inv(K_r)
    # p_r = d_r * K_r^-1 * [u, v, 1]^T
    p_r_hom = np.einsum('ij,hwj->hwi', K_r_inv, pixel_coords) # (H, W, 3)
    p_r = D_r[..., np.newaxis] * p_r_hom # (H, W, 3)
    
    n_r = N_r # (H, W, 3)
    
    # 2. Compute Plane Homography H_rn
    # H_rn = K_n * (R_rn + T_rn * n_r^T / (p_r^T * n_r)) * K_r^-1
    denom = np.sum(p_r * n_r, axis=-1, keepdims=True) # (H, W, 1)
    denom = np.clip(denom, a_min=1e-8, a_max=None)
    
    T_rn_col = T_rn[np.newaxis, np.newaxis, :] # (1, 1, 3)
    n_r_row = n_r[..., np.newaxis] # (H, W, 3, 1)
    T_n_outer = T_rn_col * n_r_row # (H, W, 3, 3)
    
    inner_term = R_rn + T_n_outer / denom[..., np.newaxis] # (H, W, 3, 3)
    H_rn = np.einsum('ij,hjkl,hklm->hkim', K_n, inner_term, K_r_inv) # (H, W, 3, 3)
    
    # 3. Compute Forward-Backward Cycle Error
    # Compute H_rr (neighbor to ref) using neighbor depth/normal if available,
    # otherwise approximate using inverse relative pose and reference plane.
    if D_n is not None and N_n is not None:
        K_n_inv = np.linalg.inv(K_n)
        p_n_hom = np.einsum('ij,hwj->hwi', K_n_inv, pixel_coords)
        p_n = D_n[..., np.newaxis] * p_n_hom
        n_n = N_n
    else:
        # Fallback: use reference depth/normal with inverse pose
        p_n = p_r
        n_n = n_r
        
    R_nr = R_rn.T
    T_nr = -np.dot(R_nr, T_rn)
    
    denom_n = np.sum(p_n * n_n, axis=-1, keepdims=True)
    denom_n = np.clip(denom_n, a_min=1e-8, a_max=None)
    
    T_nr_col = T_nr[np.newaxis, np.newaxis, :]
    n_n_row = n_n[..., np.newaxis]
    T_n_n_outer = T_nr_col * n_n_row
    
    inner_term_nr = R_nr + T_n_n_outer / denom_n[..., np.newaxis]
    K_r_inv = np.linalg.inv(K_r)
    H_rr = np.einsum('ij,hjkl,hklm->hkim', K_r, inner_term_nr, K_n_inv) # (H, W, 3, 3)
    
    # Warp grid: u_r -> H_rn -> u_n -> H_rr -> u_r'
    grid_ref = np.stack([u.astype(np.float32), v.astype(np.float32)], axis=-1) # (H, W, 2)
    grid_neighbor = warp_grid(H_rn, grid_ref) # (H, W, 2)
    grid_cycle = warp_grid(H_rr, grid_neighbor) # (H, W, 2)
    
    phi = np.linalg.norm(grid_ref - grid_cycle, axis=-1) # (H, W)
    
    # 4. Confidence Weight
    mask = phi < 1.0
    w = np.where(mask, np.exp(-phi), 0.0)
    
    # 5. Photometric Loss
    I_n_warped = bilinear_sample(I_n, grid_neighbor)
    ncc = compute_patch_ncc(I_r, I_n_warped, patch_size=3)
    L_pc = np.sum(w * (1.0 - ncc))
    
    # 6. Geometric Loss
    L_gc = np.sum(w * phi)
    
    # 7. Combine
    L_mv = w_pc * L_pc + w_gc * L_gc
    
    return L_mv

def warp_grid(H, grid):
    """Applies homography H to grid coordinates."""
    # H: (H, W, 3, 3), grid: (H, W, 2)
    grid_h = np.concatenate([grid, np.ones((grid.shape[0], grid.shape[1], 1))], axis=-1) # (H, W, 3)
    # Batched matrix-vector multiplication
    warped_h = np.einsum('hijk,hwj->hwi', H, grid_h) # (H, W, 3)
    # Divide by z
    z = np.clip(warped_h[..., 2:], a_min=1e-8, a_max=None)
    warped = warped_h[..., :2] / z
    return warped

def bilinear_sample(I, coords):
    """Samples image I at pixel coordinates using bilinear interpolation."""
    H, W, C = I.shape
    # coords: (H, W, 2) in pixel space (x, y)
    x = np.clip(coords[..., 0], 0, W - 1)
    y = np.clip(coords[..., 1], 0, H - 1)
    x0, x1 = np.floor(x).astype(int), np.ceil(x).astype(int)
    y0, y1 = np.floor(y).astype(int), np.ceil(y).astype(int)
    
    w00 = (y1 - y) * (x1 - x)
    w01 = (y1 - y) * (x - x0)
    w10 = (y - y0) * (x1 - x)
    w11 = (y - y0) * (x - x0)
    
    val = (w00[..., np.newaxis] * I[y0, x0] +
           w01[..., np.newaxis] * I[y0, x1] +
           w10[..., np.newaxis] * I[y1, x0] +
           w11[..., np.newaxis] * I[y1, x1])
    return val

def compute_patch_ncc(I_r, I_n, patch_size=3):
    """Computes patch-level NCC between I_r and I_n."""
    pad = patch_size // 2
    I_r_pad = np.pad(I_r, ((pad, pad), (pad, pad), (0, 0)), mode='reflect')
    I_n_pad = np.pad(I_n, ((pad, pad), (pad, pad), (0, 0)), mode='reflect')
    
    H, W = I_r.shape[:2]
    patches_r = np.lib.stride_tricks.sliding_window_view(I_r_pad, (patch_size, patch_size, 3))
    patches_n = np.lib.stride_tricks.sliding_window_view(I_n_pad, (patch_size, patch_size, 3))
    
    patches_r = patches_r[:H, :W].reshape(-1, patch_size * patch_size * 3)
    patches_n = patches_n[:H, :W].reshape(-1, patch_size * patch_size * 3)
    
    mean_r = np.mean(patches_r, axis=1, keepdims=True)
    mean_n = np.mean(patches_n, axis=1, keepdims=True)
    
    std_r = np.std(patches_r, axis=1, keepdims=True, ddof=0)
    std_n = np.std(patches_n, axis=1, keepdims=True, ddof=0)
    
    std_r = np.clip(std_r, a_min=1e-8, a_max=None)
    std_n = np.clip(std_n, a_min=1e-8, a_max=None)
    
    ncc = np.mean(((patches_r - mean_r) * (patches_n - mean_n)) / (std_r * std_n), axis=1)
    return ncc
```

**Edge Cases and Pitfalls:**
*   **Occlusions:** The cycle reprojection error $\phi(\mathbf{u}_r)$ becomes large for occluded pixels [S1, unofficial]. The confidence weight $w(\mathbf{u}_r)$ discards these pixels ($\phi \ge 1$), preventing incorrect gradients [S1, unofficial].
*   **Depth/Normal Usage:** The homography $\mathbf{H}_{rn}$ uses rendered depth and normals to approximate the local surface plane [S1, unofficial].
*   **Redundancy:** The term provides marginal gains when the base depth-rendering formulation already enforces strong multi-view consistency [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of pixels and the cost of homography warping and NCC computation [S1, unofficial]. The custom CUDA kernel improves efficiency [S1, unofficial].
*   **Measured Performance:** On DTU dataset, multi-view regularizers substantially boost accuracy [S1, unofficial]. The method is faster than GeoSVR (15 vs. 53 min) and PGSR (25 vs. 30 min) due to efficient implementation [S1, unofficial].
*   **Strengths:** Handles occlusions via cycle error [S1, unofficial].
*   **Limitations:** Brings only marginal gains when combined with depth-rendering formulations that already enforce strong multi-view consistency (e.g., RaDe-GS) [S1, unofficial].
*   **When to Use:** Applicable during training to enforce view consistency, though optional if the base renderer already enforces it [S1, unofficial].
*   **When Not to Use:** When the underlying depth-rendering formulation already provides strong multi-view consistency, as the additional term may offer only marginal gains [S1, unofficial].

## Background
Multi-view Regularization, specifically the cycle reprojection variant, was introduced in the context of Gaussian Splatting optimization [S1, unofficial]. It was notably used in PGSR (Photometric and Geometric Regularization for Gaussian Splatting) [S1, unofficial]. The method builds on the idea of enforcing consistency across multiple views to improve geometry [S1, unofficial]. It has been applied to datasets like DTU and Tanks & Temples [S1, unofficial].

## Sources
[S1] Geometry-Grounded Gaussian Splatting, https://arxiv.org/abs/2601.17835v2, fetched 2026-10-26 (unofficial)
