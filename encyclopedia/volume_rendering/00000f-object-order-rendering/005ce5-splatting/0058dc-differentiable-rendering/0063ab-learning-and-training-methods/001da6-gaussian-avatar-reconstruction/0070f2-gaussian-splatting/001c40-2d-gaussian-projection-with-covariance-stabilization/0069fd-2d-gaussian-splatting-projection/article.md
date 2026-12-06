# 2D Gaussian Splatting Projection

Also called: 2DGS Ray Transform, Fully Fused Projection 2DGS

## Overview
Projects 3D Gaussians into 2D image space to compute screen-space means, radii, depths, and ray transform matrices required for accumulation in 2D Gaussian Splatting [S1, unofficial]. It differs from standard 3D Gaussian Splatting by explicitly computing the ray transform matrix $M$ for affine approximation of the projection, enabling efficient rasterization of elliptical splats [S1, unofficial].

## How it works
**Inputs:**
- `xyz`: 3D means, shape $(N, 3)$ [S1, unofficial].
- `quats`: 3D orientations (wxyz), shape $(N, 4)$ [S1, unofficial].
- `scales`: 3D scales, shape $(N, 3)$ [S1, unofficial].
- `viewmat`: $4 \times 4$ view matrix [S1, unofficial].
- `Ks`: $3 \times 3$ camera intrinsic matrix [S1, unofficial].
- `near_plane`, `far_plane`, `eps`: Parameters (see below) [S1, unofficial].

**Outputs:**
- `radii`: Integer radii for bounding boxes, shape $(N,)$ [S1, unofficial].
- `means2d`: 2D screen-space means, shape $(N, 2)$ [S1, unofficial].
- `depths`: Depth values, shape $(N,)$ [S1, unofficial].
- `M`: Ray transform matrices, shape $(N, 3, 3)$ [S1, unofficial].
- `normals`: Transformed normals, shape $(N, 3)$ [S1, unofficial].

**Parameters:**
- `near_plane`: Minimum valid depth, default $0.01$ [S1, unofficial].
- `far_plane`: Maximum valid depth, default $10^{10}$ [S1, unofficial].
- `eps`: Validity epsilon, default $10^{-6}$ [S1, unofficial].

**Steps:**
1. **Extract View Transform:** Extract rotation $R_{cw}$ and translation $t_{cw}$ from `viewmat` [S1, unofficial].
2. **Transform Means to Camera Space:** $\text{means}_c = R_{cw} \cdot \text{xyz}^\top + t_{cw}$, shape $(N, 3)$ [S1, unofficial].
3. **Compute RS Matrix:** Construct $RS_{wl}$ from `quats` and `scales` (rotation scaled by scale) [S1, unofficial]. Transform to camera-left frame: $RS_{cl} = R_{cw} \cdot RS_{wl}$, shape $(N, 3, 3)$ [S1, unofficial].
4. **Compute Normals and Visibility:** Extract normals as the third column of $RS_{cl}$ [S1, unofficial]. Compute $\cos = -\text{normals} \cdot \text{means}_c$ [S1, unofficial]. Set multiplier to $1$ if $\cos > 0$, else $-1$ [S1, unofficial]. Multiply normals by multiplier to ensure dual visibility [S1, unofficial].
5. **Construct Ray Transform Matrix $M$:** Construct $T_{cl}$ by concatenating the first two columns of $RS_{cl}$ and $\text{means}_c$ as the third column [S1, unofficial]. Transform by intrinsics: $T_{sl} = K_s \cdot T_{cl}$ [S1, unofficial]. Transpose $T_{sl}$ to get $M$, shape $(N, 3, 3)$ [S1, unofficial].
6. **Compute Depth and Validity:** Compute $d = \sum_{k=0}^{2} M_{:, 2, k}^2 \cdot w_k$ where $w = [1.0, 1.0, -1.0]$ [S1, unofficial]. Check validity: $|d| > \text{eps}$ [S1, unofficial]. Compute $f = \text{test} / d$ if valid, else $0$ [S1, unofficial]. (Note: `test` is not defined in the sources [S1, unofficial].)
7. **Compute Screen Means and Extents:** $\text{means2d} = \sum M_{:, :2, :} \cdot M_{:, 2:3, :} \cdot f$ [S1, unofficial]. $\text{extents} = \sqrt{\text{means2d}^2 - \sum M_{:, :2, :} \cdot M_{:, :2, :} \cdot f}$ [S1, unofficial].
8. **Compute Radius:** $\text{radius} = \lceil 3.33 \cdot \text{extents} \rceil$ [S1, unofficial].
9. **Filtering:** Filter valid Gaussians by depth ($\text{near\_plane} < \text{depth} < \text{far\_plane}$) and screen bounds [S1, unofficial]. Set radius to $0$ if invalid [S1, unofficial]. Check if Gaussian bounding box is inside image dimensions; set radius to $0$ if outside [S1, unofficial]. Return radii, means2d, depths, M, normals [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def project_2d_gaussians(xyz, quats, scales, viewmat, Ks, near_plane=0.01, far_plane=1e10, eps=1e-6):
    N = xyz.shape[0]
    R_cw = viewmat[:3, :3]
    t_cw = viewmat[:3, 3]
    
    # 1-2. Transform means to camera space
    means_c = torch.matmul(xyz, R_cw.T) + t_cw  # (N, 3)
    
    # 3. Compute RS_wl and transform to camera-left frame
    RS_wl = quat_scale_to_matrix(quats, scales)  # (N, 3, 3)
    RS_cl = torch.matmul(RS_wl, R_cw.T)  # (N, 3, 3)
    
    # 4. Compute normals and visibility
    normals = RS_cl[:, :, 2]  # (N, 3)
    cos = -(normals * means_c).sum(dim=1)  # (N,)
    multiplier = torch.where(cos > 0, torch.ones_like(cos), -torch.ones_like(cos))  # (N,)
    normals = normals * multiplier[:, None]  # (N, 3)
    
    # 5. Construct T_cl and M
    T_cl = torch.cat([RS_cl[:, :, :2], means_c[:, :, None]], dim=2)  # (N, 3, 3)
    T_sl = torch.matmul(T_cl, Ks.T)  # (N, 3, 3)
    M = T_sl.transpose(1, 2)  # (N, 3, 3)
    
    # 6. Compute depth and validity
    weights = torch.tensor([1.0, 1.0, -1.0], device=M.device)  # (3,)
    d = (M[:, 2, :] ** 2 * weights).sum(dim=1)  # (N,)
    valid = torch.abs(d) > eps  # (N,)
    # test is not defined in the sources [S1, unofficial]
    test = M[:, 2, 2]  # [G] Standard depth scaling factor in ray transform
    f = torch.where(valid, test / d, torch.zeros_like(d))  # (N,)
    
    # 7. Compute screen means and extents
    means2d = (M[:, :2, :] * M[:, 2:3, :] * f[:, None, None]).sum(dim=2)  # (N, 2)
    extents = torch.sqrt(means2d**2 - (M[:, :2, :] * M[:, :2, :] * f[:, None, None]).sum(dim=2))  # (N, 2)
    
    # 8. Compute radius
    radius = torch.ceil(3.33 * extents).int()  # (N,)
    
    # 9. Filtering
    depth = means_c[:, 2]  # (N,)
    depth_valid = (depth > near_plane) & (depth < far_plane)  # (N,)
    # Screen bounds check requires image dimensions, not provided in sources [S1, unofficial]
    screen_valid = torch.ones(N, dtype=torch.bool, device=M.device)
    is_valid = valid & depth_valid & screen_valid
    radius = torch.where(is_valid, radius, torch.zeros_like(radius))
    
    return radius, means2d, depth, M, normals

def quat_scale_to_matrix(quats, scales):
    quats = quats / torch.norm(quats, dim=1, keepdim=True)
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    R = torch.stack([
        1 - 2 * (y**2 + z**2), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x**2 + z**2), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x**2 + y**2)
    ], dim=1).reshape(-1, 3, 3)
    scales = scales.unsqueeze(1)  # (N, 1, 3)
    return R * scales  # (N, 3, 3)
```

**Edge Cases and Pitfalls:**
- **Precision:** The validity check uses `eps` to avoid division by zero. If `d` is close to zero, the Gaussian is considered invalid [S1, unofficial].
- **Boundaries:** Gaussians outside the near/far planes or screen bounds are filtered out by setting their radius to $0$ [S1, unofficial].
- **Undefined Variables:** The source notes leave `test` undefined in the validity step [S1, unofficial]. Implementers must supply the correct numerator term for $f$ based on their specific ray transform implementation [G].

## Subtopics

### Frequency Violation Metric
A per-Gaussian metric $\eta$ that compares the size of projected scene Gaussians to the local texture wavelength to determine if a Gaussian is under-resolved [S2]. Associate each scene Gaussian with a structure tensor by uniformly sampling $S$ within the Gaussian's image-space footprint and averaging the samples to obtain a representative tensor [S2]. Compute the violation metric for each axis $k$: $\eta_k = \frac{\|\mathbf{v}_k\|_2}{\Lambda_{\min}}$, where $\mathbf{v}_k$ are the projected principal axis vectors [S2]. If $\eta > 1$, the Gaussian's projected extent exceeds the local texture wavelength, indicating under-resolution and potential reconstruction error [S2]. An alternative projection-based metric $\eta_k^{(\text{proj})} = \sqrt{S_{xx}u_k^2 + 2S_{xy}u_kv_k + S_{yy}v_k^2}$ yields lower-quality results [S2].

### [Adaptive Bounding Box Computation](1206-adaptive-bounding-box-computation.md)
Computes bounding boxes for Gaussians to optimize rasterization. Choose when memory bandwidth is a bottleneck.

### [Render Means](2070-render-means.md)
Computes final screen-space means for rendering. Choose when integrating with the rasterizer.

### [Optimal Gaussian Splatting Projection](3311-optimal-gaussian-splatting-projection.md)
Optimizes projection for accuracy. Choose when high-fidelity rendering is critical.

### [Projection Jacobian Computation](4272-projection-jacobian-computation.md)
Computes gradients for backpropagation. Choose when training differentiable models.

### [Per-Primitive Texture Mapping for Gaussian Splatting](8622-per-primitive-texture-mapping-for-gaussian-splatting.md)
Maps textures to Gaussians. Choose when using textured Gaussians.

### [3D Ellipsoid Projection](15723-3d-ellipsoid-projection.md)
Projects 3D ellipsoids. Choose when using 3D ellipsoids instead of Gaussians.

### [Rotationally Invariant Gaussian Splatting](18868-rotationally-invariant-gaussian-splatting.md)
Ensures rotational invariance. Choose when orientation stability is important.

### [Covariance Stabilization and Correction](19062-covariance-stabilization-and-correction.md)
Stabilizes covariance matrices. Choose when numerical stability is a concern.

### [Candidate-Driven Projection and Gradient Storage](20076-candidate-driven-projection-and-gradient-storage.md)
Optimizes gradient storage. Choose when memory efficiency is critical.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Efficient projection with explicit ray transform matrix [S1, unofficial].
- **Limitations:** Ambiguities in source notes may require implementation adjustments [S1, unofficial].
- **When to Use:** When using 2D Gaussian Splatting for rendering [S1, unofficial].
- **When Not to Use:** When using 3D Gaussian Splatting or other rendering methods [S1, unofficial].

## Background
Originated in the GS-Scale project by SNU-ARC [S1, unofficial]. Used in 2D Gaussian Splatting for efficient rendering [S1, unofficial].

## Sources
[S1] SNU-ARC/GS-Scale, https://github.com/SNU-ARC/GS-Scale, fetched 2026-10-27 (unofficial)
[S2] Faster 3D Gaussian Splatting Convergence via Structure-Aware Densification, https://doi.org/10.1145/3799902.3811212, fetched 2026-10-30
