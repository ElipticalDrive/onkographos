# Normal Consistency Regularization


## Overview
Normal Consistency Regularization is a geometric constraint used in 3D Gaussian Splatting to ensure that the oriented 2D Gaussian surface elements (splats) align with the underlying scene geometry [S1]. It solves the problem of misaligned splats in geometrically accurate radiance fields by penalizing the angular difference between the splat's normal and the estimated surface normal derived from depth map gradients [S1]. Unlike sibling methods that may focus solely on depth consistency or differentiable rasterization outputs, this method explicitly enforces local surface alignment during optimization [S1].

## How it works
The method operates by comparing the normal of each contributing Gaussian splat against a target surface normal estimated from the rendered depth map [S1].

**Inputs and Outputs:**
- **Inputs:**
  - Set of 3D Gaussians $\{G_i\}$, each with position $\mathbf{p}_i$, rotation quaternion $q_i$, scale $\mathbf{s}_i$, opacity $\alpha_i$, and view-dependent color [G].
  - Camera parameters (extrinsics $\mathbf{R}_{cam}, \mathbf{t}_{cam}$) [G].
  - Rendered depth map $D(x,y)$ and opacity map $\alpha(x,y)$ [S1].
- **Outputs:**
  - Regularization loss $\mathcal{L}_n$ [S1].

**Data Structures:**
- **Gaussian Attributes:** Stored in arrays/tensors [G]. Quaternions $q_i=(w,x,y,z)$, scales $\mathbf{s}_i=(s_1, s_2, s_3)$, positions $\mathbf{p}_i$ [G].
- **Depth Map:** 2D array $D$ of shape $(H, W)$ [G].
- **Surface Normal Map:** 2D array $\mathbf{N}$ of shape $(H, W, 3)$, computed from $D$ [G].

**Step-by-Step Method:**

1.  **Estimate Surface Normal from Depth:**
    Compute the surface normal $\mathbf{N}(x,y)$ at each pixel $(x,y)$ using finite differences on the depth map $D$ [S1]. The normal is the cross product of the partial derivatives of the 3D point position $\mathbf{p}_s$ reconstructed from depth:
    $$
    \mathbf{N}(x, y) = \frac{\nabla_x \mathbf{p}_s \times \nabla_y \mathbf{p}_s}{\|\nabla_x \mathbf{p}_s \times \nabla_y \mathbf{p}_s\|}
    $$
    where $\mathbf{p}_s$ is the 3D point corresponding to pixel $(x,y)$ at the estimated depth [S1].

2.  **Identify Median Intersection Point:**
    For each ray (pixel), identify the median point of intersection $p_m$ along the ray where the accumulated opacity reaches 0.5 [S1]. This point represents the effective surface location for the ray [G].

3.  **Extract Splat Normal:**
    For each Gaussian $i$ contributing to the pixel, extract its geometric normal $\hat{\boldsymbol{n}}_i$ [S1]. As defined in the parent article [Depth and Normal Estimation](24526-depth-and-normal-estimation.md), the normal corresponds to the column of the rotation matrix $\mathbf{R}_i$ associated with the minimum scaling coefficient:
    $$
    \hat{\boldsymbol{n}}_i = \mathbf{R}_i \cdot \text{OneHot}(\arg\min(s_1, s_2, s_3))
    $$
    Transform this normal into camera space:
    $$
    \boldsymbol{n}_i^{cam} = \mathbf{R}_{cam} \hat{\boldsymbol{n}}_i
    $$
    Orient the normal towards the camera [S1].

4.  **Compute Alignment Loss:**
    Calculate the loss for each splat $i$ intersecting the pixel [S1]. The loss is based on the dot product between the splat normal $\mathbf{n}_i$ (oriented towards the camera) and the estimated surface normal $\mathbf{N}$ at the median intersection point [S1]:
    $$
    \mathcal{L}_n = \sum_i \omega_i (1 - \mathbf{n}_i^T \mathbf{N})
    $$
    where $\omega_i$ denotes the blending weight of the intersection point, $\mathbf{n}_i$ is the splat normal, and $\mathbf{N}$ is the surface normal estimated from the depth map gradient [S1].

**Parameters:**
- **Blending Weights $\omega_i$:** Denotes the blending weight of the intersection point [S1].
- **Finite Difference Step:** Not given in the sources [S1]. Typical values are 1 pixel [G].

**Edge Cases and Pitfalls:**
- **Depth Discontinuities:** Finite difference gradients can be noisy at depth edges [G].
- **Transparent Regions:** In regions with low accumulated opacity, the median intersection point may be ill-defined or far from the actual surface [S1].
- **Normal Ambiguity:** If the splat normal is nearly perpendicular to the surface normal, the dot product is near zero, leading to high loss [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def normal_consistency_regularization(gaussians, camera_extrinsics, depth_map, opacity_map, image_h, image_w, intrinsics=None):
    """
    Computes the Normal Consistency Regularization loss.
    """
    eps = 1e-6
    loss = 0.0
    n_gaussians = len(gaussians)
    
    # Precompute camera rotation matrix
    R_cam = camera_extrinsics[:3, :3]
    
    # Precompute splat normals in camera space
    splat_normals_cam = np.zeros((n_gaussians, 3))
    for i, g in enumerate(gaussians):
        w, x, y, z = g['quat']
        R = np.array([
            [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
        ])
        s = g['scale']
        min_idx = int(np.argmin(s))
        n_world = R[:, min_idx]
        n_cam = R_cam @ n_world
        # Orient normal towards camera (view direction is (0,0,1) in camera space)
        if np.dot(n_cam, np.array([0.0, 0.0, 1.0])) < 0:
            n_cam = -n_cam
        splat_normals_cam[i] = n_cam
        
    # Estimate surface normals from depth map using finite differences
    if intrinsics is not None:
        fx, fy, cx, cy = intrinsics
        ys, xs = np.meshgrid(np.arange(image_h), np.arange(image_w), indexing='ij')
        Z = depth_map
        X = (xs - cx) * Z / fx
        Y = (ys - cy) * Z / fy
        P_s = np.stack([X, Y, Z], axis=-1)
        dPdx = np.gradient(P_s, axis=1)
        dPdy = np.gradient(P_s, axis=0)
        N_map = np.cross(dPdy, dPdx)
        N_norm = np.linalg.norm(N_map, axis=-1, keepdims=True) + eps
        surface_normals = N_map / N_norm
    else:
        dy, dx = np.gradient(depth_map)
        surface_normals = np.zeros((image_h, image_w, 3))
        surface_normals[:, :, 0] = -dx
        surface_normals[:, :, 1] = -dy
        surface_normals[:, :, 2] = 1.0
        N_norm = np.linalg.norm(surface_normals, axis=-1, keepdims=True) + eps
        surface_normals /= N_norm

    # Not given in the sources: rasterizer populates this structure with per-pixel splat indices and blending weights
    pixel_splats = {} 
    
    for y in range(image_h):
        for x in range(image_w):
            if opacity_map[y, x] < eps:
                continue
                
            # Not given in the sources: rasterizer tracks accumulated opacity to find the median depth
            median_depth = 0.0 
            
            N = surface_normals[y, x]
            
            for idx, weight in pixel_splats.get((y, x), []):
                n_i = splat_normals_cam[idx]
                dot_product = np.dot(n_i, N)
                dot_product = np.clip(dot_product, -1.0, 1.0)
                loss += weight * (1.0 - dot_product)
                
    return loss
```

## Subtopics

### Normal Alignment via Quaternion Correction
A post-optimization constraint that rotates Gaussian orientations to align with surface normals by applying a small delta quaternion derived from the cross product of the splat's thin axis and the target normal [S2, unofficial]. It differs from the main method by applying a direct geometric correction to the quaternion rather than a loss term during gradient descent [S2, unofficial].
- **Step:**
  1. Check if `normal_lambda > 0` and `len(splat_normals_cur) == splats['quats'].shape[0]` [S2, unofficial].
  2. Convert quaternions to rotation matrices: `R_cur = _quat_to_rotmat(splats['quats'].data)` [S2, unofficial].
  3. Find the thin axis (axis with minimum scale): `thin_idx = exp_s.argmin(dim=-1)`, where `exp_s = torch.exp(splats['scales'].data)` [S2, unofficial].
  4. Extract thin axis direction in world space: `thin_axis = R_cur[torch.arange(len(R_cur), device=device), :, thin_idx]` [S2, unofficial].
  5. Compute alignment error: `alignment = (thin_axis * splat_normals_cur).sum(dim=-1).abs()` [S2, unofficial].
  6. Compute cross product for rotation axis: `cross = torch.cross(thin_axis, splat_normals_cur, dim=-1)` [S2, unofficial]. Normalize cross with clamp min `1e-8` [S2, unofficial].
  7. Compute rotation angle: `angle = (1.0 - alignment) * normal_lambda` [S2, unofficial].
  8. Construct delta quaternion `dq = [cos(angle/2), sin(angle/2)*cross]` [S2, unofficial].
  9. Multiply delta quaternion by current quaternion: `q_new = dq * q_old` using standard quaternion multiplication formula, then normalize [S2, unofficial].
- **Parameter:** `normal_lambda`: Slider controlling correction strength. `1.0` means full correction [S2, unofficial].

## Operating characteristics
- **Time Complexity:** The loss computation is $O(N \cdot K)$, where $N$ is the number of pixels and $K$ is the average number of contributing splats per pixel [G]. The depth gradient computation is $O(H \cdot W)$ [G].
- **Memory Complexity:** Requires storing the depth map, surface normal map, and intermediate rasterization buffers. $O(H \cdot W)$ for maps and $O(N \cdot K)$ for contributing splats [G].
- **Measured Performance:** Not given in the sources [G].
- **Scaling:** Scales linearly with the number of Gaussians and image resolution [G].
- **Strengths:** Improves geometric accuracy by enforcing surface alignment. Simple to implement as a loss term [G].
- **Limitations:** Relies on accurate depth estimation. Can be noisy in textureless or transparent regions [G].
- **When to use:** When geometric fidelity is critical and depth estimates are reliable [G].
- **When not to use:** In scenes with significant transparency or where depth estimation is poor [G].

## Background
Originated in the context of 2D Gaussian Splatting for Geometrically Accurate Radiance Fields [S1]. The method addresses the limitation of standard 3D Gaussian Splatting, which optimizes for photometric accuracy but may result in misaligned surface elements [S1]. The concept of using depth gradients to estimate surface normals and align splats was introduced to improve the geometric consistency of the rendered scene [S1].

## Sources
[S1] 2D Gaussian Splatting for Geometrically Accurate Radiance Fields, https://doi.org/10.1145/3641519.3657428, fetched 2026-10-27
[S2] SpaceCollectors/dust3r-3dgs, https://github.com/SpaceCollectors/dust3r-3dgs, fetched 2026-10-27 (unofficial)
