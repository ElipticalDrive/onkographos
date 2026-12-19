# Gaussian Splatting Rendering with Camera Pose Override

Also called: render function with rel_w2c transform

## Overview
This method modifies the standard 3D Gaussian Splatting rasterization pipeline to allow the camera pose to be overridden by an external tensor during rendering, rather than using the stored viewpoint parameters [S1, unofficial]. It solves the problem of rendering a pre-trained Gaussian model from arbitrary or dynamically computed camera positions (e.g., from a SLAM system or a differentiable reconstruction loop) without retraining the model [G]. It sets apart from standard rendering by injecting a custom relative world-to-camera transformation (`rel_w2c`) and quaternion rotation into the projection and covariance computation steps, enabling differentiable rendering with respect to the camera pose [S1, unofficial].

## How it works
**Inputs:**
- `pc`: The Gaussian Point Cloud object containing 3D means (`xyz`), rotations (quaternions), scales, opacities, and spherical harmonics (SH) coefficients [S1, unofficial].
- `camera_pose`: A tensor representing the override camera pose, used to construct the relative world-to-camera matrix [S1, unofficial].
- `viewpoint_camera`: The original viewpoint object containing intrinsic parameters (FoVx, FoVy, projection matrix) and resolution [S1, unofficial].
- `pipe`: A pipeline configuration object with boolean flags `compute_cov3D_python` and `convert_SHs_python` [S1, unofficial].
- `override_color`: An optional tensor to replace SH-based color computation [S1, unofficial].

**Outputs:**
- `render_image`: The rendered RGB image.
- `viewspace_points`: Screen-space points with gradient tracking enabled.
- `visibility_filter`: A boolean mask indicating which Gaussians have non-zero radii (are visible).
- `radii`: The screen-space radii of the Gaussians.

**Data Structures:**
- `screenspace_points`: A tensor of shape matching `pc.get_xyz`, initialized to zeros, with `requires_grad=True` and `retain_grad()` called to allow backpropagation to 2D means [S1, unofficial].
- `gaussians_xyz_trans`: Transformed 3D means in the camera frame.
- `gaussians_rot_trans`: Transformed rotations (quaternions) in the camera frame.

**Steps:**

1. Initialize a zero tensor for screen-space points with gradient tracking enabled to allow backpropagation to 2D means: `screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device='cuda') + 0`; call `screenspace_points.retain_grad()` [S1, unofficial].
2. Compute half-field-of-view tangents for the rasterizer settings: `tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)`; `tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)` [S1, unofficial].
3. Set the world-to-camera matrix (`w2c`) to identity and compute the projection matrix by multiplying identity with the viewpoint's projection matrix: `w2c = torch.eye(4).cuda()`; `projmatrix = (w2c.unsqueeze(0).bmm(viewpoint_camera.projection_matrix.unsqueeze(0))).squeeze(0)`; `camera_pos = w2c.inverse()[3, :3]` [S1, unofficial].
4. Transform Gaussian 3D means and rotations to the camera frame using the provided `camera_pose` tensor: `rel_w2c = get_camera_from_tensor(camera_pose)`; `gaussians_xyz_trans = (rel_w2c @ xyz_homo.T).T[:, :3]`; `gaussians_rot_trans = quadmultiply(camera_pose[:4], gaussians_rot)` [S1, unofficial].
5. Determine covariance representation: if `pipe.compute_cov3D_python` is true, compute `cov3D_precomp` from `pc.get_covariance(scaling_modifier)`; otherwise, pass scales and rotations (`gaussians_rot_trans`) separately to the rasterizer [S1, unofficial].
6. Determine color representation: if `override_color` is None and `pipe.convert_SHs_python` is true, convert SHs to RGB in Python using `eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)` and clamp to [0, 1]; otherwise, pass SHs directly to rasterizer or use `override_color` [S1, unofficial].
7. Rasterize visible Gaussians using `GaussianRasterizer` with `means3D`, `means2D`, `shs`/`colors_precomp`, `opacities`, `scales`/`rotations`/`cov3D_precomp`, returning `rendered_image` and `radii` [S1, unofficial].
8. Return render result, viewspace points, visibility filter (`radii > 0`), and radii [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn.functional as F

def get_camera_from_tensor(pose_tensor):
    # Extracts a 4x4 world-to-camera matrix from the pose tensor.
    # If pose_tensor is already 4x4, returns it directly.
    # Otherwise, constructs it from quaternion (w,x,y,z) and translation.
    if pose_tensor.shape == (4, 4):
        return pose_tensor.clone()
    q = pose_tensor[:4]
    t = pose_tensor[4:7]
    w, x, y, z = q[0], q[1], q[2], q[3]
    R = torch.tensor([
        [1-2*(y*y+z*z), 2*(x*y-w*z),     2*(x*z+w*y)],
        [2*(x*y+w*z),   1-2*(x*x+z*z),   2*(y*z-w*x)],
        [2*(x*z-w*y),   2*(y*z+w*x),     1-2*(x*x+y*y)]
    ], device=q.device)
    w2c = torch.eye(4, device=q.device)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ t
    return w2c

def quadmultiply(q1, q2):
    # Rotates quaternion q2 by quaternion q1. Returns q1 * q2.
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return torch.tensor([w, x, y, z], device=q1.device)

def eval_sh(degree, shs, dirs):
    # Evaluates spherical harmonics of given degree at directions dirs.
    if degree == 0:
        return shs[:, 0, :]
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    f1 = 0.282095 * x
    f2 = 0.282095 * y
    f3 = 0.282095 * z
    return shs[:, 0:1, :] + shs[:, 1:4, :] * torch.stack([f1, f2, f3], dim=1)

def GaussianRasterizer(means3D, means2D, shs, colors_precomp, opacities, 
                       scales, rotations, cov3D_precomp, tanfovx, tanfovy, projmatrix):
    # Invokes the tiled 2D Gaussian rasterization kernel from [Parent](2061-tiled-2d-gaussian-splatting-rasterization.md).
    # Returns rendered_image and radii. Stub provided for syntactic validity.
    return torch.zeros(3, 512, 512, device=means3D.device), torch.zeros(means3D.shape[0], device=means3D.device)

def render_with_camera_pose_override(pc, camera_pose, viewpoint_camera, pipe, override_color=None):
    # 1. Initialize screen-space points for gradient tracking
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device='cuda') + 0
    screenspace_points.retain_grad()

    # 2. Compute FOV tangents
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # 3. Construct projection matrix (standard setup)
    w2c = torch.eye(4, device='cuda')
    projmatrix = (w2c.unsqueeze(0).bmm(viewpoint_camera.projection_matrix.unsqueeze(0))).squeeze(0)
    camera_pos = w2c.inverse()[3, :3]

    # 4. Transform Gaussian means and rotations using override pose
    rel_w2c = get_camera_from_tensor(camera_pose)
    xyz_homo = torch.cat([pc.get_xyz, torch.ones(pc.get_xyz.shape[0], 1, device='cuda')], dim=1)
    gaussians_xyz_trans = (rel_w2c @ xyz_homo.T).T[:, :3]
    gaussians_rot_trans = quadmultiply(camera_pose[:4], pc.get_rotations())

    # 5. Determine covariance representation
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier=1.0)
    else:
        cov3D_precomp = None

    # 6. Determine color representation
    if override_color is None and pipe.convert_SHs_python:
        dir_pp_normalized = F.normalize(gaussians_xyz_trans, dim=1)
        shs_view = pc.get_SHs()
        sh_degree = pc.active_sh_degree
        colors_precomp = eval_sh(sh_degree, shs_view, dir_pp_normalized)
        colors_precomp = torch.clamp(colors_precomp, 0.0, 1.0)
    else:
        colors_precomp = override_color if override_color is not None else pc.get_SHs()

    # 7. Rasterize
    rendered_image, radii = GaussianRasterizer(
        means3D=gaussians_xyz_trans,
        means2D=screenspace_points,
        shs=colors_precomp if not pipe.convert_SHs_python else None,
        colors_precomp=colors_precomp if pipe.convert_SHs_python else None,
        opacities=pc.get_opacities(),
        scales=pc.get_scales() if not pipe.compute_cov3D_python else None,
        rotations=gaussians_rot_trans if not pipe.compute_cov3D_python else None,
        cov3D_precomp=cov3D_precomp if pipe.compute_cov3D_python else None,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        projmatrix=projmatrix
    )

    # 8. Return results
    visibility_filter = radii > 0
    return rendered_image, screenspace_points, visibility_filter, radii
```

**Parameters:**
- `camera_pose`: The override pose tensor [S1, unofficial].
- `pipe.compute_cov3D_python`: Boolean. If true, covariance is computed in Python; otherwise, on GPU [S1, unofficial].
- `pipe.convert_SHs_python`: Boolean. If true, SH to RGB conversion is done in Python; otherwise, on GPU [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Gradient Flow:** `screenspace_points` must have `requires_grad=True` and `retain_grad()` called to ensure gradients can flow back to the 2D means during backpropagation [S1, unofficial].
- **Rotation Convention:** `quadmultiply` must handle the specific quaternion convention (wxyz vs xyzw) used by the Gaussian storage and the `camera_pose` tensor [G].
- **Direction Vectors:** When computing SH colors in Python, the direction vectors must be normalized and computed in the correct coordinate system (camera space) [S1, unofficial].

## Subtopics

### 3D Mask Representation (3D-GS)
This variant integrates a mask confidence score $m_{gi}$ as a new attribute for each 3D Gaussian $g_i$, initialized to zero [S2]. The Gaussian is wholly assigned to either the segmentation target or the background [S2]. The mask rendering process uses the differentiable rasterization algorithm:
$$ M(\mathbf{r}) = \sum_{i=1}^{|G_r|} \omega_{gi} m_{gi} $$
where $\omega_{gi}$ is the weight of the Gaussian and $m_{gi}$ is its mask confidence score [S2]. This approach is more memory-efficient than using voxel grids (10 million Gaussians vs 32.77 million entries for a $320^3$ grid) and has lower computation as no additional querying is needed [S2].

## Operating characteristics
- **Time Complexity:** Dominated by the rasterization step, which is $O(N)$ for $N$ Gaussians, but depends on the number of visible Gaussians per tile [G]. The overhead of transforming means and rotations is $O(N)$ [G].
- **Memory Complexity:** $O(N)$ for storing Gaussian attributes [G]. The mask representation adds $O(N)$ memory for the mask confidence score [S2].
- **Strengths:** Allows rendering from arbitrary camera poses without retraining [S1, unofficial]. The mask representation is memory-efficient and computationally lightweight compared to grid-based methods [S2].
- **Limitations:** Requires careful handling of coordinate transformations and quaternion rotations [G]. The Python-based SH and covariance computations (if enabled) may be slower than GPU-based equivalents [S1, unofficial].

## Background
This method is based on the implementation in NVlabs/InstantSplat, which provides a rendering function that overrides the camera pose [S1, unofficial]. The concept of integrating mask attributes into 3D Gaussians for segmentation is described in "Segment Anything in 3D with Radiance Fields" [S2].

## Sources
[S1] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S2] Segment Anything in 3D with Radiance Fields, https://doi.org/10.1007/s11263-025-02421-7, fetched 2026-10-26
