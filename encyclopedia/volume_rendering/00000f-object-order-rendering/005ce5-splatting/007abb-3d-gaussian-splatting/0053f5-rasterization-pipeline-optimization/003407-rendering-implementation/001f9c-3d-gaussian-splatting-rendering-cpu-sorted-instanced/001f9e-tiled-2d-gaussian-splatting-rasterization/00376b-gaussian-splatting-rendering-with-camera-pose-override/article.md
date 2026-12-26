# Gaussian Splatting Rendering with Camera Pose Override

Also called: render function with rel_w2c transform

## Overview
This method modifies the standard 3D Gaussian Splatting rasterization pipeline to allow the camera pose to be overridden by an external tensor during rendering, rather than using the stored viewpoint parameters [G]. It solves the problem of rendering a pre-trained Gaussian model from arbitrary or dynamically computed camera positions without retraining the model [G]. It sets apart from standard rendering by injecting a custom relative world-to-camera transformation and quaternion rotation into the projection and covariance computation steps, enabling differentiable rendering with respect to the camera pose [G].

## How it works
**Inputs:**
- `pc`: The Gaussian Point Cloud object containing 3D means, rotations, scales, opacities, and spherical harmonics coefficients [G].
- `camera_pose`: A tensor representing the override camera pose [G].
- `viewpoint_camera`: The original viewpoint object containing intrinsic parameters and resolution [G].
- `pipe`: A pipeline configuration object with boolean flags `compute_cov3D_python` and `convert_SHs_python` [G].
- `override_color`: An optional tensor to replace SH-based color computation [G].

**Outputs:**
- `render_image`: The rendered RGB image.
- `viewspace_points`: Screen-space points with gradient tracking enabled.
- `visibility_filter`: A boolean mask indicating which Gaussians have non-zero radii.
- `radii`: The screen-space radii of the Gaussians.

**Data Structures:**
- `screenspace_points`: A tensor of shape matching `pc.get_xyz`, initialized to zeros, with `requires_grad=True` and `retain_grad()` called to allow backpropagation to 2D means [G].
- `gaussians_xyz_trans`: Transformed 3D means in the camera frame.
- `gaussians_rot_trans`: Transformed rotations in the camera frame.

**Steps:**
1. Initialize a zero tensor for screen-space points with gradient tracking enabled to allow backpropagation to 2D means [G].
2. Compute half-field-of-view tangents for the rasterizer settings [G].
3. Set the world-to-camera matrix to identity and compute the projection matrix by multiplying identity with the viewpoint's projection matrix [G].
4. Transform Gaussian 3D means and rotations to the camera frame using the provided `camera_pose` tensor [G].
5. Determine covariance representation: if `pipe.compute_cov3D_python` is true, compute `cov3D_precomp` from the point cloud covariance function; otherwise, pass scales and rotations separately to the rasterizer [G].
6. Determine color representation: if `override_color` is None and `pipe.convert_SHs_python` is true, convert SHs to RGB in Python and clamp to [0, 1]; otherwise, pass SHs directly to the rasterizer or use `override_color` [G].
7. Rasterize visible Gaussians using the rasterization kernel with the prepared attributes, returning `rendered_image` and `radii` [G].
8. Return render result, viewspace points, visibility filter, and radii [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import torch
import torch.nn.functional as F

def get_camera_from_tensor(pose_tensor):
    # Extracts a 4x4 world-to-camera matrix from the pose tensor.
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

# Sources do not provide the rasterization kernel implementation; see [Parent](2061-tiled-2d-gaussian-splatting-rasterization.md).
def GaussianRasterizer(*args, **kwargs):
    pass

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
- `camera_pose`: The override pose tensor [G].
- `pipe.compute_cov3D_python`: Boolean. If true, covariance is computed in Python; otherwise, on GPU [G].
- `pipe.convert_SHs_python`: Boolean. If true, SH to RGB conversion is done in Python; otherwise, on GPU [G].

**Edge Cases and Pitfalls:**
- **Gradient Flow:** `screenspace_points` must have `requires_grad=True` and `retain_grad()` called to ensure gradients can flow back to the 2D means during backpropagation [G].
- **Rotation Convention:** `quadmultiply` must handle the specific quaternion convention used by the Gaussian storage and the `camera_pose` tensor [G].
- **Direction Vectors:** When computing SH colors in Python, the direction vectors must be normalized and computed in the correct coordinate system [G].

## Subtopics

### 3D Mask Representation (3D-GS)
This variant integrates a mask confidence score $m_{gi}$ as a new attribute for each 3D Gaussian $g_i$, initialized to zero [S2]. The Gaussian is wholly assigned to either the segmentation target or the background [S2]. The mask rendering process uses the differentiable rasterization algorithm:
$$ M(\mathbf{r}) = \sum_{i=1}^{|G_r|} \omega_{gi} m_{gi} $$
where $\omega_{gi}$ is the weight of the Gaussian and $m_{gi}$ is its mask confidence score [S2]. This approach is more memory-efficient than using voxel grids (10 million Gaussians vs 32.77 million entries for a $320^3$ grid) and has lower computation as no additional querying is needed [S2].

## Operating characteristics
- **Time Complexity:** Dominated by the rasterization step, which is $O(N)$ for $N$ Gaussians, but depends on the number of visible Gaussians per tile [G]. The overhead of transforming means and rotations is $O(N)$ [G].
- **Memory Complexity:** $O(N)$ for storing Gaussian attributes [G]. The mask representation adds $O(N)$ memory for the mask confidence score [S2].
- **Strengths:** Allows rendering from arbitrary camera poses without retraining [G]. The mask representation is memory-efficient and computationally lightweight compared to grid-based methods [S2].
- **Limitations:** Requires careful handling of coordinate transformations and quaternion rotations [G]. The Python-based SH and covariance computations may be slower than GPU-based equivalents [G].

## Background
This method extends standard Gaussian Splatting rendering pipelines to support external camera pose injection [G]. The concept of integrating mask attributes into 3D Gaussians for segmentation is described in "Segment Anything in 3D with Radiance Fields" [S2].

## Sources
[S1] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S2] Segment Anything in 3D with Radiance Fields, https://doi.org/10.1007/s11263-025-02421-7, fetched 2026-10-26
