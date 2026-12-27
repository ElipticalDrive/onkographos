# DOF Gaussian Rendering Interface

## Overview
The method serves as the entry point for rendering a scene with Depth-of-Field Gaussian Splatting, accepting camera, model, pipeline, and optical parameters [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A list of `cameras` (containing rotation `R`, translation `T`, and focal length), a Gaussian model object (with `get_xyz`, `get_scaling`, `opacity`, `covariance_activation`), and a `pipeline` configuration [S1, unofficial].
*   **Parameters:** `focal_distance` (default `None`), `K_apert` (default `None`), `kernel_size` (default `0.1`), `band_limit` (default `False`), `subpixel_offset` (default `None`), and `scaling_modifier` (default `1.0`) [S1, unofficial].
*   **Outputs:** A rendered 2D image and associated buffers [S1, unofficial].

**Data Structures:**
*   `cameras`: List of objects. Each has `R` (3×3 rotation matrix, stored transposed due to 'glm' in CUDA code) and `T` (3×1 translation vector) [S1, unofficial].
*   `model`: Object containing `get_xyz`, `get_scaling`, `opacity`, `covariance_activation`, and internal rotation/scale tensors [S1, unofficial].

**Steps:**
1.  **Initialize 3D filter:** Call `compute_3D_filter(cameras)` to determine valid points and distances [S1, unofficial].
    *   Initialize `distance` tensor of shape `(N)` with value `100000.0` [S1, unofficial].
    *   Initialize `valid_points` boolean tensor of shape `(N)` to `False` [S1, unofficial].
    *   Iterate through each `camera` in `cameras` [S1, unofficial].
    *   Extract `R` and `T` from `camera` [S1, unofficial].
    *   Transform points to camera space (implementation detail: `R` is stored transposed) [S1, unofficial].
2.  **Compute covariance:** Call `get_covariance(scaling_modifier)` [S1, unofficial].
    *   This calls `model.covariance_activation(model.get_scaling, scaling_modifier, model._rotation)` [S1, unofficial].
3.  **Apply opacity adjustment:** Compute coefficient as $\text{coef} = \sqrt{\det_1 / \det_2}$ and update opacity via $\text{opacity} \leftarrow \text{opacity} \times \text{coef}[\dots, \text{None}]$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_dof(cameras, model, pipeline, focal_distance=None, K_apert=None, kernel_size=0.1, band_limit=False, subpixel_offset=None, scaling_modifier=1.0):
    # 1. Compute 3D filter and valid points
    xyz = model.get_xyz()
    N = len(xyz)
    distance = [100000.0] * N
    valid_points = [False] * N
    focal_length = 0.0
    for camera in cameras:
        R = camera.R
        T = camera.T
        # Transform xyz to camera space: xyz_cam = (xyz - T) @ R
        # Update distance and valid_points based on depth [G]
    # 2. Compute covariance
    covariances = model.covariance_activation(model.get_scaling(), scaling_modifier, model._rotation)
    # 3. Apply opacity adjustment
    opacity = model.opacity
    det1 = 1.0
    det2 = 1.0
    coef = sqrt(det1 / det2)
    opacity = opacity * coef  # Broadcasting applied per element [G]
    # 4. Handle optional parameters
    if band_limit:
        # Apply frequency-domain low-pass filter to prevent aliasing [G]
    if subpixel_offset is not None:
        xyz = xyz + subpixel_offset
    # 5. Rasterize to image using underlying tiled 2D splatting
    # Project covariances, compute 2D alpha, accumulate color/depth to image buffer [G]
    return zeros((pipeline.image_height, pipeline.image_width, 3))
```

## Subtopics

### [DOF Gaussian Rasterization](21471-dof-gaussian-rasterization.md)
DOF Gaussian Rasterization is a differentiable rasterization method for 3D Gaussians that supports adjustable depth-of-field, enabling refocusing, defocus rendering, and blur removal by incorporating circle-of-confusion (CoC) alpha and depth-dependent scaling. It builds on [DOF Gaussian Rendering Interface](21453-dof-gaussian-rendering-interface.md) and extends standard 3D Gaussian Splatting by decoupling the rendered focus plane from the camera's optical center, allowing focal distance to be varied post-training.

## Operating characteristics
Not given in the sources.

## Background
The method originates from an unofficial implementation of Depth-of-Field Gaussian Splatting [S1, unofficial].

## Sources
[S1] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
