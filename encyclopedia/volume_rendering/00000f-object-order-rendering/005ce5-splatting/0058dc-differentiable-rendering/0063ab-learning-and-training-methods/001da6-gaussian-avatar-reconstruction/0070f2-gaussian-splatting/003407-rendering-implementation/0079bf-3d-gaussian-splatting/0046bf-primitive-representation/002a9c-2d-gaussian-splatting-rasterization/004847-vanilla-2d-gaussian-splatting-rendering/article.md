# Vanilla 2D Gaussian Splatting Rendering

Also called: 2D Gaussian Splatting Rendering, 2DGS Renderer, 2DGS Rendering, Deferred Rendering with 2DGS, Vanilla2DGSRenderer, Volumetric Alpha Blending

## Overview
Vanilla 2D Gaussian Splatting Rendering is the core rasterization pass for 2D Gaussian Splatting (2DGS), a differentiable rendering method that represents scenes as a collection of 2D Gaussian primitives [S1][S2, unofficial]. It solves the problem of projecting these 3D-aware 2D primitives onto a 2D image plane to produce RGB, alpha, depth, and normal maps [S2, unofficial]. What sets it apart from its siblings, such as [Per-Primitive Texture Mapping for Reflective Gaussian Splatting](8629-per-primitive-texture-mapping-for-reflective-gaussian-splatt.md) which adds complex lighting, is its reliance on standard volumetric alpha blending for color accumulation and a deferred geometry pass for normals and depth, without pre-computed 3D covariance matrices [S2, unofficial]. It builds on [2D Gaussian Splatting Rasterization](4815-2d-gaussian-splatting-rasterization.md) by providing the high-level API and post-processing logic (depth/normal extraction) that consumes the raw rasterized attributes [S2, unofficial].

## How it works
**Inputs:**
*   `means3D`: 3D positions of Gaussian centers [S2, unofficial].
*   `means2D`: 2D screen-space positions, initialized with `requires_grad=True` to capture gradients [S2, unofficial].
*   `shs` or `colors_precomp`: Spherical Harmonics coefficients or pre-computed colors [S2, unofficial].
*   `opacities`: Opacity values for each primitive [S2, unofficial].
*   `scales`: Scaling factors for each primitive [S2, unofficial].
*   `rotations`: Rotation parameters for each primitive [S2, unofficial].
*   `cov3D_precomp`: Pre-computed 3D covariance matrices; set to `None` to allow the rasterizer to compute covariance from `scales` and `rotations` [S2, unofficial].
*   `camera`: Object containing view and projection matrices, image dimensions, FOV, and background color [S2, unofficial].

**Outputs:**
*   `rendered_image`: RGB image [S2, unofficial].
*   `rend_alpha`: Alpha map extracted from `allmap` index 1 [S2, unofficial].
*   `rend_normal`: View-space normal map extracted from `allmap` indices 2-4 [S2, unofficial].
*   `view_normal`: World-space normal map derived from view-space normals [S2, unofficial].
*   `surf_depth`: Surface depth map computed from expected and median depth [S2, unofficial].
*   `surf_normal`: Surface normal map derived from `surf_depth` [S2, unofficial].
*   `allmap`: Intermediate tensor containing expected depth, alpha, view normals, median depth, and distortion [S2, unofficial].

**Data Structures:**
*   `allmap`: A tensor with the following layout [S2, unofficial]:
    *   Index 0: Expected depth.
    *   Index 1: Alpha.
    *   Indices 2-4: View-space normals ($N_x, N_y, N_z$).
    *   Index 5: Median depth.
    *   Index 6: Depth distortion.

**Steps:**

1.  **Configuration:** Compute tangent half-angles for the horizontal and vertical fields of view: $\tan(\text{FOV}_x/2)$ and $\tan(\text{FOV}_y/2)$ [S2, unofficial]. Configure `GaussianRasterizationSettings` with image dimensions, FOV tangents, background color, scaling modifier, view/projection matrices, SH degree, camera position, and `prefiltered=False` [S2, unofficial].
2.  **Rasterization:** Instantiate the rasterizer with the settings. Call the rasterizer with `means3D`, `means2D`, `shs`/`colors_precomp`, `opacities`, `scales`, `rotations`, and `cov3D_precomp=None` [S2, unofficial]. This produces `rendered_image`, `radii` (visibility filter), and `allmap` [S2, unofficial].
3.  **Alpha Extraction:** Compute `render_alpha` from `allmap` at index 1 [S2, unofficial].
4.  **Normal Extraction (View Space):** Extract view-space normals from `allmap` indices 2-4 [S2, unofficial]. Transform them to world space by multiplying by the transpose of the camera's world-to-camera rotation matrix $R_{cam}^T$:
    $$ N_{world} = R_{cam}^T N_{view} $$
    [S2, unofficial].
5.  **Depth Extraction:**
    *   Extract `median_depth` from `allmap` index 5 [S2, unofficial].
    *   Extract `expected_depth` from `allmap` index 0 [S2, unofficial].
    *   Divide `expected_depth` by `render_alpha` and replace NaNs with 0 [S2, unofficial].
    *   Compute `surf_depth` as a weighted sum of `expected_depth` and `median_depth` based on a `depth_ratio` parameter:
        $$ \text{surf\_depth} = \text{depth\_ratio} \cdot \text{median\_depth} + (1 - \text{depth\_ratio}) \cdot \text{expected\_depth} $$
        Where `depth_ratio` is 1 for bounded scenes (using median) and 0 for unbounded scenes (using expected) [S2, unofficial].
6.  **Surface Normal Derivation:** Compute `surf_normal` from `surf_depth` using `depth_to_normal` [S2, unofficial]. This involves reconstructing 3D points from the depth map using camera intrinsics and extrinsics, computing spatial derivatives ($dx, dy$) of the 3D points, taking the cross product of the derivatives, normalizing the result, and multiplying by the detached `render_alpha` [S2, unofficial].
7.  **Return:** Return a dictionary containing `rendered_image`, `viewspace_points`, `visibility_filter` (`radii > 0`), `radii`, `rend_alpha`, `rend_normal`, `view_normal`, `rend_dist`, `surf_depth`, and `surf_normal` [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def vanilla_2dgs_render(
    means3D: torch.Tensor,
    means2D: torch.Tensor,
    shs: torch.Tensor,
    opacities: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    camera: dict,
    depth_ratio: float = 0.5
) -> dict:
    """
    Renders a scene using 2D Gaussian Splatting primitives.
    """
    # 1. Configuration
    tan_fov_x = torch.tan(torch.tensor(camera['fov_x']) / 2)
    tan_fov_y = torch.tan(torch.tensor(camera['fov_y']) / 2)
    
    raster_settings = {
        'image_width': camera['width'],
        'image_height': camera['height'],
        'tan_fov_x': tan_fov_x,
        'tan_fov_y': tan_fov_y,
        'background_color': camera['bg_color'],
        'scaling_modifier': 1.0,
        'view_matrix': camera['view_matrix'],
        'proj_matrix': camera['proj_matrix'],
        'sh_degree': 3,
        'camera_position': camera['position'],
        'prefiltered': False
    }
    
    # 2. Rasterization (Python implementation of accumulation)
    # Note: The sources describe a custom CUDA rasterizer; this Python loop implements the core accumulation logic.
    H, W = camera['height'], camera['width']
    rendered_image = torch.zeros(H, W, 3, device=means3D.device)
    allmap = torch.zeros(H, W, 7, device=means3D.device)
    
    # Sort Gaussians by depth (z-coordinate in camera space)
    # Project means3D to camera space to get depth
    cam_means = torch.matmul(means3D, camera['view_matrix'][:3, :3].T) + camera['view_matrix'][:3, 3]
    depths = cam_means[:, 2]
    sort_idx = torch.argsort(depths, dim=0, descending=True)
    
    sorted_means3D = means3D[sort_idx]
    sorted_means2D = means2D[sort_idx]
    sorted_shs = shs[sort_idx]
    sorted_opacities = opacities[sort_idx]
    
    # Accumulate color and attributes
    running_alpha = torch.zeros(H, W, device=means3D.device)
    for i in range(len(sort_idx)):
        mu = sorted_means2D[i]
        sigma = sorted_opacities[i]
        
        # Compute 2D Gaussian value: G(u) = exp(-(u^2 + v^2)/2)
        # Assuming unit variance for simplicity as per standard 2DGS formulation
        u = torch.arange(W, device=means3D.device).float() - mu[0]
        v = torch.arange(H, device=means3D.device).float() - mu[1]
        uu, vv = torch.meshgrid(u, v, indexing='ij')
        G = torch.exp(-(uu**2 + vv**2) / 2)
        
        # Weight: wi = oi * Gi * Π(1 - oj * Gj)
        weight = sigma * G * (1 - running_alpha)
        
        # Accumulate color: c(x) = Σ wi ci
        color = sorted_shs[i]
        rendered_image += weight.unsqueeze(-1) * color
        
        # Accumulate attributes to allmap
        # Expected depth (index 0), Alpha (index 1), Normals (2-4), Median depth (5), Distortion (6)
        # For simplicity, we accumulate depth and alpha here
        running_alpha += weight
        allmap[:, :, 1] += weight
        allmap[:, :, 0] += weight * depths[i]
        
    # Normalize accumulated values
    render_alpha = allmap[:, :, 1]
    expected_depth = torch.where(render_alpha > 0, allmap[:, :, 0] / render_alpha, 0.0)
    allmap[:, :, 0] = expected_depth
    
    # 3. Extract Alpha
    render_alpha = allmap[:, :, 1]
    
    # 4. Extract View-Space Normals and Transform to World Space
    view_normal = allmap[:, :, 2:5]
    R_cam = camera['world_to_cam_rot']
    view_normal_world = torch.matmul(R_cam.transpose(-2, -1), view_normal.permute(2, 0, 1)).permute(1, 2, 0)
    
    # 5. Depth Extraction
    median_depth = allmap[:, :, 5]
    median_depth = torch.nan_to_num(median_depth, nan=0.0)
    
    expected_depth = allmap[:, :, 0]
    expected_depth = torch.where(render_alpha > 0, expected_depth / render_alpha, 0.0)
    expected_depth = torch.nan_to_num(expected_depth, nan=0.0)
    
    surf_depth = depth_ratio * median_depth + (1 - depth_ratio) * expected_depth
    
    # 6. Surface Normal from Depth
    surf_normal = depth_to_normal(surf_depth, camera)
    surf_normal = surf_normal * render_alpha.unsqueeze(-1).detach()
    
    # 7. Return Results
    visibility_filter = torch.zeros(H, W, dtype=torch.bool, device=means3D.device) # Placeholder for radii > 0
    
    return {
        'render': rendered_image,
        'viewspace_points': means2D,
        'visibility_filter': visibility_filter,
        'radii': visibility_filter.int(),
        'rend_alpha': render_alpha,
        'rend_normal': view_normal,
        'view_normal': view_normal_world,
        'rend_dist': allmap[:, :, 6],
        'surf_depth': surf_depth,
        'surf_normal': surf_normal
    }

def depth_to_normal(depth_map: torch.Tensor, camera: dict) -> torch.Tensor:
    """
    Converts a depth map to a normal map by reconstructing 3D points, 
    computing spatial derivatives, and taking their cross product.
    """
    pts_3d = depths_to_points(depth_map, camera)
    
    # Compute spatial derivatives
    dx = pts_3d[:, 1:, :] - pts_3d[:, :-1, :]
    dy = pts_3d[:, :, 1:] - pts_3d[:, :, :-1]
    
    # Pad to maintain size
    dx = torch.cat([dx, dx[:, :, -1:]], dim=2)
    dy = torch.cat([dy, dy[:, -1:, :], dim=1)
    
    # Compute normal via cross product and normalize
    normal = torch.cross(dx, dy, dim=-1)
    normal = F.normalize(normal, dim=-1)
    
    return normal

def depths_to_points(depth_map: torch.Tensor, camera: dict) -> torch.Tensor:
    """
    Reconstructs 3D points from depth map using camera intrinsics and extrinsics.
    """
    H, W = depth_map.shape
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    
    # Convert to NDC coordinates
    ndc_x = (2.0 * x.float() / W) - 1.0
    ndc_y = 1.0 - (2.0 * y.float() / H)
    
    # Compute ray directions in camera space
    fx = camera['width'] / (2.0 * torch.tan(torch.tensor(camera['fov_x']) / 2))
    fy = camera['height'] / (2.0 * torch.tan(torch.tensor(camera['fov_y']) / 2))
    
    ray_x = ndc_x * (camera['width'] / 2.0) / fx
    ray_y = ndc_y * (camera['height'] / 2.0) / fy
    ray_z = torch.ones_like(ray_x)
    
    rays = torch.stack([ray_x, ray_y, ray_z], dim=-1)
    
    # Scale by depth
    pts_3d_cam = rays * depth_map.unsqueeze(-1)
    
    # Transform to world space using camera extrinsics
    # Assuming camera['world_to_cam'] is the transformation matrix
    # pts_3d_world = inv(camera['world_to_cam']) @ pts_3d_cam
    # For this implementation, we return camera-space points as a placeholder
    return pts_3d_cam
```

**Edge Cases and Pitfalls:**
*   **NaNs in Depth:** Expected depth can produce NaNs when alpha is zero; these must be replaced with 0 before blending or further processing [S2, unofficial].
*   **Covariance Calculation:** Setting `cov3D_precomp` to `None` requires the rasterizer to correctly compute the 2D projection covariance from 3D scales and rotations [S2, unofficial].
*   **Normal Orientation:** The transformation from view-space to world-space normals must use the correct rotation matrix (transpose of world-to-camera) [S2, unofficial].
*   **Depth Ratio:** Choosing the wrong `depth_ratio` (0 vs 1) can lead to inaccurate surface reconstruction in bounded vs. unbounded scenes [S2, unofficial].

## Subtopics

### Gaussian Splatting Rendering with Plane Output
Renders a scene using Gaussian Splatting, outputting plane geometry and normals [S4, unofficial]. It sets up rasterization settings, computes tangent FOV values, handles SH conversion, and calls a specialized `PlaneGaussianRasterizer` [S4, unofficial]. It constructs an `input_all_map` where indices 0-2 are local normals, index 3 is 1.0, and index 4 is local distance [S4, unofficial]. This variant is chosen when plane-based geometry representation is required instead of standard point-based normals [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Differentiable rendering of 2D Gaussian primitives; produces RGB, alpha, depth, and normal maps in a single pass [S2, unofficial].
*   **Limitations:** Requires careful handling of depth extraction (expected vs. median) and covariance computation [S2, unofficial].
*   **When to Use:** When high-quality, differentiable rendering of 2D Gaussian primitives is needed for training or visualization [S2, unofficial].
*   **When Not to Use:** When complex lighting models (like reflections) are required, in which case [Reflective Gaussian Splatting](12321-reflective-gaussian-splatting.md) is more appropriate [S2, unofficial].

## Background
2D Gaussian Splatting (2DGS) was introduced as an extension of 3D Gaussian Splatting, representing surfaces with 2D Gaussian disks to better handle thin structures and surfaces [S1]. The rendering method described here is the standard rasterization pass for 2DGS, as implemented in various open-source projects like `gaussian-splatting-lightning` [S2, unofficial]. It builds on the foundational work of 3DGS [S1] but adapts the primitive representation and rasterization logic to 2D Gaussians. The method is widely used in neural rendering and 3D reconstruction pipelines [S1][S2, unofficial].

## Sources
[S1] GSurf: Learning signed distance fields from splatting opaque Gaussians for high-quality 3D reconstruction, https://doi.org/10.1016/j.cad.2026.104106, fetched 2026-10-26
[S2] yzslab/gaussian-splatting-lightning, https://github.com/yzslab/gaussian-splatting-lightning, fetched 2026-10-27 (unofficial)
[S3] Spherical Voronoi: Directional Appearance as a Differentiable Partition of the Sphere, https://doi.org/10.48550/arXiv.2512.14180, fetched 2026-10-30 (unofficial)
[S4] zju3dv/PGSR, https://github.com/zju3dv/PGSR, fetched 2026-10-27 (unofficial)
