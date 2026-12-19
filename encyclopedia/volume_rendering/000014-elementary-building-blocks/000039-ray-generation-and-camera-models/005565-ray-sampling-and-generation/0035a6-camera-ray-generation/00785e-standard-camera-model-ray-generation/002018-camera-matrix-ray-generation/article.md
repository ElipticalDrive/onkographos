# Camera Matrix Ray Generation

Also called: Ray Generation from Camera Matrix, Ray Generation from Camera Parameters, Ray Generation from Camera Pose, Ray Origin and Direction Transformation, Ray to World Coordinates

## Overview
This method generates primary rays for volume rendering by mapping 2D pixel coordinates to 3D world-space rays using a camera's intrinsic matrix $K$ and extrinsic camera-to-world transformation matrix $c2w$ [S12, S20, S35, unofficial]. It solves the problem of converting discrete raster coordinates into continuous viewing directions and origins required for ray marching, handling perspective projection where rays diverge from a single center of projection [S12, S14, unofficial]. It differs from [Orthographic (Parallel) Camera Ray Generation](1319-orthographic-parallel-camera-ray-generation.md) by accounting for perspective divergence and from [Pinhole Camera Ray Generation](5058-pinhole-camera-ray-generation.md) by supporting arbitrary intrinsic parameters (non-square pixels, offset principal points) rather than assuming centered pixels or simplified focal lengths [S12, S34, unofficial].

## How it works
**Inputs:**
*   Image dimensions: $W$ (width), $H$ (height) in pixels [S12, S20, unofficial].
*   Intrinsic matrix $K$: A $3 \times 3$ matrix containing focal lengths $f_x, f_y$ and principal point coordinates $c_x, c_y$ [S12, S34, unofficial].
    *   Layout: $K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$ [S34, unofficial].
*   Extrinsic matrix $c2w$: A $4 \times 4$ homogeneous transformation matrix mapping camera coordinates to world coordinates [S12, S20, unofficial].
    *   Layout: The upper-left $3 \times 3$ submatrix $\mathbf{R}_{c2w}$ is the rotation matrix [S30, S35, unofficial]. The upper-right $3 \times 1$ column $\mathbf{t}_{c2w}$ is the camera origin in world space [S30, S32, unofficial].

**Outputs:**
*   `rays_o`: A tensor of shape $(H, W, 3)$ containing ray origins in world space [S11, S12, unofficial].
*   `rays_d`: A tensor of shape $(H, W, 3)$ containing unnormalized ray directions in world space [S12, S32, unofficial]. Implementations typically normalize these immediately for ray marching [S30, S35, unofficial].

**Data Structures:**
*   Pixel coordinate grids: Two 2D arrays (or tensors) of shape $(H, W)$ representing column indices $i \in [0, W)$ and row indices $j \in [0, H)$ [S12, S19, S34, unofficial].

**Steps:**

1.  **Generate Pixel Grids:** Create meshgrids for pixel coordinates $i$ (width) and $j$ (height) [S12, S19, unofficial].
    *   $i$ ranges from $0$ to $W-1$.
    *   $j$ ranges from $0$ to $H-1$.
    *   *Note:* Some implementations add $0.5$ to these coordinates to target pixel centers [S6, S25, S36, unofficial], while others omit this for performance or due to calibration inaccuracies [S10, S35, unofficial]. The standard geometric approach uses pixel centers [S6, S25, unofficial].

2.  **Compute Camera-Space Directions:** Calculate unnormalized direction vectors in the camera coordinate system [S12, S20, S34, unofficial]. The camera looks down the negative Z-axis (OpenGL convention) [S12, S13, unofficial].
    *   Calculate normalized offsets from the principal point:
        $$ u = \frac{i - c_x}{f_x} $$
        $$ v = -\frac{j - c_y}{f_y} $$
    *   Construct the direction vector in camera space $\mathbf{d}_{\text{cam}}$:
        $$ \mathbf{d}_{\text{cam}} = \begin{bmatrix} u \\ v \\ -1 \end{bmatrix} $$
        *   The negative sign on $v$ accounts for the screen Y-axis pointing downward while the camera Y-axis points upward [S6, S12, S34, unofficial].
        *   The negative sign on $z$ indicates the ray travels into the scene (negative Z direction in camera space) [S12, S13, unofficial].
        *   *Alternative:* If $f_x = f_y = f$ and $c_x = W/2, c_y = H/2$, this simplifies to $\mathbf{d}_{\text{cam}} = [\frac{i - W/2}{f}, -\frac{j - H/2}{f}, -1]^\top$ [S20, S34, unofficial].

3.  **Transform to World Space:** Rotate the camera-space directions to world space using the rotation part of the $c2w$ matrix [S30, S35, unofficial].
    *   $$ \mathbf{d}_{\text{world}} = \mathbf{d}_{\text{cam}} \cdot \mathbf{R}_{c2w}^\top $$ [S36, unofficial].
    *   In code, if $\mathbf{d}_{\text{cam}}$ is shape $(H, W, 3)$ and $\mathbf{R}_{c2w}$ is $(3, 3)$, this is a matrix multiplication along the last dimension [S35, unofficial].

4.  **Set Ray Origins:** The ray origin is the camera position in world space, which is the translation component of the $c2w$ matrix [S30, S32, unofficial].
    *   $$ \mathbf{o}_{\text{world}} = \mathbf{t}_{c2w} $$ [S9, S30, unofficial].
    *   This origin is broadcasted to match the shape $(H, W, 3)$ of the directions [S32, unofficial].

5.  **Normalize:** Normalize $\mathbf{d}_{\text{world}}$ to unit length for ray marching [S30, S35, unofficial].
    *   $$ \mathbf{d}_{\text{world}} = \frac{\mathbf{d}_{\text{world}}}{\|\mathbf{d}_{\text{world}}\|} $$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_camera_rays(W, H, K, c2w):
    """
    Generate ray origins and directions for a perspective camera.
    
    Args:
        W (int): Image width.
        H (int): Image height.
        K (np.ndarray): 3x3 intrinsic matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
        c2w (np.ndarray): 4x4 camera-to-world transformation matrix.
        
    Returns:
        rays_o (np.ndarray): Shape (H, W, 3), ray origins in world space.
        rays_d (np.ndarray): Shape (H, W, 3), normalized ray directions in world space.
    """
    # 1. Extract intrinsic parameters [S12, unofficial]
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    
    # 2. Extract extrinsic parameters [S30, S32, unofficial]
    R_c2w = c2w[:3, :3]  # 3x3 rotation matrix
    t_c2w = c2w[:3, 3]   # 3x1 translation vector (camera origin)
    
    # 3. Create pixel coordinate grids [S12, S19, unofficial]
    # i corresponds to columns (x), j corresponds to rows (y)
    # Using 'xy' indexing: i is width-dim, j is height-dim
    i, j = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
    
    # 4. Add 0.5 to center rays on pixels [S6, S25, unofficial]
    # Note: Some implementations skip this [S10, S35, unofficial]
    i = i.astype(np.float32) + 0.5
    j = j.astype(np.float32) + 0.5
    
    # 5. Compute unnormalized directions in camera space [S12, S34, unofficial]
    # Camera looks down -Z, Y is up, X is right [S12, S34, unofficial]
    # Screen Y is down, so we negate the Y component
    u = (i - cx) / fx
    v = -(j - cy) / fy  # Negative sign for Y-axis flip
    z = -1.0            # Negative Z for forward direction
    
    # Stack into (H, W, 3)
    directions_cam = np.stack([u, v, z], axis=-1)
    
    # 6. Transform directions to world space [S30, S35, unofficial]
    # Rotate by R_c2w. directions_cam is (H, W, 3), R_c2w is (3, 3)
    # We want d_world = d_cam @ R_c2w.T [S36, unofficial]
    directions_world = np.einsum('hwk,kl->hwl', directions_cam, R_c2w)
    
    # 7. Normalize directions [S30, S35, unofficial]
    norms = np.linalg.norm(directions_world, axis=-1, keepdims=True)
    # Avoid division by zero [G]
    norms = np.where(norms == 0, 1.0, norms)
    directions_world = directions_world / norms
    
    # 8. Set origins [S32, unofficial]
    # Broadcast camera origin to (H, W, 3)
    rays_o = np.broadcast_to(t_c2w, (H, W, 3)).copy()
    
    return rays_o, directions_world
```

## Subtopics

### [Camera Intrinsics Simplification](2271-camera-intrinsics-simplification.md)
Computes FOV angles from $K$ to bypass explicit FOV inputs. Use when only calibration matrix is available.

### [Camera Intrinsic Matrix Construction](3112-camera-intrinsic-matrix-construction.md)
Builds $K$ from focal length and image dimensions. Use when constructing camera parameters from physical specs.

### [Pinhole Camera Ray Generation](5058-pinhole-camera-ray-generation.md)
Simplified ray generation assuming centered principal point and equal focal lengths. Use for simple perspective rendering without calibration data.

## Operating characteristics
*   **Time Complexity:** $O(W \times H)$ for generating rays for all pixels [G]. The dominant operations are element-wise arithmetic and rotation via matrix multiplication, which are highly parallelizable on GPUs [S12, S20, unofficial].
*   **Memory Complexity:** $O(W \times H)$ to store the ray origins and directions tensors [S11, S12, unofficial].
*   **Performance:** Vectorized implementations using NumPy/PyTorch are efficient. GPU implementations (e.g., in compute shaders) can generate rays per-pixel in parallel with minimal overhead [S1, S8, unofficial].
*   **Strengths:** Handles arbitrary camera calibrations (non-square pixels, offset principal points) [S12, S34, unofficial].
*   **Limitations:** Assumes a perfect pinhole model; does not account for lens distortion or depth of field [S12, unofficial]. Precision issues may arise if $f_x, f_y$ are very small or if $c_x, c_y$ are large relative to image dimensions [G].
*   **When to use:** Standard volume rendering, NeRF, and photogrammetry-based rendering where camera parameters are known [G].
*   **When not to use:** When lens distortion is significant (requires undistortion first) or when using orthographic projection [1319-orthographic-parallel-camera-ray-generation.md] [G].

## Background
The method originates from the standard pinhole camera model used in computer vision and graphics [S12, S14, unofficial]. The use of intrinsic matrix $K$ and extrinsic matrix $c2w$ is standard in NeRF (Neural Radiance Fields) implementations [S9, S12, S20, unofficial]. The transformation from pixel coordinates to world rays is a fundamental building block for volume rendering and ray tracing [S1, S5, unofficial].

## Sources
[S1] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S2] Forceflow/cpu_voxel_raycaster, https://github.com/Forceflow/cpu_voxel_raycaster, fetched 2026-10-24 (unofficial)
[S3] GitHub - DeadlockCode/voxel_ray_traversal, https://github.com/DeadlockCode/voxel_ray_traversal, fetched 2026-10-25 (unofficial)
[S4] Estudio de la compresión y la eficiencia del Sparse Voxel Octree en el cálculo de la Iluminación Global, https://hdl.handle.net/2117/445971, fetched 2026-10-26 (unofficial)
[S5] kkhese/Volume-Rendering, https://github.com/kkhese/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S6] Rintarooo/volume_rendering_plot, https://github.com/Rintarooo/volume_rendering_plot, fetched 2026-10-26 (unofficial)
[S7] Leesan-haruki/FunctionRenderer, https://github.com/Leesan-haruki/FunctionRenderer, fetched 2026-10-26 (unofficial)
[S8] Shibodd/volume_path_tracer, https://github.com/Shibodd/volume_path_tracer, fetched 2026-10-26 (unofficial)
[S9] kwea123/nerf_pl, https://github.com/kwea123/nerf_pl, fetched 2026-10-26 (unofficial)
[S10] yashbhalgat/HashNeRF-pytorch, https://github.com/yashbhalgat/HashNeRF-pytorch, fetched 2026-10-26 (unofficial)
[S11] emmanueladutwum123/nerf-from-scratch, https://github.com/emmanueladutwum123/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S12] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S13] Adam-Gleave/sdf-terrain, https://github.com/Adam-Gleave/sdf-terrain, fetched 2026-10-26 (unofficial)
[S14] ChadMcKinney/Dirac-Sea-Engine, https://github.com/ChadMcKinney/Dirac-Sea-Engine, fetched 2026-10-26 (unofficial)
[S15] SPARF: Neural Radiance Fields from Sparse and Noisy Poses, https://doi.org/10.1109/cvpr52729.2023.00408, fetched 2026-10-26
[S16] nortonBryan/Clear-plenoxels, https://github.com/nortonBryan/Clear-plenoxels, fetched 2026-10-27 (unofficial)
[S17] szat/Jax-Volumetric-Renderer, https://github.com/szat/Jax-Volumetric-Renderer, fetched 2026-10-27 (unofficial)
[S18] an1pse/voxel-traversal, https://github.com/an1pse/voxel-traversal, fetched 2026-10-27 (unofficial)
[S19] weiyithu/NerfingMVS, https://github.com/weiyithu/NerfingMVS, fetched 2026-10-27 (unofficial)
[S20] rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, https://github.com/rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, fetched 2026-10-27 (unofficial)
[S21] suvadityamuk/NeRF-Experiments, https://github.com/suvadityamuk/NeRF-Experiments, fetched 2026-10-27 (unofficial)
[S22] hopexn/VolumeRenderingParallel, https://github.com/hopexn/VolumeRenderingParallel, fetched 2026-10-27 (unofficial)
[S23] wanmeihuali/taichi_3d_gaussian_splatting, https://github.com/wanmeihuali/taichi_3d_gaussian_splatting, fetched 2026-10-27 (unofficial)
[S24] erickTornero/realtime-volumetric-cloudscapes, https://github.com/erickTornero/realtime-volumetric-cloudscapes, fetched 2026-10-27 (unofficial)
[S25] bennyguo/instant-nsr-pl, https://github.com/bennyguo/instant-nsr-pl, fetched 2026-10-27 (unofficial)
[S26] Linyou/taichi-ngp-renderer, https://github.com/Linyou/taichi-ngp-renderer, fetched 2026-10-27 (unofficial)
[S27] blurgyy/jaxngp, https://github.com/blurgyy/jaxngp, fetched 2026-10-27 (unofficial)
[S28] Ray Marching with Three.js Guide, https://www.scribd.com/document/882338593/Ray-Marching-in-Three-js, fetched 2026-10-28 (unofficial)
[S29] gkouros/ref-dvgo, https://github.com/gkouros/ref-dvgo, fetched 2026-10-28 (unofficial)
[S30] Mercerai/PFGS, https://github.com/Mercerai/PFGS, fetched 2026-10-28 (unofficial)
[S31] Camera Model in Path Tracing - Pinhole, Lens, and DOF Guide | Dev ..., https://code-note-vr.vercel.app/pathtracer-learning-camera-model, fetched 2026-10-29 (unofficial)
[S32] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)
[S33] 7.6. Neural Radiance Fields for Drones, https://www.roboticsbook.org/S76_drone_learning.html, fetched 2026-10-29 (unofficial)
[S34] NeRF: A Volume Rendering Perspective | Yue Yu - GitHub Pages, https://yconquesty.github.io/blog/ml/nerf/nerf_rendering.html, fetched 2026-10-29 (unofficial)
[S35] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
[S36] https://github.com/WangFeng18/3d-gaussian-splatting, fetched 2026-10-30 (unofficial)
[S37] Raymarching with Fennel and LÖVE · Andrey Listopadov, https://andreyor.st/posts/2020-10-15-raymarching-with-fennel-and-love/, fetched 2026-10-30 (unofficial)
