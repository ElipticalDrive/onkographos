# Camera Matrix Ray Generation

Also called: Ray Generation from Camera Matrix, Ray Generation from Camera Parameters, Ray Generation from Camera Pose, Ray Origin and Direction Transformation, Ray to World Coordinates

## Overview
Camera Matrix Ray Generation computes the 3D world-space origin and direction vectors for viewing rays corresponding to each pixel in a raster image, given a camera's intrinsic calibration matrix $K$ and extrinsic camera-to-world transformation matrix $c2w$ [S12, S21, S34, unofficial]. It solves the problem of mapping 2D screen coordinates to 3D rays for volume rendering or ray tracing when the camera is defined by standard computer vision parameters rather than geometric primitives like field of view [S5, S9, unofficial]. Unlike [Pinhole Camera Ray Generation](5058-pinhole-camera-ray-generation.md), which derives rays directly from geometric primitives such as field of view (FOV), aspect ratio, and camera basis vectors, or uses a simplified look-at formulation [S1, S2, S9, unofficial], this method relies on explicit intrinsic and extrinsic matrices to handle precise calibration [S12, S21, unofficial].

## How it works
**Inputs:**
*   Image dimensions: $W$ (width), $H$ (height) in pixels [S12, S21, unofficial].
*   Intrinsic matrix $K$: A $3 \times 3$ matrix containing focal lengths $f_x, f_y$ and principal point offsets $c_x, c_y$ [S12, unofficial].
    *   $K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$ [S12, S21, S34, unofficial]. Note: Some implementations use a simplified symmetric version where $f_x = f_y = f_{\text{camera}}$ and $c_x = W/2, c_y = H/2$ [S34, unofficial].
*   Camera-to-World matrix $c2w$: A $4 \times 4$ homogeneous transformation matrix [S12, unofficial]. The upper-left $3 \times 3$ block is the rotation matrix $\mathbf{R}_{c2w}$, and the rightmost column (first 3 elements) is the translation vector $\mathbf{t}_{c2w}$ (camera origin in world space) [S12, unofficial].

**Outputs:**
*   `ray_origins`: Tensor of shape $(H, W, 3)$ containing world-space ray origins [S11, S12, unofficial].
*   `ray_directions`: Tensor of shape $(H, W, 3)$ containing unnormalized or normalized world-space ray directions [S12, S11, unofficial].

**Data Structures:**
*   Pixel coordinate grids: Two 2D arrays (or tensors) of shape $(H, W)$ representing column indices $i \in [0, W)$ and row indices $j \in [0, H)$ [S12, S19, unofficial].

**Steps:**

1.  **Generate Pixel Grids:** Create meshgrids for pixel coordinates [S9, unofficial]. Let $i$ be the column index (x-axis) and $j$ be the row index (y-axis) [S12, S19, unofficial].
    *   $i \in \{0, 1, \dots, W-1\}$
    *   $j \in \{0, 1, \dots, H-1\}$
    *   *Note:* Some implementations add $0.5$ to these coordinates to target pixel centers, while others omit this for performance or due to calibration inaccuracies [S10, S25, S34, unofficial]. The following steps assume centering is handled or omitted consistently [S10, unofficial].
2.  **Compute Camera-Space Directions:** Calculate the unnormalized ray direction in the camera's local coordinate system [S34, unofficial]. In standard computer vision and OpenGL conventions, the camera looks down the negative Z-axis, and the Y-axis points down (or up, requiring a sign flip) [S12, S33, unofficial].
    *   Normalize pixel coordinates relative to the principal point and scale by focal length:
        $$ d_{cam, x} = \frac{i - c_x}{f_x} $$
        $$ d_{cam, y} = -\frac{j - c_y}{f_y} $$
        $$ d_{cam, z} = -1 $$
    *   Stack these components to form the direction vector in camera space:
        $$ \mathbf{d}_{cam} = \begin{bmatrix} d_{cam, x} \\ d_{cam, y} \\ d_{cam, z} \end{bmatrix} $$
    *   *Note:* The negative sign on $d_{cam, y}$ accounts for the screen Y-axis pointing downward while the camera Y-axis typically points upward in world space, or vice versa depending on the specific convention (e.g., OpenCV vs OpenGL) [S6, S12, S33, unofficial]. The negative $z$ indicates the ray travels into the scene [S13, S33, unofficial].
3.  **Transform Directions to World Space:** Rotate the camera-space directions into world coordinates using the rotation part of the $c2w$ matrix [S36, unofficial].
    *   Let $\mathbf{R}_{c2w}$ be the $3 \times 3$ rotation matrix from $c2w$ [S12, unofficial].
    *   For each pixel, compute:
        $$ \mathbf{d}_{world} = \mathbf{R}_{c2w} \cdot \mathbf{d}_{cam} $$
    *   In batched tensor operations (where $\mathbf{d}_{cam}$ has shape $(H, W, 3)$):
        $$ \mathbf{D}_{world} = \mathbf{D}_{cam} \cdot \mathbf{R}_{c2w}^\top $$
        (Assuming row-vector multiplication convention common in PyTorch/NumPy broadcasting) [S9, S31, S34, unofficial].
4.  **Normalize Directions (Optional):** If unit vectors are required for ray marching, normalize $\mathbf{d}_{world}$:
    $$ \mathbf{d}_{world, norm} = \frac{\mathbf{d}_{world}}{\|\mathbf{d}_{world}\|} $$
    *   *Note:* Some implementations skip normalization to save computation, relying on the renderer to handle unnormalized directions or using them for affine transformations [S12, unofficial].
5.  **Set Ray Origins:** The origin of every ray is the camera center in world space, extracted from the translation part of the $c2w$ matrix [S12, unofficial].
    *   $\mathbf{o}_{world} = \mathbf{t}_{c2w} = c2w[0:3, 3]$ [S12, S21, unofficial].
    *   Broadcast this single 3D vector to match the shape $(H, W, 3)$ of the ray directions [S20, S31, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_camera_matrix_rays(W, H, K, c2w):
    """
    Generate ray origins and directions for a perspective camera defined by
    intrinsic matrix K and camera-to-world matrix c2w.
    
    Args:
        W (int): Image width in pixels.
        H (int): Image height in pixels.
        K (np.ndarray): 3x3 intrinsic matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
        c2w (np.ndarray): 4x4 camera-to-world transformation matrix.
        
    Returns:
        ray_origins (np.ndarray): Shape (H, W, 3), world-space origins.
        ray_directions (np.ndarray): Shape (H, W, 3), world-space directions (unnormalized).
    """
    # 1. Extract parameters
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    
    # Rotation and translation from c2w
    R_c2w = c2w[:3, :3]  # 3x3 rotation
    t_c2w = c2w[:3, 3]   # 3x1 translation (camera origin)
    
    # 2. Create pixel coordinate grids
    # i: column indices (0 to W-1), j: row indices (0 to H-1)
    # Using 'xy' indexing: i varies along columns, j along rows
    i, j = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
    
    # 3. Compute camera-space directions
    # Formula: d_cam = [(i - cx)/fx, -(j - cy)/fy, -1]
    # The negative sign on y accounts for screen Y-down vs camera Y-up conventions
    # The negative sign on z indicates looking down -Z axis
    d_cam_x = (i - cx) / fx
    d_cam_y = -(j - cy) / fy
    d_cam_z = -1.0
    
    # Stack into (H, W, 3)
    directions_cam = np.stack([d_cam_x, d_cam_y, d_cam_z], axis=-1)
    
    # 4. Transform directions to world space
    # Rotate by R_c2w. 
    # If directions_cam is (H, W, 3) and R_c2w is (3, 3), 
    # we need to multiply each vector by the rotation matrix.
    # Using einsum or matmul: (H, W, 3) @ (3, 3).T -> (H, W, 3)
    directions_world = np.matmul(directions_cam, R_c2w.T)
    
    # 5. Set ray origins
    # Broadcast the single camera origin to all pixels
    ray_origins = np.broadcast_to(t_c2w, (H, W, 3))
    
    return ray_origins, directions_world
```

## Subtopics

### [Camera Intrinsics Simplification](2271-camera-intrinsics-simplification.md)
Computes FOV, focal lengths, and principal point offsets from a raw intrinsic matrix $K$ and sensor parameters. Choose this when you have calibration data but need geometric primitives like FOV for rendering.

### [Camera Intrinsic Matrix Construction](3112-camera-intrinsic-matrix-construction.md)
Builds the $3 \times 3$ intrinsic matrix $K$ from focal length and image dimensions. Use this when you have FOV and resolution but need the matrix form for the main generation method.

### [Pinhole Camera Ray Generation](5058-pinhole-camera-ray-generation.md)
Computes rays from geometric primitives (FOV, aspect ratio, basis vectors) without explicit matrices. Choose this for simple, analytically defined cameras where calibration matrices are not available or needed.

## Operating characteristics
*   **Time Complexity:** $O(W \times H)$ for generating the pixel grids and computing directions [G]. The matrix multiplication is a constant-time operation per pixel (or batched efficiently) [G].
*   **Memory Complexity:** $O(W \times H)$ to store the origin and direction tensors [G]. For high-resolution images (e.g., 4K), this requires significant VRAM if stored as full-precision floats [G].
*   **Performance:** Highly parallelizable on GPUs. The computation is memory-bound due to the large output tensors [G]. Using half-precision floats can reduce memory bandwidth pressure [G].
*   **Strengths:** Accurate mapping for calibrated cameras; supports arbitrary camera poses and intrinsics (including non-square pixels if $f_x \neq f_y$); standard in NeRF and multi-view stereo pipelines [G].
*   **Limitations:** Requires pre-computed $K$ and $c2w$ matrices; sensitive to calibration errors (e.g., incorrect principal point shifts ray origins/directions); does not handle depth of field or lens distortion by default [G].
*   **When to use:** When working with datasets that provide camera poses and intrinsics (e.g., COLMAP, Blender, standard NeRF datasets) [G].
*   **When not to use:** For simple artistic cameras where FOV is sufficient; when memory is extremely constrained and approximate ray generation is acceptable [G].

## Background
The method is rooted in the pinhole camera model widely used in computer vision and graphics [S9, S12, unofficial]. It formalizes the relationship between 2D image coordinates and 3D world rays using the intrinsic matrix $K$ (focusing on lens properties) and extrinsic matrix (focusing on camera position/orientation) [S32, unofficial]. This approach is standard in Neural Radiance Fields (NeRF) implementations [S9, S11, S12, unofficial].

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
[S30] Camera Model in Path Tracing - Pinhole, Lens, and DOF Guide | Dev ..., https://code-note-vr.vercel.app/pathtracer-learning-camera-model, fetched 2026-10-29 (unofficial)
[S31] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)
[S32] 7.6. Neural Radiance Fields for Drones, https://www.roboticsbook.org/S76_drone_learning.html, fetched 2026-10-29 (unofficial)
[S33] NeRF: A Volume Rendering Perspective | Yue Yu - GitHub Pages, https://yconquesty.github.io/blog/ml/nerf/nerf_rendering.html, fetched 2026-10-29 (unofficial)
[S34] https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, https://github.com/ZhenyangLiu/Collaborative-Neural-Radiance-Fields-for-Novel-View-Synthesis, fetched 2026-10-29 (unofficial)
[S35] https://github.com/WangFeng18/3d-gaussian-splatting, https://github.com/WangFeng18/3d-gaussian-splatting, fetched 2026-10-30 (unofficial)
[S36] Raymarching with Fennel and LÖVE · Andrey Listopadov, https://andreyor.st/posts/2020-10-15-raymarching-with-fennel-and-love/, fetched 2026-10-30 (unofficial)
