# 3D Point Projection to 2D

Also called: Point Projection, Point Projection onto Detector

## Overview
3D Point Projection to 2D transforms a set of 3D points from world or object coordinates into 2D image coordinates (pixel locations) for one or more camera views [S1, S2, S5, S7, S9, unofficial]. It solves the problem of determining where 3D geometry appears in a specific camera's view, enabling visibility testing, feature retrieval, and depth map generation [S1, S2, S4, S5, unofficial]. Unlike [World to Clip Space Conversion](2634-world-to-clip-space-conversion.md), which prepares points for rasterization by mapping them to normalized device coordinates (NDC) and handling clipping planes, Point Projection typically focuses on the geometric mapping to pixel space and visibility (in-front-of-camera) checks, often without explicit clipping to the view frustum boundaries in the core projection step [S1, S4, S5, S7, S9, unofficial].

## How it works
The method generally follows a pipeline: coordinate homogenization, world-to-camera transformation, perspective division, and intrinsic mapping [S3, S4, S5, S6, S9, unofficial]. The exact steps vary based on the coordinate system (world vs. normalized volume) and camera model (perspective vs. parallel) [S1, S7, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   `points`: 3D points, shape $[N, 3]$ or $[N, 3, 1]$ [S1, S7, S9, unofficial].
    *   `extrinsics` (or `c2w`): Camera-to-world transformation matrix, shape $[4, 4]$ [S2, S4, S5, S6, unofficial][S12].
    *   `intrinsics` (or `K`): Camera intrinsic matrix, shape $[3, 3]$ [S2, S4, S5, S6, S8, unofficial][S12].
    *   Optional: `detector_normal`, `source` position, `d1` (source-to-origin), `d2` (source-to-detector) for parallel/CT projections [S1, S7, unofficial].
*   **Outputs:**
    *   `uv`: 2D pixel coordinates, shape $[N, 2]$ [S1, S7, S9, unofficial].
    *   `mask`: Boolean mask indicating if points are in front of the camera and/or within bounds [S1, S2, S4, S5, S6, unofficial].

### Data Structures
*   **Homogeneous Coordinates:** Points are extended to $[N, 4]$ by appending $1.0$ for position vectors [S3, S5, S6, S9, unofficial]. Vectors (like normals or eigenvectors) are extended with $0.0$ [S6, S8, unofficial].
*   **Intrinsic Matrix $K$:**
    $$
    K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}
    $$
    where $f_x, f_y$ are focal lengths and $c_x, c_y$ are principal points [S4, unofficial].

### Numbered Steps (Standard Perspective Projection)
1.  **Homogenize Points:** Append $1.0$ to the last dimension of `points` to create homogeneous coordinates $P_w = [x, y, z, 1]^T$ [S3, S5, S6, S9, unofficial].
2.  **World-to-Camera Transformation:** Compute the inverse of the camera-to-world matrix ($W2C = C2W^{-1}$) [S4, S5, S6, unofficial]. Transform points: $P_c = W2C \times P_w$ [S3, S4, S6, unofficial][S12].
    *   *Note:* Some implementations invert camera axes (multiply y and z columns by -1) depending on the coordinate system convention (e.g., OpenGL vs. OpenCV) [S4, unofficial].
3.  **Check Visibility (In-Front-of-Camera):** Verify if the point is in front of the camera [S3, S5, S6, unofficial]. In a right-handed camera system where $+Z$ is forward, check $P_c.z \ge 0$ [S3, S5, S6, unofficial]. In a left-handed system (or after axis inversion), check $-P_c.z \ge 0$ or $P_c.z \le 0$ [S4, unofficial].
4.  **Perspective Division:** Convert to normalized device coordinates (NDC) or normalized image coordinates by dividing $x$ and $y$ by $z$ (depth) [S2, S4, S6, unofficial]. To avoid division by zero, add a small epsilon $\epsilon$ to the depth or clamp depth to a minimum value (e.g., $1e-8$) [S2, unofficial]. Infinite depth values are replaced with a large finite number (e.g., $1e8$) [S3, unofficial].
    $$
    x_{ndc} = \frac{P_c.x}{P_c.z + \epsilon}, \quad y_{ndc} = \frac{P_c.y}{P_c.z + \epsilon}
    $$
5.  **Apply Intrinsics:** Map NDC to pixel coordinates using the intrinsic matrix $K$ [S4, S6, unofficial][S12].
    $$
    \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K \times \begin{bmatrix} x_{ndc} \\ y_{ndc} \\ 1 \end{bmatrix}
    $$
    Or explicitly:
    $$
    u = f_x \cdot x_{ndc} + c_x, \quad v = f_y \cdot y_{ndc} + c_y
    $$
6.  **Bounding Box Check (Optional):** Determine if points are within the image width $W$ and height $H$ [S4, unofficial]. A mask can be created: $0 \le u < W$ and $0 \le v < H$ [S4, unofficial]. Some implementations do not clamp coordinates, allowing out-of-bounds values for downstream masking [S7, unofficial].

### Special Case: Parallel Beam / CT Projection
For parallel beam projections (e.g., CT scans), the projection is linear and depends on the detector geometry [S1, S7, unofficial].
1.  **Center and Rotate:** Center points (e.g., subtract 0.5) and invert Z-axis if necessary [S7, unofficial].
2.  **Scale to Physical Units:** Multiply by voxel resolution and spacing [S7, unofficial].
3.  **Rotate:** Apply 2D rotation matrix based on source angle [S7, unofficial].
4.  **Project:** Compute projection coefficient $coeff = \frac{d_2}{d_1 - p_x}$, where $d_1$ is source-to-origin distance and $d_2$ is source-to-detector distance [S7, unofficial].
    $$
    d_{points} = coeff \times \begin{bmatrix} p_z \\ p_y \end{bmatrix}
    $$
5.  **Normalize:** Divide by detector resolution and spacing, then scale to $[-1, 1]$ [S7, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def project_points_to_2d(points, c2w, K, epsilon=1e-8):
    """
    Projects 3D points to 2D image coordinates.
    
    Args:
        points: Tensor of shape [N, 3] or [N, 3, 1] in world coordinates.
        c2w: Tensor of shape [4, 4] camera-to-world matrix.
        K: Tensor of shape [3, 3] intrinsic matrix.
        epsilon: Small value to prevent division by zero.
        
    Returns:
        uv: Tensor of shape [N, 2] pixel coordinates.
        mask: Boolean tensor of shape [N] indicating if points are in front of camera.
    """
    # 1. Homogenize points
    if points.dim() == 3:
        points = points.squeeze(-1)
    points_homo = torch.cat([points, torch.ones_like(points[..., :1])], dim=-1) # [N, 4]
    
    # 2. World-to-Camera Transformation
    w2c = torch.inverse(c2w) # [4, 4]
    points_cam_homo = torch.matmul(w2c, points_homo.unsqueeze(-1)).squeeze(-1) # [N, 4]
    
    cam_x = points_cam_homo[..., 0]
    cam_y = points_cam_homo[..., 1]
    cam_z = points_cam_homo[..., 2]
    
    # 3. Check Visibility (In-Front-of-Camera)
    mask = cam_z >= 0 # [S3, S5, S6, unofficial]
    
    # 4. Perspective Division
    # Replace infinities with a large finite value [S3, unofficial]
    cam_z = torch.where(torch.isinf(cam_z), torch.tensor(1e8, device=cam_z.device), cam_z)
    # Clamp to epsilon to prevent division by zero [S2, S4, S6, unofficial]
    cam_z_safe = torch.clamp(cam_z, min=epsilon)
    
    x_ndc = cam_x / cam_z_safe
    y_ndc = cam_y / cam_z_safe
    
    # 5. Apply Intrinsics
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = fx * x_ndc + cx
    v = fy * y_ndc + cy
    
    uv = torch.stack([u, v], dim=-1) # [N, 2]
    
    return uv, mask

def project_parallel_beam(points, d1, d2, rot_M, p_res, p_spacing, v_res, v_spacing):
    """
    Projects points for parallel/CT beam geometry.
    
    Args:
        points: [N, 3] float array in normalized [0,1] volume coords.
        d1: Source-to-origin distance.
        d2: Source-to-detector distance.
        rot_M: 2D rotation matrix.
        p_res: Detector resolution.
        p_spacing: Detector pixel spacing.
        v_res: Volume resolution.
        v_spacing: Volume voxel spacing.
        
    Returns:
        d_points: [N, 2] detector coordinates.
    """
    pts = points.clone()
    pts[:, :2] -= 0.5
    pts[:, 2] = 0.5 - pts[:, 2]
    pts *= v_res * v_spacing
    pts[:, :2] = pts[:, :2] @ rot_M.T
    
    coeff = d2 / (d1 - pts[:, 0])
    d_points = pts[:, [2, 1]] * coeff[:, None]
    d_points /= (p_res * p_spacing)
    d_points *= 2
    
    return d_points
```

### Parameters
*   `epsilon`: Small value added to depth to prevent division by zero. Default is `torch.finfo(torch.float32).eps` or `1e-8` [S2, S3, unofficial].
*   `d1` (DSO): Source-to-origin distance in mm [S7, unofficial].
*   `d2` (DSD): Source-to-detector distance in mm [S7, unofficial].
*   `train_cameras`: Tensor of shape `[n_views, 34]` containing image size, intrinsics, and extrinsics [S2, unofficial].

### Edge Cases and Pitfalls
*   **Division by Zero:** Points exactly on the camera plane ($z=0$) cause division by zero. Use epsilon or clamp [S2, S3, S4, S6, unofficial].
*   **Out-of-Bounds:** Points may project outside the image boundaries. Some implementations do not clamp these coordinates, allowing them to be filtered by downstream masking [S4, S7, unofficial].
*   **Coordinate System Conventions:** Inversion of Y and Z axes may be required depending on whether the camera model uses OpenGL (Z-forward, Y-up) or OpenCV (Z-forward, Y-down) conventions [S4, unofficial].
*   **Parallel Beam Geometry:** If the source is at infinity, the detector must be perpendicular to the beam axis [S7, unofficial].
*   **Eigenvector Orthogonality:** Projected eigenvectors are generally not orthogonal in 2D image space, even if the original 3D tensor was symmetric [S8, unofficial].

## Subtopics

### [Perspective Projection of Points](4037-perspective-projection-of-points.md)
Perspective projection maps 3D world points to 2D image coordinates using a pinhole camera model, where a line joining the 3D point to the center of projection intersects the image plane. It solves the problem of determining the 2D pixel location of 3D geometry for a specific camera view.

### [Depth Estimation from Point Cloud](8043-depth-estimation-from-point-cloud.md)
This method generates a depth image at a novel viewpoint by projecting a pre-existing 3D point cloud onto the camera's image plane. It converts explicit geometric data into a depth map for novel view synthesis. It is distinguished from standard Multi-View Stereo (MVS) by relying on an explicit point cloud rather than volumetric optimization, and resolves pixel collisions by explicitly selecting the closest 3D point to the camera.

### Reprojection of 2D Features to 3D Space
For a query 3D point $p$, an observed 2D view $I_m$, camera pose $\xi_m$, and intrinsics $K_m$, the corresponding 2D pixel features $F_p^m$ are retrieved using the reprojection function $P$ [S10]. If the projected point lies inside the image boundaries, the nearest pixel's features are duplicated to the 3D point; if outside, a zero vector is assigned [S10]. Nearest neighbor interpolation is used instead of bilinear interpolation [S10].

### Depth-Guided Projection
Given an RGB image $I_i$ and its estimated depth map $D_i$, the 3D point cloud $p_i$ is calculated using inverse projection $P^{-1}(D_i, K_i, \xi_i)$ [S11]. This point cloud is then projected to view $j$ to find corresponding pixels $I_{i,j} = P(I_j, K_j, \xi_j, p_i)$ [S11]. Reprojection error is computed to filter out invalid pairs and mitigate occlusion effects [S11].

### PPC Colorization via Forward Projection
For a point $X$ in 3D space, forward projection to camera coordinates is performed using the extrinsic matrix $d$: $\tilde{X}_c = d\tilde{X}_w$ [S12]. 2D pixel coordinates $x_c$ are obtained by normalizing homogeneous image coordinates $\tilde{x}_c = K\tilde{X}_c$ [S12]. Occlusion is estimated by grouping points projecting to the same pixel $(u,v)$ into set $P_{uv}$ and marking the point with the minimum $z$-value as non-occluded [S12]. Occluded voxels are filled with the average color of non-occluded views [S12].

## Operating characteristics
*   **Time Complexity:** $O(N)$ for $N$ points, as each point is transformed independently [S1, S2, S5, S7, S9, unofficial].
*   **Memory Complexity:** $O(N)$ to store the output coordinates and masks [S1, S2, S5, S7, S9, unofficial].
*   **Performance:** Highly parallelizable on GPUs due to independent point transformations [S2, S6, unofficial].
*   **Strengths:** Simple, efficient, and fundamental for visibility testing and feature retrieval [S1, S2, S5, unofficial][S10].
*   **Limitations:** Does not handle occlusion between points automatically (requires additional sorting or depth testing) [S12]. Does not account for perspective distortion in non-perspective cameras (e.g., parallel beam) without specific modifications [S1, S7, unofficial].

## Background
The method is a fundamental operation in computer graphics and vision, rooted in projective geometry [S10]. It is used in various applications including SLAM [S4, unofficial], NeRF rendering [S2, S6, unofficial], volume rendering [S1, S7, unofficial], and 3D feature extraction [S10, S11]. The specific implementations cited range from standard OpenGL-style projections [S8, unofficial] to custom CT scanner geometries [S7, unofficial] and neural rendering pipelines [S2, S6, unofficial].

## Sources
[S1] ufo-kit/tofu, https://github.com/ufo-kit/tofu, fetched 2026-10-26 (unofficial)
[S2] albertgassol1/vf-nerf, https://github.com/albertgassol1/vf-nerf, fetched 2026-10-26 (unofficial)
[S3] cvg/depthsplat, https://github.com/cvg/depthsplat, fetched 2026-10-27 (unofficial)
[S4] VladimirYugay/Gaussian-SLAM, https://github.com/VladimirYugay/Gaussian-SLAM, fetched 2026-10-27 (unofficial)
[S5] cvg/NoPoSplat, https://github.com/cvg/NoPoSplat, fetched 2026-10-27 (unofficial)
[S6] pulangk97/VoLoDSplat, https://github.com/pulangk97/VoLoDSplat, fetched 2026-10-27 (unofficial)
[S7] xmed-lab/DIF-Gaussian, https://github.com/xmed-lab/DIF-Gaussian, fetched 2026-10-27 (unofficial)
[S8] Image-Space Tensor Field Visualization Using a LIC-like Method, https://doi.org/10.1007/978-3-642-21608-4_11, fetched 2026-10-27 (unofficial)
[S9] mesh_to_sdf, https://github.com/marian42/mesh_to_sdf, fetched 2026-10-28 (unofficial)
[S10] GRF: Learning a General Radiance Field for 3D Representation and Rendering, https://doi.org/10.1109/iccv48922.2021.01490, fetched 2026-10-26
[S11] ViCA-NeRF: View-Consistency-Aware 3D Editing of Neural Radiance Fields, https://arxiv.org/abs/2402.00864v1, fetched 2026-10-26
[S12] A Comparative Assessment Of Implicit and Explicit Plenoptic Scene Representations, https://inria.hal.science/hal-04709909v1, fetched 2026-10-26
