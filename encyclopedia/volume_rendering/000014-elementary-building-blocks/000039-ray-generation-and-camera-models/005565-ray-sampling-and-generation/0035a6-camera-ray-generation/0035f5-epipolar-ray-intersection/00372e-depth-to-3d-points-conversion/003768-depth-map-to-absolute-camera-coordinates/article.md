# Depth Map to Absolute Camera Coordinates

Also called: 3D Point Cloud Generation via Back-projection, Depth Map Unprojection, RGBD to Point Cloud Back-Projection, camera back-projection, depth-to-3D conversion, depth2pc

## Overview
This method converts a 2D depth map and associated camera parameters into a 3D point cloud in absolute world coordinates by back-projecting each pixel into 3D space [S1, S3, S5, unofficial]. It solves the problem of establishing a geometric representation from sparse or dense RGB-D inputs, serving as the foundational step for subsequent differentiable rendering, multi-view fusion, and scene understanding [S1, S2, unofficial]. Unlike sibling methods that rely on explicit mesh extraction or virtual laser scans, this approach directly unprojects per-pixel depth and learned feature vectors into 3D space, preserving high-dimensional semantic information alongside geometry [S1, 16278-virtual-laser-scan-for-point-cloud-generation.md, unofficial].

## How it works
**Inputs:**
- Depth map $D'$ of size $H \times W$, where $d_{i,j}$ is the depth value at pixel $(i, j)$ [S5, unofficial].
- Camera intrinsic matrix $K$ (3x3), where $K_{0,0}=f_x, K_{1,1}=f_y, K_{0,2}=c_x, K_{1,2}=c_y$ [S2, S4, unofficial].
- Camera pose $T$ (or extrinsics), defined by rotation matrix $R$ and translation vector $t$, representing the transformation from world to camera or camera to world [S1, S4, unofficial].

**Outputs:**
- 3D point cloud $D \in \mathbb{R}^{H \times W \times 3}$ containing Cartesian coordinates in world space [S5, unofficial].
- Optional: Associated RGB color for each point [S1, unofficial].

**Data Structures:**
- Pixel grid indices: 1D arrays of shape $(H \times W,)$ representing $u$ and $v$ coordinates [S2, unofficial].
- Homogeneous coordinates: 4D vectors $[x, y, z, 1]^T$ used for affine transformations [S1, S5, unofficial].

**Steps:**

1. **Generate Pixel Grid:** Create 2D meshgrid coordinates $(u, v)$ for all pixels. In implementation, these are often flattened to 1D arrays `xx` and `yy` of shape `(height * width,)` [S2, S4, unofficial].

2. **Normalize Pixel Coordinates:** Convert pixel indices to normalized camera coordinates. Two common conventions exist:
   - **Convention A (Standard Pinhole):**
     $$x_c = (u - c_x) \frac{z}{f_x}, \quad y_c = (v - c_y) \frac{z}{f_y}, \quad z_c = z$$
     where $z$ is the depth value $d_{i,j}$ [S2, unofficial].
   - **Convention B (Normalized Device Coordinates):**
     $$x_{norm} = \frac{2u}{W-1} - 1, \quad y_{norm} = \frac{2v}{H-1} - 1$$
     These are then used in homogeneous camera space $p_{camera} = [x_{norm}, y_{norm}, d_{i,j}]^T$ [S5, unofficial]. Some implementations further scale depth using intrinsic elements $f_1, f_2$: $s_{d_{i,j}} = \frac{f_1 d_{i,j} + f_2}{d_{i,j}}$, resulting in $p'_{camera} = [x_{norm}, y_{norm}, s_{d_{i,j}}]^T$ [S5, unofficial].

3. **Form Homogeneous Camera Coordinates:** Construct the 3D point in camera space.
   - Using Convention A: $p_{cam} = [x_c, y_c, z_c, 1]^T$ [S2, unofficial].
   - Using Convention B: $p_{cam} = [x_{norm}, y_{norm}, s_{d_{i,j}}, 1]^T$ [S5, unofficial].

4. **Transform to World Coordinates:** Apply the inverse camera pose.
   - If the pose $T$ is given as World-to-Camera ($W2C$) with rotation $R_{w2c}$ and translation $t_{w2c}$:
     $$p_{world} = R_{w2c}^{-1} (p_{cam} - t_{w2c})$$
     Or explicitly for the 3D point $[x, y, z]^T$:
     $$\begin{bmatrix} x \\ y \\ z \end{bmatrix} = R^{-1} \left( d \cdot K^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} - t \right)$$
     where $R$ and $t$ are from the camera pose $T$ [S1, unofficial].
   - If the pose is Camera-to-World ($C2W$) with rotation $R_{c2w}$ and translation $t_{c2w}$:
     $$p_{world} = R_{c2w} \cdot p_{cam} + t_{c2w}$$
     In matrix form using homogeneous coordinates: $pts = (c2w @ pts4.T).T[:, :3]$ where $c2w$ is the 4x4 inverse of the world-to-camera matrix [S2, unofficial].
   - For Convention B with full projection transform matrix $T_{proj}$:
     $$p_{world} = T_{proj} \times [x_{norm}, y_{norm}, s_{d_{i,j}}, 1]^T$$
     Then discard the homogeneous coordinate: $D = p'_{world} = \frac{p_{world}[0:3]}{p_{world}[3]}$ [S5, unofficial].

5. **Append Color (Optional):** For each 3D point, append the RGB color value from the corresponding pixel in the input image to create a colored point cloud [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def depth_map_to_absolute_camera_coordinates(depth_map, intrinsics, camera_pose):
    """
    Convert a depth map to 3D world coordinates.
    
    Args:
        depth_map: np.ndarray of shape (H, W), depth values.
        intrinsics: np.ndarray of shape (3, 3), camera intrinsic matrix K.
        camera_pose: np.ndarray of shape (4, 4), camera-to-world transformation matrix.
                     If None, returns camera-space coordinates.
    
    Returns:
        points: np.ndarray of shape (H, W, 3), 3D points in world coordinates.
    """
    H, W = depth_map.shape
    
    # 1. Generate pixel grid
    # Create meshgrid of pixel coordinates
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    
    # Flatten to 1D arrays
    u_flat = u.flatten()
    v_flat = v.flatten()
    z_flat = depth_map.flatten()
    
    # 2. Normalize pixel coordinates to camera space
    # Extract intrinsic parameters
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]
    
    # Avoid division by zero
    fx = max(fx, 1e-6)
    fy = max(fy, 1e-6)
    
    # Calculate camera space coordinates (Convention A)
    x_cam = (u_flat - cx) * z_flat / fx
    y_cam = (v_flat - cy) * z_flat / fy
    z_cam = z_flat
    
    # Stack into homogeneous coordinates (H, W, 4)
    # pts_cam shape: (H*W, 4)
    pts_cam = np.stack([x_cam, y_cam, z_cam, np.ones_like(z_cam)], axis=-1)
    
    # 3. Transform to world coordinates
    if camera_pose is not None:
        # camera_pose is 4x4 C2W matrix
        # Transform: p_world = C2W * p_cam
        # pts_cam is (N, 4), camera_pose is (4, 4)
        pts_world_hom = (camera_pose @ pts_cam.T).T  # Shape (N, 4)
        points = pts_world_hom[:, :3]  # Discard homogeneous coordinate
    else:
        points = pts_cam[:, :3]
    
    # Reshape to (H, W, 3)
    points = points.reshape(H, W, 3)
    
    return points
```

**Parameters:**
- `intrinsics`: 3x3 camera intrinsic matrix $K$ [S2, unofficial].
- `camera_pose`: 4x4 transformation matrix from camera to world coordinates [S2, S5, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Depth:** Pixels with depth $0$ or near-zero values can cause division by zero or numerical instability. A small epsilon (e.g., $1e-8$) should be added to depth values or focal lengths [S4, unofficial].
- **Invalid Depth:** Depth maps often contain invalid values (e.g., 0, NaN, or max depth) for pixels with no valid measurement. These should be masked out before back-projection [S3, unofficial].
- **Coordinate System Mismatch:** Ensure consistency between the depth map's coordinate system (e.g., Z-forward vs Z-backward) and the camera pose definition [S1, S4, unofficial].
- **Precision:** Using single-precision floats for large scenes may lead to jittering in point clouds. Double precision is recommended for high-accuracy applications [S2, unofficial].

## Subtopics

### [Point Cloud Construction](13172-point-cloud-construction.md)
Point Cloud Construction converts 2D input views into 3D point clouds containing geometric positions and view-dependent semantic features. It solves the problem of representing complex scenes in a memory-efficient and scalable format, serving as the foundational representation for subsequent differentiable rendering and multi-view fusion. Unlike sibling methods that rely on explicit mesh extraction or virtual laser scans, this approach directly unprojects per-pixel depth and learned feature vectors into 3D space, preserving high-dimensional semantic information alongside geometry.

### [Virtual Laser Scan for Point Cloud Generation](16278-virtual-laser-scan-for-point-cloud-generation.md)
A method to generate a point cloud with normals from a mesh by rendering normal and depth buffers from a specific camera viewpoint and reprojecting the buffer data into world space. It differs from direct mesh sampling by relying on rasterization to handle visibility and occlusion, effectively acting as a "virtual laser scan" from a single viewpoint. It builds on [Depth Map to Absolute Camera Coordinates](7984-depth-map-to-absolute-camera-coordinates.md) by providing the specific reprojection logic required to convert rendered buffers into 3D points.

### [Lidar Depth Generation](17865-lidar-depth-generation.md)
Lidar Depth Generation converts accumulated 3D LiDAR points into pixel-aligned depth maps for synchronized RGB images. It projects LiDAR points from multiple time steps onto the 2D image plane, selecting the nearest point per pixel to handle sparsity.

### [Distance-from-Center (DFC) Map Generation](18869-distance-from-center-dfc-map-generation.md)
Distance-from-Center (DFC) map generation converts per-view depth maps into a global radial distance representation relative to a scene center. It solves the problem of separating foreground and background elements in outdoor scenes by providing a unified metric that is invariant to camera position. Unlike sibling methods that operate in local camera coordinates or raw point clouds, DFC maps express depth in a common global reference frame, enabling a single distance threshold to segment foreground and background regions across all views.

### [Gaussian Seeding](20988-gaussian-seeding.md)
Gaussian Seeding initializes the 3D Gaussian primitives for a SLAM or reconstruction system by sampling points from a ground truth depth map and camera pose. It solves the problem of establishing an initial point cloud representation that balances uniform spatial coverage with high-frequency detail preservation. It differs from simple uniform sampling by incorporating gradient-based pixel selection and handles submap initialization logic to manage memory constraints during incremental mapping.

### Mirror Plane Estimation via RANSAC
Estimates the mirror plane equation $\hat{\pi} = [n, o]$ in world coordinates using back-projected depth and normals from a single camera view, assuming the plane is calculated once during training [S6, unofficial]. After optimizing the 3D-GS scene with depth and normal regularization for a few thousand steps, a camera view containing a mirror is selected. The depth $\hat{D}$ and normal $\hat{N}$ maps of the mirror region are back-projected to world coordinates to get 3D mirror coordinates $\hat{C}$ and normal $\hat{N}_w$. The average of $\hat{N}_w$ is used as the plane normal $n$, and RANSAC estimates the robust plane equation $\hat{\pi}^T [x, y, z, -1] = 0$ [S6, unofficial]. The mirror plane calculation frequency is once during the full training procedure [S6, unofficial].

### Level-of-Detail Unprojection
An algorithm to generate per-image Sparse Voxel Octrees (SVOs) by unprojecting pseudo depth maps into 3D, adapting voxel resolution to the pixel's spatial footprint to enforce level awareness [S7, unofficial]. Input includes N calibrated images, camera parameters, pseudo depths, confidence maps, and estimated poses. Estimated poses are aligned to real poses using Umeyama alignment to obtain a similarity transform $(R_i, t_i, s)$, and the global scale $s$ is applied to pseudo depths $\tilde{D}_i$ [S7, unofficial]. For each pixel $p=(u,v)$, the 3D footprint is approximated by sampling the pixel center and four half-offset neighbors: $x(\cdot) = R_i^\top (\tilde{D}_i(u', v') K_i [u', v', 1]^\top - t_i)$, where $(u', v') \in \{(u, v), (u\pm0.5, v), (u, v\pm0.5)\}$ [S7, unofficial]. The spatial footprint area $A_{i,p}$ is approximated by the cross product of neighbor offsets: $A_{i,p} \approx (x_{u+0.5} - x_{u-0.5}) \times (x_{v+0.5} - x_{v-0.5})$ [S7, unofficial]. The voxel level $\ell_{i,p}$ is selected as the largest level (smallest voxel) covering the footprint: $\ell_{i,p} = \max\{ \ell \mid s^{2^\ell} \ge A_{i,p} \}$, where $s_\ell = S/2^\ell$ is the voxel size at level $\ell$ [S7, unofficial]. Voxels are initialized with color and zero-degree spherical harmonic coefficient following 3DGS [16]. Merging enforces a minimum occupancy constraint: $n_{req}(v') = 2^{\max(\ell_{min}(v')-\ell', 0)+1}$, where $\ell_{min}(v') = \min \ell_k$ for $v_k \in V_{v'}$ [S7, unofficial].

### Depth-to-Gaussian Reconstruction
Initializes a cloud by extracting $f_x, f_y, c_x, c_y$ from the 3x3 camera intrinsic matrix and $H, W$ from the depth map [S8, unofficial]. Depth is normalized: if $d_{max} - d_{min} > 10^{-6}$, $depth_{normalized} = (depth\_map - d_{min}) / (d_{max} - d_{min})$, else $depth_{normalized} = depth\_map$. Then scaled: $depth_{scaled} = 0.5 + depth_{normalized} \times 2.5$ (range 0.5 to 3.0 meters) [S8, unofficial]. Color is extracted from the image; if max(color) > 1.0, it is divided by 255.0, else default to [0.5, 0.5, 0.5] [S8, unofficial]. Scale is computed as $s = scale\_base \times (1.0 + d \times 0.5)$, creating a scale vector $[s, s, s]$ [S8, unofficial]. Points are created with position $[X, Y, Z]$, color, scale vector, and opacity [S8, unofficial].

### SA-Points Generation (Depth-Anything-v3)
Generates 3D points using Depth-Anything-v3 (DA-v3) which predicts 3D geometry and per-point confidence, aligned to COLMAP frame via Umeyama algorithm [S9]. Uses all eight extrapolated views (all combinations of $\pm x$ and $\pm y$ perturbations) jointly with the training view [S9]. Processes these views jointly using the pretrained DA-v3 model (DA3NESTED-GIANT-LARGE) [S9]. Aligns predicted depth points to the COLMAP reference frame using the Umeyama algorithm [S9]. Filters out depth points with confidence below 1.0 [S9]. The Umeyama alignment fails when only a single extrapolated view is used [S9].

## Operating characteristics
- **Time Complexity:** $O(H \times W)$ per view, as each pixel is processed independently [S1, S5, unofficial].
- **Memory Complexity:** $O(H \times W \times 3)$ for storing the 3D points, plus $O(H \times W \times 3)$ if colors are stored [S1, S5, unofficial].
- **Measured Performance:** Performance depends on the resolution of the depth map and the efficiency of the matrix operations. GPU acceleration (e.g., using PyTorch or CUDA) is typically employed for large images [S2, S4, unofficial].
- **Scaling:** Scales linearly with the number of pixels and the number of input views [S1, unofficial].
- **Strengths:** Simple to implement, computationally efficient, preserves high-dimensional semantic information when combined with color/feature maps [S1, unofficial].
- **Limitations:** Sensitive to depth errors and noise; does not handle occlusions or multi-view consistency inherently; requires accurate camera intrinsics and poses [S1, S3, unofficial].
- **When to Use:** When a quick geometric initialization is needed from RGB-D data, or as a preprocessing step for more complex reconstruction pipelines [S1, S2, unofficial].
- **When Not to Use:** When high-precision geometric consistency across multiple views is required without further refinement, or when depth data is sparse and unreliable [S1, S3, unofficial].

## Background
The method originates from the standard pinhole camera model and is widely used in computer vision for 3D reconstruction from stereo or RGB-D images [S1, S5, unofficial]. It has been adopted in various recent works on 3D Gaussian Splatting and point cloud processing, such as Point Cloud Unsupervised Pre-training via 3D Gaussian Splatting [S1, unofficial], SplaTAM [S2, unofficial], InstantSplat [S3, unofficial], and AtomGS [S5, unofficial]. The technique is fundamental for initializing point-based representations in neural rendering and 3D scene understanding tasks [S1, S2, unofficial].

## Sources
[S1] Point Cloud Unsupervised Pre-training via 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2411.18667, fetched 2026-10-26 (unofficial)
[S2] spla-tam/SplaTAM, https://github.com/spla-tam/SplaTAM, fetched 2026-10-27 (unofficial)
[S3] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S4] YaourtB/GPS_plus, https://github.com/YaourtB/GPS_plus, fetched 2026-10-27 (unofficial)
[S5] AtomGS: Atomizing Gaussian Splatting for High-Fidelity Radiance Field, https://core.ac.uk/works/391753628, fetched 2026-10-30 (unofficial)
[S6] Gaussian Splatting in Mirrors: Reflection-Aware Rendering via Virtual Camera Optimization, https://doi.org/10.48550/arxiv.2410.01614, fetched 2026-10-26 (unofficial)
[S7] Advancing Structured Priors for Sparse-Voxel Surface Reconstruction, https://doi.org/10.48550/arxiv.2601.17720, fetched 2026-10-26 (unofficial)
[S8] Laityperfect7/GaussianScan-Recon, https://github.com/Laityperfect7/GaussianScan-Recon, fetched 2026-10-27 (unofficial)
[S9] SA-ResGS: Self-augmented Residual 3D Gaussian Splatting for Next Best View Selection, https://doi.org/10.1007/978-3-032-37013-6_17, fetched 2026-10-29
