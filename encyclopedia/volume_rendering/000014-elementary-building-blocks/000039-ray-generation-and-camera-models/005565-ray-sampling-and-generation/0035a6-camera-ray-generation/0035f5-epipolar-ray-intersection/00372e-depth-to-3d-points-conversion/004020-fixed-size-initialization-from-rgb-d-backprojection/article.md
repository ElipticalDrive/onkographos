# Fixed-size initialization from RGB-D backprojection

Also called: Explicit Geometry Recovery, RGB-D Back-Projection to Point Cloud, RGBD Backprojection

## Overview
This method converts rendered canonical radiance fields (color and depth maps) into 3D point clouds for explicit geometry extraction [S2]. It differs from sibling methods by starting from optimized implicit fields rather than raw sensor data or global scene construction, allowing for the generation of dense, consistent point clouds from a single trained model [S2]. It serves as a bridge between implicit neural representations and explicit mesh-based simulation inputs [S2].

## How it works
**Inputs:**
- Optimized canonical radiance field (implicit representation).
- Camera intrinsics (principal point $C_x, C_y$, focal length $f$).
- Camera extrinsics (pose matrices for the views used to render).
- Image dimensions (width $W$, height $H$).

**Outputs:**
- Colored 3D point cloud $\mathcal{P} = \{(x_i, y_i, z_i, r_i, g_i, b_i)\}$.

**Data Structures:**
- Point Cloud: A list or array of tuples containing 3D coordinates $(x, y, z)$ and RGB color values.
- Depth Map: A 2D array of depth values $\hat{\mathbf{D}}$ aligned with the image grid.
- Color Map: A 2D array of RGB values aligned with the image grid.

**Parameters:**
- $ds$: Image downsampling factor applied during projection to control initial point density [S1, unofficial].
- $stride\_ratio$: Uniform subsampling stride applied to valid depth points to regulate point count [S1, unofficial].
- $\xi$: Width of the transfer function, empirically set to 1 [S3].

**Steps:**
1. **Render RGB-D Maps:** Render the optimized radiance field to obtain color and depth maps for the specified camera views [S2].
2. **Smooth Depth Maps:** Apply bilateral filtering to the rendered depth maps to reduce noise [S2, S3].
3. **Downsample Images (Optional):** If generating large-scale initializations, downsample input images by a factor $ds$ during the projection step to reduce point density [S1, unofficial].
4. **Backproject to 3D:** For each pixel $(P_u, P_v)$ in the depth map with depth value $\hat{\mathbf{D}}$, compute the 3D point $(x, y, z)$ using the camera intrinsics [S2]:
   $$
   (x, y, z) = \left( \frac{\hat{\mathbf{D}}(P_u - C_x)}{f}, \frac{\hat{\mathbf{D}}(P_v - C_y)}{f}, \hat{\mathbf{D}} \right)
   $$
   where $(C_x, C_y)$ is the principal point and $f$ is the focal length [S2].
5. **Subsample Points:** Uniformly subsample the valid depth points using a stride ratio to further control the point count [S1, unofficial].
6. **Filter Point Cloud (Optional):** Apply bilateral filtering to the generated point clouds to smooth them [S2].
7. **Scale Reduction (Optional):** To derive smaller initializations (e.g., 102M or 25M points) from a larger one (e.g., 1B points), uniformly downsample the generated point cloud. This ensures all scales share the same underlying geometry distribution [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fixed_size_initialization(radiance_field, intrinsics, extrinsics, ds=1, stride_ratio=1):
    """
    Convert radiance field to point cloud via RGB-D backprojection.
    
    Args:
        radiance_field: Optimized implicit radiance field model.
        intrinsics: Dict with keys 'Cx', 'Cy', 'f'.
        extrinsics: List of camera pose matrices.
        ds: Image downsampling factor.
        stride_ratio: Subsampling stride for valid points.
        
    Returns:
        points: Array of shape (N, 3) for 3D coordinates.
        colors: Array of shape (N, 3) for RGB values.
    """
    points = []
    colors = []
    
    Cx = intrinsics['Cx']
    Cy = intrinsics['Cy']
    f = intrinsics['f']
    
    for pose in extrinsics:
        # Step 1: Render RGB-D maps
        # Note: Implementation of render depends on the specific radiance field library.
        # We assume a function that returns depth map and color map given pose and field.
        depth_map, color_map = render_rgbd(radiance_field, pose)
        
        # Step 2: Smooth depth maps
        # Bilateral filtering reduces noise while preserving edges.
        depth_map = bilateral_filter(depth_map)
        
        # Step 3: Downsample images if ds > 1
        if ds > 1:
            depth_map = downsample(depth_map, ds)
            color_map = downsample(color_map, ds)
            
        # Get image dimensions after downsampling
        H, W = depth_map.shape
        
        # Step 4 & 5: Backproject and Subsample
        # Create grid of pixel coordinates
        u_coords, v_coords = np.meshgrid(np.arange(W), np.arange(H))
        
        # Flatten arrays
        u_flat = u_coords.flatten()
        v_flat = v_coords.flatten()
        d_flat = depth_map.flatten()
        c_flat = color_map.reshape(-1, 3)
        
        # Filter valid depth points (depth > 0)
        valid_mask = d_flat > 0
        u_valid = u_flat[valid_mask]
        v_valid = v_flat[valid_mask]
        d_valid = d_flat[valid_mask]
        c_valid = c_flat[valid_mask]
        
        # Apply stride ratio
        if stride_ratio > 1:
            indices = np.arange(0, len(d_valid), stride_ratio)
            u_valid = u_valid[indices]
            v_valid = v_valid[indices]
            d_valid = d_valid[indices]
            c_valid = c_valid[indices]
            
        # Compute 3D coordinates
        # Formula: x = D * (u - Cx) / f, y = D * (v - Cy) / f, z = D
        x = d_valid * (u_valid - Cx) / f
        y = d_valid * (v_valid - Cy) / f
        z = d_valid
        
        # Combine into points and colors
        pts = np.stack([x, y, z], axis=1)
        cols = c_valid
        
        points.append(pts)
        colors.append(cols)
        
    # Concatenate all points from all views
    all_points = np.vstack(points)
    all_colors = np.vstack(colors)
    
    # Step 6: Filter point cloud (optional, if not done per-view)
    # all_points = bilateral_filter_point_cloud(all_points)
    
    return all_points, all_colors
```

**Edge Cases and Pitfalls:**
- **Invalid Depth:** Depth values $\le 0$ or $\infty$ must be filtered out before backprojection [S1, unofficial].
- **Occlusions:** Rendered depth maps may contain occlusion artifacts. Bilateral filtering helps smooth these [S2, S3].
- **Scale Consistency:** When deriving smaller initializations from larger ones, uniform downsampling is critical to maintain the same geometry distribution [S1, unofficial].
- **Intrinsic Calibration:** Accurate intrinsics are required. Errors in $C_x, C_y, f$ lead to geometric distortions [S2, S3].

## Subtopics

### [Depth Map to Absolute Camera Coordinates](7984-depth-map-to-absolute-camera-coordinates.md)
Converts depth maps to absolute camera coordinates. Choose when you have raw depth maps and need absolute positioning without implicit field rendering.

### [Point Cloud Generation and Refinement](8042-point-cloud-generation-and-refinement.md)
Generates and refines point clouds. Choose when you need iterative refinement of point clouds beyond simple backprojection.

### [Global Scene Point Cloud Construction](8454-global-scene-point-cloud-construction.md)
Constructs global scene point clouds. Choose when integrating multiple views into a single global coordinate system.

### [Voxel Initialization via PI3](19123-voxel-initialization-via-pi3.md)
Initializes voxels using PI3. Choose when voxel-based representation is preferred over point clouds.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of pixels in the rendered images and the number of views. Downsampling and subsampling reduce the effective number of points [S1, unofficial].
- **Memory Complexity:** Proportional to the number of points in the output cloud. A 1B-point cloud requires significant memory, necessitating out-of-core optimization for training [S1, unofficial].
- **Measured Performance:** Used to generate initializations of ~25M, ~102M, and ~1.1B points [S1, unofficial].
- **Strengths:** Provides explicit geometry from implicit fields; allows for scalable initialization by controlling point count via downsampling and stride [S1, unofficial][S2].
- **Limitations:** Requires a trained radiance field; quality depends on the accuracy of the rendered depth maps [S2].
- **When to Use:** When explicit geometry is needed for simulation (e.g., MPM, FEM) from a neural rendering model [S2].
- **When Not to Use:** When raw sensor data is available and no implicit field is trained; when real-time performance is critical and point cloud generation is too slow.

## Background
Originated in the context of surgical simulation and neural rendering [S2, S3]. The method was proposed to extract explicit geometry from implicit radiance fields for use in deformable object simulations using MPM or FEM [S2]. It has been applied in endoscopic surgery reconstruction [S2, S3] and scalable 3D Gaussian Splatting training [S1, unofficial].

## Sources
[S1] TideGS: Scalable Training of Over One Billion 3D Gaussian Splatting Primitives via Out-of-Core Optimization, https://doi.org/10.48550/arxiv.2605.20150, fetched 2026-10-26 (unofficial)
[S2] Efficient EndoNeRF reconstruction and its application for data-driven surgical simulation., https://doi.org/10.1007/s11548-024-03114-1, fetched 2026-10-26
[S3] Neural Rendering for Stereo 3D Reconstruction of Deformable Tissues in Robotic Surgery, https://doi.org/10.1007/978-3-031-16449-1_41, fetched 2026-10-26
