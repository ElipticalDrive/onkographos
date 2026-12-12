# Fixed-size initialization from RGB-D backprojection

Also called: Explicit Geometry Recovery, RGB-D Back-Projection to Point Cloud, RGBD Backprojection

## Overview
This method converts rendered canonical radiance fields (color and depth maps) into 3D point clouds for explicit geometry extraction [S2, S3]. It serves as a bridge between implicit neural representations and explicit mesh-based simulation inputs [S2].

## How it works
**Inputs:**
- Optimized canonical radiance field (implicit representation) [S2, S3].
- Camera intrinsics (principal point $C_x, C_y$, focal length $f$) [S2].
- Camera extrinsics (pose matrices for the views used to render) [S2].
- Image dimensions (width $W$, height $H$) [G].

**Outputs:**
- Colored 3D point cloud $\mathcal{P} = \{(x_i, y_i, z_i, r_i, g_i, b_i)\}$ [S2].

**Data Structures:**
- Point Cloud: A list or array of tuples containing 3D coordinates $(x, y, z)$ and RGB color values [G].
- Depth Map: A 2D array of depth values $\hat{\mathbf{D}}$ aligned with the image grid [G].
- Color Map: A 2D array of RGB values aligned with the image grid [G].

**Parameters:**
- $ds$: Image downsampling factor applied during projection to control initial point density [S1, unofficial].
- $stride\_ratio$: Uniform subsampling stride applied to valid depth points to regulate point count [S1, unofficial].
- $\xi$: Width of the transfer function, empirically set to 1 [S3].

**Steps:**
1. **Render RGB-D Maps:** Render the optimized radiance field to obtain color and depth maps for the specified camera views [S2, S3].
2. **Smooth Depth Maps:** Apply bilateral filtering to the rendered depth maps to reduce noise [S2, S3].
3. **Downsample Images (Optional):** If generating large-scale initializations, downsample input images by a factor $ds$ during the projection step to reduce point density [S1, unofficial].
4. **Backproject to 3D:** For each pixel $(P_u, P_v)$ in the depth map with depth value $\hat{\mathbf{D}}$, compute the 3D point $(x, y, z)$ using the camera intrinsics [S2]:
   $$
   (x, y, z) = \left( \frac{\hat{\mathbf{D}}(P_u - C_x)}{f}, \frac{\hat{\mathbf{D}}(P_v - C_y)}{f}, \hat{\mathbf{D}} \right)
   $$
   where $(C_x, C_y)$ is the principal point and $f$ is the focal length [S2].
5. **Subsample Points:** Uniformly subsample the valid depth points using a stride ratio to further control the point count [S1, unofficial].
6. **Filter Point Cloud (Optional):** Apply bilateral filtering to the generated point clouds to smooth them [S2].
7. **Scale Reduction (Optional):** To derive smaller initializations (e.g., 102M or 25M points) from a larger one (e.g., 1B points), uniformly downsample the generated point cloud [S1, unofficial]. This ensures all scales share the same underlying geometry distribution [S1, unofficial].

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
        points: List of (x, y, z) tuples.
        colors: List of (r, g, b) tuples.
    """
    # [G] Standard radiance field rendering to depth and color maps
    def render_rgbd(field, pose):
        pass
    # [G] Standard downsampling operation
    def downsample(arr, factor):
        pass
    # [G] Standard bilateral filtering for depth smoothing
    def bilateral_filter(arr, sigma_s=2.0, sigma_r=0.1):
        pass

    points = []
    colors = []
    Cx = intrinsics['Cx']
    Cy = intrinsics['Cy']
    f = intrinsics['f']

    for pose in extrinsics:
        depth_map, color_map = render_rgbd(radiance_field, pose)
        depth_map = bilateral_filter(depth_map)
        if ds > 1:
            depth_map = downsample(depth_map, ds)
            color_map = downsample(color_map, ds)
        H = len(depth_map)
        W = len(depth_map[0])

        for i in range(H):
            for j in range(W):
                d = depth_map[i][j]
                if d > 0:
                    u = float(j)
                    v = float(i)
                    x = d * (u - Cx) / f
                    y = d * (v - Cy) / f
                    z = d
                    r, g, b = color_map[i][j]
                    points.append((x, y, z))
                    colors.append((r, g, b))

    if stride_ratio > 1:
        points = points[::stride_ratio]
        colors = colors[::stride_ratio]

    return points, colors
```

**Edge Cases and Pitfalls:**
- **Scale Consistency:** When deriving smaller initializations from larger ones, uniform downsampling is critical to maintain the same geometry distribution [S1, unofficial].
- **Intrinsic Calibration:** Accurate intrinsics are required; errors in $C_x, C_y, f$ lead to geometric distortions [G].
- **Occlusions:** Rendered depth maps may contain occlusion artifacts; bilateral filtering helps smooth these [S2, S3].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:** Used to generate initializations of ~25M, ~102M, and ~1.1B points [S1, unofficial].
- **Strengths:** Provides explicit geometry from implicit fields; allows for scalable initialization by controlling point count via downsampling and stride [S1, unofficial][S2].
- **Limitations:** Requires a trained radiance field; quality depends on the accuracy of the rendered depth maps [S2].
- **When to Use:** When explicit geometry is needed for simulation (e.g., MPM, FEM) from a neural rendering model [S2].
- **When Not to Use:** Not given in the sources. [G]

## Background
Originated in the context of surgical simulation and neural rendering [S2, S3]. The method was proposed to extract explicit geometry from implicit radiance fields for use in deformable object simulations using MPM or FEM [S2]. It has been applied in endoscopic surgery reconstruction [S2, S3] and scalable 3D Gaussian Splatting training [S1, unofficial].

## Sources
[S1] TideGS: Scalable Training of Over One Billion 3D Gaussian Splatting Primitives via Out-of-Core Optimization, https://doi.org/10.48550/arxiv.2605.20150, fetched 2026-10-26 (unofficial)
[S2] Efficient EndoNeRF reconstruction and its application for data-driven surgical simulation., https://doi.org/10.1007/s11548-024-03114-1, fetched 2026-10-26
[S3] Neural Rendering for Stereo 3D Reconstruction of Deformable Tissues in Robotic Surgery, https://doi.org/10.1007/978-3-031-16449-1_41, fetched 2026-10-26
