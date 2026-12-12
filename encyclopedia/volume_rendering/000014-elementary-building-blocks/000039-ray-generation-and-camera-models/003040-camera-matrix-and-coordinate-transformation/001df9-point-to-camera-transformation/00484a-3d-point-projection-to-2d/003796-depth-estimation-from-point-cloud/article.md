# Depth Estimation from Point Cloud
Also called: Closest Point Depth Estimation
## Overview
This method generates a depth image at a novel viewpoint by projecting a pre-existing 3D point cloud onto the camera's image plane [S1]. It converts explicit geometric data into a depth map for novel view synthesis [S1]. It is distinguished from standard Multi-View Stereo (MVS) by relying on an explicit point cloud rather than volumetric optimization, and resolves pixel collisions by explicitly selecting the closest 3D point to the camera [S1].
## How it works
**Inputs:**
- A 3D point cloud $P = \{p_1, p_2, \dots, p_M\}$ [S1].
- Camera parameters defining the novel viewpoint [S1].
- Image dimensions $W \times H$ [S1].

**Outputs:**
- A depth image $D$ of size $W \times H$, where each pixel stores the distance from the camera center to the closest 3D point projecting to that pixel [S1].

**Data Structures:**
- Depth image $D$: A 2D array initialized to zero. Zero values indicate "holes" where no 3D points projected [S1].

**Steps:**
1. **Projection:** Project each 3D point $p_i \in P$ onto the 2D image plane of the novel viewpoint [S1].
2. **Collision Resolution:** For each pixel $(u, v)$, collect all 3D points that project to it [S1]. If multiple points map to the same pixel, select the point $p_{\text{closest}}$ with the minimum distance to the camera location [S1].
3. **Depth Assignment:** Set $D[u, v]$ to the distance of $p_{\text{closest}}$ from the camera [S1].
4. **Hole Identification:** Pixels with no corresponding 3D points retain their initial zero value, forming holes in the depth image [S1].

**Formulas:**
- Camera coordinate transformation: $p_c = R p_w + t$, where $p_w$ is the world point, $R$ is the rotation matrix, $t$ is the translation vector, and $p_c = (x_c, y_c, z_c)$ [G].
- Perspective projection: $u = f_x \frac{x_c}{z_c} + c_x$, $v = f_y \frac{y_c}{z_c} + c_z$, where $(f_x, f_y)$ are focal lengths and $(c_x, c_z)$ are principal points [G].
- Depth value: $d = z_c$ [G].

**Parameters:**
- Not given in the sources.

**Edge Cases and Pitfalls:**
- **Holes:** Pixels with zero values indicate missing 3D points [S1]. It is impossible to distinguish whether these holes represent background areas or missing foreground surface data due to limited point density [S1].
- **Precision:** Standard floating-point arithmetic is used for distance calculations [G].
- **Boundaries:** Points projecting outside the image bounds are handled by standard clipping or ignored during assignment [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def depth_estimation_from_point_cloud(points, K, R, t, W, H):
    # Initialize depth image with zeros [G]
    depth_map = [[0.0] * W for _ in range(H)]
    
    for p in points:
        # Transform to camera coordinates [G]
        p_cam = R @ p + t
        x, y, z = p_cam[0], p_cam[1], p_cam[2]
        
        # Discard points behind the camera [G]
        if z <= 0: continue
        
        # Project to pixel coordinates [G]
        u = int(K[0][0] * x / z + K[0][2])
        v = int(K[1][1] * y / z + K[1][2])
        
        # Check image bounds [G]
        if 0 <= u < W and 0 <= v < H:
            # Collision resolution: closest point wins [S1]
            if depth_map[v][u] == 0.0 or z < depth_map[v][u]:
                depth_map[v][u] = z
                
    return depth_map
```
## Subtopics

### [Triangulation for Closest Point](9933-triangulation-for-closest-point.md)
Computes 3D position via least-squares optimization of $N$ camera rays, using visibility masks for robustness. Chosen when multi-view consistency and occlusion handling are required over simple back-projection.

### [Dense Depth Estimation via Plane Sweep](10850-dense-depth-estimation-via-plane-sweep.md)
Reconstructs dense depth maps by sweeping virtual depth planes and evaluating photo-consistency on the GPU. Chosen when explicit volume generation is avoided and dense reconstruction from calibrated views is needed.

## Operating characteristics
**Measured Performance:**
- Achieves 31.44 dB PSNR on the Pavillon dataset, compared to 30.27 dB for standard MVS methods (using $\alpha = 1/2, N = 8$) [S1].

**Strengths and Limitations:**
- **Strengths:** Relies on explicit geometric structure [S1].
- **Limitations:** Produces holes when the point cloud is sparse [S1]. Cannot distinguish between background and missing foreground in holes [S1].

**When to Use:**
- When an explicit point cloud is available and a depth map for novel view synthesis is required [S1].

**When Not to Use:**
- When high-density, hole-free depth maps are needed without post-processing [S1].
## Background
This method is used in neural radiance field improvements and point cloud generation pipelines [S1]. It was described in the context of generating near-surface point clouds to improve novel view synthesis quality [S1].
## Sources
[S1] Improving Neural Radiance Fields Using Near-Surface Sampling with Point Cloud Generation, https://link.springer.com/article/10.1007/s11063-024-11654-5, fetched 2026-10-30
