# Mesh Extraction via Poisson Reconstruction

Also called: Poisson Mesh Extraction, Poisson Reconstruction from Gaussians, Poisson Surface Reconstruction

## Overview
This method extracts a textured mesh from an optimized 3D Gaussian Splatting (3DGS) scene by converting rendered 2D depth and normal maps into a 3D oriented point cloud, which is then reconstructed into a surface using Poisson surface reconstruction [S1][S3, unofficial]. It differs from implicit field-based siblings like [Gaussian Opacity Fields (GOF) Mesh Extraction](3692-gaussian-opacity-fields-gof-mesh-extraction.md) by relying on explicit geometric back-projection rather than density thresholding, and from [Distance-based Gaussian Splatting](7411-distance-based-gaussian-splatting.md) by not requiring distance-field regularization during training [G].

## How it works
**Inputs:** An optimized set of 3D Gaussians $\mathcal{G} = \{G_i\}_{i=1}^M$, where each $G_i$ has position $\mathbf{p}_i$, covariance $\mathbf{\Sigma}_i$, opacity $\alpha_i$, and color attributes [G]. A set of training views with known camera poses and intrinsics [G].

**Outputs:** A textured mesh [S1][S3, unofficial].

**Data Structures:**
1. **Rendered Depth Map:** A 2D array $D \in \mathbb{R}^{H \times W}$ storing the median depth of splats projected to each pixel [S3, unofficial].
2. **Rendered Normal Map:** A 2D array $N \in \mathbb{R}^{H \times W \times 3}$ storing the surface normal in camera space for each pixel [S3, unofficial].
3. **Oriented Point Cloud:** A list of points containing 3D positions, normals, and RGB colors generated from the aligned Gaussians [S3, unofficial].

**Steps:**
1. **Render Depth:** For each training view, project all 3D Gaussians to 2D. The projected 2D covariance is computed as $\mathbf{\hat{\Sigma}}_i = J W \mathbf{\Sigma}_i W^T J^T$, where $J$ is the Jacobian of the affine approximation of the projection and $W$ is the rotation part of the extrinsic matrix [S3, unofficial]. Render the depth map $D$ by computing the median depth value of all splats contributing to each pixel [S3, unofficial].
2. **Derive Normals:** Convert the rendered depth map $D$ back into 3D space to derive the corresponding normal map $N$ [S3, unofficial].
3. **Back-Project to Point Cloud:** For each pixel $(u, v)$ in the training views:
   * Retrieve the depth $d = D[u, v]$ and normal $\mathbf{n}_{cam} = N[u, v]$ [S3, unofficial].
   * Unproject the pixel coordinates and depth to obtain the 3D position $\mathbf{x}$ in world space [G].
   * Transform the normal $\mathbf{n}_{cam}$ to world space [G].
   * Retrieve the color $\mathbf{c}$ from the RGB image at $(u, v)$ [S3, unofficial].
   * Collect the 3D position, transformed normal, and RGB color for each pixel to form the oriented colored point cloud [S3, unofficial].
4. **Poisson Reconstruction:** Input the oriented colored point cloud into the Poisson extraction method to create the textured mesh [S3, unofficial].

**Parameters:**
* **Depth Level:** The depth of the octree used in Poisson reconstruction [S1]. Typical value: 9 [S1].
* **Point Count:** The number of points in the input cloud [S1]. Typical value: 2 million [S1].

**Edge Cases:** Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_mesh(gaussians, training_views, depth_level=9, target_points=2000000):
    point_cloud = []
    for view in training_views:
        # 1. Render depth map using median splat depth [S3, unofficial]
        depth_accum = {}
        for G in gaussians:
            # Transform to camera space
            p_cam = view.R @ G.p + view.t
            # Project to 2D using Jacobian of affine projection [S3, unofficial]
            center_2d = view.J @ (view.W @ G.p + view.t)
            # Determine pixel coverage from 2D covariance [G]
            cov_2d = view.J @ view.W @ G.Sigma @ view.W.T @ view.J.T
            for u, v in projected_pixels(center_2d, cov_2d):
                depth_accum.setdefault((u, v), []).append(p_cam[2])
        depth_map = {k: median(v) for k, v in depth_accum.items()}

        # 2. Derive normal map from depth map [S3, unofficial]
        normal_map = {}
        for (u, v), d in depth_map.items():
            d_right = depth_map.get((u + 1, v), d)
            d_down = depth_map.get((u, v + 1), d)
            dx = d_right - d
            dy = d_down - d
            n_cam = normalize([-dx, -dy, 1.0])
            normal_map[(u, v)] = n_cam

        # 3. Back-project to 3D point cloud
        for (u, v), d in depth_map.items():
            n_cam = normal_map[(u, v)]
            x_world = unproject_pixel(view, u, v, d)
            n_world = view.R @ n_cam
            c = view.rgb_image[u, v]
            point_cloud.append((x_world, n_world, c))

        # 4. Poisson reconstruction [S3, unofficial]
        # Call standard Poisson surface reconstruction solver [G]
        pass
    return point_cloud

def projected_pixels(center, cov):
    # Compute bounding box from 2D Gaussian covariance [G]
    std_x = (cov[0][0] ** 0.5) * 3.0
    std_y = (cov[1][1] ** 0.5) * 3.0
    u_min, u_max = int(center[0] - std_x), int(center[0] + std_x)
    v_min, v_max = int(center[1] - std_y), int(center[1] + std_y)
    return [(u, v) for u in range(u_min, u_max + 1) for v in range(v_min, v_max + 1)]

def median(values):
    s = sorted(values)
    return s[len(s) // 2]

def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2) ** 0.5
    return [x / mag for x in v]

def unproject_pixel(view, u, v, d):
    # Standard camera unprojection using intrinsics and extrinsics [G]
    x_cam = (u - view.K[0][2]) * d / view.K[0][0]
    y_cam = (v - view.K[1][2]) * d / view.K[1][1]
    z_cam = d
    p_cam = [x_cam, y_cam, z_cam]
    # Inverse extrinsic: [R|t] -> R^T, -R^T t
    p_world = view.R.T @ (p_cam - view.t)
    return p_world
```

## Subtopics

### Screened Poisson Equation Framework
A framework introduced by Mechrez et al. that effectively preserves structural fidelity while achieving stylization [S4].

## Operating characteristics
* **Time Complexity:** Not given in the sources [S1][S2, unofficial][S3, unofficial].
* **Memory Complexity:** Not given in the sources [S1][S2, unofficial][S3, unofficial].
* **Performance:** Fast and scalable, preserving details better than the Marching Cubes algorithm usually applied to extract meshes from Neural SDFs [S2, unofficial].
* **Strengths:** Simple pipeline leveraging existing Poisson solvers; produces watertight meshes [S1][S2, unofficial].
* **Limitations:** Not given in the sources [S1][S2, unofficial][S3, unofficial].
* **When to use:** When a textured mesh is required from a 3DGS model and training data includes depth/normal priors [S1][S3, unofficial].
* **When not to use:** Not given in the sources [S1][S2, unofficial][S3, unofficial].

## Background
Originated from the application of Poisson surface reconstruction to 3DGS scenes, as described in DN-Splatter [S1] and SuGaR [S2, unofficial]. The method leverages geometric regularization from depth and normal priors during optimization to align Gaussian positions with the scene surface [S1].

## Sources
[S1] DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing, https://doi.org/10.1109/wacv61041.2025.00241, fetched 2026-10-26
[S2] Anttwo/SuGaR, https://github.com/Anttwo/SuGaR, fetched 2026-10-26 (unofficial)
[S3] AtomGS: Atomizing Gaussian Splatting for High-Fidelity Radiance Field, https://core.ac.uk/works/391753628, fetched 2026-10-30 (unofficial)
[S4] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
