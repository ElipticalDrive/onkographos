# RaDe-GS Rasterized Depth and Normal Computation

Also called: RaDe-GS

## Overview
RaDe-GS is a method for deriving rasterized depth and normal maps directly from 3D Gaussian splats by exploiting the planar property of intersection points in ray space, allowing direct integration into existing Gaussian Splatting pipelines [S1]. It differs from NeRF-based implicit methods that use Signed Distance Fields (SDF) to represent the scene and transform SDF to opacity for ray-tracing by utilizing explicit rasterized depth and normal maps from Gaussian splats [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of 3D Gaussians (centers, covariances, opacities, spherical harmonics coefficients), training images with known camera poses, and a sparse point cloud generated via COLMAP [S1].
*   **Outputs:** Rasterized depth map, rasterized normal map, and optimized 3D Gaussian parameters [S1].

**Data Structures:**
*   **3D Gaussian:** Defined by center $\mathbf{u}_c = (u_c, v_c, t_c)^\top$ in ray space, covariance matrix, opacity, and color [S1].
*   **Ray Space Coordinates:** The local affine transformation $\mathbf{J}$ maps camera space to ray space [S1].
*   **CUDA Kernels:** Customized kernels are used for rasterized depth, normal map computations, and regularization terms, built upon the public code of 3D Gaussian Splatting [S1].

**Numbered Steps:**

1.  **Initialization:** Generate a sparse point cloud for each scene using COLMAP given the camera poses [S1].
2.  **Photometric Training:** Train the 3D Gaussians using only rendering losses (photometric loss $\mathcal{L}_c$) for 15,000 iterations [S1].
3.  **Geometry-Aware Training:** Optimize the result further with depth and normal constraints for another 15,000 iterations [S1].
    *   During this phase, detach the gradient propagation of the blending weight $\omega$ when calculating the depth distortion loss [S1].
    *   Set weight parameters $w_d = 100$ and $w_n = 5$ [S1].
4.  **Mesh Extraction:** Render depth maps for all training views [S1]. Construct a Truncated Signed Distance Field (TSDF) [S1]. Extract the mesh using the Marching Cubes algorithm [S1].

**Formulas and Definitions:**

*   **Ray Space Plane Equation:**
    The intersection points between a Gaussian splat and a bundle of light rays lie on a plane in ray space [S1].
    Let $\mathbf{u}_c = (u_c, v_c, t_c)^\top$ be the Gaussian center [S1].
    Let $\mathbf{p}$ contain the first two components of $\hat{\mathbf{p}}$ [S1].
    Define $\mathbf{q}$ as:
    $$ \mathbf{q} = \frac{t_c}{z_c} \mathbf{p} $$
    where $\mathbf{q}$ is a 2D vector derived from the Gaussian center and projection parameters [S1].
    The plane equation for all intersection points is:
    $$ (\mathbf{u} - \mathbf{u}_c) = \begin{pmatrix} -\Delta u \\ -\Delta v \\ (\Delta u - \Delta v) \mathbf{q}^\top \end{pmatrix} $$
    where $\mathbf{u}$ is a point on the plane in ray space [S1].

*   **Ray Space Normal:**
    The vector $\mathbf{q} - \mathbf{1}$ is normal to the plane formed by all intersection points, where $\mathbf{1}$ is a vector of ones [S1].
    The normal pointing toward the image plane is:
    $$ \mathbf{n}' = -(\mathbf{q} - \mathbf{1})^T $$
    Here, $\mathbf{n}'$ is a $3 \times 1$ vector since $\mathbf{q}$ is a $1 \times 2$ vector [S1].

*   **Camera Space Normal:**
    Transform the ray-space normal $\mathbf{n}'$ to camera-space normal $\mathbf{n}$ using the local affine matrix $\mathbf{J}$:
    $$ \mathbf{n} = \mathbf{J}^\top \mathbf{n}' $$
    After transformation, the vector $\mathbf{n}$ is normalized to unit length [S1].

*   **Loss Functions:**
    *   **Depth Distortion Loss:** Minimizes disparity between depths of different Gaussian splats on a ray [S1].
        $$ \mathcal{L}_d = \sum_{i,j} \omega_i \omega_j (d_i - d_j)^2 $$
        where $\omega_i$ is the blending weight of the $i$-th Gaussian and $d_i$ is its depth [S1].
    *   **Normal Consistency Loss:** Ensures Gaussian splats align with the surface [S1].
        $$ \mathcal{L}_n = \sum_i \omega_i (1 - \mathbf{n}_i^\top \tilde{\mathbf{n}}) $$
        where $\mathbf{n}_i$ is the Gaussian normal, and $\tilde{\mathbf{n}}$ is the surface normal obtained by applying finite-difference on the depth map [S1].
    *   **Total Loss:**
        $$ \mathcal{L} = \mathcal{L}_c + w_d \mathcal{L}_d + w_n \mathcal{L}_n $$
        where $\mathcal{L}_c$ is the photometric loss [S1].

**Parameters:**
*   $w_d = 100$ [S1].
*   $w_n = 5$ [S1].
*   Iterations: 15k for photometric training, 15k for geometry-aware training [S1].

**Edge Cases and Pitfalls:**
*   Gradient propagation of the blending weight $\omega$ must be detached when calculating depth distortion loss to ensure stability [S1].
*   The method assumes the local affine transformation assumption, which is standard in Gaussian Splatting [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def project_gaussian_2d(gaussian, camera):
    cx, cy = camera.project(gaussian.center)
    cov2d = gaussian.covariance_2d
    sigma_x = math.sqrt(abs(cov2d[0][0]))
    sigma_y = math.sqrt(abs(cov2d[1][1]))
    return (cx - 3*sigma_x, cy - 3*sigma_y, cx + 3*sigma_x, cy + 3*sigma_y)

def evaluate_2d_gaussian(gaussian, x, y):
    dx = x - gaussian.center[0]
    dy = y - gaussian.center[1]
    cov2d = gaussian.covariance_2d
    det = cov2d[0][0] * cov2d[1][1] - cov2d[0][1] * cov2d[1][0]
    if det <= 0: return 0.0
    inv_det = 1.0 / det
    term1 = (cov2d[1][1] * dx * dx - 2 * cov2d[0][1] * dx * dy + cov2d[0][0] * dy * dy) * inv_det
    return math.exp(-0.5 * term1)

def compute_ray_space_normal(q):
    n_prime_2d = [-(q[0] - 1.0), -(q[1] - 1.0)]
    return n_prime_2d + [0.0]

def compute_camera_space_normal(n_prime, J):
    n = [0.0, 0.0, 0.0]
    for i in range(3):
        for k in range(3):
            n[i] += J[k][i] * n_prime[k]
    norm = math.sqrt(n[0]**2 + n[1]**2 + n[2]**2)
    if norm < 1e-8: return [0.0, 0.0, 1.0]
    return [n[0]/norm, n[1]/norm, n[2]/norm]

def compute_depth_distortion_loss(depths, weights):
    loss = 0.0
    n = len(depths)
    for i in range(n):
        for j in range(n):
            loss += weights[i] * weights[j] * (depths[i] - depths[j])**2
    return loss

def compute_normal_consistency_loss(gaussian_normals, surface_normals, weights):
    loss = 0.0
    for i in range(len(gaussian_normals)):
        dot = gaussian_normals[i][0]*surface_normals[i][0] + \
              gaussian_normals[i][1]*surface_normals[i][1] + \
              gaussian_normals[i][2]*surface_normals[i][2]
        loss += weights[i] * (1.0 - dot)
    return loss

def compute_surface_normals_from_depth(depth_map):
    h, w = len(depth_map), len(depth_map[0])
    normals = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]
    for y in range(1, h-1):
        for x in range(1, w-1):
            dz_dx = depth_map[y][x+1] - depth_map[y][x-1]
            dz_dy = depth_map[y+1][x] - depth_map[y-1][x]
            normal = [-dz_dx, -dz_dy, 2.0]
            norm = math.sqrt(normal[0]**2 + normal[1]**2 + normal[2]**2)
            if norm < 1e-8: norm = 1e-8
            normals[y][x] = [normal[0]/norm, normal[1]/norm, normal[2]/norm]
    return normals

def rasterize_depth_normal(gaussians, camera):
    h, w = camera.height, camera.width
    acc_depth = [[0.0]*w for _ in range(h)]
    acc_normal = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]
    acc_weight = [[0.0]*w for _ in range(h)]
    sorted_gaussians = sorted(gaussians, key=lambda g: g.depth)

    for g in sorted_gaussians:
        bbox = project_gaussian_2d(g, camera)
        for y in range(max(0, int(bbox[1])), min(h, int(bbox[3]))):
            for x in range(max(0, int(bbox[0])), min(w, int(bbox[2]))):
                val = evaluate_2d_gaussian(g, x, y)
                if val < 1e-4: continue
                q = (g.t_c / g.z_c) * g.p
                n_prime = compute_ray_space_normal(q)
                n_camera = compute_camera_space_normal(n_prime, g.J)
                acc_weight[y][x] += val
                acc_depth[y][x] += val * g.depth
                acc_normal[y][x][0] += val * n_camera[0]
                acc_normal[y][x][1] += val * n_camera[1]
                acc_normal[y][x][2] += val * n_camera[2]

    depth_map = [[0.0]*w for _ in range(h)]
    normal_map = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]
    weight_map = [[0.0]*w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            if acc_weight[y][x] > 0:
                depth_map[y][x] = acc_depth[y][x] / acc_weight[y][x]
                normal_map[y][x] = [acc_normal[y][x][0]/acc_weight[y][x],
                                    acc_normal[y][x][1]/acc_weight[y][x],
                                    acc_normal[y][x][2]/acc_weight[y][x]]
                weight_map[y][x] = acc_weight[y][x]
    return depth_map, normal_map, weight_map

def rasterize_rgb(gaussians, camera):
    h, w = camera.height, camera.width
    acc_rgb = [[0.0, 0.0, 0.0] for _ in range(h)]
    acc_weight = [[0.0]*w for _ in range(h)]
    sorted_gaussians = sorted(gaussians, key=lambda g: g.depth)
    for g in sorted_gaussians:
        bbox = project_gaussian_2d(g, camera)
        for y in range(max(0, int(bbox[1])), min(h, int(bbox[3]))):
            for x in range(max(0, int(bbox[0])), min(w, int(bbox[2]))):
                val = evaluate_2d_gaussian(g, x, y)
                if val < 1e-4: continue
                acc_weight[y][x] += val
                acc_rgb[y][x][0] += val * g.color[0]
                acc_rgb[y][x][1] += val * g.color[1]
                acc_rgb[y][x][2] += val * g.color[2]
    rgb_map = [[0.0, 0.0, 0.0] for _ in range(h)]
    for y in range(h):
        for x in range(w):
            if acc_weight[y][x] > 0:
                rgb_map[y][x] = [acc_rgb[y][x][0]/acc_weight[y][x],
                                 acc_rgb[y][x][1]/acc_weight[y][x],
                                 acc_rgb[y][x][2]/acc_weight[y][x]]
    return rgb_map

def mean_squared_error(rendered, target):
    loss = 0.0
    h, w = len(rendered), len(rendered[0])
    for y in range(h):
        for x in range(w):
            for c in range(3):
                loss += (rendered[y][x][c] - target[y][x][c])**2
    return loss / (h * w * 3)

def get_ray_depths_and_weights(gaussians, camera, x, y):
    h, w = camera.height, camera.width
    depths = []
    weights = []
    sorted_gaussians = sorted(gaussians, key=lambda g: g.depth)
    for g in sorted_gaussians:
        bbox = project_gaussian_2d(g, camera)
        if not (bbox[0] <= x < bbox[2] and bbox[1] <= y < bbox[3]): continue
        val = evaluate_2d_gaussian(g, x, y)
        if val < 1e-4: continue
        weights.append(val)
        depths.append(g.depth)
    return depths, weights

def fuse_tsdf(depth_maps, camera_poses, voxel_size=0.01, truncation=0.05):
    # Standard TSDF fusion algorithm
    tsdf_volume = []
    for d_map, pose in zip(depth_maps, camera_poses):
        pass
    return tsdf_volume

def marching_cubes(tsdf_volume, threshold=0.0):
    # Standard Marching Cubes algorithm
    pass

def train_rade_gs(gaussians, training_views, iters_photometric=15000, iters_geometry=15000):
    for step in range(iters_photometric):
        for view in training_views:
            rendered_rgb = rasterize_rgb(gaussians, view)
            loss_c = mean_squared_error(rendered_rgb, view.target_rgb)
            pass

    for step in range(iters_geometry):
        for view in training_views:
            depth_map, normal_map, weight_map = rasterize_depth_normal(gaussians, view)
            loss_d = 0.0
            for y in range(view.height):
                for x in range(view.width):
                    ray_depths, ray_weights = get_ray_depths_and_weights(gaussians, view, x, y)
                    detached_weights = [w for w in ray_weights]
                    loss_d += compute_depth_distortion_loss(ray_depths, detached_weights)
            surface_normals = compute_surface_normals_from_depth(depth_map)
            loss_n = compute_normal_consistency_loss(normal_map, surface_normals, weight_map)
            w_d = 100
            w_n = 5
            loss = loss_c + w_d * loss_d + w_n * loss_n
            pass

    all_depth_maps = [rasterize_depth_normal(gaussians, view)[0] for view in training_views]
    tsdf_volume = fuse_tsdf(all_depth_maps, training_views)
    mesh = marching_cubes(tsdf_volume)
    return mesh
```

## Operating characteristics
*   **Performance:** Achieves a Mean Chamfer Distance error of 0.68mm on the DTU dataset, outperforming all Gaussian splatting-based methods [S1]. For comparison, Neuralangelo achieves 0.61mm on DTU [S1].
*   **Hardware:** Experiments conducted on a single NVIDIA H800 GPU [S1].
*   **Strengths:** Direct integration into existing 3D Gaussian Splatting pipelines; outperforms other Gaussian Splatting methods in surface reconstruction accuracy [S1].
*   **Limitations:** Requires additional training iterations (15k for depth and normal constraints) [S1]. Relies on custom CUDA kernels [S1].

## Background
*   **Origin:** RaDe-GS was introduced in the paper "RaDe-GS: Rasterizing Depth in Gaussian Splatting" [S1].
*   **History:** The method builds upon 3D Gaussian Splatting [Kerbl et al. 2023] and incorporates techniques from Mip-Splatting [Yu et al. 2024a] and GOF [Yu et al. 2024c] [S1].
*   **Usage:** Used for novel view synthesis and 3D reconstruction on datasets like DTU [Jensen et al. 2014] and Tanks & Temples (TNT) [Knapitsch et al. 2017] [S1].

## Sources
[S1] RaDe-GS: Rasterizing Depth in Gaussian Splatting, https://arxiv.org/abs/2406.01467v2, fetched 2026-10-26
