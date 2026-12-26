# Surface-Constrained Gaussian Splatting

Also called: Surface-Anchor Gaussian Splatting

## Overview
Surface-Constrained Gaussian Splatting initializes 3D Gaussian Splatting splats directly on a pre-existing triangle mesh surface and applies surface anchor loss during training to prevent floating artifacts [S1, unofficial]. It differs from unconstrained 3DGS by enforcing planar geometry constraints through mesh-aligned initialization and regularization [S1, unofficial].

## How it works
**Inputs:**
- A triangle mesh $M$ with vertices and triangles [S1, unofficial].
- Training images and camera poses [S1, unofficial].
- Initial RGB colors for each Gaussian [S1, unofficial].

**Outputs:**
- A set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ optimized for rendering [G].

**Data Structures:**
- **Gaussian Attributes:** For each Gaussian $i$: mean $\boldsymbol{\mu}_i \in \mathbb{R}^3$, covariance $\boldsymbol{\Sigma}_i$ parameterized by rotation quaternion $\mathbf{q}_i \in \mathbb{R}^4$ and scale vector $\mathbf{s}_i \in \mathbb{R}^3$, opacity $\alpha_i \in [0, 1]$, and Spherical Harmonics coefficients $\mathbf{c}_i$ [G].
- **Mesh Cache:** Triangle list for area-weighted sampling and a nearest-point cache for surface anchor loss updated every 50 steps [S1, unofficial].

**Initialization Steps:**
1. **Sample Points:** Sample points uniformly on the mesh surface using area-weighted sampling and random barycentric coordinates [S1, unofficial]. Barycentric coordinates are computed as $bary = [1 - \sqrt{r_1}, \sqrt{r_1}(1 - r_2), \sqrt{r_1}r_2]$ where $r_1, r_2 \sim U[0,1]$ [S1, unofficial].
2. **Initialize Scales:** Compute KNN distances for each point [S1, unofficial]. Set scales as $s_{xy} = \log(\text{avg\_dist} \times 1.0)$ and $s_{z} = \log(\text{avg\_dist} \times 0.2)$ to create flat discs overlapping neighbors [S1, unofficial].
3. **Initialize Rotations:** Compute quaternions aligning the Gaussian Z-axis to the surface normal at $\boldsymbol{\mu}_i$ using the half-angle Rodrigues formula: $q_w = \sqrt{(1+\cos\theta)/2}$, $\mathbf{q}_{xyz} = \sqrt{(1-\cos\theta)/2} \cdot \text{axis}$, where $\theta$ is the angle between the initial Z-axis and the surface normal [S1, unofficial].
4. **Initialize Opacity:** Set $\alpha_i = 0.5$ to prevent premature pruning during training [S1, unofficial].
5. **Initialize Colors:** Compute $SH_0$ from RGB colors and initialize higher-order SH coefficients to zero [S1, unofficial].

**Training Steps:**
1. **Render:** Render the scene using standard differentiable Gaussian splatting [G].
2. **Compute Losses:**
   - **Flatness Loss:** Penalize the ratio of the thinnest axis scale to the middle axis scale to enforce disc-like shapes [S1, unofficial].
   - **Normal Alignment Loss:** Penalize deviation of the thin axis from the surface normal using $L = (1 - |\text{dot}(\text{thin\_axis}, \text{normal})|)$ [S1, unofficial].
   - **Surface Anchor Loss:** Compute L2 distance from splat means to nearest mesh points, cached every 50 steps [S1, unofficial].
3. **Regularization:** Apply Laplacian smoothing to scales, quaternions, and $SH_0$ with a strength parameter using k-nearest neighbors [S1, unofficial].
4. **Adaptive Control:** Spawn new splats at pixels with high frequency gap or low alpha using weighted multinomial sampling [S1, unofficial].

**Pitfalls:** Handle anti-aligned normals ($\cos\theta < -0.999$) by setting quaternion to $[0, 1, 0, 0]$ (180-degree rotation around X) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import numpy as np
from scipy.spatial import KDTree

def initialize_gaussians(mesh_triangles, mesh_vertex_normals, mesh_tri_vertex_indices, num_samples):
    # 1. Sample points on mesh using area-weighted sampling
    triangle_areas = compute_triangle_areas(mesh_triangles)
    triangle_probs = triangle_areas / triangle_areas.sum()
    sampled_tri_idx = np.random.choice(len(mesh_triangles), size=num_samples, p=triangle_probs)
    selected_triangles = mesh_triangles[sampled_tri_idx]

    # Barycentric coordinates: bary = [1 - sqrt(r1), sqrt(r1)*(1-r2), sqrt(r1)*r2]
    r1 = np.random.uniform(0, 1, num_samples)
    r2 = np.random.uniform(0, 1, num_samples)
    bary = np.stack([1 - np.sqrt(r1), np.sqrt(r1) * (1 - r2), np.sqrt(r1) * r2], axis=1)

    # Interpolate vertices to get means
    v0 = selected_triangles[:, 0]
    v1 = selected_triangles[:, 1]
    v2 = selected_triangles[:, 2]
    means = (bary[:, 0:1] * v0 + bary[:, 1:2] * v1 + bary[:, 2:3] * v2)

    # 2. Initialize Scales using KNN distances
    avg_dist = compute_knn_average_distance(means, k=5)
    scales_xy = np.log(avg_dist * 1.0)
    scales_z = np.log(avg_dist * 0.2)
    scales = np.stack([scales_xy, scales_xy, scales_z], axis=1)

    # 3. Initialize Rotations aligning Z-axis to surface normals
    normals = interpolate_normals(mesh_vertex_normals, mesh_tri_vertex_indices[sampled_tri_idx], bary)
    quaternions = align_z_to_vector(normals)

    # 4. Initialize Opacity
    opacities = np.full(num_samples, 0.5)

    # 5. Initialize Colors [G]
    sh_coeffs = np.zeros((num_samples, 3, 16))
    # sh_coeffs[:, :, 0] = rgb_to_sh(initial_colors)

    return means, scales, quaternions, opacities, sh_coeffs

def compute_triangle_areas(triangles):
    v0 = triangles[:, 0]
    v1 = triangles[:, 1]
    v2 = triangles[:, 2]
    cross = np.cross(v1 - v0, v2 - v0)
    return 0.5 * np.linalg.norm(cross, axis=1)

def compute_knn_average_distance(points, k=5):
    tree = KDTree(points)
    dists, _ = tree.query(points, k=k+1)
    return np.mean(dists[:, 1:], axis=1)

def interpolate_normals(vertex_normals, tri_vertex_indices, barycentric_coords):
    v0_n = vertex_normals[tri_vertex_indices[:, 0]]
    v1_n = vertex_normals[tri_vertex_indices[:, 1]]
    v2_n = vertex_normals[tri_vertex_indices[:, 2]]
    return (barycentric_coords[:, 0:1] * v0_n +
            barycentric_coords[:, 1:2] * v1_n +
            barycentric_coords[:, 2:3] * v2_n)

def rotate_vector(q, v):
    # Rotate vector v by quaternion q
    q_w, q_xyz = q[..., 0], q[..., 1:]
    v_xyz = v[..., None]
    t = 2.0 * np.cross(q_xyz, v_xyz)
    return v + q_w * t + np.cross(q_xyz, t)

def align_z_to_vector(vectors):
    z_axis = np.array([0, 0, 1])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    v_norm = vectors / (norms + 1e-8)
    cos_theta = np.sum(z_axis * v_norm, axis=1, keepdims=True)

    anti_aligned = cos_theta < -0.999
    aligned = cos_theta > 0.999
    quaternions = np.zeros((len(vectors), 4))
    quaternions[aligned.squeeze()] = [1, 0, 0, 0]
    quaternions[anti_aligned.squeeze()] = [0, 1, 0, 0]

    non_aligned_mask = ~anti_aligned.squeeze() & ~aligned.squeeze()
    v_na = v_norm[non_aligned_mask]
    cos_na = cos_theta[non_aligned_mask]

    cross = np.cross(z_axis, v_na)
    cross_norm = np.linalg.norm(cross, axis=1, keepdims=True)
    axis = cross / (cross_norm + 1e-8)

    w = np.sqrt((1 + cos_na.squeeze()) / 2)
    sin_half = np.sqrt((1 - cos_na.squeeze()) / 2)
    xyz = sin_half * axis
    quaternions[non_aligned_mask] = np.stack([w, xyz[:, 0], xyz[:, 1], xyz[:, 2]], axis=1)
    return quaternions

def compute_flatness_loss(scales):
    # Penalize ratio of thinnest to middle axis scale
    sorted_scales = np.sort(scales, axis=1)
    thin = sorted_scales[:, 0]
    middle = sorted_scales[:, 1]
    return np.mean(thin / (middle + 1e-8))

def compute_normal_alignment_loss(means, scales, quaternions, mesh_normals_at_means):
    # Thin axis is the direction of the smallest scale in world space
    thin_idx = np.argmin(scales, axis=1)
    thin_axis_local = np.zeros_like(means)
    for i in range(len(means)):
        axis_idx = thin_idx[i]
        thin_axis_local[i, axis_idx] = 1.0
    thin_axis_world = rotate_vector(quaternions, thin_axis_local)
    normals = mesh_normals_at_means
    dot_product = np.abs(np.sum(thin_axis_world * normals, axis=1))
    return np.mean(1.0 - dot_product)

def compute_surface_anchor_loss(means, mesh_points_cache):
    # L2 distance from splat means to nearest mesh points
    tree = KDTree(mesh_points_cache)
    dists, _ = tree.query(means, k=1)
    return np.mean(dists ** 2)

def compute_laplacian_smoothing(means, scales, quaternions, sh0, k=5, strength=0.1):
    # Apply Laplacian smoothing to scales, quaternions, and SH0 with strength parameter using k-NN
    tree = KDTree(means)
    dists, indices = tree.query(means, k=k+1)
    neighbor_indices = indices[:, 1:]
    
    neighbors_scales = scales[neighbor_indices]
    smoothed_scales = scales + strength * (np.mean(neighbors_scales, axis=1) - scales)

    neighbors_quats = quaternions[neighbor_indices]
    smoothed_quats = np.mean(neighbors_quats, axis=1)
    smoothed_quats = smoothed_quats / (np.linalg.norm(smoothed_quats, axis=1, keepdims=True) + 1e-8)

    neighbors_sh0 = sh0[neighbor_indices]
    smoothed_sh0 = sh0 + strength * (np.mean(neighbors_sh0, axis=1) - sh0)
    return smoothed_scales, smoothed_quats, smoothed_sh0

def spawn_new_splats(means, opacities, threshold_alpha=0.1):
    # Spawn new splats at pixels with high frequency gap or low alpha using weighted multinomial sampling
    low_alpha_mask = opacities < threshold_alpha
    spawn_indices = np.where(low_alpha_mask)[0]
    if len(spawn_indices) == 0:
        return np.array([])
    # Weighted multinomial sampling
    weights = 1.0 / (opacities[spawn_indices] + 1e-8)
    weights = weights / weights.sum()
    new_indices = np.random.choice(spawn_indices, size=len(spawn_indices), p=weights)
    return new_indices

def train_step(gaussians, images, cameras, mesh, step):
    means, scales, quats, opacities, sh = gaussians
    # Render scene using standard differentiable Gaussian splatting [G]
    rendered_image = render_gaussian_splats(means, scales, quats, opacities, sh, cameras)
    # Compute reconstruction loss [G]
    loss = torch.mean(torch.abs(rendered_image - images))
    # Flatness loss
    loss += compute_flatness_loss(scales)
    # Normal alignment loss
    loss += compute_normal_alignment_loss(means, scales, quats, mesh)
    # Surface anchor loss (cached every 50 steps)
    if step % 50 == 0:
        mesh_points = cache_nearest_mesh_points(means, mesh)
    loss += compute_surface_anchor_loss(means, mesh_points)
    # Laplacian smoothing
    scales, quats, sh = compute_laplacian_smoothing(means, scales, quats, sh, k=5)
    # Adaptive control
    new_splats = spawn_new_splats(means, opacities, images)
    return loss
```

## Operating characteristics
Not given in the sources.

## Background
Surface-Constrained Gaussian Splatting is a variant of 3D Gaussian Splatting that initializes splats on a mesh surface and trains with surface anchor loss to prevent floating artifacts [S1, unofficial]. It builds on the standard 3DGS representation but incorporates explicit geometric constraints derived from a mesh [S1, unofficial].

## Sources
[S1] SpaceCollectors/dust3r-3dgs, https://github.com/SpaceCollectors/dust3r-3dgs, fetched 2026-10-27 (unofficial)
