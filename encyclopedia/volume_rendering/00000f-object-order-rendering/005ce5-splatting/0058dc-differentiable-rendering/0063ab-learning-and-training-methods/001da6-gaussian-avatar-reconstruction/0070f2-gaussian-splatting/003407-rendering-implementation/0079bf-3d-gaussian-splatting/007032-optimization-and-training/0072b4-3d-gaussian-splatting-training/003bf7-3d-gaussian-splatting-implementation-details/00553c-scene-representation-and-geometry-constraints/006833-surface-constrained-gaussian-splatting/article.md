# Surface-Constrained Gaussian Splatting

Also called: Surface-Anchor Gaussian Splatting

## Overview
Surface-Constrained Gaussian Splatting initializes and regularizes 3D Gaussian Splatting representations using a pre-existing mesh surface to eliminate floating artifacts and improve geometric fidelity [S1, unofficial]. It anchors Gaussian means to sampled mesh points and enforces planar constraints via specific loss functions during training [S1, unofficial].

## How it works
**Inputs:**
- A triangle mesh $M$ with vertices and triangles [S1, unofficial].
- Initial RGB colors for each Gaussian [S1, unofficial].
- Training images and camera poses [S1, unofficial].

**Outputs:**
- A set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ optimized for rendering [S1, unofficial].

**Data Structures:**
- **Gaussian Attributes:** For each Gaussian $i$: mean $\boldsymbol{\mu}_i \in \mathbb{R}^3$, covariance $\boldsymbol{\Sigma}_i$ parameterized by rotation quaternion $\mathbf{q}_i \in \mathbb{R}^4$ and scale vector $\mathbf{s}_i \in \mathbb{R}^3$, opacity $\alpha_i \in [0, 1]$, and Spherical Harmonics coefficients $\mathbf{c}_i$ [S1, unofficial].
- **Mesh Cache:** Triangle list for area-weighted sampling, a KNN structure for nearest neighbor queries, and a mesh point cache for surface anchor loss updated every 50 steps [S1, unofficial].

**Initialization Steps:**
1. **Sample Points:** Sample points uniformly on the mesh surface using area-weighted sampling and random barycentric coordinates [S1, unofficial]. Barycentric coordinates are computed as $bary = [1 - \sqrt{r_1}, \sqrt{r_1}(1 - r_2), \sqrt{r_1}r_2]$ where $r_1, r_2 \sim U[0,1]$ [S1, unofficial].
2. **Initialize Means:** Set $\boldsymbol{\mu}_i$ to the sampled 3D points [S1, unofficial].
3. **Initialize Scales:** Compute KNN distances for each point [S1, unofficial]. Set scales as $s_{xy} = \log(\text{avg\_dist} \times 1.0)$ and $s_{z} = \log(\text{avg\_dist} \times 0.2)$ to create flat discs overlapping neighbors [S1, unofficial].
4. **Initialize Rotations:** Compute quaternions aligning the Gaussian Z-axis to the surface normal at $\boldsymbol{\mu}_i$ using the half-angle Rodrigues formula: $q_w = \sqrt{(1+\cos\theta)/2}$, $\mathbf{q}_{xyz} = \sqrt{(1-\cos\theta)/2} \cdot \text{axis}$, where $\theta$ is the angle between the initial Z-axis and the surface normal [S1, unofficial]. **Pitfall:** Handle anti-aligned normals ($\cos\theta < -0.999$) by setting $\mathbf{q} = [0, 1, 0, 0]$ (180-degree rotation around X) [S1, unofficial].
5. **Initialize Opacity:** Set $\alpha_i = 0.5$ to prevent premature pruning during training [S1, unofficial].
6. **Initialize Colors:** Compute $SH_0$ from RGB colors and initialize higher-order SH coefficients to zero [S1, unofficial].

**Training Steps:**
1. **Render:** Render the scene using standard differentiable Gaussian splatting [S1, unofficial].
2. **Compute Losses:**
   - **Reconstruction Loss:** Standard L1/SSIM loss between rendered and ground truth images [S1, unofficial].
   - **Flatness Loss:** Penalize the ratio of the thinnest axis scale to the middle axis scale to enforce disc-like shapes [S1, unofficial].
   - **Normal Alignment Loss:** Penalize deviation of the thin axis from the surface normal using $L = (1 - |\text{dot}(\text{thin\_axis}, \text{normal})|)$ [S1, unofficial].
   - **Surface Anchor Loss:** Compute L2 distance from splat means to nearest mesh points, cached every 50 steps [S1, unofficial].
3. **Regularization:** Apply Laplacian smoothing to scales, quaternions, and $SH_0$ with a strength parameter using k-nearest neighbors [S1, unofficial].
4. **Adaptive Control:** Spawn new splats at pixels with high frequency gap or low alpha using weighted multinomial sampling [S1, unofficial].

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

def align_z_to_vector(vectors):
    z_axis = np.array([0, 0, 1])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    v_norm = vectors / (norms + 1e-8)
    cos_theta = np.sum(z_axis * v_norm, axis=1, keepdims=True)

    anti_aligned = cos_theta < -0.999
    quaternions = np.zeros((len(vectors), 4))
    quaternions[anti_aligned.squeeze()] = [0, 1, 0, 0]

    non_aligned_mask = ~anti_aligned.squeeze()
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

def train_step(gaussians, images, cameras, mesh, step):
    means, scales, quats, opacities, sh = gaussians
    # Render scene
    rendered_image = render_gaussian_splats(means, scales, quats, opacities, sh, cameras)
    # Compute reconstruction loss [G]
    loss = compute_l1_ssim_loss(rendered_image, images)
    # Flatness loss
    loss += compute_flatness_loss(scales)
    # Normal alignment loss
    loss += compute_normal_alignment_loss(means, scales, mesh)
    # Surface anchor loss (cached every 50 steps)
    if step % 50 == 0:
        mesh_points = cache_nearest_mesh_points(means, mesh)
    loss += compute_surface_anchor_loss(means, mesh_points)
    # Laplacian smoothing
    loss += compute_laplacian_smoothing(scales, quats, sh, k=5)
    # Adaptive control
    spawn_new_splats(means, opacities, images)
    return loss
```

## Operating characteristics
- **Time Complexity:** Initialization is $O(N \log N)$ due to KNN queries [S1, unofficial]. Training adds overhead for surface anchor loss computation (nearest mesh point query) every 50 steps [S1, unofficial].
- **Memory Complexity:** Requires storing the mesh geometry and a cache of nearest mesh points for all Gaussians [S1, unofficial].
- **Strengths:** Effectively removes floating artifacts common in standard 3DGS when reconstructing scenes with clear surfaces [S1, unofficial]. Improves geometric consistency [S1, unofficial].
- **Limitations:** Requires a high-quality input mesh [S1, unofficial]. Performance degrades if the mesh is noisy or incomplete [S1, unofficial]. The surface anchor loss may constrain the Gaussians too rigidly [S1, unofficial].
- **When to use:** When a reliable mesh is available and geometric accuracy is prioritized over pure photometric fidelity [S1, unofficial].
- **When not to use:** For scenes without a clear surface structure or when the mesh quality is poor [S1, unofficial].

## Background
Surface-Constrained Gaussian Splatting is a variant of 3D Gaussian Splatting that initializes splats on a mesh surface and trains with surface anchor loss to prevent floating artifacts [S1, unofficial]. It builds on the standard 3DGS representation but incorporates explicit geometric constraints derived from a mesh [S1, unofficial].

## Sources
[S1] SpaceCollectors/dust3r-3dgs, https://github.com/SpaceCollectors/dust3r-3dgs, fetched 2026-10-27 (unofficial)
