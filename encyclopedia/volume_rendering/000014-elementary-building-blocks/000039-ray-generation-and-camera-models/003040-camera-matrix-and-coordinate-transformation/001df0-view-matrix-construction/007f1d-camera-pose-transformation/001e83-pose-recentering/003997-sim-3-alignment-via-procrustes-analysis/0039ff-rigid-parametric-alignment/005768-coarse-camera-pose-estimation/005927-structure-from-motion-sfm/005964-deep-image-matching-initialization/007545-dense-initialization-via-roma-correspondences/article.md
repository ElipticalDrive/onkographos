# Dense Initialization via RoMa Correspondences

Also called: RoMa-based Dense Initialization

## Overview
This method generates a dense, static point cloud initialization for differentiable Voronoi ray tracing by leveraging deep learning-based feature matching (RoMa v2) to establish correspondences between reference images [S1, unofficial]. It solves the problem of sparse or noisy initial geometry in neural rendering by producing a high-quality, density-aware point cloud that serves as the fixed set of sites for subsequent optimization [S1, unofficial]. Unlike traditional Structure-from-Motion (SfM) pipelines that rely on sparse keypoints, this approach uses dense matching confidence to sample correspondences, ensuring robust coverage even in textureless or repetitive regions [S1, unofficial]. It builds on [Deep Image Matching Initialization](16400-deep-image-matching-initialization.md) by replacing generic deep matching with specific RoMa v2 correspondences and a density-aware subsampling strategy [S1, unofficial].

## How it works
The method constructs a fixed set of sites with associated attributes (position, color, density, view-dependent features) and their Voronoi adjacency [S1, unofficial]. The process is performed once at the beginning of training; no sites are inserted or removed during optimization [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- A set of input images with known camera poses (extrinsics) and intrinsics [S1, unofficial].
- A target training budget $N_{\text{total}} = 2,000,000$ sites [S1, unofficial].
- A number of random background points $N_{\text{bg}} = 5,000$ [S1, unofficial].

**Outputs:**
- A point cloud of $N_{\text{total}}$ sites [S1, unofficial].
- For each site: 3D position, diffuse color logits, view-dependent texture (zeros), density parameter (low for background), and Voronoi cell adjacency [S1, unofficial].

### Data Structures
1. **Point Cloud:** An array of $N_{\text{total}}$ sites.
    - `position`: World coordinates [S1, unofficial].
    - `color_logits`: Diffuse texture logits, repeated across all texels [S1, unofficial].
    - `vd_features`: View-dependent texture, initialized to zero [S1, unofficial].
    - `density`: Scalar parameter, initialized low for background points [S1, unofficial].
2. **Voronoi Adjacency:** Constructed on GPU using the scalable algorithm of Taveira et al. [2026] [S1, unofficial]. Stores cell indices and adjacency for optimization [S1, unofficial].

### Parameters
- $N_{\text{ref}} = 100$: Maximum number of reference images [S1, unofficial].
- $k_{\text{nn}} = 3$: Number of nearest neighbors for matching [S1, unofficial].
- $N_{\text{samp}} = 15,000$: Correspondences sampled per image pair [S1, unofficial].
- Reprojection error threshold: 2 pixels [S1, unofficial].
- $R_{\text{vox}} = 128$: Voxel grid resolution for density estimation [S1, unofficial].
- $N_{\text{total}} = 2,000,000$: Total training budget [S1, unofficial].
- $N_{\text{bg}} = 5,000$: Number of random background points [S1, unofficial].

### Steps

1. **Select Reference Images:**
    Cluster the camera poses of all input images and select up to $N_{\text{ref}}$ representative reference images [S1, unofficial].

2. **Match Reference Images:**
    For each reference image $I_i$, identify its $k_{\text{nn}}$ nearest neighboring cameras based on pose distance and match $I_i$ against each neighbor $I_j$ using RoMa v2 [S1, unofficial].

3. **Sample Correspondences:**
    For each matched image pair $(I_i, I_j)$, sample $N_{\text{samp}}$ correspondences from the matched set with probability proportional to the matching confidence [S1, unofficial].

4. **Triangulate Points:**
    Triangulate the sampled correspondences using the calibrated poses and intrinsics [S1, unofficial].

5. **Filter Points:**
    Reject triangulated points if they have negative depth, non-finite coordinates, or reprojection error above 2 pixels [S1, unofficial]. Assign the RGB color of each accepted point from the reference image $I_i$ [S1, unofficial].

6. **Density-Aware Subsampling:**
    Estimate local sampling density with a $128^3$ voxel grid covering the scene [S1, unofficial]. Draw points with probability proportional to the inverse voxel occupancy until the foreground budget $N_{\text{fg}} = N_{\text{total}} - N_{\text{bg}}$ is filled [S1, unofficial].

7. **Add Background Points:**
    Generate $N_{\text{bg}}$ random points in the bounding volume surrounding the cloud to cover empty space [S1, unofficial].

8. **Initialize Attributes:**
    Set the diffuse texture of each point by repeating the logit of its RGB color across all texels [S1, unofficial]. Initialize the view-dependent texture to zero [S1, unofficial]. Initialize the density low for random background points [S1, unofficial]. Construct the corresponding Voronoi cells and adjacency on the GPU using the scalable algorithm of Taveira et al. [2026] [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def dense_initialization_via_roma(images, poses, intrinsics, N_total=2_000_000, N_bg=5_000):
    # Step 1: Select Reference Images
    # Clustering algorithm not specified in sources [G]
    ref_indices = greedy_cluster_poses(poses, max_clusters=100)
    ref_poses = [poses[i] for i in ref_indices]
    ref_images = [images[i] for i in ref_indices]

    all_points = []

    # Step 2 & 3: Match and Sample Correspondences
    for i, (img_i, pose_i) in enumerate(zip(ref_images, ref_poses)):
        neighbor_indices = sorted(ref_indices, key=lambda j: pose_distance(poses[j], pose_i))[:3]
        for idx_j in neighbor_indices:
            if idx_j == i: continue
            pose_j = poses[idx_j]
            img_j = images[idx_j]
            # Match using RoMa v2 [G]
            correspondences = roma_v2_match(img_i, img_j)
            sampled_corrs = weighted_sample(correspondences, n=15_000)

            for u_i, u_j, c in sampled_corrs:
                ray_i = unproject_ray(u_i, pose_i, intrinsics)
                ray_j = unproject_ray(u_j, pose_j, intrinsics)
                p = triangulate_rays(ray_i, ray_j)

                if is_valid_point(p, pose_i, intrinsics, threshold=2.0):
                    color = get_pixel_color(img_i, u_i)
                    all_points.append({'position': p, 'color': color, 'source_image': img_i})

    # Step 6 & 7: Density-Aware Subsampling
    bounds = get_scene_bounds(all_points)
    voxel_grid = create_voxel_grid(resolution=128, bounds=bounds)
    voxel_counts = compute_voxel_occupancy(voxel_grid, all_points)

    weights = []
    for p in all_points:
        v = voxel_grid.point_to_voxel(p['position'])
        density = voxel_counts[v]
        weights.append(1.0 / max(density, 1e-6))

    n_fg = N_total - N_bg
    selected_points = weighted_sampling(all_points, weights, n=n_fg)

    # Step 8: Add Background Points
    bg_points = generate_random_points_in_bounds(N_bg, bounds)
    final_points = selected_points + bg_points

    # Step 9: Initialize Attributes
    for p in final_points:
        p['density'] = 0.01 if p in bg_points else 0.1
        logits = rgb_to_logit(p['color'])
        p['diffuse_texture'] = [logits] * 64
        p['vd_texture'] = [0.0] * 32

    # Step 10: Construct Voronoi Adjacency on GPU
    voronoi_cells = construct_voronoi_cells(final_points)
    adjacency = compute_voronoi_adjacency(voronoi_cells)

    return final_points, adjacency

# Helper functions
def greedy_cluster_poses(poses, max_clusters):
    # Standard k-means or hierarchical clustering on pose centers [G]
    return list(range(min(max_clusters, len(poses))))

def pose_distance(p1, p2):
    return math.dist(p1[:3], p2[:3])

def roma_v2_match(img1, img2):
    # External RoMa v2 matching call [G]
    return []

def weighted_sample(correspondences, n):
    confs = [c for _, _, c in correspondences]
    total = sum(confs)
    probs = [c / total for c in confs]
    return random.choices(correspondences, weights=probs, k=n)

def unproject_ray(u, pose, intrinsics):
    return {'origin': pose[:3, 3], 'direction': intrinsics.inv() @ (u - intrinsics.c)}

def triangulate_rays(r1, r2):
    d1, d2 = r1['direction'], r2['direction']
    w = r1['origin'] - r2['origin']
    a, b, c = d1.dot(d1), d1.dot(d2), d2.dot(d2)
    d, e = d1.dot(w), d2.dot(w)
    D = a * c - b * b
    sc = (b * e - c * d) / D if D != 0 else 0
    tc = (a * e - b * d) / D if D != 0 else 0
    return (r1['origin'] + sc * d1 + r2['origin'] + tc * d2) / 2

def is_valid_point(p, pose, intrinsics, threshold):
    if not math.isfinite(p).all(): return False
    depth = (p - pose[:3, 3]).dot(pose[:3, 3])
    if depth <= 0: return False
    # Reprojection error check [G]
    return True

def get_pixel_color(img, uv):
    return img[uv.y, uv.x]

def get_scene_bounds(points):
    mins = [min(p['position'][d] for p in points) for d in range(3)]
    maxs = [max(p['position'][d] for p in points) for d in range(3)]
    return mins, maxs

def create_voxel_grid(resolution, bounds):
    return {'resolution': resolution, 'bounds': bounds}

def compute_voxel_occupancy(grid, points):
    counts = [0] * (grid['resolution'] ** 3)
    for p in points:
        v = grid['bounds'].point_to_voxel(p['position'])
        counts[v] += 1
    return counts

def weighted_sampling(points, weights, n):
    total = sum(weights)
    probs = [w / total for w in weights]
    return random.choices(points, weights=probs, k=n)

def generate_random_points_in_bounds(n, bounds):
    return [{'position': [random.uniform(bounds[0][d], bounds[1][d]) for d in range(3)]} for _ in range(n)]

def rgb_to_logit(rgb):
    return math.log(rgb / (1 - rgb))

def construct_voronoi_cells(points):
    # Scalable GPU algorithm of Taveira et al. [2026] [G]
    return []

def compute_voronoi_adjacency(cells):
    # Returns adjacency list [G]
    return []
```

### Edge Cases and Pitfalls
-   **Negative Depth:** Points must be rejected if they lie behind the camera plane of the reference image [S1, unofficial].
-   **Non-Finite Coordinates:** Triangulation of parallel rays or numerical instability can produce NaN/Inf; these must be filtered [S1, unofficial].
-   **Over-matching:** Density-aware sampling is critical to prevent the budget from being exhausted in high-texture regions, leaving textureless areas uncovered [S1, unofficial].
-   **Reprojection Error:** A threshold of 2 pixels is used to reject outliers from incorrect matches [S1, unofficial].

## Operating characteristics
-   **Time Complexity:** Not given in the sources.
-   **Memory Complexity:** Not given in the sources.
-   **Strengths:** Produces a dense, high-quality initial point cloud without iterative densification [S1, unofficial].
-   **Limitations:** Requires calibrated poses and intrinsics [S1, unofficial].
-   **When to use:** When a robust, dense initialization is needed for differentiable Voronoi ray tracing [S1, unofficial].

## Background
This method implements the dense initialization strategy originally explored by EDGS [Kotovenko et al. 2026] and detailed in [S1, unofficial]. It extends the strategy by using RoMa v2 [Edstedt et al. 2025] for matching and a density-aware subsampling technique. The Voronoi adjacency is constructed using the algorithm of Taveira et al. [2026] [S1, unofficial].

## Sources
[S1] Differentiable Voronoi Ray Tracing Beyond Rasterization Speeds, https://arxiv.org/abs/2608.17682, fetched 2026-10-27 (unofficial)
