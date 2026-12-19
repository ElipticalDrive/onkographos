# Dense Initialization via RoMa Correspondences

Also called: RoMa-based Dense Initialization

## Overview
This method generates a dense, static point cloud initialization for differentiable Voronoi ray tracing by leveraging deep learning-based feature matching (RoMa v2) to establish correspondences between reference images [S1, unofficial]. It solves the problem of sparse or noisy initial geometry in neural rendering by producing a high-quality, density-aware point cloud that serves as the fixed set of sites for subsequent optimization [S1, unofficial]. Unlike traditional Structure-from-Motion (SfM) pipelines that rely on sparse keypoints, this approach uses dense matching confidence to sample correspondences, ensuring robust coverage even in textureless or repetitive regions [S1, unofficial]. It builds on [Deep Image Matching Initialization](16400-deep-image-matching-initialization.md) by replacing generic deep matching with specific RoMa v2 correspondences and a density-aware subsampling strategy [S1, unofficial].

## How it works
The method constructs a fixed set of sites with associated attributes (position, color, density, view-dependent features) and their Voronoi adjacency [S1, unofficial]. The process is performed once at the beginning of training; no sites are inserted or removed during optimization [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- A set of input images with known camera poses (extrinsics) and intrinsics [S1, unofficial].
- A target training budget $N_{total}$ (2,000,000 sites) [S1, unofficial].
- A number of random background points $N_{bg}$ (5,000) [S1, unofficial].

**Outputs:**
- A point cloud of $N_{total}$ sites [S1, unofficial].
- For each site: 3D position, diffuse color (logits), view-dependent texture (zeros), density parameter (low for background), and Voronoi cell adjacency [S1, unofficial].

### Data Structures
1. **Point Cloud:** An array of $N_{total}$ sites.
    - `position`: World coordinates [S1, unofficial].
    - `color_logits`: Diffuse texture logits, repeated across all texels [S1, unofficial].
    - `vd_features`: View-dependent texture, initialized to zero [S1, unofficial].
    - `density`: Scalar parameter, initialized low for background points [S1, unofficial].
2. **Voronoi Adjacency:** Constructed on GPU using the scalable algorithm of Taveira et al. [2026] [S1, unofficial]. Stores cell indices and neighbors for ray tracing [S1, unofficial].

### Parameters
- $N_{ref}$: Maximum number of reference images (100) [S1, unofficial].
- $k_{nn}$: Number of nearest neighbors for matching (3) [S1, unofficial].
- $N_{samp}$: Correspondences sampled per image pair (15,000) [S1, unofficial].
- $\epsilon_{reproj}$: Reprojection error threshold (2 pixels) [S1, unofficial].
- $R_{vox}$: Voxel grid resolution for density estimation ($128^3$) [S1, unofficial].
- $N_{total}$: Total training budget (2,000,000) [S1, unofficial].
- $N_{bg}$: Number of random background points (5,000) [S1, unofficial].

### Steps

1. **Select Reference Images:**
    Cluster the camera poses of all input images and select up to $N_{ref}$ representative reference images [S1, unofficial].

2. **Match Reference Images:**
    For each reference image $I_i$, identify its $k_{nn}$ nearest neighboring cameras based on pose distance and match $I_i$ against each neighbor $I_j$ using RoMa v2 [S1, unofficial].

3. **Sample Correspondences:**
    For each matched image pair $(I_i, I_j)$, sample $N_{samp}$ correspondences from the matched set with probability proportional to the matching confidence [S1, unofficial].

4. **Triangulate Points:**
    For each sampled correspondence, unproject to 3D rays using calibrated poses and intrinsics, compute the midpoint of the shortest segment between the rays as the 3D point $P$ [S1, unofficial].

5. **Filter Points:**
    Reject $P$ if it has negative depth, non-finite coordinates, or reprojection error $> \epsilon_{reproj}$ [S1, unofficial]. Assign the RGB color of $P$ from the reference image $I_i$ [S1, unofficial].

6. **Density-Aware Subsampling:**
    Estimate local sampling density with a $R_{vox} \times R_{vox} \times R_{vox}$ voxel grid covering the scene [S1, unofficial]. Draw points with probability proportional to the inverse voxel occupancy until the foreground budget $N_{fg} = N_{total} - N_{bg}$ is filled [S1, unofficial].

7. **Add Background Points:**
    Generate $N_{bg}$ random points in the bounding volume surrounding the cloud to cover empty space [S1, unofficial].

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
        # Find 3 nearest neighbors among reference images
        neighbor_indices = sorted(ref_indices, key=lambda j: pose_distance(poses[j], pose_i))[:3]
        for idx_j in neighbor_indices:
            if idx_j == i: continue
            pose_j = poses[idx_j]
            img_j = images[idx_j]
            # Match using RoMa v2
            correspondences = roma_v2_match(img_i, img_j) # [G]
            # Sample 15,000 correspondences by confidence
            sampled_corrs = weighted_sample(correspondences, n=15_000)
            
            # Step 4: Triangulate
            for u_i, u_j, c in sampled_corrs:
                ray_i = unproject_ray(u_i, pose_i, intrinsics)
                ray_j = unproject_ray(u_j, pose_j, intrinsics)
                # Compute closest point between two rays
                p, _, _ = closest_point_between_rays(ray_i, ray_j)
                
                # Step 5: Filter
                if is_valid_point(p, pose_i, intrinsics, threshold=2.0):
                    color = get_pixel_color(img_i, u_i)
                    all_points.append({'position': p, 'color': color, 'source_image': img_i})
    
    # Step 6: Density-Aware Subsampling
    bounds = get_scene_bounds(all_points)
    voxel_grid = create_voxel_grid(resolution=128, bounds=bounds)
    voxel_counts = compute_voxel_occupancy(voxel_grid, all_points)
    
    weights = []
    for p in all_points:
        v = voxel_grid.get_voxel(p['position'])
        density = voxel_counts[v]
        w = 1.0 / max(density, 1e-6)
        weights.append(w)
    
    n_fg = N_total - N_bg
    selected_points = weighted_sampling(all_points, weights, n=n_fg)
    
    # Step 7: Add Background Points
    bg_points = generate_random_points_in_bounds(N_bg, bounds)
    
    # Combine
    final_points = selected_points + bg_points
    
    # Step 8: Initialize Attributes
    for p in final_points:
        if p in bg_points:
            p['density'] = 0.01 # Low density for background [G]
        else:
            p['density'] = 0.1 # Standard density [G]
            
        logits = rgb_to_logit(p['color'])
        p['diffuse_texture'] = [logits] * 64 # num_texels not given [G]
        p['vd_texture'] = [0.0] * 32 # vd_dim not given [G]
        
    # Construct Voronoi Adjacency on GPU
    voronoi_cells = construct_voronoi_cells(final_points) # [G]
    adjacency = compute_voronoi_adjacency(voronoi_cells) # [G]
    
    return final_points, adjacency

# Helper functions (standard operations or [G] where sources are silent)
def pose_distance(p1, p2):
    return math.dist(p1[:3], p2[:3])

def roma_v2_match(img1, img2):
    # Returns list of (u1, u2, confidence)
    return [] # [G]

def weighted_sample(correspondences, n):
    confs = [c for _, _, c in correspondences]
    total = sum(confs)
    probs = [c/total for c in confs]
    return random.choices(correspondences, weights=probs, k=n)

def unproject_ray(u, pose, intrinsics):
    # Standard pinhole unprojection
    return {'origin': pose[:3, 3], 'direction': intrinsics.inv() @ (u - intrinsics.c)}

def closest_point_between_rays(r1, r2):
    d1, d2 = r1['direction'], r2['direction']
    w = r1['origin'] - r2['origin']
    a = d1.dot(d1); b = d1.dot(d2); c = d2.dot(d2); d = d1.dot(w); e = d2.dot(w)
    D = a*c - b*b
    sc = (b*e - c*d)/D if D != 0 else 0
    tc = (a*e - b*d)/D if D != 0 else 0
    p1 = r1['origin'] + sc * d1
    p2 = r2['origin'] + tc * d2
    return (p1 + p2)/2, sc, tc

def is_valid_point(p, pose, intrinsics, threshold):
    depth = (p - pose[:3, 3]).dot(pose[:3, 3]) # Simplified depth check
    if depth <= 0: return False
    if not math.isfinite(p).all(): return False
    proj = intrinsics @ (p - pose[:3, 3])
    reproj = math.dist(proj[:2], p.uv)
    return reproj <= threshold

def get_scene_bounds(points):
    mins = [min(p['position'][d] for p in points) for d in range(3)]
    maxs = [max(p['position'][d] for p in points) for d in range(3)]
    return mins, maxs

def create_voxel_grid(resolution, bounds):
    return {'resolution': resolution, 'bounds': bounds}

def compute_voxel_occupancy(grid, points):
    counts = [0] * (grid['resolution']**3)
    for p in points:
        v = grid['bounds'].point_to_voxel(p['position'])
        counts[v] += 1
    return counts

def weighted_sampling(points, weights, n):
    total = sum(weights)
    probs = [w/total for w in weights]
    return random.choices(points, weights=probs, k=n)

def generate_random_points_in_bounds(n, bounds):
    return [{'position': [random.uniform(bounds[0][d], bounds[1][d]) for d in range(3)]} for _ in range(n)]

def rgb_to_logit(rgb):
    return math.log(rgb / (1 - rgb))

def construct_voronoi_cells(points):
    # Calls Taveira et al. [2026] algorithm [G]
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
-   **Strengths:** Produces a dense, high-quality initial point cloud without iterative densification [S1, unofficial]. Robust to sparse features due to deep matching [S1, unofficial].
-   **Limitations:** Requires calibrated poses and intrinsics [S1, unofficial]. Computationally expensive for large numbers of input images [S1, unofficial].
-   **When to use:** When a robust, dense initialization is needed for differentiable Voronoi ray tracing, especially in scenes where traditional SfM might fail [S1, unofficial].
-   **When not to use:** If computational resources for RoMa matching are limited, or if the scene has no overlapping views for matching [S1, unofficial].

## Background
This method implements the dense initialization strategy originally explored by EDGS [Kotovenko et al. 2026] and detailed in [S1, unofficial]. It extends the strategy by using RoMa v2 [Edstedt et al. 2025] for matching and a density-aware subsampling technique. The Voronoi adjacency is constructed using the algorithm of Taveira et al. [2026] [S1, unofficial].

## Sources
[S1] Differentiable Voronoi Ray Tracing Beyond Rasterization Speeds, https://arxiv.org/abs/2608.17682, fetched 2026-10-27 (unofficial)
