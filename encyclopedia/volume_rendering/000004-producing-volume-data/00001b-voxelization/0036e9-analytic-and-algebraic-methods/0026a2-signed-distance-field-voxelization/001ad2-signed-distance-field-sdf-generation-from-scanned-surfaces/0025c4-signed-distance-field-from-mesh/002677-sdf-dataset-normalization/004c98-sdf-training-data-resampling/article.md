# SDF Training Data Resampling

Also called: Point cloud sampling for SDF, SDF Training Sample Generation, volume/surface resampling

## Overview
Generates a balanced set of training points (surface, uniform, volume) with ground-truth Signed Distance Field (SDF) values for neural network training [S1, unofficial]. It differs from [SDF Grid Resampling from File](4878-sdf-grid-resampling-from-file.md) by generating samples on-the-fly from a mesh geometry rather than loading pre-computed voxel grids, and from [Mesh Normalization](3796-mesh-normalization.md) by adding the sampling and distance query logic [S1, S2, unofficial].

## How it works
**Inputs:**
- Triangular mesh with vertices $V$ and faces $F$ [S1, S2, unofficial].
- Total sample count $N$ [S1, S2, unofficial].
- Sampling ratios $r_s$ (surface) and $r_u$ (uniform), or base count $N_{base}$ [S1, S2, unofficial].
- Perturbation range $d=0.2$ [S1, unofficial].
- Optional octree structure or axis-aligned bounding box (AABB) bounds [S2, unofficial].
- Boolean flag `uniform_only` to skip surface sampling [S2, unofficial].

**Outputs:**
- Positions tensor $P \in \mathbb{R}^{N \times 3}$ [S1, S2, unofficial].
- Distances tensor $D \in \mathbb{R}^{N}$ [S1, S2, unofficial].

**Data Structures:**
- Bounding Volume Hierarchy (BVH) for fast SDF queries [S1, S2, unofficial].
- Triangle cumulative distribution function (CDF) for uniform surface sampling [S2, unofficial].
- Random number generator (RNG) state [S2, unofficial].

**Steps:**

1. **Normalize Mesh:** Compute center $c = \frac{1}{|V|}\sum v_i$ [S1, unofficial]. Subtract center: $v'_i = v_i - c$. Compute max norm $r_{max} = \max_i \|v'_i\|$ [S1, unofficial]. Scale by $s = \frac{1.0/1.03}{r_{max}}$. Final vertices: $v''_i = v'_i \cdot s$ [S1, unofficial].
2. **Build BVH:** Construct `cubvh.cuBVH` (or equivalent) from $V, F$ [S1, S2, unofficial].
3. **Calculate Counts:** Two approaches exist [S1, S2, unofficial]. S1 uses ratios: $N_{surface} = \lfloor N \cdot r_s \rfloor$, $N_{uniform} = \lfloor N \cdot r_u \rfloor$, $N_{volume} = N - N_{surface} - N_{uniform}$ [S1, unofficial]. S2 uses a base count $N_{base} = N / 8$: $N_{surface\_exact} = 4 \cdot N_{base}$, $N_{surface\_offset} = 3 \cdot N_{base}$, $N_{surface} = N_{surface\_exact} + N_{surface\_offset}$, $N_{uniform} = N_{base}$ (or $N$ if `uniform_only`) [S2, unofficial].
4. **Generate Surface Points:** S1 repeats vertices if needed, shuffles, and takes $N_{surface}$ points with distance 0 [S1, unofficial]. S2 samples uniformly on triangle surfaces using CDF, splits into exact (distance 0) and offset [S2, unofficial].
5. **Generate Uniform/Volume Points:** S1 samples $N_{volume}$ points with normals from mesh, perturbs with Gaussian $\delta \sim \mathcal{N}(0, (d/6)^2 I)$, clips magnitude to $d$, adds to anchors [S1, unofficial]. S2 samples uniformly in $[-1, 1]^3$, confines to octree leaves or AABB inflated by `zero_offset`, and perturbs offset points with Logistic distribution (stddev $\sigma$) [S2, unofficial].
6. **Query SDF:** Compute signed distances for all non-zero-distance points using BVH [S1, S2, unofficial].
7. **Concatenate and Shuffle:** Combine all points and distances, shuffle the final dataset [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def sample_sdf_training_data(mesh_vertices, mesh_faces, total_samples, surface_ratio=0.0, uniform_ratio=0.05, d=0.2):
    # 1. Normalize
    center = mesh_vertices.mean(dim=0)
    vertices = mesh_vertices - center
    r_max = vertices.norm(dim=1).max().clamp_min(1e-8) # [G] guard against division by zero
    target_radius = 1.0 / 1.03
    scale = target_radius / r_max
    vertices = vertices * scale

    # 2. Build BVH
    # [G] In practice, construct a BVH (e.g., cubvh.cuBVH) from vertices and faces
    bvh = None 

    # 3. Calculate counts (S1 style)
    num_surface = int(total_samples * surface_ratio)
    num_uniform = int(total_samples * uniform_ratio)
    num_volume = total_samples - num_surface - num_uniform

    points_list = []
    distances_list = []

    # 4. Surface points
    if num_surface > 0:
        repeat_factor = (num_surface + len(vertices) - 1) // len(vertices)
        surf_pts = vertices.repeat(repeat_factor, 1)[:num_surface]
        perm = torch.randperm(num_surface)
        surf_pts = surf_pts[perm]
        surf_dists = torch.zeros(num_surface)
        points_list.append(surf_pts)
        distances_list.append(surf_dists)

    # 5. Uniform points
    if num_uniform > 0:
        unif_pts = torch.rand(num_uniform, 3) * 2.0 - 1.0
        unif_dists = query_bvh_sdf(bvh, unif_pts)
        points_list.append(unif_pts)
        distances_list.append(unif_dists)

    # 6. Volume points (S1 style)
    if num_volume > 0:
        vol_pts = vertices[:num_volume] # [G] sample from surface anchors
        sigma = d / 6.0
        delta = torch.randn(num_volume, 3) * sigma
        r = delta.norm(dim=1)
        mask = r > d
        if mask.any():
            delta[mask] *= (d / r[mask]).unsqueeze(1)
        vol_pts = vol_pts + delta
        vol_dists = query_bvh_sdf(bvh, vol_pts)
        points_list.append(vol_pts)
        distances_list.append(vol_dists)

    # 7. Concatenate and shuffle
    all_points = torch.cat(points_list, dim=0)
    all_dists = torch.cat(distances_list, dim=0)
    perm = torch.randperm(len(all_points))
    return all_points[perm], all_dists[perm]

def query_bvh_sdf(bvh, points):
    # [G] Queries the BVH for signed distances; returns tensor of shape (len(points),)
    return torch.zeros(len(points))
```

## Subtopics

### Training Preparation
If `generate_sdf_data_online` is true, set `training.size` to `batch_size` [S2, unofficial]. Enlarge buffers for positions, distances, and their shuffled counterparts to `training.size` [S2, unofficial]. Call `generate_training_samples_sdf` with `uniform_only=false` [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, S2, unofficial].
- **Memory:** $O(N)$ for storing points and distances [S1, S2, unofficial].
- **Performance:** GPU-accelerated via CUDA kernels (e.g., `linear_kernel`) for sampling and BVH queries [S2, unofficial].
- **Strengths:** Provides balanced training data (surface, uniform, volume) which is critical for SDF network convergence [S1, S2, unofficial].
- **Limitations:** Not given in the sources [S1, S2, unofficial].

## Background
Used to prepare training datasets for neural networks that predict SDF values from 3D coordinates [S1, S2, unofficial].

## Sources
[S1] naver-ai/TetraSDF, https://github.com/naver-ai/TetraSDF, fetched 2026-10-27 (unofficial)
[S2] jaeyeol816/Dynamic-NGPs, https://github.com/jaeyeol816/Dynamic-NGPs, fetched 2026-10-27 (unofficial)
