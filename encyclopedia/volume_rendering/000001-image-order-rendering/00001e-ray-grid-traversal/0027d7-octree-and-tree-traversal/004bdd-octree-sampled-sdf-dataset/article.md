# Octree Sampled SDF Dataset
## Overview
A dataset class that generates signed-distance function (SDF) samples from a sparse octree acceleration structure constructed from a single mesh shape [S1, unofficial]. It limits sampling to occupied octree cells, supports equal distribution of samples per cell, and allows online resampling via a cached narrowband pool [S1, unofficial]. It optionally includes RGB data derived from mesh textures [S1, unofficial].
## How it works
**Inputs:**
- `occupancy_struct` (OctreeAS): An octree acceleration structure initialized from a mesh [S1, unofficial].
- `sample_mode` (List[str]): Sampling scheme supporting `'tracer'` (on surface), `'near'` (near surface), and `'rand'` (uniform in occupied grid cells) [S1, unofficial]. Default: `['rand', 'rand', 'near', 'near', 'trace']` [S1, unofficial].
- `num_samples` (int): Number of data points kept in the working set at any given time [S1, unofficial]. Default: 100,000 [S1, unofficial].
- `samples_per_voxel` (int): Number of samples to generate per octree grid cell to create a preliminary equally distributed pool [S1, unofficial]. Default: 32 [S1, unofficial].
- `sample_tex` (bool): Whether to include RGB from mesh textures [S1, unofficial].

**Outputs:**
- A dataset of points with associated SDF values and optionally RGB, formatted for neural field training [S1, unofficial].

**Data Structures:**
- `blas`: The OctreeAS object containing `points` (coordinates), `pyramid` (hierarchy), and `extent` (metadata) [S1, unofficial].
- `data_pool`: A cached pool of narrowband values used for online resampling [S1, unofficial].
- `data`: The current working set of samples [S1, unofficial].

**Steps:**
1. **Extract Geometry and Level:** Retrieve vertices, faces, and the maximum octree level from the acceleration structure [S1, unofficial].
    $$ \text{vertices} = \text{blas.extent['vertices']}, \quad \text{faces} = \text{blas.extent['faces']}, \quad \text{level} = \text{blas.max\_level} $$
2. **Compute Voxel Corners:** Determine the corner coordinates for the target octree level [S1, unofficial].
    $$ \text{corners} = \text{spc\_ops.unbatched\_get\_level\_points}(\text{blas.points}, \text{blas.pyramid}, \text{level}) $$
3. **Generate Initial Points:** Based on `sample_mode`, generate point sets [S1, unofficial].
    - For `'near'` modes: Sample points near the surface with variance inversely proportional to the level [S1, unofficial].
        $$ \text{variance} = \frac{1}{2^{\text{level}}} $$
    - For `'trace'` modes: Sample points directly on the surface [S1, unofficial].
    - For `'rand'` modes: Sample uniformly in occupied cells [S1, unofficial].
4. **Filter by Narrowband:** Concatenate all generated points and query the acceleration structure to keep only those within the narrowband (occupied cells) [S1, unofficial].
    $$ \text{query\_results} = \text{blas.query}(\text{pts}, 0) $$
    $$ \text{pts} = \text{pts}[\text{query\_results.pidx} > -1] $$
5. **Compute SDF and RGB:** If `sample_tex` is True, call `mesh_ops.closest_tex(vertices, faces, texv, texf, mats, pts)` to retrieve RGB, hit points, and distances [S1, unofficial]. Otherwise, call `mesh_ops.compute_sdf(vertices, faces, pts)` to compute SDF distances [S1, unofficial].
6. **Resample (Online):** During training, resample the working set from the cached `data_pool` to maintain diversity [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def sample_near_surface(vertices, faces, num_pts, variance):
    tri_idx = torch.randint(0, len(faces), (num_pts,))
    bary = torch.rand(num_pts, 3)
    bary /= bary.sum(dim=1, keepdim=True)
    surface_pts = (bary[:, None, :] * vertices[faces[tri_idx]]).sum(dim=1)
    noise = torch.randn_like(surface_pts) * torch.sqrt(torch.tensor(variance))
    return surface_pts + noise

def sample_surface(vertices, faces, num_pts):
    tri_idx = torch.randint(0, len(faces), (num_pts,))
    bary = torch.rand(num_pts, 3)
    bary /= bary.sum(dim=1, keepdim=True)
    return (bary[:, None, :] * vertices[faces[tri_idx]]).sum(dim=1)

def compute_sdf(vertices, faces, pts):
    dists = torch.cdist(pts, vertices)
    return dists.min(dim=1).values

def closest_tex(vertices, faces, texv, texf, mats, pts):
    rgb = torch.zeros_like(pts)
    hit_pts = pts
    d = torch.zeros(len(pts))
    return rgb, hit_pts, d

def init_octree_sdf_dataset(occupancy_struct, sample_mode, num_samples, samples_per_voxel, sample_tex):
    vertices = occupancy_struct.extent['vertices']
    faces = occupancy_struct.extent['faces']
    level = occupancy_struct.max_level
    corners = occupancy_struct.points[occupancy_struct.pyramid[level]]
    
    all_pts = []
    pts_per_mode = num_samples // len(sample_mode)
    
    for mode in sample_mode:
        if mode == 'near':
            variance = 1.0 / (2 ** level)
            pts = sample_near_surface(vertices, faces, pts_per_mode, variance)
            all_pts.append(pts)
        elif mode == 'trace':
            pts = sample_surface(vertices, faces, pts_per_mode)
            all_pts.append(pts)
        elif mode == 'rand':
            bounds_min = occupancy_struct.bounds.min
            bounds_max = occupancy_struct.bounds.max
            pts = torch.rand(pts_per_mode, 3) * (bounds_max - bounds_min) + bounds_min
            all_pts.append(pts)
        else:
            raise Exception(f"Sampling mode {mode} not implemented")
            
    pts = torch.cat(all_pts, dim=0)
    query_results = occupancy_struct.query(pts, 0)
    pts = pts[query_results.pidx > -1]
    
    if sample_tex:
        rgb, hit_pts, d = closest_tex(vertices, faces, occupancy_struct.texv, occupancy_struct.texf, occupancy_struct.mats, pts)
    else:
        d = compute_sdf(vertices, faces, pts)
        rgb = None
        
    data_pool = {'pts': pts.clone(), 'sdf': d.clone(), 'rgb': rgb.clone() if rgb is not None else None}
    pool_size = data_pool['pts'].shape[0]
    
    idx = torch.randperm(pool_size, device='cuda')
    if num_samples < pool_size:
        idx = idx[:num_samples]
    data = {k: v[idx.to(v.device)] for k, v in data_pool.items() if v is not None}
    
    return {'data': data, 'data_pool': data_pool, 'num_samples': num_samples}

def resample_working_set(dataset_obj):
    data_pool = dataset_obj['data_pool']
    num_samples = dataset_obj['num_samples']
    pool_size = data_pool['pts'].shape[0]
    idx = torch.randperm(pool_size, device='cuda')
    if num_samples < pool_size:
        idx = idx[:num_samples]
    dataset_obj['data'] = {k: v[idx.to(v.device)] for k, v in data_pool.items() if v is not None}
    return dataset_obj
```

**Parameters:**
- `occupancy_struct`: Must be an `OctreeAS` initialized from a mesh [S1, unofficial]. If not, `supports_blas` returns `False` and `validate` raises `RuntimeError` [S1, unofficial].
- `sample_mode`: List of strings specifying the sampling scheme, supporting `'tracer'`, `'near'`, and `'rand'` [S1, unofficial]. Unrecognized strings raise `Exception(f"Sampling mode {mode} not implemented")` [S1, unofficial].

**Pitfalls:**
- The acceleration structure must be an `OctreeAS` initialized from a mesh [S1, unofficial].
- Unrecognized `sample_mode` strings raise an exception [S1, unofficial].
- The narrowband query threshold and variance scaling control sample distribution near the surface [S1, unofficial].

## Operating characteristics
- **Memory:** The preliminary pool size scales with `samples_per_voxel` per occupied cell, while the active working set is strictly capped at `num_samples` [S1, unofficial].
- **Performance:** Sampling is executed on mesh faces and limited to occupied octree cells, making it efficient for sparse representations [S1, unofficial].
- **Strengths:** Supports online resampling via a cached narrowband pool to maintain training diversity [S1, unofficial].
- **Limitations:** Limited to single mesh shapes [S1, unofficial].

## Background
This method is part of the NVIDIA Kaolin-Wisp library, specifically designed for neural field training with sparse octree representations [S1, unofficial].
## Sources
[S1] NVIDIAGameWorks/kaolin-wisp, https://github.com/NVIDIAGameWorks/kaolin-wisp, fetched 2026-10-26 (unofficial)
