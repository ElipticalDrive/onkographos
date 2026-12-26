# Angular Normal Error Metric

Also called: normal angular distance, surface orientation error

## Overview
The Angular Normal Error Metric quantifies surface orientation accuracy by comparing ground-truth mesh normals with network-computed SDF gradients at sampled surface points [S1, unofficial]. It is distinct from distance-based metrics because it detects orientation mismatches, such as parallel surfaces with different normals, that distance analysis may miss [S2, unofficial].

## How it works
**Inputs:**
- Ground-truth mesh (vertices, faces) [S1, unofficial].
- Trained SDF network [S1, unofficial].
- Scaling factor `training_data.R` [S1, unofficial].
- Number of samples `n_samples` (default 2,097,152) [S1, unofficial].
- Batch size `batch_size` (default 16,384) [S1, unofficial].

**Outputs:**
- Mean Angular Error (MAE), Standard Deviation, Maximum, and Median in degrees [S1, unofficial].

**Data Structures:**
- `mesh_normals_normalized`: Tensor of shape `(N, 3)` containing unit normals for the ground-truth mesh faces [S1, unofficial].
- `net_normals_normalized`: Tensor of shape `(N, 3)` containing normalized gradients of the SDF at sampled points [S1, unofficial].

**Steps:**
1. **Sample Points:** Generate `n_samples` points on the ground-truth mesh surface [S1, unofficial].
2. **Compute Mesh Normals:** Extract face normals for the sampled points [S1, unofficial].
3. **Scale Points:** Scale the sampled points by `training_data.R` [S1, unofficial].
4. **Batch Process:** Process points in chunks of `batch_size`: enable gradients, compute SDF, compute normals via `net.normal(batch_points)`, and normalize the resulting gradients [S1, unofficial].
5. **Concatenate Normals:** Collect the normalized network normals from all batches into a single tensor [S1, unofficial].
6. **Normalize Mesh Normals:** Normalize the extracted mesh face normals to unit length [S1, unofficial].
7. **Compute Dot Products:** Calculate the dot product between mesh normals and network normals [S1, unofficial].
8. **Clamp:** Clamp dot products to `[-1.0, 1.0]` to handle floating-point precision errors [S1, unofficial].
9. **Compute Angle:** Apply `acos` to the absolute value of the clamped dot products [S1, unofficial].
10. **Convert Units:** Convert the result from radians to degrees [S1, unofficial].
11. **Aggregate Statistics:** Compute MAE, Std, Max, and Median of the angular errors [S1, unofficial].

**Formula:**
The angular error $\theta$ for a single point is:
$$
\theta = \arccos( | \mathbf{n}_{mesh} \cdot \mathbf{n}_{net} | ) \times \frac{180}{\pi}
$$
where $\mathbf{n}_{mesh}$ and $\mathbf{n}_{net}$ are normalized mesh and network normals [S1, unofficial].

**Pitfalls:**
- Dot products may exceed `[-1, 1]` due to floating-point precision, causing `acos` to return NaN; clamping is required [S1, unofficial].
- The metric uses absolute value, making it insensitive to normal flip (inward vs outward) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def compute_angular_normal_error(mesh_normals, net_normals):
    # Compute dot product
    dot_products = torch.sum(mesh_normals * net_normals, dim=1)
    # Clamp to [-1, 1] to avoid NaNs from floating point errors
    dot_products = torch.clamp(dot_products, -1.0, 1.0)
    # Compute absolute dot product for orientation-agnostic error
    abs_dot = torch.abs(dot_products)
    # Compute arccos in radians
    angular_differences_rad = torch.acos(abs_dot)
    # Convert to degrees
    angular_differences_deg = torch.rad2deg(angular_differences_rad)
    return angular_differences_deg

def evaluate_meshes(net, mesh_original, training_data, n_samples=2097152, batch_size=16384):
    # Sample points on mesh and extract corresponding face normals [G]
    points, face_indices = mesh_original.sample(n_samples, return_index=True)
    mesh_normals = mesh_original.face_normals[face_indices]
    
    # Scale points by training_data.R
    points = points * training_data.R
    
    # Process in batches
    net_normals_list = []
    num_batches = math.ceil(n_samples / batch_size)
    for i in range(num_batches):
        start = i * batch_size
        end = min((i + 1) * batch_size, n_samples)
        batch_points = points[start:end]
        
        batch_points_tensor = torch.tensor(batch_points, dtype=torch.float32, requires_grad=True)
        
        # Compute SDF and compute normals via network
        net_normals_batch = net.normal(batch_points_tensor)
        
        # Normalize gradients
        net_normals_batch = net_normals_batch / torch.norm(net_normals_batch, dim=1, keepdim=True)
        
        net_normals_list.append(net_normals_batch)
    
    net_normals = torch.cat(net_normals_list, dim=0)
    
    # Normalize mesh normals
    mesh_normals = mesh_normals / torch.norm(mesh_normals, dim=1, keepdim=True)
    
    angular_errors = compute_angular_normal_error(mesh_normals, net_normals)
    
    mae = torch.mean(angular_errors).item()
    std = torch.std(angular_errors).item()
    max_err = torch.max(angular_errors).item()
    median_err = torch.median(angular_errors).item()
    
    return {"MAE": mae, "Std": std, "Max": max_err, "Median": median_err}
```

## Subtopics

### Normal Analysis
An efficient method to compare surface smoothness by comparing the orientation of normal vectors extracted from a CAD model with gradients obtained from a 3DCT dataset [S2, unofficial]. It detects differences in curvature/orientation that distance analysis might miss, such as parallel surfaces with different orientations [S2, unofficial]. It is used to detect roughness at edges and orientation differences in industrially manufactured parts compared to CAD models [S2, unofficial]. Pitfall: Distance analysis may report no difference if interfaces overlap, even if orientations differ [S2, unofficial].

## Operating characteristics
- Time complexity: Not given in the sources.
- Memory complexity: Not given in the sources.
- Performance: Not given in the sources.
- Strengths: Sensitive to orientation errors that distance metrics miss; computationally efficient if points are already sampled [S2, unofficial].
- Limitations: Requires ground-truth mesh normals; sensitive to normal flip if absolute value is not used (though the standard metric uses absolute value) [S1, unofficial].

## Background
The Angular Normal Error Metric is used in SDF-based surface reconstruction to evaluate the quality of reconstructed surfaces [S1, unofficial]. It was introduced in the context of TetraSDF evaluation [S1, unofficial]. Normal analysis, a related concept, was proposed in the context of feature-centric volume visualization for comparing CAD models with 3DCT data [S2, unofficial].

## Sources
[S1] naver-ai/TetraSDF, https://github.com/naver-ai/TetraSDF, fetched 2026-10-27 (unofficial)
[S2] Feature Centric Volume Visualization, https://doi.org/10.2312/diss.20098222, fetched 2026-10-26 (unofficial)
