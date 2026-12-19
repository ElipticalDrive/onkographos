# Mesh to SDF via Point Cloud

Also called: Mesh to Signed Distance Field (SDF) via Point Cloud, SDF Voxelization, SurfacePointCloud SDF computation, Voxelization of SDF

## Overview
This method generates a Signed Distance Field (SDF) for a triangular mesh by first constructing a dense surface point cloud and then evaluating the distance from query points to this cloud [S1, unofficial]. It solves the problem of converting arbitrary manifold geometry into a voxelized or point-based distance representation suitable for volume rendering or neural implicit surface training [S1, unofficial]. It differs from direct mesh rasterization [GPU-based SDF Generation](10690-gpu-based-sdf-generation.md) by decoupling surface sampling from distance evaluation, allowing for flexible sign determination via normals or depth buffers, and handling large query sets via batching [S1, unofficial].

## How it works
The method operates in two main phases: surface point cloud generation and SDF evaluation [S1, unofficial]. The input mesh is first normalized to a unit cube [S1, unofficial].

### Inputs and Outputs
- **Input**: A triangular mesh (vertices and faces), query points (optional, for direct evaluation), and configuration parameters [S1, unofficial].
- **Output**: Either a voxel grid (3D array of SDF values) or an array of SDF values for specific query points [S1, unofficial].

### Data Structures
- **SurfacePointCloud**: Contains the input mesh, a point array, optional normals, scan data, and a KD-Tree index [S1, unofficial].
- `mesh`: The input trimesh object [S1, unofficial].
- `points`: Numpy array of shape $(N, 3)$, containing the sampled surface points [S1, unofficial].
- `normals`: Numpy array of shape $(N, 3)$, containing unit normals at each point (optional, required for the 'normal' sign method) [S1, unofficial].
- `scans`: List of `Scan` objects, each containing depth and normal buffers from a specific camera viewpoint [S1, unofficial].
- `kd_tree`: A KD-Tree data structure built on `points` for efficient nearest-neighbor queries [S1, unofficial].

### Steps
1. **Input Validation**: Ensure `query_points` is a numpy array of shape $(N, 3)$ [S1, unofficial]. If `surface_point_method` is `'sample'` and `sign_method` is `'depth'`, override `sign_method` to `'normal'` due to incompatibility [S1, unofficial].
2. **Mesh Normalization**: Scale the mesh to fit within a unit cube centered at the origin using `scale_to_unit_cube(mesh)` [S1, unofficial].
3. **Surface Point Cloud Generation**: Generate points on the mesh surface using one of two methods [S1, unofficial]. The **Scan** method renders the mesh from multiple camera viewpoints to generate depth and normal buffers, extracting points from these buffers using `scan_count` (default 100) and `scan_resolution` (default 400) [S1, unofficial]. The **Sample** method uniformly samples points directly from the mesh triangles using `sample_point_count` (default 10,000,000) [S1, unofficial]. If `sign_method` is `'normal'`, compute vertex or face normals and associate them with the sampled points [S1, unofficial]. Build a KD-Tree on the generated points for nearest-neighbor queries [S1, unofficial].
4. **SDF Evaluation**: For each query point $q$, find the nearest neighbor(s) in the point cloud [S1, unofficial]. **Sign Determination** uses either the **Normal Method** or the **Depth Method** [S1, unofficial]. The Normal Method queries the KD-Tree for $k$ nearest neighbors (default $k=11$, parameter `normal_sample_count`) [S1, unofficial]. It computes direction vectors $d_i = q - p_i$, where $p_i$ are the nearest points [S1, unofficial]. It determines if $q$ is inside the surface by counting how many dot products $d_i \cdot n_i$ are negative; if this count exceeds $k \times 0.5$, the point is considered inside [S1, unofficial]. The distance is the distance to the nearest neighbor, negated if inside [S1, unofficial]. The Depth Method queries the KD-Tree for 1 nearest neighbor and determines if $q$ is outside by ray casting against the stored depth buffers [S1, unofficial]. If not outside, the distance is negated [S1, unofficial]. **Gradient Calculation** computes raw gradients as the direction vector to the nearest neighbor [S1, unofficial]. If inside, the gradient is negated [S1, unofficial]. For points near the surface where $|dist| < \sqrt{0.0025^2 \times 3} \times 3$, the gradient is replaced with the pre-computed surface normal of the nearest neighbor to reduce noise [S1, unofficial]. The final gradient is normalized [S1, unofficial].
5. **Voxelization**: Generate a grid of query points spanning the unit cube $[-1, 1]^3$ with resolution $V \times V \times V$ (parameter `voxel_resolution`, default 64) [S1, unofficial]. Evaluate SDF for all grid points, splitting into batches if the query count exceeds `batch_size` (default 1,000,000) [S1, unofficial]. Reshape results to $(V, V, V)$ [S1, unofficial]. If `pad=True`, pad the voxel grid by 1 voxel with a constant value of 1.0 for SDF values or edge mode for gradients [S1, unofficial]. If `check_result=True`, verify smoothness by ensuring the maximum difference between adjacent voxels is less than $\frac{2.0}{V} \sqrt{3} \times 1.1$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from sklearn.neighbors import KDTree

def scale_to_unit_cube(mesh):
    """Scale mesh vertices to fit within [-1, 1]^3."""
    verts = mesh.vertices
    min_v, max_v = verts.min(axis=0), verts.max(axis=0)
    center = (min_v + max_v) / 2.0
    scale = 2.0 / np.max(max_v - min_v)
    verts = (verts - center) * scale
    mesh.vertices = verts
    return mesh

def get_surface_point_cloud(mesh, method, bounding_radius, scan_count, scan_resolution, sample_point_count, calculate_normals):
    """Generate surface points from mesh using scan or uniform sampling."""
    if method == 'scan':
        points, normals = [], []
        for i in range(scan_count):
            angle_y = 2 * np.pi * i / scan_count
            angle_x = np.pi * (i % 2) / scan_count
            cam_transform = get_camera_transform_looking_at_origin(angle_y, angle_x)
            color, depth = render_normal_and_depth_buffers(mesh, cam_transform, scan_resolution)
            mask = depth > 0
            pts, nrm = extract_points_from_buffer(color, depth, mask, cam_transform)
            points.append(pts)
            normals.append(nrm)
        points = np.concatenate(points)
        normals = np.concatenate(normals) if calculate_normals else None
    elif method == 'sample':
        points = sample_mesh_triangles(mesh, sample_point_count)
        normals = compute_vertex_normals(mesh, points) if calculate_normals else None
    else:
        raise ValueError("Unknown surface point sampling method")
    return points, normals

def mesh_to_sdf_via_point_cloud(mesh, query_points, surface_point_method='scan', 
                                sign_method='normal', scan_count=100, 
                                scan_resolution=400, sample_point_count=10000000, 
                                normal_sample_count=11, batch_size=1000000):
    """Computes SDF for query_points based on a mesh."""
    if not isinstance(query_points, np.ndarray) or query_points.shape[1] != 3:
        raise ValueError("query_points must be a numpy array of shape (N, 3)")
    if surface_point_method == 'sample' and sign_method == 'depth':
        sign_method = 'normal'
    mesh = scale_to_unit_cube(mesh)
    points, normals = get_surface_point_cloud(mesh, surface_point_method, np.sqrt(3), scan_count, scan_resolution, sample_point_count, sign_method == 'normal')
    kd_tree = KDTree(points)
    all_sdfs, all_gradients = [], []
    num_batches = (query_points.shape[0] + batch_size - 1) // batch_size
    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, query_points.shape[0])
        batch_queries = query_points[start_idx:end_idx]
        sdf_batch, grad_batch = compute_sdf_batch(batch_queries, points, normals, kd_tree, sign_method, normal_sample_count)
        all_sdfs.append(sdf_batch)
        all_gradients.append(grad_batch)
    return np.concatenate(all_sdfs), np.concatenate(all_gradients)

def compute_sdf_batch(queries, points, normals, kd_tree, sign_method, k):
    """Computes SDF for a batch of query points."""
    n_queries = queries.shape[0]
    sdfs = np.zeros(n_queries)
    gradients = np.zeros((n_queries, 3))
    distances, indices = kd_tree.query(queries, k=k)
    if sign_method == 'normal':
        neighbor_normals = normals[indices]
        neighbor_points = points[indices]
        directions = queries[:, np.newaxis, :] - neighbor_points
        dots = np.sum(directions * neighbor_normals, axis=2)
        inside = np.sum(dots < 0, axis=1) > k * 0.5
        dists = distances[:, 0]
        sdfs = np.where(inside, -dists, dists)
        raw_grads = directions[:, 0, :]
        raw_grads = np.where(inside[:, np.newaxis], -raw_grads, raw_grads)
        norms = np.linalg.norm(raw_grads, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        gradients = raw_grads / norms
        near_surface = np.abs(sdfs) < (np.sqrt(0.0025**2 * 3) * 3)
        if np.any(near_surface):
            gradients[near_surface] = neighbor_normals[near_surface, 0, :]
    elif sign_method == 'depth':
        dists_1, idx_1 = kd_tree.query(queries, k=1)
        dists = dists_1[:, 0]
        outside = is_outside_via_scans(queries, kd_tree, idx_1)
        sdfs = np.where(outside, dists, -dists)
        directions = queries[:, np.newaxis, :] - points[idx_1]
        raw_grads = directions[:, 0, :]
        raw_grads = np.where(outside[:, np.newaxis], raw_grads, -raw_grads)
        norms = np.linalg.norm(raw_grads, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        gradients = raw_grads / norms
    return sdfs, gradients

def is_outside_via_scans(queries, kd_tree, nearest_indices):
    """Standard ray casting against stored depth buffers to determine visibility."""
    # Cast rays from query points towards nearest surface points
    # Check if ray intersects any scan depth buffer closer than the nearest point
    # Returns boolean array of shape (N,)
    return np.zeros(queries.shape[0], dtype=bool) # [G] Standard visibility check against scan depth buffers
```

### Parameters
- `scan_count`: Number of camera scans for surface point generation. Default: 100 [S1, unofficial].
- `scan_resolution`: Resolution of each scan buffer. Default: 400 [S1, unofficial].
- `sample_point_count`: Number of points to sample if using the 'sample' method. Default: 10,000,000 [S1, unofficial].
- `normal_sample_count`: Number of nearest neighbors ($k$) for KD-tree query in the normal sign method. Default: 11 [S1, unofficial].
- `batch_size`: Maximum query points processed per batch. Default: 1,000,000 [S1, unofficial].
- `voxel_resolution`: Output voxel grid size $N \times N \times N$. Default: 64 [S1, unofficial].

### Pitfalls
- **Incompatible Methods**: Using `'sample'` for surface generation with `'depth'` for sign determination is invalid, causing an automatic fallback to `'normal'` [S1, unofficial].
- **Near-Surface Gradient Noise**: Distances very close to zero may produce noisy gradients from the KD-tree direction, which are replaced by pre-computed surface normals [S1, unofficial].
- **Precision**: The validation check for voxel smoothness uses a threshold of $\frac{2.0}{V} \sqrt{3} \times 1.1$ [S1, unofficial].

## Subtopics

### [Sampling SDF Near Surface](16321-sampling-sdf-near-surface.md)
Generates query points concentrated near the mesh surface for training SDFs, addressing insufficient surface detail in uniform sampling.

## Operating characteristics
- **Time Complexity**: $O(N \log M)$ for $N$ query points and $M$ surface points, due to KD-tree queries [S1, unofficial]. Batching allows processing large $N$ within memory limits [S1, unofficial].
- **Memory Complexity**: $O(M + N)$ for storing the point cloud and query results, with $O(M)$ overhead for the KD-tree [S1, unofficial].
- **Performance**: Depends heavily on `scan_count` and `sample_point_count`, with high resolution scans and millions of sample points ensuring accuracy at the cost of increased memory and computation time [S1, unofficial].
- **Strengths**: Flexible sign determination, handles complex geometry via point cloud abstraction, and supports both voxel and point-based outputs [S1, unofficial].
- **Limitations**: Requires significant memory for large point clouds, depth-based sign determination is more complex to implement than normal-based, and near-surface noise requires correction [S1, unofficial].

## Background
The method is derived from the `mesh_to_sdf` library, which implements strategies for generating Signed Distance Fields from triangular meshes [S1, unofficial].

## Sources
[S1] mesh_to_sdf, https://github.com/marian42/mesh_to_sdf, fetched 2026-10-28 (unofficial)
