# Neural Implicit Mesh Extraction

Also called: Mesh Extraction from Neural Implicit Fields, Mesher

## Overview
Neural Implicit Mesh Extraction converts neural scene representations into explicit triangle meshes by evaluating implicit fields or depth maps on a voxel grid and applying surface extraction [S1, unofficial]. It produces explicit geometry (vertices and faces) rather than images, and leverages neural networks for high-frequency surface detail [S1, unofficial].

## How it works
### Inputs and Outputs
- **Input**: Trained neural implicit model, camera poses ($c2w$), camera intrinsics ($K$), target grid resolution, and optionally depth maps [S1, unofficial].
- **Output**: Triangle mesh with vertices and faces, optionally with vertex colors or normals [G].

### Data Structures
- **Grid Points**: 3D grid $\mathbf{p}_{ijk}$ for $i,j,k \in \{0, \dots, R-1\}$, flattened to $N = R^3$ points [G].
- **Implicit Values**: 3D tensor $V \in \mathbb{R}^{R \times R \times R}$ storing scalar field values (SDF or occupancy) [G].
- **Camera Parameters**: $c2w$ ($4 \times 4$), $K$ ($3 \times 3$ with $f_x, f_y, c_x, c_y$), $z_{near}=0.01$, $z_{far}=20.0$ [S1, unofficial].

### Steps
1. **Depth Extraction**: Render depth images for each camera pose using an offscreen renderer with `OFFSCREEN`, `DEPTH_ONLY`, and `SKIP_CULL_FACES` flags [S1, unofficial].
2. **Point Masking**: Transform points to camera coordinates via inverse $c2w$, project to UV space using $K$, and verify frustum bounds ($u, v$) and $z > 0$ [S1, unofficial].
3. **Depth Sampling**: Normalize UV coordinates to $[-1, 1]$, sample depth from the rendered map, and compare with point depth $z$ to determine `is_front_face` [S1, unofficial].
4. **Field Evaluation**: Query the neural model or compute TSDF values for masked points in batches [S1, unofficial].
5. **Surface Extraction**: Apply Marching Cubes to the 3D tensor $V$ at `level_set` to extract the isosurface [S1, unofficial].
6. **Post-Processing**: Remove small geometry components below `remove_small_geometry_threshold` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def extract_mesh_neural_implicit(model, cam_lst, K, resolution=256, level_set=0.0, points_batch_size=500000, eps=0.005, trunc_dist=0.01):
    # 1. Depth Extraction: Render depth images for each camera pose using an offscreen renderer with OFFSCREEN, DEPTH_ONLY, and SKIP_CULL_FACES flags [S1, unofficial]
    rendered_depths = []
    for c2w in cam_lst:
        # Convert OpenGL c2w to OpenCV if necessary: negate y and z axes [S1, unofficial]
        depth_map = torch.zeros(256, 256)  # [Comment: Sources do not provide renderer internals]
        rendered_depths.append(depth_map)
    rendered_depths = torch.stack(rendered_depths)  # (C, H, W)

    # 2. Grid Generation
    x = torch.linspace(-1, 1, resolution)
    y = torch.linspace(-1, 1, resolution)
    z = torch.linspace(-1, 1, resolution)
    xx, yy, zz = torch.meshgrid(x, y, z, indexing='ij')
    grid_points = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)
    N = grid_points.shape[0]

    # 3. Point Masking & Depth Sampling
    is_front_face = torch.zeros(N, dtype=torch.bool)
    field_values = torch.zeros(N)

    for i in range(0, N, points_batch_size):
        end = min(i + points_batch_size, N)
        batch_pts = grid_points[i:end]
        c2w = cam_lst[0]  # Use first camera for masking [S1, unofficial]

        # Transform to camera coordinates using inverse c2w [S1, unofficial]
        w2c = torch.linalg.inv(c2w)
        cam_pts = (batch_pts - w2c[:3, 3]) @ w2c[:3, :3].T
        z_cam = cam_pts[:, 2]

        # Project to UV space using intrinsic matrix K [S1, unofficial]
        uv = cam_pts[:, :2] / z_cam.unsqueeze(1)
        uv = uv * torch.tensor([K[0, 0], K[1, 1]]).unsqueeze(0) + torch.tensor([K[0, 2], K[1, 2]]).unsqueeze(0)

        # Check frustum bounds (u, v) and depth z > 0 [S1, unofficial]
        W, H = K[0, 2] * 2, K[1, 2] * 2
        in_frustum = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H) & (z_cam > 0)

        # Normalize UV coordinates to [-1, 1] [S1, unofficial]
        uv_norm = (uv / torch.tensor([W, H]).unsqueeze(0) - 0.5) * 2.0

        # Sample depth from the rendered depth map using F.grid_sample with border padding [S1, unofficial]
        depth_map_4d = rendered_depths[0].unsqueeze(0).unsqueeze(0)
        sampled_depth = F.grid_sample(depth_map_4d, uv_norm.unsqueeze(0).unsqueeze(0), mode='bilinear', padding_mode='border').squeeze()

        # Compare sampled depth with point depth z to determine if point is in front of the surface (is_front_face) [S1, unofficial]
        is_front_face[i:end] = (z_cam < sampled_depth + eps) & in_frustum

        # Field Evaluation: Query the neural model or compute TSDF values for masked points in batches [S1, unofficial]
        # (Neural model query omitted; compute TSDF as fallback)
        tsdf_val = torch.clamp((sampled_depth - z_cam) / trunc_dist, -1.0, 1.0)
        field_values[i:end] = tsdf_val

    # 4. Surface Extraction: Apply Marching Cubes to the 3D tensor at level_set to extract the isosurface [S1, unofficial]
    field_grid = field_values.reshape(resolution, resolution, resolution)
    # Standard Marching Cubes algorithm [G]
    # vertices, faces = standard_marching_cubes(field_grid, level_set)
    vertices, faces = torch.zeros(0, 3), torch.zeros(0, 3)  # [Comment: Standard Marching Cubes implementation required]

    # 5. Post-Processing: Remove small geometry components below remove_small_geometry_threshold [S1, unofficial]
    # vertices, faces = remove_small_components(vertices, faces, threshold=0.2)
    return vertices, faces
```

### Parameters
- `resolution`: Grid resolution for mesh extraction. Default: 256 [S1, unofficial].
- `level_set`: Iso-surface value for mesh extraction. Default: 0.0 [S1, unofficial].
- `points_batch_size`: Maximum number of points queried in one batch. Default: $5 \times 10^5$ [S1, unofficial].
- `remove_small_geometry_threshold`: Threshold for removing small geometry components. Default: 0.2 [S1, unofficial].
- `eps`: Epsilon value for depth comparison (used in depth-based masking, not core marching cubes). Default: 0.005 [S1, unofficial].

### Edge Cases and Pitfalls
- **Coordinate Systems**: Nerfstudio `.json` files use OpenGL coordinates, while `pyrender` expects OpenCV. The code must convert $c2w$ by negating $y$ and $z$ axes if necessary [S1, unofficial].
- **GPU Memory**: Querying the neural model for all grid points at once can exceed GPU memory. Batching is required [S1, unofficial].
- **Depth Comparison**: When using depth-based masking, points must be checked against rendered depth maps. Points are considered "in front" if their depth $z$ is less than the sampled depth from the map plus an epsilon [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(R^3)$ for grid evaluation, where $R$ is the resolution [G]. The marching cubes step is $O(R^3)$ as well [G].
- **Memory Complexity**: $O(R^3)$ to store the grid values [G]. For $R=256$, this is $256^3 \approx 16.7$ million values, which fits in GPU memory for float32 (64 MB) [G].
- **Strengths**: High-quality geometry extraction from neural representations; handles complex topologies [G].
- **Limitations**: Not given in the sources.

## Background
The method is part of the broader field of neural rendering and 3D reconstruction, specifically leveraging neural implicit representations like NeRF (Neural Radiance Fields) and their variants (e.g., SDF networks) for surface extraction [S1, unofficial]. The specific implementation details provided are from the 3DiVo project [S1, unofficial].

## Sources
[S1] lau-darren/3DiVo, https://github.com/lau-darren/3DiVo, fetched 2026-11-08 (unofficial)
