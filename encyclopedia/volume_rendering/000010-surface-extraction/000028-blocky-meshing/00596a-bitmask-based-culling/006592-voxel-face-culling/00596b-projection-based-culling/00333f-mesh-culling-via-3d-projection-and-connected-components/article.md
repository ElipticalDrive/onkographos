# Mesh Culling via 3D Projection and Connected Components

Also called: Grid Culling Pattern, Grid Culling Pattern / Mesh Culling, Mesh Culling, Mesh Culling via Multi-View Depth Projection, cull with 3d projection

## Overview
This method removes artifacts from unbounded Gaussian splatting reconstructions by classifying mesh geometry as seen, unseen, or forecast, and culling faces based on multi-view depth consistency [S1, unofficial]. It projects mesh vertices into 2D view space for multiple camera poses, compares projected depths against reference depth maps to validate front-facing visibility, and optionally filters disconnected components using an Oriented Bounding Box (OBB) [S1, unofficial]. Unlike sibling methods that rely on voxel backface tests or single-view masks, this approach aggregates visibility counts across many views to robustly identify surface geometry in noisy reconstructions [S1, unofficial].

## How it works
**Inputs**: 
- A triangular mesh $M$ with vertices $V \in \mathbb{R}^{N \times 3}$ and faces $F \in \mathbb{R}^{K \times 3}$ [G].
- A list of camera poses $C = \{c2w_i\}_{i=1}^L$ and intrinsic parameters $K = \text{diag}(f_x, f_y, 1)$ with principal point $(c_x, c_y)$ and image dimensions $H, W$ [S1, unofficial].
- Reference depth maps $D_i \in \mathbb{R}^{H \times W}$ for each camera pose, extracted from the mesh or ground truth [S1, unofficial].
- Parameters: `points_batch_size` (max points per batch, default $5 \times 10^5$), `eps` (depth tolerance, default 0.005), `forecast_radius` $r$ (default 0), and `remove_small_geometry_threshold` (default 0.2) [S1, unofficial].

**Outputs**: 
- A culled mesh $M'$ containing only faces deemed visible or forecast [G].

**Data Structures**:
- `valid`: Boolean tensor of shape $(N)$, true if vertex is seen in $\ge 20$ views [S1, unofficial].
- `valid_num`: Integer tensor of shape $(N)$, count of views where vertex is visible [S1, unofficial].
- `valid_forecast`: Boolean tensor of shape $(N)$, true if vertex is in forecast frustum and front-facing [S1, unofficial].
- `face_mask`: Boolean tensor of shape $(K)$, true if all three vertices of a face are valid [S1, unofficial].

**Steps**:

1. **Initialize Masks**: Create `valid_num` and `valid_forecast` as zero tensors on the target device with shape $(N)$ [S1, unofficial].

2. **Iterate Cameras**: For each camera pose $c2w_i$ in $C$:
   a. **Coordinate Transformation**: Negate the $y$ and $z$ rows of the rotation matrix in $c2w_i$ to adjust coordinate systems [S1, unofficial]. Compute the world-to-camera matrix $W = c2w_i^{-1}$ [S1, unofficial].
   b. **Project Vertices**: For a batch of vertices $v \in V$:
      - Append ones to form homogeneous coordinates $v_h = [v, 1]^T$.
      - Transform to camera space: $v_{cam} = W \cdot v_h$. Extract the first three rows to get $(x_c, y_c, z_c)$ [S1, unofficial].
      - Apply intrinsic matrix $K$: $uv = K \cdot v_{cam}$ [S1, unofficial].
      - Extract depth $z = uv[:, -1] + 10^{-8}$ and compute pixel coordinates: $u_{px} = uv[:, 0] / z$, $v_{px} = uv[:, 1] / z$ [S1, unofficial].
   c. **Frustum Tests**:
      - **Seen Frustum**: $in\_frustum = (u_{px} \ge 0) \land (u_{px} \le W-1) \land (v_{px} \ge 0) \land (v_{px} \le H-1) \land (z > 0)$ [S1, unofficial].
      - **Forecast Frustum** (if $r > 0$): $forecast\_frustum = (u_{px} \ge -r) \land (u_{px} \le W-1+r) \land (v_{px} \ge -r) \land (v_{px} \le H-1+r) \land (z > 0)$ [S1, unofficial].
   d. **Depth Sampling**:
      - Reshape reference depth $D_i$ to $(1, 1, H, W)$ [S1, unofficial].
      - Normalize UV grid to $[-1, 1]$ for grid sampling: $vgrid = [2u_{px}/W - 1, 2v_{px}/H - 1]$ [S1, unofficial].
      - Sample depth using bilinear interpolation with border padding: $d_{sample} = \text{grid\_sample}(D_i, vgrid, \text{padding\_mode='border'}, \text{align\_corners=True})$ [S1, unofficial].
   e. **Visibility Validation**:
      - Check front-facing geometry: $is\_front = (d_{sample} > 0.0) \land (z < d_{sample} + \text{eps})$ [S1, unofficial].
      - Update masks:
        - If $in\_frustum \land is\_front$: increment `valid_num` for these vertices [S1, unofficial].
        - If $forecast\_frustum \land is\_front$: set `valid_forecast` to true [S1, unofficial].

3. **Finalize Vertex Masks**: After processing all cameras, set `valid = (valid_num >= 20)` [S1, unofficial]. This requires projection into at least 20 cameras to be considered "seen" [S1, unofficial].

4. **Face Masking**:
   - Create `face_mask` by checking if all vertices of each face are visible: `face_mask = valid[mesh.faces].all(axis=1)` [S1, unofficial].
   - Update mesh: `mesh_with_hole.update_faces(face_mask)` [S1, unofficial].
   - Remove unreferenced vertices: `mesh_with_hole.remove_unreferenced_vertices()` [S1, unofficial].

5. **Connected Component Culling (Optional)**:
   - If `forecast_radius > 0`:
     - Create a `forecast_mask` from `valid_forecast` [S1, unofficial].
     - Compute the Oriented Bounding Box (OBB) of the cull mesh's vertices [S1, unofficial].
     - Keep only forecast faces within this OBB [S1, unofficial].
   - Filter mesh components by area:
     - Keep components where area $> \text{remove\_small\_geometry\_threshold} \times \text{global\_area}$ [S1, unofficial].
     - Alternatively, keep only the largest component if `get_largest_components` is True [S1, unofficial].

**Pseudocode**:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F
import numpy as np

def cull_mesh(mesh, cameras, depth_maps, params):
    """
    mesh: trimesh.Mesh with vertices V (N,3) and faces F (K,3)
    cameras: list of c2w matrices (4,4)
    depth_maps: list of depth maps (H,W)
    params: dict with eps, forecast_radius, points_batch_size, etc.
    """
    N = mesh.vertices.shape[0]
    device = mesh.vertices.device
    H, W = depth_maps[0].shape
    fx, fy = params.get('fx', 1.0), params.get('fy', 1.0)
    cx, cy = params.get('cx', 0.0), params.get('cy', 0.0)
    eps = params.get('eps', 0.005)
    r = params.get('forecast_radius', 0)
    batch_size = params.get('points_batch_size', 500000)

    # Initialize masks
    valid_num = torch.zeros(N, dtype=torch.int32, device=device)
    valid_forecast = torch.zeros(N, dtype=torch.bool, device=device)

    # Process vertices in batches
    num_batches = (N + batch_size - 1) // batch_size
    for b in range(num_batches):
        start = b * batch_size
        end = min((b + 1) * batch_size, N)
        vertices_batch = mesh.vertices[start:end]

        for i, (c2w, depth_map) in enumerate(zip(cameras, depth_maps)):
            # Coordinate transformation
            c2w_adj = c2w.clone()
            c2w_adj[:3, 1:3] *= -1  # Negate y and z rows
            w2c = torch.inverse(c2w_adj)

            # Project to camera space
            v_h = torch.cat([vertices_batch, torch.ones(vertices_batch.shape[0], 1, device=device)], dim=1)
            v_cam = (w2c @ v_h.T).T[:, :3]  # (x_c, y_c, z_c)

            # Apply intrinsics
            z = v_cam[:, 2] + 1e-8
            u_px = fx * v_cam[:, 0] / z + cx
            v_px = fy * v_cam[:, 1] / z + cy

            # Frustum tests
            in_frustum = (u_px >= 0) & (u_px <= W-1) & (v_px >= 0) & (v_px <= H-1) & (z > 0)

            if r > 0:
                forecast_frustum = (u_px >= -r) & (u_px <= W-1+r) & (v_px >= -r) & (v_px <= H-1+r) & (z > 0)
            else:
                forecast_frustum = torch.zeros_like(in_frustum, dtype=torch.bool)

            # Depth sampling
            depth_tensor = torch.from_numpy(depth_map).unsqueeze(0).unsqueeze(0).to(device)
            vgrid = torch.stack([2*u_px/W - 1, 2*v_px/H - 1], dim=-1).unsqueeze(0)
            depth_sample = F.grid_sample(depth_tensor, vgrid, padding_mode='border', align_corners=True).squeeze()

            # Visibility validation
            is_front = (depth_sample > 0.0) & (z < depth_sample + eps)

            # Update masks
            seen_mask = in_frustum & is_front
            valid_num[start:end] += seen_mask.int()
            valid_forecast[start:end] = valid_forecast[start:end] | (forecast_frustum & is_front)

    # Finalize seen mask
    valid = valid_num >= 20

    # Face masking
    face_mask = valid[mesh.faces].all(dim=1)

    # Connected component culling (Optional)
    if r > 0:
        forecast_mask = valid_forecast[mesh.faces].all(dim=1)
        # Compute OBB from cull mesh vertices and filter forecast faces within it [G]
        # Sources do not provide the exact OBB routine. Implement standard OBB construction and point-in-OBB test.

    # Filter mesh components by area
    # Build face adjacency graph, find connected components, compute area per component,
    # and keep those > threshold * global_area [G]
    # Or keep only the largest component if get_largest_components is True [S1, unofficial]
    
    return mesh.subset_faces(face_mask)
```

## Subtopics

### [Mesh Post-Processing (Cluster Filtering)](7002-mesh-post-processing-cluster-filtering.md)
Filters floating artifacts and disconnected components by clustering triangles and retaining only the largest connected clusters. It serves as a cleanup step following this method, specifically targeting small, noisy geometry that survives projection-based culling [G]. Unlike this method which removes occluded or distant geometry, it removes topologically isolated fragments based on triangle count.

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Measured Performance**: On the DTU dataset, this method achieves a mean Chamfer distance of 0.74 (reproduce) versus 0.80 (paper) [S1, unofficial]. On the TnT dataset, the mean F1 score is 0.32 [S1, unofficial].
- **Strengths**: Robust to noise in unbounded reconstructions; leverages multi-view consistency to reduce false positives [G].
- **Limitations**: Requires pre-extracted depth maps; sensitive to camera pose accuracy; high computational cost for large meshes and many cameras [G].
- **When to use**: When reconstructing meshes from Gaussian splatting with significant background noise or unbounded scenes [G].
- **When not to use**: For bounded scenes with clean depth maps or when real-time performance is critical [G].

## Background
Originated in the "2D Gaussian Splatting for Geometrically Accurate Radiance Fields" paper by Huang et al. (SIGGRAPH 2024) [S1, unofficial]. The method addresses the challenge of extracting clean meshes from 2D Gaussian splatting, which often produces noisy geometry due to the unbounded nature of the reconstruction [S1, unofficial]. It extends standard projection-based visibility tests by aggregating multi-view depth consistency and applying connected component filtering to remove isolated artifacts [S1, unofficial].

## Sources
[S1] hbb1/2d-gaussian-splatting, https://github.com/hbb1/2d-gaussian-splatting, fetched 2026-10-27 (unofficial)
[S2] maturk/dn-splatter, https://github.com/maturk/dn-splatter, fetched 2026-10-27 (unofficial)
