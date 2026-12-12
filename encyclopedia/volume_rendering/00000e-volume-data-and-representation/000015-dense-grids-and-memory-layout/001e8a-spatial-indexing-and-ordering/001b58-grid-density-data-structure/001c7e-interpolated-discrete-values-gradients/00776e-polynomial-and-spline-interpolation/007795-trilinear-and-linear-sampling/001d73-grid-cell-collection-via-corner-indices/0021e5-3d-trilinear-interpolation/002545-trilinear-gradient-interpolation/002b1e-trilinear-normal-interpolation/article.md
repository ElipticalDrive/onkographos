# Trilinear Normal Interpolation


## Overview
Trilinear Normal Interpolation estimates the surface normal at a specific 3D point by interpolating pre-computed or derived normal vectors from the eight corners of the enclosing voxel using trilinear weights [S1, unofficial][S2, S3]. It solves the problem of providing smooth, continuous shading for voxelized or implicit surfaces defined by discrete grids, avoiding artifacts associated with flat shading or discontinuous gradients [S2, S3]. It differs from [Normal Approximation with Finite Differences](9736-normal-approximation-with-finite-differences.md) by explicitly handling the interpolation of the resulting vector field rather than just computing local derivatives, and from [Gradient Volume Interpolation (General)](16060-gradient-volume-interpolation-general.md) by restricting the interpolation kernel to the standard trilinear basis [S1, unofficial][S2].

## How it works
**Inputs:**
1.  Intersection point position $P = (x, y, z)$ in world or grid coordinates [S1, unofficial][S3].
2.  Grid dimensions: $N_x, N_y, N_z$ (or width, height, depth) [S1, unofficial][S2].
3.  Voxel size $\Delta$ (assumed uniform in all axes for standard trilinear) [G].
4.  Grid of normal vectors $\mathbf{N}_{grid}$, where each voxel corner $(i,j,k)$ has a normal vector $\mathbf{n}_{i,j,k} = (n_x, n_y, n_z)$ [S1, unofficial][S2]. These normals are typically computed via central finite differences of the scalar field values at the corners [S2, S3].

**Outputs:**
*   Interpolated normal vector $\mathbf{N}_{interp}$ at point $P$ [S1, unofficial][S2].

**Data Structures:**
*   The grid normals are stored as three separate arrays (or a single 3D tensor) of shape $(N_x, N_y, N_z)$ for the $x, y, z$ components respectively [S1, unofficial].
*   During interpolation, the 8 corner normals are gathered into a tensor of shape `[width, height, 8]` for each component [S1, unofficial].

**Steps:**
1.  **Identify Voxel:** Determine the integer voxel indices $(i, j, k)$ such that the point $P$ lies within the voxel defined by corners $(i,j,k)$ to $(i+1,j+1,k+1)$ [S1, unofficial][S3].
2.  **Compute Fractional Coordinates:** Calculate the local coordinates $(t_x, t_y, t_z)$ within the voxel, where $t \in [0, 1]$ [S1, unofficial]:
    $$ t_x = \frac{x - x_{min}}{\Delta x}, \quad t_y = \frac{y - y_{min}}{\Delta y}, \quad t_z = \frac{z - z_{min}}{\Delta z} $$
    where $(x_{min}, y_{min}, z_{min})$ is the position of the corner $(i,j,k)$ [S1, unofficial].
3.  **Retrieve Corner Normals:** Fetch the normal vectors $\mathbf{n}_{ijk}$ for all 8 corners of the voxel, where indices range from $i$ to $i+1$, $j$ to $j+1$, and $k$ to $k+1$ [S1, unofficial][S2].
4.  **Compute Trilinear Weights:** Calculate the weight $w_{ijk}$ for each corner $(i,j,k)$ where $i,j,k \in \{0,1\}$ [S1, unofficial]:
    $$ w_{ijk} = (1-t_x)^{1-i} t_x^i (1-t_y)^{1-j} t_y^j (1-t_z)^{1-k} t_z^k $$
5.  **Interpolate Normal Vector:** Compute the weighted sum of the 8 corner normals [S1, unofficial][S2]:
    $$ \mathbf{N}_{raw} = \sum_{i=0}^{1} \sum_{j=0}^{1} \sum_{k=0}^{1} w_{ijk} \mathbf{n}_{i,j,k} $$
6.  **Normalize:** Normalize the resulting vector to ensure it has unit length [S1, unofficial][S2]:
    $$ \mathbf{N}_{final} = \frac{\mathbf{N}_{raw}}{\|\mathbf{N}_{raw}\|} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_normal_interpolation(grid_normals_x, grid_normals_y, grid_normals_z, voxel_indices, intersection_pos, voxel_min_point, voxel_size):
    """
    grid_normals_x/y/z: Arrays of shape (Nx, Ny, Nz) containing pre-normalized corner normals.
    voxel_indices: Tuple (i, j, k) of the lower-left-back corner of the voxel containing intersection_pos.
    intersection_pos: Tuple (x, y, z) of the intersection point.
    voxel_min_point: Tuple (x_min, y_min, z_min) of the voxel's minimum corner.
    voxel_size: Scalar float, the size of one voxel edge.
    """
    i, j, k = voxel_indices
    
    # 1. Compute fractional coordinates relative to voxel_min_point
    tx = (intersection_pos[0] - voxel_min_point[0]) / voxel_size
    ty = (intersection_pos[1] - voxel_min_point[1]) / voxel_size
    tz = (intersection_pos[2] - voxel_min_point[2]) / voxel_size
    
    # Clamp to [0, 1] to handle boundary precision issues [G]
    tx = max(0.0, min(1.0, tx))
    ty = max(0.0, min(1.0, ty))
    tz = max(0.0, min(1.0, tz))
    
    # 2. Retrieve 8 corner normals
    corners_x = []
    corners_y = []
    corners_z = []
    for dx in [0, 1]:
        for dy in [0, 1]:
            for dz in [0, 1]:
                # Handle boundary conditions by clamping indices [G]
                nx = min(max(i + dx, 0), grid_normals_x.shape[0] - 1)
                ny = min(max(j + dy, 0), grid_normals_x.shape[1] - 1)
                nz = min(max(k + dz, 0), grid_normals_x.shape[2] - 1)
                corners_x.append(grid_normals_x[nx, ny, nz])
                corners_y.append(grid_normals_y[nx, ny, nz])
                corners_z.append(grid_normals_z[nx, ny, nz])
                
    # 3. Compute trilinear weights and sum weighted normals directly
    weighted_sum_x = 0.0
    weighted_sum_y = 0.0
    weighted_sum_z = 0.0
    idx = 0
    for dx in [0, 1]:
        for dy in [0, 1]:
            for dz in [0, 1]:
                # Weight formula: (1-t)^(1-i) * t^i
                wx = (1 - tx)**(1 - dx) * tx**dx
                wy = (1 - ty)**(1 - dy) * ty**dy
                wz = (1 - tz)**(1 - dz) * tz**dz
                w = wx * wy * wz
                
                weighted_sum_x += w * corners_x[idx]
                weighted_sum_y += w * corners_y[idx]
                weighted_sum_z += w * corners_z[idx]
                idx += 1
                
    # 4. Normalize result
    norm_val = math.sqrt(weighted_sum_x**2 + weighted_sum_y**2 + weighted_sum_z**2)
    if norm_val == 0:
        return (0.0, 0.0, 1.0) # Default normal if degenerate [G]
        
    return (weighted_sum_x / norm_val, weighted_sum_y / norm_val, weighted_sum_z / norm_val)
```

**Parameters:**
*   **Voxel Size:** Must be uniform for the standard formula above. If non-uniform, $t_x, t_y, t_z$ must be computed using the specific edge lengths of the voxel [G].
*   **Threshold Density:** In some contexts (e.g., [S3]), the intersection point itself is found by thresholding a scalar field (e.g., 0.5) via trilinear interpolation, but the normal interpolation step remains the same [S3].

**Edge Cases and Pitfalls:**
*   **Degenerate Normals:** If the weighted sum is zero (rare, but possible with opposing normals), normalization fails. A default normal should be returned [G].
*   **Boundary Conditions:** If the intersection point lies on the grid boundary, indices $i+1, j+1, k+1$ may exceed grid dimensions. These must be clamped to the maximum index [G].
*   **Sharp Angles:** If the surface is nearly perpendicular to the viewing ray (silhouette), position estimation errors can propagate to normal errors [S3].

## Subtopics

### Normal Vector Calculation at Resampling Points
This variant explicitly describes the process within a volume rendering pipeline where resampling points are classified [S2]. It emphasizes that the gradient vectors $\nabla F$ at the 8 voxel points must be normalized *before* trilinear interpolation [S2]. The gradient is computed using central differences: $\nabla F_{l,m,n} = [ (F_{l+1,m,n} - F_{l-1,m,n})/2\Delta x, (F_{l,m+1,n} - F_{l,m-1,n})/2\Delta y, (F_{l,m,n+1} - F_{l,m,n-1})/2\Delta z ]^T$ [S2]. The final normal is $N(S) = \text{normalize}(f_{\text{Trilinear}}(\text{normalize}(F(S))))$ [S2]. This approach is chosen when material properties are interpolated alongside normals to avoid color confusion [S2].

### Trilinear Surface Normal Estimation
This variant focuses on the accuracy of normal estimation for voxelized objects, particularly spheres [S3]. It highlights a specific experimental setup: rays are shot uniformly from the center of the sphere to minimize surface position estimation error near silhouettes, which otherwise degrades normal accuracy [S3]. The method involves finding the precise intersection $p_i$ with the trilinearly interpolated surface (threshold 0.5) and then interpolating the normals of the 8 surrounding samples [S3]. It notes that while higher-order filters are better near the Nyquist rate, trilinear is often used for its simplicity [S3].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per intersection point, as it involves a fixed number of memory accesses (8 corners) and arithmetic operations (weights and sum) [G].
*   **Memory Complexity:** $O(N)$ to store the grid normals, where $N$ is the number of voxels. Requires storing 3 floats per voxel corner [G].
*   **Strengths:** Smooth shading; continuous normals across voxel boundaries if corner normals are consistent [S1, unofficial][S2].
*   **Limitations:** Normals may not be perfectly accurate if the underlying scalar field is not smooth or if the voxel size is large relative to surface curvature [S3]. Sharp features may appear blurred [S3].
*   **When to use:** When smooth shading is required for voxel-based or implicit surfaces and computational cost is a concern [G].
*   **When not to use:** When high-frequency surface details are critical and grid resolution is insufficient, or when sampling frequency is near the Nyquist rate and higher-order interpolation is required [S3].

## Background
The method originates from the need to provide realistic shading in volume rendering and voxel-based visualization [G]. Early volume rendering methods often used flat shading or simple gradient approximations [S2]. The specific formulation of interpolating pre-computed normals via trilinear weights is detailed in implementations for differentiable rendering and SDF-based methods [S1, unofficial]. The importance of normal interpolation for accurate lighting models (like Blinn-Phong) in explosion field visualization is discussed in [S2]. The analysis of normal estimation errors in voxelized objects, comparing trilinear to other filters, is presented in [S3].

## Sources
[S1] YueJiang-nj/CVPR2020-SDFDiff, https://github.com/YueJiang-nj/CVPR2020-SDFDiff, fetched 2026-10-27 (unofficial)
[S2] A volume rendering visualization method oriented to explosion field features, https://doi.org/10.1063/5.0226283, fetched 2026-10-26
[S3] Object voxeliztion by filtering, https://doi.org/10.1145/288126.288178, fetched 2026-11-03
