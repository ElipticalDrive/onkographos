# Forward-Mode Derivative of Monte Carlo 2D Voxelization
## Overview
Computes the forward-mode derivatives of the voxel occupancy grid with respect to the input mesh vertex positions [S1, unofficial]. It extends [Monte Carlo 2D Voxelization](1734-monte-carlo-2d-voxelization.md) by propagating gradients through the Monte Carlo integration of the generalized winding number boundary term [S1, unofficial]. Unlike the forward pass which only computes occupancy, this method computes $\frac{\partial \text{occupancy}}{\partial \text{vertices}}$ using the same sampling strategy, enabling gradient-based optimization of mesh geometry [S1, unofficial].

## How it works
**Inputs:**
- `vertices`: Array of shape $(N, 2)$ containing 2D vertex positions [S1, unofficial].
- `edges`: Array of shape $(M, 2)$ containing vertex indices for each edge [S1, unofficial].
- `d_vertices`: Array of shape $(N, 2)$ containing seed gradients with respect to vertex positions [S1, unofficial].
- `voxel_size`: Scalar defining the grid resolution [S1, unofficial].
- `num_samples_per_simplex`: `uint32_t` specifying the number of Monte Carlo samples per simplex [S1, unofficial].
- `filter.radius`: Radius of the voxelization filter [S1, unofficial].
- `min_coord`, `max_coord`: Bounds passed to the grid support query [S1, unofficial].

**Outputs:**
- `d_occupancy`: Array of shape $(H, W)$ containing the computed gradients of the occupancy grid with respect to the input vertices [S1, unofficial].

**Data Structures:**
- `d_occupancy`: Accumulates contributions from all edge samples and is initialized to zero [S1, unofficial].
- `d_vertices`: Input gradients used to compute the directional derivative of the sample position on the edge [S1, unofficial].

**Steps:**
1. **Initialize**: Create a random engine and distribution identical to the forward pass [S1, unofficial]. Initialize `d_occupancy` to zero [S1, unofficial].
2. **Loop over edges**: Iterate $e$ from $0$ to $M-1$ [S1, unofficial].
   a. Retrieve vertex indices $v0\_idx = edges[e][0]$ and $v1\_idx = edges[e][1]$ [S1, unofficial].
   b. Get positions $\mathbf{v}_0 = \text{vertices}[v0\_idx]$ and $\mathbf{v}_1 = \text{vertices}[v1\_idx]$ [S1, unofficial].
   c. Compute edge vector $\mathbf{v}_{01} = \mathbf{v}_1 - \mathbf{v}_0$ [S1, unofficial].
   d. Compute edge normal $\mathbf{n} = \text{normalize}(\langle v_{01,y}, -v_{01,x} \rangle)$ (90-degree clockwise rotation) [S1, unofficial].
   e. Compute edge length $L = \|\mathbf{v}_{01}\|$ [S1, unofficial].
   f. **Loop over samples**: Iterate sample index $s$ from $0$ to $\text{num\_samples\_per\_simplex}-1$ [S1, unofficial].
      i. Generate uniform random number $u \in [0, 1)$ [S1, unofficial]. If stratified sampling is used, $u = (s + u) \times \frac{1}{\text{num\_samples\_per\_simplex}}$ [S1, unofficial].
      ii. Compute the derivative of the boundary point $\mathbf{x}_{bn} = \mathbf{v}_0 + u \mathbf{v}_{01}$ with respect to vertices:
          $$ \frac{\partial \mathbf{x}_{bn}}{\partial \mathbf{v}_0} = \mathbf{n} (1 - u) $$
          $$ \frac{\partial \mathbf{x}_{bn}}{\partial \mathbf{v}_1} = \mathbf{n} u $$
          [S1, unofficial]
      iii. Compute the directional derivative of the boundary point using the input vertex gradients $\mathbf{d}_{v0}$ and $\mathbf{d}_{v1}$ from `d_vertices`:
          $$ \mathbf{d}_{x_{bn}} = \text{dot}(\mathbf{d}_{v0}, \frac{\partial \mathbf{x}_{bn}}{\partial \mathbf{v}_0}) + \text{dot}(\mathbf{d}_{v1}, \frac{\partial \mathbf{x}_{bn}}{\partial \mathbf{v}_1}) $$
          [S1, unofficial]
      iv. Compute the sample position on the edge: $\mathbf{x}_{sample} = \mathbf{v}_0 + u \mathbf{v}_{01}$ [S1, unofficial].
      v. Convert to grid coordinates: $\mathbf{c} = \text{point\_to\_grid\_coord}(\mathbf{x}_{sample}, \text{voxel\_size})$ [S1, unofficial].
      vi. Determine filter support: Query voxel indices $(nx, ny)$ within the filter radius using `get_grid_support` [S1, unofficial].
      vii. **Loop over affected voxels**: For each voxel $(nx, ny)$ in the support:
           1. Compute voxel center $\mathbf{c}_{center} = \langle nx \cdot \text{voxel\_size} + \text{half\_voxel\_size\_minus\_one}_x, ny \cdot \text{voxel\_size} + \text{half\_voxel\_size\_minus\_one}_y \rangle$ [S1, unofficial].
           2. Compute the gradient contribution by dotting $\mathbf{d}_{x_{bn}}$ with the gradient of the smoothing kernel evaluated at $\mathbf{x}_{sample} - \mathbf{c}_{center}$ [S1, unofficial].
           3. Accumulate the result into `d_occupancy[ny, nx]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def forward_mode_derivative_mc_2d_voxelize(
    vertices: list,
    edges: list,
    d_vertices: list,
    voxel_size: float,
    num_samples_per_simplex: int,
    filter_radius: float,
    min_coord: list,
    max_coord: list,
    use_stratified: bool = False
) -> list:
    width = int(math.ceil((max_coord[0] - min_coord[0]) / voxel_size))
    height = int(math.ceil((max_coord[1] - min_coord[1]) / voxel_size))
    d_occupancy = [[0.0 for _ in range(width)] for _ in range(height)]
    half_voxel_size_minus_one = [voxel_size / 2.0, voxel_size / 2.0]
    
    rng = random.Random()
    stratum_size = 1.0 / num_samples_per_simplex
    
    for e in range(len(edges)):
        v0_idx = edges[e][0]
        v1_idx = edges[e][1]
        v0 = vertices[v0_idx]
        v1 = vertices[v1_idx]
        v0v1 = [v1[0] - v0[0], v1[1] - v0[1]]
        length = math.hypot(*v0v1)
        
        normal_x = v0v1[1]
        normal_y = -v0v1[0]
        norm_len = math.hypot(normal_x, normal_y)
        if norm_len > 0:
            normal_x /= norm_len
            normal_y /= norm_len
        else:
            normal_x, normal_y = 0.0, 0.0
            
        for s in range(num_samples_per_simplex):
            u = rng.random()
            if use_stratified:
                u = (s + u) * stratum_size
            
            d_xbn_d_v0_x = normal_x * (1.0 - u)
            d_xbn_d_v0_y = normal_y * (1.0 - u)
            d_xbn_d_v1_x = normal_x * u
            d_xbn_d_v1_y = normal_y * u
            
            d_v0 = d_vertices[v0_idx]
            d_v1 = d_vertices[v1_idx]
            d_xbn = (d_v0[0] * d_xbn_d_v0_x + d_v0[1] * d_xbn_d_v0_y) + \
                    (d_v1[0] * d_xbn_d_v1_x + d_v1[1] * d_xbn_d_v1_y)
            
            sample_x = v0[0] + u * v0v1[0]
            sample_y = v0[1] + u * v0v1[1]
            
            grid_x = int((sample_x - min_coord[0]) / voxel_size)
            grid_y = int((sample_y - min_coord[1]) / voxel_size)
            grid_x = max(0, min(grid_x, width - 1))
            grid_y = max(0, min(grid_y, height - 1))
            
            radius_cells = filter_radius / voxel_size
            support = []
            for dx in range(-int(radius_cells), int(radius_cells) + 1):
                for dy in range(-int(radius_cells), int(radius_cells) + 1):
                    nx = grid_x + dx
                    ny = grid_y + dy
                    if 0 <= nx < width and 0 <= ny < height:
                        dist_sq = (dx * voxel_size)**2 + (dy * voxel_size)**2
                        if dist_sq <= filter_radius**2:
                            support.append((nx, ny))
            
            for (nx, ny) in support:
                n_center_x = nx * voxel_size + half_voxel_size_minus_one[0]
                n_center_y = ny * voxel_size + half_voxel_size_minus_one[1]
                dx = sample_x - n_center_x
                dy = sample_y - n_center_y
                dist_sq = dx**2 + dy**2
                
                # Standard box filter derivative [G]
                if dist_sq <= (filter_radius * 0.5)**2:
                    kernel_grad = -1.0 / (filter_radius * 0.5)
                else:
                    kernel_grad = 0.0
                
                grad_contribution = d_xbn * kernel_grad
                d_occupancy[ny][nx] += grad_contribution
                
    return d_occupancy
```

**Parameters:**
- `Mode`: `DifferentiationMode::Forward` [S1, unofficial].
- `d_vertices`: Input gradients, shape $(N, 2)$, type `Float` [S1, unofficial].
- `d_occupancy`: Output gradients, shape $(H, W)$, type `Float` [S1, unofficial].
- `num_samples_per_simplex`: Number of Monte Carlo samples per simplex [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero-length edges**: If $\mathbf{v}_0 = \mathbf{v}_1$, the normal vector is undefined and must be guarded [G].
- **Precision**: Accumulating gradients in `d_occupancy` may suffer from precision loss if many edges contribute to the same voxel [G].
- **Boundary Conditions**: The filter support calculation must correctly clamp voxel indices to the grid bounds [G].

## Subtopics

### Forward Differentiable Monte Carlo Voxelization
A variant that generalizes the 2D forward-mode derivative to both 2D and 3D cases [S1, unofficial]. It validates inputs (`d_vertices` and `d_occupancy` shapes and device placement) and dispatches to the appropriate 2D or 3D implementation with `DifferentiationMode::Forward` [S1, unofficial]. It accepts `d_vertices` of shape $(N, \text{dim})$ and outputs `d_occupancy` of shape $(H, W)$ or $(D, H, W)$ [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1, unofficial].
- **Memory Complexity**: Not given in the sources [S1, unofficial].
- **Performance**: Not given in the sources [S1, unofficial].
- **Strengths**: Provides exact gradients for the Monte Carlo estimator; differentiable with respect to vertex positions; supports adaptive and stratified sampling [G].
- **Limitations**: Stochastic noise in gradients due to Monte Carlo sampling; requires careful tuning of sample counts for smooth gradients [G].

## Background
The method is part of the "Differentiable Voxelization of Surface Representations" framework by Djuren et al. (2026) [S1, unofficial]. It builds on the generalized winding number formulation for voxelization, extending it to support gradient-based optimization of mesh geometry via forward-mode automatic differentiation [S1, unofficial]. The code is available in the `differentiable-voxelization` repository [S1, unofficial].

## Sources
[S1] Differentiable Voxelization of Surface Representations, https://github.com/mworchel/differentiable-voxelization, fetched 2026-10-29 (unofficial)
