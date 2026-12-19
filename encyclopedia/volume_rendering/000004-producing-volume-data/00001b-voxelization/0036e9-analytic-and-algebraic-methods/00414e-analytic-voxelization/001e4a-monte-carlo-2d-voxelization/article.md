# Monte Carlo 2D Voxelization

Also called: Differentiable 2D Voxelization (Forward/Backward Mode), Monte Carlo 3D Voxelization, Monte Carlo Voxelization

## Overview
Monte Carlo 2D Voxelization is a differentiable method for converting a 2D triangle mesh (defined by vertices and edges) into a volumetric occupancy grid using Monte Carlo integration of the generalized winding number, with optional adaptive and stratified sampling [S1, unofficial]. It computes voxel occupancy by sampling triangles and projecting samples into voxels, using a box filter to accumulate contributions [S1, unofficial]. Unlike [Analytic Moment Voxelization](3307-analytic-moment-voxelization.md) which uses exact geometric integration, this method relies on stochastic sampling, making it robust to complex topology but introducing variance [S1, unofficial]. It builds on [Analytic Voxelization](10493-analytic-voxelization.md) by providing a differentiable path for gradient-based optimization of mesh geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Vertices:** Array of shape $(n, 2)$ containing 2D vertex coordinates, type `Float` [S1, unofficial].
*   **Edges:** Array of shape $(m, 2)$ containing edge vertex indices, type `uint32_t` [S1, unofficial].
*   **Grid Dimensions:** Width $w$ and height $h$ [S1, unofficial].
*   **Output:** Occupancy grid of shape $(h, w)$, type `Float`, initialized to zero [S1, unofficial].

**Data Structures:**
*   **Grid:** Row-major array of size $h \times w$. Index $(y, x)$ maps to linear index $y \cdot w + x$ [S1, unofficial].
*   **Filter:** Box filter with radius $r$ and evaluation function `eval(dist)` [S1, unofficial].
*   **Random State:** Engine and uniform distribution for sampling [S1, unofficial].

**Parameters:**
*   `num_samples_per_voxel`: Number of Monte Carlo samples per voxel for non-adaptive voxels [S1, unofficial].
*   `sampling_flags`: Bitmask controlling strategy. Default is `Adaptive | Stratified` [S1, unofficial].
    *   `Adaptive` (1<<0): Uses a bitset mask to identify boundary voxels [S1, unofficial].
    *   `Stratified` (1<<1): Uses stratified sampling within voxels [S1, unofficial].
*   `filter_radius`: Radius for the box filter [S1, unofficial].

**Coordinate System:**
The volume is the $[-1, 1]^2$ square. The voxel grid covers this volume exactly, from $(-1, -1)$ to $(1, 1)$ [S1, unofficial]. Voxel size is computed from grid dimensions: `voxel_size = get_voxel_size<Float>(grid)` [S1, unofficial]. The origin of a voxel at grid coordinates $(vx, vy)$ is `voxel_origin = {vx * voxel_size[0] - 1, vy * voxel_size[1] - 1}` [S1, unofficial].

**Steps:**

1.  **Initialization:**
    *   Initialize random engine and uniform distribution [S1, unofficial].
    *   Compute `voxel_size` from grid dimensions and `voxel_volume` [S1, unofficial].
    *   Compute `half_voxel_size_minus_one = 0.5 * voxel_size - 1` [S1, unofficial].
    *   If `Adaptive` flag is set:
        *   Create a bitset mask of size $h \times w$ [S1, unofficial].
        *   Call `mark_boundary_voxels` to identify voxels near the surface using the mesh edges and filter radius [S1, unofficial].

2.  **Sampling Loop:**
    *   Total samples: `num_samples_total = num_samples_per_voxel * (h * w)` [S1, unofficial].
    *   For `sample_index` from 0 to `num_samples_total - 1`:
        *   Determine `voxel_index = sample_index / num_samples_per_voxel` [S1, unofficial].
        *   Determine `sample_lane = sample_index % num_samples_per_voxel` [S1, unofficial].
        *   **Adaptive Check:**
            *   If `Adaptive` is set and the voxel at `voxel_index` is NOT marked in the mask (constant voxel):
                *   Set `num_samples_this_voxel = 1` [S1, unofficial].
                *   If `sample_lane > 0`, skip to next sample [S1, unofficial].
            *   Else:
                *   Set `num_samples_this_voxel = num_samples_per_voxel` [S1, unofficial].
        *   **Sample Position Generation:**
            *   Generate `sample_local = {distribution(engine), distribution(engine)}` in $[0, 1)^2$ [S1, unofficial].
            *   Convert `voxel_index` to coordinates `(vx, vy)` [S1, unofficial].
            *   Compute `voxel_origin = {vx * voxel_size[0] - 1, vy * voxel_size[1] - 1}` [S1, unofficial].
            *   If `Stratified` and `num_samples_this_voxel > 1`:
                *   Compute `num_samples_sqrt = sqrt(num_samples_per_voxel)` [G].
                *   Compute `stratum = {sample_lane % num_samples_sqrt, sample_lane / num_samples_sqrt}` [S1, unofficial].
                *   Compute `stratum_size = voxel_size / num_samples_sqrt` [S1, unofficial].
                *   `sample = voxel_origin + (stratum + sample_local) * stratum_size` [S1, unofficial].
            *   Else:
                *   `sample = voxel_origin + voxel_size * sample_local` [S1, unofficial].
        *   **Generalized Winding Number (GWN):**
            *   Compute `sample_occupancy = generalized_winding_number<Float, 2>(vertices, edges, sample)` [S1, unofficial].
        *   **Filtering and Accumulation:**
            *   Compute `sample_grid_coord = Point2<Float>(voxel) + sample_local` [S1, unofficial].
            *   Determine filter support range using `get_grid_support(sample_grid_coord, filter.radius / voxel_size, min_coord, max_coord)` [S1, unofficial].
            *   Compute `sample_weight = voxel_volume / num_samples_this_voxel` [S1, unofficial].
            *   For `ny` from `max(min_coord[1], 0)` to `min(grid.height(), max_coord[1]+1)`:
                *   For `nx` from `max(min_coord[0], 0)` to `min(grid.width(), max_coord[0]+1)`:
                    *   Compute `n_center = {nx * voxel_size[0] + half_voxel_size_minus_one[0], ny * voxel_size[1] + half_voxel_size_minus_one[1]}` [S1, unofficial].
                    *   Compute `filter_weight = filter.eval(n_center - sample)` [S1, unofficial].
                    *   If `filter_weight > 0`:
                        *   `n_voxel_index = ny * w + nx` [S1, unofficial].
                        *   `occupancy[n_voxel_index] += filter_weight * sample_occupancy * sample_weight` [S1, unofficial].

**Gradients (Differentiable Mode):**
*   **Forward Mode:**
    *   Input: `d_vertices` (gradients of loss w.r.t vertices), `d_occupancy` (gradients of loss w.r.t occupancy) [S1, unofficial].
    *   During accumulation, if `filter_weight > 0`:
        *   `d_occupancy[n_voxel_index] += d_xbn * filter_weight * area / num_samples_per_simplex` [S1, unofficial].
*   **Backward Mode:**
    *   Input: `d_occupancy` (gradients of loss w.r.t occupancy) [S1, unofficial].
    *   During accumulation, if `filter_weight > 0`:
        *   `differential_weight = d_occupancy[n_voxel_index] * filter_weight * area / num_samples_per_simplex` [S1, unofficial].
        *   Compute gradient of GWN w.r.t vertices `d_xbn_d_v0` and `d_xbn_d_v1` [S1, unofficial].
        *   `d_vertices[2 * v0_idx + d] += d_xbn_d_v0[d] * differential_weight` [S1, unofficial].
        *   `d_vertices[2 * v1_idx + d] += d_xbn_d_v1[d] * differential_weight` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def monte_carlo_2d_voxelization(vertices, edges, width, height, num_samples_per_voxel=16, 
                                adaptive=True, stratified=True, filter_radius=1.0):
    """
    Monte Carlo 2D Voxelization.
    
    Args:
        vertices: (N, 2) array of vertex coordinates in [-1, 1]^2.
        edges: (M, 2) array of edge indices.
        width: int, grid width.
        height: int, grid height.
        num_samples_per_voxel: int, samples per voxel.
        adaptive: bool, use adaptive sampling.
        stratified: bool, use stratified sampling.
        filter_radius: float, box filter radius.
        
    Returns:
        occupancy: (height, width) array.
    """
    occupancy = np.zeros((height, width), dtype=np.float32)
    
    voxel_size_x = 2.0 / width
    voxel_size_y = 2.0 / height
    half_voxel_size_minus_one = np.array([0.5 * voxel_size_x - 1, 0.5 * voxel_size_y - 1])
    
    mask = None
    if adaptive:
        mask = np.zeros((height, width), dtype=bool)
        for y in range(height):
            for x in range(width):
                center = np.array([x * voxel_size_x + half_voxel_size_minus_one[0], 
                                   y * voxel_size_y + half_voxel_size_minus_one[1]])
                for e in edges:
                    v0 = vertices[e[0]]
                    v1 = vertices[e[1]]
                    dist = point_to_segment_distance(center, v0, v1)
                    if dist < filter_radius * voxel_size_x:
                        mask[y, x] = True
                        break

    num_voxels = height * width
    num_samples_total = num_samples_per_voxel * num_voxels
    
    rng = np.random.default_rng()
    
    for sample_index in range(num_samples_total):
        voxel_index = sample_index // num_samples_per_voxel
        sample_lane = sample_index % num_samples_per_voxel
        
        if adaptive:
            if not mask[voxel_index // width, voxel_index % width]:
                num_samples_this_voxel = 1
                if sample_lane > 0:
                    continue
            else:
                num_samples_this_voxel = num_samples_per_voxel
        else:
            num_samples_this_voxel = num_samples_per_voxel
            
        sample_local = rng.uniform(0, 1, 2)
        
        vy = voxel_index // width
        vx = voxel_index % width
        
        voxel_origin = np.array([vx * voxel_size_x - 1, vy * voxel_size_y - 1])
        
        if stratified and num_samples_this_voxel > 1:
            sqrt_samples = int(np.sqrt(num_samples_per_voxel))
            stratum = np.array([sample_lane % sqrt_samples, sample_lane // sqrt_samples])
            stratum_size = np.array([voxel_size_x / sqrt_samples, voxel_size_y / sqrt_samples])
            sample = voxel_origin + (stratum + sample_local) * stratum_size
        else:
            sample = voxel_origin + sample_local * np.array([voxel_size_x, voxel_size_y])
            
        sample_occupancy = generalized_winding_number_2d(vertices, edges, sample)
        
        voxel_volume = voxel_size_x * voxel_size_y
        sample_weight = voxel_volume / num_samples_this_voxel
        
        sample_grid_coord = np.array([vx + sample_local[0], vy + sample_local[1]])
        min_coord = np.floor(sample_grid_coord - filter_radius / np.array([voxel_size_x, voxel_size_y])).astype(int)
        max_coord = np.ceil(sample_grid_coord + filter_radius / np.array([voxel_size_x, voxel_size_y])).astype(int)
        
        min_coord = np.clip(min_coord, 0, [width, height] - 1)
        max_coord = np.clip(max_coord, 0, [width, height] - 1)
        
        for ny in range(max(min_coord[1], 0), min(height, max_coord[1] + 1)):
            for nx in range(max(min_coord[0], 0), min(width, max_coord[0] + 1)):
                n_center = np.array([nx * voxel_size_x + half_voxel_size_minus_one[0], 
                                     ny * voxel_size_y + half_voxel_size_minus_one[1]])
                dist = n_center - sample
                filter_weight = box_filter_eval(dist, filter_radius)
                
                if filter_weight > 0:
                    n_voxel_index = ny * width + nx
                    occupancy[n_voxel_index] += filter_weight * sample_occupancy * sample_weight
                    
    return occupancy

def generalized_winding_number_2d(vertices, edges, point):
    gwn = 0.0
    for e in edges:
        v0 = vertices[e[0]]
        v1 = vertices[e[1]]
        p0 = v0 - point
        p1 = v1 - point
        angle = np.arctan2(np.cross(p0, p1), np.dot(p0, p1))
        gwn += angle
    return gwn / (2 * np.pi)

def box_filter_eval(dist, radius):
    if np.all(np.abs(dist) <= radius):
        return 1.0
    return 0.0

def point_to_segment_distance(point, v0, v1):
    l2 = np.sum((v1 - v0) ** 2)
    if l2 == 0:
        return np.sum((point - v0) ** 2)
    t = max(0, min(1, np.dot(point - v0, v1 - v0) / l2))
    projection = v0 + t * (v1 - v0)
    return np.sum((point - projection) ** 2)
```

## Subtopics

### [Forward-Mode Derivative of Monte Carlo 2D Voxelization](1876-forward-mode-derivative-of-monte-carlo-2d-voxelization.md)
Computes the forward-mode derivatives of the voxel occupancy grid with respect to the input mesh vertex positions. It extends [Monte Carlo 2D Voxelization](1734-monte-carlo-voxelization.md) by propagating gradients through the Monte Carlo integration of the generalized winding number boundary term. Unlike the forward pass which only computes occupancy, this method computes $\frac{\partial \text{occupancy}}{\partial \text{vertices}}$ using the same sampling strategy, enabling gradient-based optimization of mesh geometry.

### [Backward Differentiable Monte Carlo Voxelization](1997-backward-differentiable-monte-carlo-voxelization.md)
Computes backward-mode gradients of voxel occupancy with respect to mesh vertex positions using Monte Carlo sampling. It differs from [Forward-Mode Derivative of Monte Carlo 2D Voxelization](1876-forward-mode-derivative-of-monte-carlo-voxelization.md) by propagating gradients from the output occupancy grid back to the input vertices, enabling geometry optimization from voxel supervision.

### Palette-Based Rendering with Thresholded Selection
A post-processing step where each voxelization element $E_v$ is associated with a list of real objects $R_{v,j}$, selected based on the similarity measure $B_v$ falling within specific thresholds [S2, unofficial]. Thresholds $D_{v,j}$ are assigned to each object $R_{v,j}$ such that $D_{v,j} < D_{v,j-1}$, with $D_{v,0} = 1$ and $D_{v,T_v} = 0$ [S2, unofficial]. Element $E_v$ is rendered with object $R_{v,j}$ if $D_{v,j} \le B_v < D_{v,j-1}$ [S2, unofficial]. The association is defined as $E_v \rightarrow \{R_{v,1}, R_{v,2}, \dots, R_{v,T_v}\}$, where $T_v$ is the number of objects associated with element $E_v$ [S2, unofficial]. In the source example, the voxel size for 'Europa' text was $x_l = y_l = 1, z_l = 0.4$ with a palette size of 10 elements [S2, unofficial]. Using the similarity measure for selection ensures consistent and deterministic output, unlike random selection [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales linearly with the number of samples and edges. Adaptive sampling reduces the effective number of samples for constant voxels [S1, unofficial].
*   **Strengths:** Differentiable, robust to complex topology, easy to implement.
*   **Limitations:** Noisy output due to Monte Carlo variance, slower than analytic methods for high-resolution grids.
*   **When to use:** When differentiability is required and the mesh topology is complex.
*   **When not to use:** When high-quality, noise-free results are needed without post-processing, or when performance is critical and differentiability is not required.

## Background
The method is part of the "Differentiable Voxelization of Surface Representations" paper by Tobias Djuren, Ugo Finnendahl, Markus Worchel, Hendrik Meyer, and Marc Alexa, published in SIGGRAPH Conference Papers '26 [S1, unofficial]. It is implemented in the `dvx` package, targeting CPU and CUDA GPU [S1, unofficial]. The method uses the generalized winding number to define a smooth occupancy field, which is then integrated using Monte Carlo sampling [S1, unofficial].

## Sources
[S1] Differentiable Voxelization of Surface Representations, https://github.com/mworchel/differentiable-voxelization, fetched 2026-10-29 (unofficial)
[S2] Discretization of 3D Models Using Voxel Elements of Different Shapes, https://doi.org/10.2312/compaesth/compaesth10/091-098, fetched 2026-10-28 (unofficial)
