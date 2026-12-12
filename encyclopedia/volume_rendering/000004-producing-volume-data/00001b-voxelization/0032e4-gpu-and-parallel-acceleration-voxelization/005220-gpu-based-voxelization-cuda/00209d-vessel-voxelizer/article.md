# Vessel Voxelizer
Also called: GPU accelerated (fuzzy) voxelization of vascular structures, Vessel Voxelization

## Overview
The Vessel Voxelizer is a CUDA-accelerated method that converts vascular structures, defined as line segments with associated radii, into a 3D "fuzzy" voxel volume where each voxel's value represents the fraction of its volume occupied by the vessels [S1, unofficial]. It distinguishes itself from conservative voxelization methods by using deterministic grid supersampling within each voxel to compute a continuous occupancy value, making it suitable for soft-tissue rendering where sharp boundaries are less critical than volumetric density [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `vessel_positions`: Array of shape $(N, 2, 3)$ containing the start and end 3D coordinates for $N$ vessel segments [S1, unofficial].
    *   `vessel_radii`: Array of shape $(N,)$ containing the radius for each vessel segment [S1, unofficial].
    *   `volume_shape`: Array of 3 integers defining the dimensions $(n_x, n_y, n_z)$ of the output voxel grid [S1, unofficial].
    *   `volume_origin`: Array of 3 floats defining the $(x_0, y_0, z_0)$ coordinates of the volume's starting corner (min bounds) [S1, unofficial].
    *   `volume_spacing`: Array of 3 floats (or a single float) defining the side length of each voxel along each axis [S1, unofficial].
*   **Output:**
    *   `volume`: A 3D array of shape $(n_x, n_y, n_z)$ with `float32` values representing the fractional occupancy of vessels within each voxel [S1, unofficial].

**Data Structures:**
*   **Vessel Bounding Boxes (`vessel_bbox`):** Precomputed for each vessel $i$ [S1, unofficial]. For a vessel with start point $p_0$, end point $p_1$, and radius $r$, the bounding box is computed by sorting the coordinates of $p_0$ and $p_1$ along each axis and expanding by $r$ [S1, unofficial]. The layout is a flat array of shape $(N, 2, 3)$, where `vessel_bbox[i, 0, :]` contains the minimum coordinates and `vessel_bbox[i, 1, :]` contains the maximum coordinates for vessel $i$ [S1, unofficial].
*   **CUDA Kernel Parameters:**
    *   `volume`: `scalar*` (output)
    *   `volume_start`: `scalar*` (input, size 3)
    *   `vol_spacing`: `scalar*` (input, size 3)
    *   `n_x, n_y, n_z`: `int`
    *   `vessels`: `const scalar*` (input, shape $N \times 2 \times 3$)
    *   `vessel_bbox`: `const scalar*` (input, shape $N \times 2 \times 3$)
    *   `rads`: `const scalar*` (input, shape $N$)
    *   `n_vessels`: `int`

**Parameters:**
*   **K**: The supersampling resolution per voxel dimension. The total number of sample points per voxel is $K^3$ [S1, unofficial]. The source code hardcodes `#define K 10`, resulting in 1000 points per voxel [S1, unofficial]. A TODO item notes this should be made adaptable [S1, unofficial].
*   **Thread Block Dimensions**: Fixed at $8 \times 8 \times 8$ threads per block [S1, unofficial].

**Algorithm Steps:**

1.  **Preprocessing (CPU):**
    For each vessel $i$ with start point $p_0^i$, end point $p_1^i$, and radius $r^i$:
    *   Sort the coordinates of $p_0^i$ and $p_1^i$ along each axis to get min/max endpoints [S1, unofficial].
    *   Compute the bounding box:
        $$ \text{bbox}_{min}^i = \min(p_0^i, p_1^i) - r^i $$
        $$ \text{bbox}_{max}^i = \max(p_0^i, p_1^i) + r^i $$
    *   Store these in `vessel_bbox` [S1, unofficial].

2.  **Kernel Launch:**
    Launch a CUDA kernel with a grid dimension matching `volume_shape` and block dimension $(8, 8, 8)$ [S1, unofficial]. Each thread $(x, y, z)$ is responsible for one voxel [S1, unofficial].

3.  **Voxel Coordinate Calculation:**
    For thread $(x, y, z)$:
    *   Compute voxel minimum and maximum coordinates:
        $$ \text{voxel\_min}[d] = \text{volume\_start}[d] + x \cdot \text{vol\_spacing}[d] \quad \text{for } d \in \{0, 1, 2\} $$
        $$ \text{voxel\_max}[d] = \text{voxel\_min}[d] + \text{vol\_spacing}[d] $$

4.  **Bounding Box Culling:**
    Initialize `intersections = 0`.
    For each vessel $i$ from $0$ to $n\_vessels - 1$:
    *   Check if the voxel intersects the vessel's bounding box:
        $$ \text{intersect} = (\text{voxel\_max}[0] \ge \text{vessel\_bbox}[i, 0, 0] \land \text{voxel\_min}[0] \le \text{vessel\_bbox}[i, 1, 0]) \land $$
        $$ (\text{voxel\_max}[1] \ge \text{vessel\_bbox}[i, 0, 1] \land \text{voxel\_min}[1] \le \text{vessel\_bbox}[i, 1, 1]) \land $$
        $$ (\text{voxel\_max}[2] \ge \text{vessel\_bbox}[i, 0, 2] \land \text{voxel\_min}[2] \le \text{vessel\_bbox}[i, 1, 2]) $$
    *   If `!intersect`, skip to the next vessel [S1, unofficial].

5.  **Internal Sampling:**
    If the bounding box intersects, initialize a local array `internal_point` of size $K \times K \times K$ to zero [S1, unofficial].
    For $ix, iy, iz$ from $0$ to $K-1$:
    *   Calculate the check point coordinates:
        $$ \text{check\_point}[d] = \text{voxel\_min}[d] + \left( \frac{1}{2K} + \frac{\text{idx}}{K} \right) \cdot \text{vol\_spacing}[d] \quad \text{for } d \in \{0, 1, 2\} $$
        where $\text{idx} \in \{ix, iy, iz\}$ respectively. This places points in the center of $K$ sub-cells along each axis [S1, unofficial].

6.  **Distance Calculation and Inside Test:**
    For the current check point $p = \text{check\_point}$:
    *   Retrieve vessel segment start $p_0^i$, end $p_1^i$, and radius $r^i$ [S1, unofficial].
    *   Compute the squared distance from $p$ to the line segment $p_0^i p_1^i$:
        $$ \vec{v} = p_1^i - p_0^i $$
        $$ \vec{w} = p - p_0^i $$
        $$ c_1 = \vec{w} \cdot \vec{v} $$
        $$ c_2 = \vec{v} \cdot \vec{v} $$
        $$ t = \text{clamp}\left( \frac{c_1}{c_2}, 0.0, 1.0 \right) $$
        $$ p_{proj} = p_0^i + t \cdot \vec{v} $$
        $$ \text{dist\_squared} = \| p - p_{proj} \|^2 $$
    *   If $\text{dist\_squared} \le (r^i)^2$, set `internal_point[(iz * K * K) + (iy * K) + ix] = 1` [S1, unofficial].

7.  **Volume Update:**
    Sum all values in `internal_point` to get `intersections` [S1, unofficial].
    Set the voxel value:
    $$ \text{volume}[x, y, z] = \frac{\text{intersections}}{K^3} $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sqdist_point_linesegment(p, ls_start, ls_end):
    """Computes squared distance from point p to line segment ls_start-ls_end."""
    ls_dir = [ls_end[d] - ls_start[d] for d in range(3)]
    p_to_ls_start = [p[d] - ls_start[d] for d in range(3)]
    
    ls_dir_dot = sum(d * d for d in ls_dir)
    
    # Guard against degenerate zero-length segments [G]
    if ls_dir_dot == 0.0:
        return sum((p[d] - ls_start[d]) ** 2 for d in range(3))
        
    t = sum(p_to_ls_start[d] * ls_dir[d] for d in range(3)) / ls_dir_dot
    t = max(0.0, min(1.0, t))
    
    p_proj = [ls_start[d] + t * ls_dir[d] for d in range(3)]
    diff = [p[d] - p_proj[d] for d in range(3)]
    
    return sum(d * d for d in diff)

def vessel_voxelizer(volume_shape, volume_origin, volume_spacing, vessel_positions, vessel_radii):
    """
    CPU-side logic for preprocessing and invoking the kernel logic.
    Note: The actual heavy lifting is done in a CUDA kernel. This pseudocode
    represents the logical flow if implemented in pure Python for clarity,
    or the host-side preparation for the CUDA kernel.
    """
    n_x, n_y, n_z = volume_shape
    K = 10  # Hardcoded supersampling factor [S1, unofficial]
    
    # Preprocessing: Compute bounding boxes
    # vessel_positions shape: (N, 2, 3)
    # vessel_radii shape: (N,)
    N = len(vessel_radii)
    vessel_bbox = [[None, None] for _ in range(N)]
    
    for i in range(N):
        p0 = vessel_positions[i][0]
        p1 = vessel_positions[i][1]
        r = vessel_radii[i]
        
        # Sort coordinates to find min/max
        mins = [min(p0[d], p1[d]) for d in range(3)]
        maxs = [max(p0[d], p1[d]) for d in range(3)]
        
        # Expand by radius
        vessel_bbox[i][0] = [mins[d] - r for d in range(3)]
        vessel_bbox[i][1] = [maxs[d] + r for d in range(3)]
        
    # Initialize output volume
    volume = [[[0.0 for _ in range(n_z)] for _ in range(n_y)] for _ in range(n_x)]
    
    # Simulate CUDA kernel execution for each voxel
    # In reality, this is parallelized on GPU
    for x in range(n_x):
        for y in range(n_y):
            for z in range(n_z):
                # 1. Voxel Coordinates
                voxel_min = [volume_origin[d] + x * volume_spacing[d] for d in range(3)]
                voxel_max = [voxel_min[d] + volume_spacing[d] for d in range(3)]
                
                intersections = 0
                
                # 2. Bounding Box Culling & Sampling
                for i in range(N):
                    # Check intersection with vessel bbox
                    intersects_bbox = True
                    for d in range(3):
                        if not (voxel_max[d] >= vessel_bbox[i][0][d] and voxel_min[d] <= vessel_bbox[i][1][d]):
                            intersects_bbox = False
                            break
                    
                    if not intersects_bbox:
                        continue
                        
                    # 3. Internal Sampling
                    # We check K^3 points
                    for ix in range(K):
                        for iy in range(K):
                            for iz in range(K):
                                # Calculate check point (fixed axis indexing from source typo)
                                check_point = [
                                    voxel_min[0] + (1.0 / (2 * K) + ix / K) * volume_spacing[0],
                                    voxel_min[1] + (1.0 / (2 * K) + iy / K) * volume_spacing[1],
                                    voxel_min[2] + (1.0 / (2 * K) + iz / K) * volume_spacing[2]
                                ]
                                
                                # 4. Distance Calculation
                                ls_start = vessel_positions[i][0]
                                ls_end = vessel_positions[i][1]
                                radius = vessel_radii[i]
                                
                                dist_sq = sqdist_point_linesegment(check_point, ls_start, ls_end)
                                
                                if dist_sq <= radius * radius:
                                    intersections += 1
                                
                # 5. Volume Update
                volume[x][y][z] = intersections / (K * K * K)
                
    return volume
```

## Operating characteristics
*   **Time Complexity**: $O(V \cdot N_{voxels} \cdot K^3)$ in the worst case where all vessels intersect all voxels, where $V$ is the number of vessels, $N_{voxels}$ is the total number of voxels, and $K$ is the sampling resolution (10) [S1, unofficial]. The bounding box check provides an early exit optimization, reducing the constant factor for sparse scenes [S1, unofficial].
*   **Strengths**:
    *   Fuzzy voxelization captures the partial volume effect naturally [S1, unofficial].
    *   Simple bounding box culling reduces unnecessary distance calculations [S1, unofficial].
*   **Limitations**:
    *   The supersampling factor $K$ is hardcoded to 10 in the source, limiting adaptability to different quality/performance trade-offs [S1, unofficial].
    *   Performance degrades linearly with the number of vessels if the scene is dense and bounding box culling is ineffective [S1, unofficial].
    *   Does not handle overlapping vessels with different densities explicitly; it sums intersections across all vessels, so if multiple vessels hit the same sample point, it counts multiple times. The final value is `intersections / K^3`, which can exceed 1.0 if `intersections` exceeds $K^3$ due to multiple vessels occupying the same voxel [S1, unofficial]. The source text mentions mapping 0 points to 0.0 and all points to 1.0, but the code logic suggests unclamped summation [S1, unofficial].

## Background
The Vessel Voxelizer is an open-source project hosted on GitHub by faberno [S1, unofficial]. It is designed for the GPU-accelerated (fuzzy) voxelization of vascular structures [S1, unofficial]. The project uses `nanobind` for Python bindings and CUDA for the core voxelization kernel [S1, unofficial].

## Sources
[S1] faberno/vessel_voxelizer, https://github.com/faberno/vessel_voxelizer, fetched 2026-10-26 (unofficial)
