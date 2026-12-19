# Nearest Voxel Lookup with Periodic Boundary

Also called: Grid Probing, Grid density evaluation, Nearest Voxel Lookup, Nearest neighbor density lookup, Periodic Boundary Voxel Lookup, Voxel Grid Density Sampling (Nearest Neighbor), Wrapped Nearest Neighbor Sampling

## Overview
Nearest Voxel Lookup with Periodic Boundary retrieves the scalar density value of the single voxel containing a continuous 3D sample point, without interpolating neighboring values [S1, unofficial]. It solves the problem of sampling arbitrary locations within a dense grid by mapping the point to integer grid indices using a floor-based nearest neighbor approach [S2, unofficial]. Unlike [Interpolated Discrete Values & Gradients](1268-interpolated-discrete-values-gradients.md), which blends eight neighboring voxels to produce smooth fields, this method produces a constant field with faster computation but larger interpolation error margins [S6, unofficial][S4, unofficial]. It differs from [Boundary-Safe Voxel Access](19620-boundary-safe-voxel-access.md) by wrapping indices using modulo arithmetic (periodic boundary conditions) instead of clamping or returning sentinel values for out-of-bounds access [S3, unofficial].

## How it works
**Inputs:**
- `p_world`: A 3D query point in world coordinates ($p_{\text{World}}$) [S2, unofficial].
- `grid.bounds[0]`: The minimum extent (AABB min) of the grid in world space ($p_{\text{min}}$) [S1, unofficial].
- `grid.bounds[1]`: The maximum extent (AABB max) of the grid in world space ($p_{\text{max}}$) [S1, unofficial].
- `grid.baseResolution`: The number of voxels along each axis (resolution) [S1, unofficial]. Let $N_x, N_y, N_z$ be the resolution along x, y, and z axes [S2, unofficial]. If isotropic, $N = N_x = N_y = N_z$.
- `density_volume`: A dense array storing density values, indexed as `[xi][yi][zi][6]` for density, or `[xi][yi][zi][0/1/2]` for position coordinates [S2, unofficial].

**Outputs:**
- `density`: The scalar density value of the nearest voxel [S1, unofficial].

**Data Structures:**
- The grid is defined by an Axis-Aligned Bounding Box (AABB) with bounds $[p_{\text{min}}, p_{\text{max}}]$ [S2, unofficial].
- For a 3D grid of resolution $N_x \times N_y \times N_z$, the linear memory index $I$ for voxel $(x, y, z)$ is calculated as:
  $$ I = (z \cdot N_y + y) \cdot N_x + x $$
  where $x, y, z$ are the integer voxel coordinates [S1, unofficial].

**Steps:**
1. **Transform to Local/Object Space:**
   Compute the vector from the grid's minimum bound to the query point:
   $$ p_{\text{Local}} = p_{\text{World}} - p_{\text{min}} $$
   [S1, S2, unofficial]

2. **Normalize Coordinates:**
   Divide the local coordinates by the grid dimensions to obtain normalized coordinates in the range $[0, 1]$:
   $$ p_{\text{Normalized}} = \frac{p_{\text{Local}}}{p_{\text{max}} - p_{\text{min}}} $$
   [S1, S2, unofficial]

3. **Scale to Voxel Space:**
   Multiply the normalized coordinates by the grid resolution to obtain floating-point voxel coordinates:
   $$ p_{\text{Voxel}} = p_{\text{Normalized}} \times \text{resolution} $$
   [S1, S2, unofficial]

4. **Compute Integer Indices:**
   Apply the floor function to each component of $p_{\text{Voxel}}$ to determine the integer grid indices $(x_i, y_i, z_i)$:
   $$ x_i = \lfloor p_{\text{Voxel}.x} \rfloor $$
   $$ y_i = \lfloor p_{\text{Voxel}.y} \rfloor $$
   $$ z_i = \lfloor p_{\text{Voxel}.z} \rfloor $$
   [S1, S2, unofficial]

5. **Apply Periodic Boundary Conditions:**
   Wrap the indices using modulo arithmetic to handle periodic boundaries [S3, unofficial]. For a grid with resolution $N_x, N_y, N_z$:
   $$ x_{\text{final}} = x_i \pmod{N_x} $$
   $$ y_{\text{final}} = y_i \pmod{N_y} $$
   $$ z_{\text{final}} = z_i \pmod{N_z} $$
   [S3, unofficial]

6. **Retrieve Density:**
   Calculate the linear memory index and retrieve the value:
   $$ \text{index} = (z_{\text{final}} \cdot N_y + y_{\text{final}}) \cdot N_x + x_{\text{final}} $$
   $$ \text{density} = \text{density\_volume}[\text{index}] $$
   [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def nearest_voxel_lookup_periodic(p_world, grid_min, grid_max, resolution, density_volume):
    """
    Performs nearest voxel lookup with periodic boundary conditions.
    
    Args:
        p_world (tuple): (x, y, z) world coordinates of the query point.
        grid_min (tuple): (x_min, y_min, z_min) AABB minimum bounds.
        grid_max (tuple): (x_max, y_max, z_max) AABB maximum bounds.
        resolution (int): Number of voxels along each axis (assumed isotropic for simplicity).
        density_volume (list): 1D or 3D array of density values.
        
    Returns:
        float: Density value of the nearest voxel.
    """
    # Step 1: Transform to local space
    p_local_x = p_world[0] - grid_min[0]
    p_local_y = p_world[1] - grid_min[1]
    p_local_z = p_world[2] - grid_min[2]
    
    # Step 2: Normalize coordinates
    grid_size_x = grid_max[0] - grid_min[0]
    grid_size_y = grid_max[1] - grid_min[1]
    grid_size_z = grid_max[2] - grid_min[2]
    
    # Avoid division by zero
    if grid_size_x == 0 or grid_size_y == 0 or grid_size_z == 0:
        return 0.0
        
    p_norm_x = p_local_x / grid_size_x
    p_norm_y = p_local_y / grid_size_y
    p_norm_z = p_local_z / grid_size_z
    
    # Step 3: Scale to voxel space
    p_voxel_x = p_norm_x * resolution
    p_voxel_y = p_norm_y * resolution
    p_voxel_z = p_norm_z * resolution
    
    # Step 4: Compute integer indices using floor
    xi = math.floor(p_voxel_x)
    yi = math.floor(p_voxel_y)
    zi = math.floor(p_voxel_z)
    
    # Step 5: Apply periodic boundary conditions (modulo)
    # Python's % operator returns results with the same sign as the divisor,
    # correctly handling negative indices for periodic wrapping.
    xi = xi % resolution
    yi = yi % resolution
    zi = zi % resolution
    
    # Step 6: Retrieve density
    # Assuming 1D array layout: (z * resolution + y) * resolution + x
    index = (zi * resolution + yi) * resolution + xi
    
    return density_volume[index]
```

**Parameters:**
- `grid_resolution`: Number of voxels along each axis. Typical values in code: 16, 30, 128 [S2, unofficial].
- `grid.bounds`: Defines the spatial extent of the volume.

**Edge Cases and Pitfalls:**
- **Coordinates exactly 1.0:** If normalized coordinates are exactly 1.0, the voxel space coordinate equals the resolution. `floor(resolution)` results in an index equal to the resolution, which is out of bounds $[0, N)$. Periodic wrapping handles this by mapping $N \pmod N = 0$, effectively wrapping to the first voxel [S1, unofficial].
- **Negative Coordinates:** If the query point is outside the grid bounds in the negative direction, `p_voxel` becomes negative. `floor` correctly identifies the preceding voxel index (e.g., -0.5 → -1), which is then wrapped by modulo arithmetic. Using truncation would incorrectly map -0.5 to 0 [S1, unofficial].
- **Out-of-Bounds Handling:** Unlike boundary-safe access which returns a default value (e.g., 0) for out-of-bounds queries, this method assumes the volume is periodic and always returns a valid voxel from the grid [S3, unofficial].

## Subtopics

### Nearest Integer Rounding (Floor)
Rounds a 3D vector down to the nearest integer coordinates [S5]. It serves as the core quantization step in this method, providing the integer coordinates required for grid access [G]. Unlike [Nearest Neighbor Interpolation](5891-nearest-neighbor-interpolation.md), it strictly identifies the single nearest integer lattice point without weighted blending [G]. It differs from [Boundary-Safe Voxel Access](19620-boundary-safe-voxel-access.md) by not inherently handling clamping or out-of-bounds errors, relying instead on the parent context to manage boundary conditions [G].

### [Nearest Neighbor Interpolation](5891-nearest-neighbor-interpolation.md)
Maps a continuous 3D world point to the value of the closest discrete grid point in a volume dataset. It solves the problem of sampling arbitrary locations within a dense grid by assigning the value of the nearest voxel center, effectively treating the volume as a collection of identical rectangular boxes of uniform value. Unlike trilinear interpolation, which blends eight neighboring voxels, this method produces a constant field, resulting in faster computation but larger interpolation error margins. Choose it when performance is critical and visual smoothness is secondary [G].

### [Boundary-Safe Voxel Access](19620-boundary-safe-voxel-access.md)
Provides robust retrieval of voxel values from a dense 3D grid by handling out-of-bounds coordinates gracefully, typically by returning a null or default value. It serves as the foundational safety layer for nearest-neighbor sampling, ensuring that coordinate rounding or continuous-to-discrete mapping does not trigger memory access violations. Unlike this method, which wraps indices using modulo arithmetic, it treats the volume boundary as a hard limit, returning a sentinel value for any access outside the defined grid dimensions. Choose it when the volume domain is finite and non-periodic [G].

### Nearest Neighbor Search Interpolation
Initializes implicit function values to zeros, constructs a KD-tree from constraint points, and performs a range nearest neighbor search within a radius $w$ for each grid vertex [S4, unofficial]. If no neighbors are found, it sets the value to 100.0; otherwise, it extracts positions and values, generates weight and basis matrices, solves for coefficients via LLT or LDLT decomposition, and computes the final value using the basis vector [S4, unofficial]. Choose it when implicit field reconstruction from scattered constraints is required [G].

### Wrap Around
Wraps around the dataset along a specified dimension to handle periodic boundary conditions [S6, unofficial]. It retrieves dimension min/max values, calculates slice start/stop points, and returns data selected by the slice, effectively cycling the domain boundaries [S6, unofficial]. Choose it when implementing periodic tiling in array-based data structures [G].

### Nearest Voxel Lookup with Tolerance
Finds the closest index in an array `x` for a given `value` within a specified tolerance `dx` [S6, unofficial]. It calculates the absolute difference, filters indices within the tolerance threshold, and selects the index with the minimum difference [S6, unofficial]. Choose it when approximate matching within a numerical error margin is acceptable [G].

### Nearest-Center Scan with 4x4x16 Bricks
Scans a GPU-resident voxel grid to find the nearest point center for each occupied cell, accumulating Lloyd gradient, statistics, and affinity sums [S7, unofficial]. It uses 4x4x16 bricks to prune candidate centers and accumulates counts, sums, and second moments in double precision [S7, unofficial]. A critical pitfall is that the candidate-selection loop may leave the best index at -1 if NaN distances occur, requiring a fallback to a valid candidate index before indexing accumulation arrays [S7, unofficial]. Choose it for GPU-accelerated Lloyd relaxation or centroidal Voronoi tessellation on voxel grids [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample point [G].
- **Memory Complexity:** $O(N_x \cdot N_y \cdot N_z)$ for the density volume storage [S2, unofficial].
- **Measured Performance:** Not given in the sources.
- **Strengths:** Extremely fast computation; no interpolation overhead; handles periodic domains naturally via modulo arithmetic [S3, unofficial].
- **Limitations:** Produces a blocky, discontinuous field with visible artifacts compared to interpolated methods [S6, unofficial].
- **When to use:** When performance is critical and visual smoothness is secondary, or when the volume is inherently discrete [G].
- **When not to use:** When smooth transitions between voxel values are required, such as in high-quality volume rendering or texture mapping [S6, unofficial].

## Background
Nearest Voxel Lookup is often referred to as "probing" in libraries like OpenVDB [S1, unofficial]. It serves as a foundational step for more complex interpolation methods, which build upon the same coordinate transformation logic but add blending steps [S1, unofficial].

## Sources
[S1] Volume Rendering Based On 3D Voxel Grids, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-voxel-grids.html, fetched 2026-10-24 (unofficial)
[S2] Rintarooo/volume_rendering_plot, https://github.com/Rintarooo/volume_rendering_plot, fetched 2026-10-26 (unofficial)
[S3] DanJbk/Plenoxels, https://github.com/DanJbk/Plenoxels, fetched 2026-10-27 (unofficial)
[S4] mwrazam/marchingtets-reconstruction, https://github.com/mwrazam/marchingtets-reconstruction, fetched 2026-10-27 (unofficial)
[S5] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
[S6] lforster/hybridCT, https://github.com/lforster/hybridCT, fetched 2026-10-27 (unofficial)
[S7] Add optional CUDA backend to TSMC ARAP volume tracking, https://github.com/open4dfoundation/Open4D/pull/66, fetched 2026-10-26 (unofficial)
