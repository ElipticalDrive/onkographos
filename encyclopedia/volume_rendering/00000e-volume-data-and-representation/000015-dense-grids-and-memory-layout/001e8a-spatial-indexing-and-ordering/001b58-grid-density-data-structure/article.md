# Grid Density Data Structure

Also called: 3D Grid, 3D Scalar Grid, Dense Voxel Grid Storage, Volume Grid Data Structure

## Overview
The Grid Density Data Structure represents a volumetric scalar field (typically density) as a dense, axis-aligned 3D array of voxels [S1, unofficial][S5, unofficial]. It solves the problem of storing and sampling spatially varying media by providing direct memory access to any voxel [S5, unofficial]. Unlike sparse alternatives which offer memory efficiency and bounding box culling but slower sampling, dense grids trade higher memory consumption for faster sampling speeds and the ability to easily store precomputed auxiliary data (e.g., lighting) [S5, unofficial].

## How it works
**Inputs:**
- Grid resolution $N$ (assumed equal in all dimensions, typically a power of 2, e.g., 32, 64, 128) [S1, unofficial].
- World-space bounds: minimum point $P_{min}$ and maximum point $P_{max}$ defining an axis-aligned bounding box (AABB) [S1, unofficial].
- Optional: Additional scalar fields (e.g., temperature) [S2, unofficial].

**Outputs:**
- A contiguous memory block storing density values, accessible via linear indexing [S1, unofficial][S3, unofficial].
- A coordinate transformation matrix allowing conversion between world coordinates and local grid indices [S3, unofficial].

**Data Structures:**
The structure consists of a contiguous 1D array of floating-point values representing the 3D density field [S1, unofficial][S3, unofficial].
Fields:
- `density`: `float*` or `std::vector<float>`, size $n_x \cdot n_y \cdot n_z$ [S1, unofficial][S3, unofficial].
- `dimension`: `size_t` or `int`, the resolution $N$ [S1, unofficial][S4, unofficial].
- `bounds`: `Point[2]` or similar, storing $P_{min}$ and $P_{max}$ [S1, unofficial].
- `voxel_size`: `float`, the spacing between grid points (derived from bounds and resolution) [S4, unofficial].

**Indexing:**
Coordinates $(x, y, z)$ map to a linear index $I$ using row-major ordering (Z-Y-X):
$$ I = (z \cdot n_y + y) \cdot n_x + x $$
where $0 \le x, y, z < N$ [S3, unofficial].

**Coordinate Transformation:**
To sample the grid at a world-space point $P_{world}$, it must be transformed to local grid coordinates $P_{local}$ [S3, unofficial].
1. Define the local grid bounds $p_0$ and $p_1$ as the two local-coordinate points [S3, unofficial].
2. Compute the transformation matrix $M$ from local to world space:
   $$ M = T(p_0) \times S(p_1 - p_0) $$
   where $T$ is translation and $S$ is scaling [S3, unofficial].
3. Given a world-to-object transformation matrix $W$, compute the inverse matrix $D$ to go from world to local coordinates:
   $$ D = (W \times M)^{-1} $$
   [S3, unofficial].
4. Apply $D$ to $P_{world}$ to get $P_{local}$ [S3, unofficial].

**Generation Example (Spherical Density):**
A common initialization pattern creates a spherical density falloff [S3, unofficial]:
1. Initialize `density` array of size $n_x \cdot n_y \cdot n_z$ to 0 [S3, unofficial].
2. Iterate $z$ from $1$ to $n_z-2$, $y$ from $1$ to $n_y-2$, $x$ from $1$ to $n_x-2$ [S3, unofficial].
3. Compute distance from center:
   $$ dist = \sqrt{\left(x - \frac{n_x-1}{2}\right)^2 + \left(y - \frac{n_y-1}{2}\right)^2 + \left(z - \frac{n_z-1}{2}\right)^2} $$
   [S3, unofficial].
4. Set density:
   $$ density[index] = \frac{1}{2^{dist+2}} $$
   [S3, unofficial].
5. Enforce edges to be 0 to reduce harsh boundaries [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class GridDensity:
    def __init__(self, resolution, bounds_min, bounds_max):
        """
        Initialize a dense 3D grid.
        resolution: int, N (assumed equal in x, y, z)
        bounds_min: tuple (x, y, z), world space min
        bounds_max: tuple (x, y, z), world space max
        """
        self.N = resolution
        self.bounds_min = bounds_min
        self.bounds_max = bounds_max
        
        # Grid dimensions are equal in all dimensions per [S1, unofficial]
        extent = bounds_max[0] - bounds_min[0]
        self.voxel_size = extent / resolution
        
        # Allocate contiguous memory for density, initialized to 0 per [S3, unofficial]
        self.density = [0.0] * (resolution ** 3)
        
        # Precompute inverse scaling for world-to-local transformation
        self.inv_voxel_size = 1.0 / self.voxel_size
        self.offset_x = -bounds_min[0] * self.inv_voxel_size
        self.offset_y = -bounds_min[1] * self.inv_voxel_size
        self.offset_z = -bounds_min[2] * self.inv_voxel_size

    def set_density_sphere(self):
        """Generate a spherical density falloff as per [S3, unofficial]."""
        center = (self.N - 1) / 2.0
        # Iterate from 1 to N-2 to enforce zero edges per [S3, unofficial]
        for z in range(1, self.N - 1):
            for y in range(1, self.N - 1):
                for x in range(1, self.N - 1):
                    dist = math.sqrt(
                        (x - center)**2 + 
                        (y - center)**2 + 
                        (z - center)**2
                    )
                    index = (z * self.N + y) * self.N + x
                    self.density[index] = 1.0 / (2**(dist + 2))

    def sample(self, world_x, world_y, world_z):
        """
        Sample density at world coordinates using nearest-neighbor lookup.
        Returns 0.0 if out of bounds.
        """
        # Transform to local grid indices
        local_x = world_x * self.inv_voxel_size + self.offset_x
        local_y = world_y * self.inv_voxel_size + self.offset_y
        local_z = world_z * self.inv_voxel_size + self.offset_z
        
        # Check bounds
        if not (0 <= local_x < self.N and 
                0 <= local_y < self.N and 
                0 <= local_z < self.N):
            return 0.0
            
        # Convert to integer indices for nearest-neighbor lookup
        ix = int(local_x)
        iy = int(local_y)
        iz = int(local_z)
        
        # Clamp indices to valid range
        ix = max(0, min(self.N - 1, ix))
        iy = max(0, min(self.N - 1, iy))
        iz = max(0, min(self.N - 1, iz))
        
        index = (iz * self.N + iy) * self.N + ix
        return self.density[index]
```

## Subtopics

### [Gradient Computation via Finite Differences](1077-gradient-computation-via-finite-differences.md)
Estimates spatial gradients using discrete neighbor sampling on the grid. It sets itself apart from analytic methods by using fixed local neighborhoods and is chosen when discrete grid data is available [G].

### [EdgeMap Data Layout](1109-edgemap-data-layout.md)
Organizes geometric primitives by decoupling attributes from scalar values into a unified edge-indexed structure. It is chosen when boundary representations are preferred over volumetric sampling [G].

### [VoxelGrid Data Structure](1216-voxelgrid-data-structure.md)
Maps continuous world coordinates to discrete voxel indices within a defined bounding box. It guarantees $O(1)$ index-based access and is chosen when strict spatial locality and fast lookup are required.

### [Interpolated Discrete Values & Gradients](1268-interpolated-discrete-values-gradients.md)
Computes continuous values and gradients via tri-cubic interpolation over discrete vertex samples. It is chosen when smooth fields are needed for volume rendering or isosurfacing.

### [Euclidean Distance Field (EDF) Data Structure](3220-euclidean-distance-field-edf-data-structure.md)
Stores distance to nearest occupied voxel to accelerate ray traversal. It is chosen when skipping empty space in large increments is more valuable than per-voxel stepping.

### [Grid Resolution Heuristic](4871-grid-resolution-heuristic.md)
Computes optimal grid densities to minimize expected ray traversal cost. It is chosen when balancing traversal and intersection overhead is critical for uniform grids.

### [Hypertree Grid Object](18823-hypertree-grid-object.md)
Represents Adaptive Mesh Refinement (AMR) data with rectilinear geometry using consecutively ordered hypertrees. It is chosen for large-scale sparse simulations requiring reduced memory footprint while maintaining connectivity.

## Operating characteristics
**Memory Complexity:**
- Memory usage scales with the cube of the resolution, requiring $N^3$ floats [S1, unofficial][S5, unofficial].
- For a 128x128x128 grid of floats, this requires $128^3 \times 4$ bytes $\approx 8$ MB [S1, unofficial].

**Performance:**
- Dense grids are faster to sample than sparse grids because they avoid indirection overhead [S5, unofficial].
- However, they require lower resolution due to higher memory usage compared to sparse structures [S5, unofficial].
- Sparse structures offer memory efficiency and bounding box culling but are slower to sample [S5, unofficial].

**Strengths:**
- Simple implementation [S1, unofficial].
- Fast sampling [S5, unofficial].
- Easy to store precomputed data (e.g., lighting) [S5, unofficial].
- Compatible with 3D textures for GPU acceleration [S5, unofficial].

**Limitations:**
- High memory consumption limits resolution [S5, unofficial].
- Poor memory locality for non-adjacent slices if not using space-filling curves (though standard row-major is common) [G].
- Inefficient for sparse data as empty space consumes memory [S5, unofficial].

**When to use:**
- When fast sampling is prioritized over memory efficiency [S5, unofficial].
- When storing precomputed auxiliary data (e.g., lighting) alongside density is required [S5, unofficial].

**When not to use:**
- For highly sparse volumes where memory is constrained [S5, unofficial].
- When extremely high resolution is required beyond available memory [S5, unofficial].

## Background
The 3D grid density structure is a fundamental representation in volume rendering, analogous to how bitmaps represent images [S1, unofficial]. It is widely used in fluid simulations (smoke, water) where results are stored in 3D grids [S1, unofficial]. Industry standards like OpenVDB support compression and multi-resolution sparse volumes, but dense grids remain a baseline for simpler implementations and educational purposes [S1, unofficial][S5, unofficial]. The structure is often loaded from sparse voxel files using libraries like OpenVDB and converted to dense grids for rendering [S5, unofficial].

## Sources
[S1] Volume Rendering Based On 3D Voxel Grids, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-voxel-grids.html, fetched 2026-10-24 (unofficial)
[S2] Shibodd/volume_path_tracer, https://github.com/Shibodd/volume_path_tracer, fetched 2026-10-26 (unofficial)
[S3] PDF Volumetric Path Tracing, https://jugoodma.github.io/docs/740-paper.pdf, fetched 2026-10-27 (unofficial)
[S4] lijiemark/floating-islands-generator, https://github.com/lijiemark/floating-islands-generator, fetched 2026-10-27 (unofficial)
[S5] Volumetric Cloud Rendering - Jack Tollenaar, https://www.jacktollenaar.top/articles/clouds.html, fetched 2026-10-29 (unofficial)
