# Uniform Grid Indexing

Also called: 3D Grid Index Calculation, 3D to 1D Grid Mapping, Froxel Index Calculation, Position Index Calculation, RegularGrid Data Layout and Indexing, getPositionIndex

## Overview
Uniform Grid Indexing converts a continuous 3D world position into a discrete 1D integer index within a dense, axis-aligned voxel grid, enabling efficient memory access for volume data [S1, S2, unofficial]. It solves the problem of mapping arbitrary spatial coordinates to a fixed-size array by combining coordinate transformation (translation and scaling) with row-major linearization [S3, S4, unofficial]. Builds on the parent's shared principles for coordinate transformation and linearization [15596-index-computation-and-mapping.md].

## How it works
**Inputs:**
- `position`: A 3D vector $(p_x, p_y, p_z)$ in world coordinates [S4, unofficial].
- `bounds_min`: A 3D vector $(b_{min,x}, b_{min,y}, b_{min,z})$ defining the minimum corner of the axis-aligned bounding box (AABB) [G].
- `bounds_max`: A 3D vector $(b_{max,x}, b_{max,y}, b_{max,z})$ defining the maximum corner of the AABB [G].
- `cells_per_edge`: An integer $N$ representing the number of voxels along each axis (assumed cubic cells, $N_x = N_y = N_z = N$) [S4, unofficial].

**Outputs:**
- `linear_index`: A 1D integer index $I$ into a flattened array of size $N^3$ [S2, unofficial].

**Data Structures:**
The grid is typically stored as one or more parallel 1D arrays of size $N^3$ [S3, unofficial].

**Steps:**
1. **Calculate Bounding Box Size:** Compute the physical size of the grid along each axis:
   $$ S_d = b_{max,d} - b_{min,d} \quad \text{for } d \in \{x, y, z\} $$
   [S4, unofficial]

2. **Handle Degenerate Bounds:** If any dimension size is zero or negative (degenerate box), clamp it to a small epsilon $\epsilon$ (e.g., $10^{-9}$) to prevent division by zero [G].
   $$ S_d = \max(S_d, \epsilon) \quad \text{for } d \in \{x, y, z\} $$
   [G]

3. **Translate Position:** Compute the relative position of the input point with respect to the bounding box minimum:
   $$ r_d = p_d - b_{min,d} \quad \text{for } d \in \{x, y, z\} $$
   [S4, unofficial]

4. **Normalize and Scale:** Convert the relative position to a floating-point grid coordinate by normalizing to $[0, 1]$ and scaling by the resolution $N$:
   $$ c_d = \frac{r_d}{S_d} \cdot N \quad \text{for } d \in \{x, y, z\} $$
   [S4, unofficial]

5. **Discretize (Floor):** Convert floating-point coordinates to integer indices:
   $$ i_d = \lfloor c_d \rfloor \quad \text{for } d \in \{x, y, z\} $$
   [S4, unofficial]

6. **Clamp Indices:** Clamp the integer indices to the valid range $[0, N-1]$ to handle points outside the AABB or floating-point precision errors at the upper bound:
   $$ i_d = \max(0, \min(N - 1, i_d)) \quad \text{for } d \in \{x, y, z\} $$
   [S4, unofficial]

7. **Linearize (Row-Major):** Compute the final 1D index using row-major ordering (X fastest, Z slowest). For a cubic grid with $N$ cells per edge:
   $$ I = i_x + i_y \cdot N + i_z \cdot N^2 $$
   [S2, S4, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_linear_index(position, bounds_min, bounds_max, cells_per_edge):
    # 1. Calculate bounding box size
    size = [bounds_max[d] - bounds_min[d] for d in range(3)]
    
    # 2. Handle degenerate bounds (epsilon guard)
    epsilon = 1e-9
    size = [max(s, epsilon) for s in size]
    
    # 3. Translate position
    rel = [position[d] - bounds_min[d] for d in range(3)]
    
    # 4. Normalize and scale
    idx_float = [rel[d] / size[d] * cells_per_edge for d in range(3)]
    
    # 5. Discretize (floor)
    idx_int = [int(f) for f in idx_float]
    
    # 6. Clamp indices to [0, N-1]
    idx_int = [max(0, min(cells_per_edge - 1, i)) for i in idx_int]
    
    # 7. Linearize (Row-major: X fastest, Z slowest)
    N = cells_per_edge
    return idx_int[0] + idx_int[1] * N + idx_int[2] * N * N
```

**Parameters:**
- `cells_per_edge`: Typical values depend on resolution requirements, e.g., 64, 128, 256. For single-cell grids, $N=1$ [S4, unofficial].

**Edge Cases and Pitfalls:**
- **Division by Zero:** If `bounds_min` equals `bounds_max` in any dimension, the size is zero. The epsilon guard prevents NaN results [G].
- **Out-of-Bounds Access:** Points outside the AABB are clamped to the nearest valid voxel index [S4, unofficial].
- **Upper Bound Precision:** Floating-point arithmetic may result in $c_d \ge N$ for points exactly at `bounds_max`. The clamp step ensures the index does not exceed $N-1$ [G].
- **Single Cell Grid:** If `cells_per_edge == 1`, all valid points map to index 0 [S4, unofficial].

## Subtopics

### [Regular Grid Decomposition](7659-regular-grid-decomposition.md)
Regular Grid Decomposition is a spatial indexing and data organization strategy that partitions a 3D domain into a uniform lattice of regions or cells to facilitate efficient querying, storage, or rendering. It serves as the foundational mapping mechanism for methods like Domain Decomposition Inference, where global coordinates are mapped to specific local models or data buckets. It is distinguished from hierarchical methods by its fixed, non-adaptive structure, and from sparse methods by its dense, array-based layout.

### [Compact Grid Method](9891-compact-grid-method.md)
The Compact Grid Method is a static data structure for representing a uniform grid acceleration structure that minimizes memory requirements by storing object indices in compacted lists within a single array, using a cell offset array to manage list boundaries without null pointers or extra tracking arrays. It solves the problem of excessive memory overhead in traditional grid implementations (which use linked lists or dynamic arrays with unused entries) by ensuring exactly one machine word per grid cell and one machine word per object reference. It sets itself apart from its sibling [Regular Grid Decomposition](7659-regular-grid-decomposition.md) and [MAP Grid Sampling and Filtering](15864-map-grid-sampling-and-filtering.md) by using a dense, linearized cell offset array rather than spatial hashing or multi-resolution decomposition, and from [Hashed Grid Method](9908-hashed-grid-method.md) by prioritizing shorter build times and simpler traversal logic over further memory compression.

### [MAP Grid Sampling and Filtering](15864-map-grid-sampling-and-filtering.md)
MAP is a program that constructs a rectangular grid from irregular input data and samples it using either Z-Buffer or A-Buffer techniques, applying optional filtering. It differs from its siblings by explicitly supporting variable plane spacing and specific filtering modes (Gaussian or density weighting) within the A-Buffer framework, whereas Z-Buffer sampling does not specify filtering in this context.

### Regular Grid Indexing
A variant where the grid stores parallel arrays for voxel states (`_grid`, `uint16_t`) and values (`_thermal`, `float`) [S3, unofficial]. Access is mediated by `getPositionIndex` which performs the standard linearization [S3, unofficial]. Constants like `VOXEL_EMPTY` and `VOXEL_FREE` define occupancy states [S3, unofficial]. The grid consists of two parallel arrays of size `numDivs.x * numDivs.y * numDivs.z`: `_grid` stores voxel states, and `_thermal` stores per-voxel temperature values [S3, unofficial].

### Voxel Remapping
A compute shader technique that remaps voxel indices from one grid size to another, packing four voxels per `uint` and using atomic operations for thread-safe writes [S5, unofficial]. It calculates source indices from `gl_GlobalInvocationID` using `model_size`, extracts packed data via bit shifts (`idx >> 2`, `idx & 3`), calculates target indices using `remap_size`, and writes to a remapped buffer using `atomicOr` [S5, unofficial]. Instance data includes `instance_size` and `remapped_size` vectors defining source and target grid dimensions [S5, unofficial].

### Point Cloud to Voxel Grid Linear Indexing
A method for voxelizing point clouds by first determining the x, y, z extents, then mapping each point to an integer grid coordinate [S6, unofficial]. The linear index is computed as $index = z_{index} \cdot res^2 + y_{index} \cdot res + x_{index}$, assuming identical resolution $res$ for x and y dimensions [S6, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ for index computation, involving a constant number of arithmetic operations and clamps [G].
- **Memory Complexity:** $O(N^3)$ for a grid with $N$ cells per edge, as it requires a dense array for every possible voxel [S3, unofficial].
- **Strengths:** Simple implementation, no build time for the structure itself, predictable memory access patterns [G].
- **Limitations:** High memory consumption for large volumes; inefficient for sparse data where most voxels are empty [G].
- **When to Use:** Dense volumes, small to medium grids, or when the domain is fully occupied [G].
- **When Not to Use:** Large, sparse scenes where memory is constrained or most voxels are empty [G].

## Background
Not given in the sources.

## Sources
[S1] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S2] ArminTajik/ue5-froxel-lighting, https://github.com/ArminTajik/ue5-froxel-lighting, fetched 2026-10-27 (unofficial)
[S3] AlfonsoLRz/tpc-anomalies, https://github.com/AlfonsoLRz/tpc-anomalies, fetched 2026-10-27 (unofficial)
[S4] JI20/unreal-splat, https://github.com/JI20/unreal-splat, fetched 2026-10-27 (unofficial)
[S5] knosvoxel/voxel-meshing-v2, https://github.com/knosvoxel/voxel-meshing-v2, fetched 2026-10-26 (unofficial)
[S6] How do I "voxelize" an OBJ mesh that was created in a voxel editor?, https://gamedev.stackexchange.com/questions/197031/how-do-i-voxelize-an-obj-mesh-that-was-created-in-a-voxel-editor, fetched 2026-10-27 (unofficial)
