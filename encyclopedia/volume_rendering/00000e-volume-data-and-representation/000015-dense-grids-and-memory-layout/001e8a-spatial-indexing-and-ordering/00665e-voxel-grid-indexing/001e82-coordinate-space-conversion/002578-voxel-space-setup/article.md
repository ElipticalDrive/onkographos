# Voxel Space Setup

Also called: AABB to Voxel Grid Mapping, Chunk-based voxel lookup, Rule D, Rule M, SetupVoxelization, Voxel-Relative Annotation Statistics and Oblique Voxel Iterator, VoxelManager.forEach extension, World-to-Voxel Coordinate Conversion

## Overview
Voxel Space Setup transforms continuous world coordinates into discrete voxel grid indices and establishes the geometric data structures (bounding boxes, transformation matrices) required for efficient ray casting, traversal, and statistical analysis [S1, S2, S3, unofficial]. It solves the problem of mapping arbitrary 3D points to specific locations in a dense or chunked voxel grid, handling padding, aspect ratio normalization, and coordinate system alignment [S2, S4, unofficial]. It sets itself apart from [Coordinate Space Conversion](1785-coordinate-space-conversion.md) by explicitly handling the initialization of the bounding volume and transformation matrices, and from [Voxel Grid Value Location Convention](13747-voxel-grid-value-location-convention.md) by defining the spatial extent and padding rather than just the value sampling point [S2, S3, unofficial].

## How it works
The method varies significantly based on the grid topology (uniform dense grid vs. chunked world) and the intended use case (rendering vs. statistical annotation). The core logic involves subtracting an origin, scaling by physical dimensions, and applying integer truncation or matrix transformations.

### Inputs and Outputs
*   **Inputs:** World-space point $P_{world}$ (or AABB for setup), volume origin $P_{origin}$, physical voxel dimensions $v_{phys}$ (size per axis), voxel grid dimensions $N_{vox}$ (count per axis), and optional chunk parameters ($CHUNK\_SIZE$, $WORLD\_DIMENSIONS$).
*   **Outputs:** Voxel indices $(i, j, k)$, chunk coordinates, or transformation matrices ($M_{world \to voxel}$).

### Data Structures

#### Uniform Dense Grid (SetupVoxelization)
*   **AABB:** Two 3D vectors `min` and `max` defining the model extent.
*   **Matrices:**
    *   `g_matWorldToVoxel`: $4 \times 4$ matrix mapping world to voxel indices.
    *   `g_matWorldToVoxelProj`: $4 \times 4$ matrix mapping world to NDC (Normalized Device Coordinates) for rendering.
*   **Padding:** Extent is expanded by 2 units (in voxel space) to prevent boundary misses [S2, unofficial].

#### Chunked World Structure
*   **Chunk Coordinates:** Tuple $(c_x, c_y, c_z)$ representing the chunk index in the world.
*   **Local Voxel Coordinates:** Tuple $(l_x, l_y, l_z)$ representing the voxel index within the chunk.
*   **Chunk Data:** A 1D array of voxel IDs. Layout is row-major in Y (height), then Z (depth), then X (width) [S4, unofficial].
    *   Index formula: $idx = l_x + CHUNK\_SIZE \cdot l_z + CHUNK\_AREA \cdot l_y$.

#### Annotation ROI (Rule M/D)
*   **Plane Anchor:** $P_0$ (world position).
*   **Normal:** $n$ (unit vector).
*   **Thickness:** $T$ (mm) and $T_v$ (voxel thickness along $n$).

### Numbered Steps

#### Case A: Uniform Grid Transformation (Rendering/Voxelization)
1.  **Calculate Extent:** Compute the model AABB extent: $E = P_{max} - P_{min}$ [S2, unofficial].
2.  **Apply Padding:** Scale the extent to add padding: $E' = E \times \frac{N_{vox} + 2}{N_{vox}}$ [S2, unofficial].
3.  **Normalize Voxel Shape (Optional):** If cube voxels are required, set $E' = (\max(E'_x), \max(E'_y), \max(E'_z))$ [S2, unofficial].
4.  **Compute Center:** Calculate the AABB center: $C = \frac{P_{min} + P_{max}}{2}$ [S2, unofficial].
5.  **Compute Voxel Space Min:** Determine the minimum corner in voxel space: $V_{min} = C - 0.5 \times E'$ [S2, unofficial].
6.  **Construct World-to-Voxel Matrix:**
    $$M_{world \to voxel} = \text{Translate}(-V_{min}) \times \text{Scale}\left(\frac{N_{vox}}{E'}\right)$$
    This maps the world origin to the voxel space minimum and scales world units to voxel indices [S2, unofficial].
7.  **Construct Projection Matrix (Optional):** For rendering, compute $M_{proj}$ mapping to NDC:
    $$M_{proj} = \text{Translate}(-C_x, -C_y, -V_{min,z}) \times \text{Scale}\left(\frac{2.0}{E'_x}, \frac{2.0}{E'_y}, \frac{1.0}{E'_z}, 0.0\right)$$
    [S2, unofficial].

#### Case B: Point-to-Voxel Conversion (Lookup)
1.  **Subtract Origin:** $P' = P_{world} - P_{origin}$ [S1, unofficial].
2.  **Normalize to Voxel Units:** $P_{voxel\_units} = \frac{P'}{v_{phys}}$ [S1, unofficial].
3.  **Scale to Indices:** $P_{indices} = P_{voxel\_units} \times N_{vox}$ [S1, unofficial].
4.  **Truncate:** Convert to integer indices $(i, j, k) = \lfloor P_{indices} \rfloor$ [S1, unofficial].

#### Case C: Chunked World Lookup
1.  **Compute Chunk Coordinates:** $c_x = \lfloor P_{world.x} / CHUNK\_SIZE \rfloor$, etc. [S4, unofficial].
2.  **Check World Bounds:** If $(c_x, c_y, c_z)$ is outside $[0, WORLD\_W) \times [0, WORLD\_H) \times [0, WORLD\_D)$, return empty/null [S4, unofficial].
3.  **Compute Chunk Index:** $idx_{chunk} = c_x + WORLD\_W \cdot c_z + WORLD\_AREA \cdot c_y$ [S4, unofficial].
4.  **Compute Local Coordinates:** $l_x = P_{world.x} - c_x \cdot CHUNK\_SIZE$, etc. [S4, unofficial].
5.  **Compute Local Voxel Index:** $idx_{local} = l_x + CHUNK\_SIZE \cdot l_z + CHUNK\_AREA \cdot l_y$ [S4, unofficial].
6.  **Retrieve ID:** Return $(voxel\_id, idx_{local}, l_{pos}, chunk)$ from `chunk.voxels[idx_local]` [S4, unofficial].

#### Case D: Annotation ROI Statistics (Rule M/D)
1.  **Calculate Voxel Thickness ($T_v$):**
    $$T_v = \sum_i |d_i \cdot n| \cdot s_i$$
    where $d_i$ are unit voxel-axis direction vectors and $s_i$ are spacings. This is an L1 norm support width [S3, unofficial].
2.  **Define Epsilon:** $\epsilon = T_v \times 10^{-5}$ [S3, unofficial].
3.  **Rule D (Display Check):** An annotation is visible if $|(P_0 - P_{focal}) \cdot n| < \frac{t + T}{2} - \epsilon$ [S3, unofficial].
4.  **Rule M (Voxel Inclusion):** A voxel with center $c$ is in the ROI if:
    *   Depth: $|(c - P_0) \cdot n| < \frac{T + T_v}{2} - \epsilon$
    *   In-Shape: The orthogonal projection of $c$ onto the plane through $P_0$ lies inside the 2D annotation area [S3, unofficial].
5.  **Iterate:** Use an oblique-capable iterator that sweeps index space, approximating the normal with an integer vector $N$ to generate 1-D runs of voxels [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def setup_uniform_voxel_grid(aabb_min, aabb_max, grid_size, use_cube_voxels=True):
    """
    Sets up transformation matrices for a uniform voxel grid.
    Returns: mat_world_to_voxel, mat_world_to_voxel_proj, voxel_space_min, voxel_space_max
    """
    # 1. Calculate Extent
    extent = aabb_max - aabb_min
    
    # 2. Apply Padding (2 units in voxel space)
    # extent *= (grid_size + 2) / grid_size
    # Using numpy for vector operations
    grid_size_vec = np.array([grid_size, grid_size, grid_size])
    extent = extent * (grid_size_vec + 2.0) / grid_size_vec
    
    # 3. Normalize Voxel Shape
    if use_cube_voxels:
        max_extent = np.max(extent)
        extent = np.array([max_extent, max_extent, max_extent])
        
    # 4. Compute Center
    center = (aabb_min + aabb_max) / 2.0
    
    # 5. Compute Voxel Space Min
    voxel_space_min = center - 0.5 * extent
    voxel_space_max = voxel_space_min + extent
    
    # 6. Construct World-to-Voxel Matrix
    # Translate(-voxel_space_min) * Scale(grid_size / extent)
    scale_factors = grid_size_vec / extent
    mat_world_to_voxel = np.eye(4)
    mat_world_to_voxel[:3, :3] = np.diag(scale_factors)
    mat_world_to_voxel[:3, 3] = -mat_world_to_voxel[:3, :3] @ voxel_space_min
    
    # 7. Construct Projection Matrix (NDC)
    # Translate(-center.x, -center.y, -voxel_space_min.z) * Scale(2.0/extent.x, 2.0/extent.y, 1.0/extent.z, 0.0)
    ndc_scale = np.array([2.0 / extent[0], 2.0 / extent[1], 1.0 / extent[2], 0.0])
    mat_world_to_voxel_proj = np.eye(4)
    mat_world_to_voxel_proj[:3, :3] = np.diag(ndc_scale[:3])
    translation = np.array([-center[0], -center[1], -voxel_space_min[2], 0.0])
    mat_world_to_voxel_proj[:3, 3] = translation - (mat_world_to_voxel_proj[:3, :3] @ translation[:3]) # Simplified translation logic
    
    return mat_world_to_voxel, mat_world_to_voxel_proj, voxel_space_min, voxel_space_max

def convert_world_to_voxel(world_pos, origin, physical_lengths, voxel_counts):
    """
    Converts a world coordinate to a voxel index.
    """
    # 1. Subtract Origin
    p_prime = world_pos - origin
    
    # 2. Normalize to Voxel Units
    p_voxel_units = p_prime / physical_lengths
    
    # 3. Scale to Indices
    p_indices = p_voxel_units * voxel_counts
    
    # 4. Truncate to Integer
    voxel_idx = np.floor(p_indices).astype(int)
    
    return voxel_idx

def lookup_chunked_voxel(world_pos, chunk_size, world_dims):
    """
    Looks up a voxel in a chunked world structure.
    """
    WORLD_W, WORLD_H, WORLD_D = world_dims
    CHUNK_AREA = chunk_size * chunk_size
    
    # 1. Compute Chunk Coordinates
    cx = int(world_pos[0] // chunk_size)
    cy = int(world_pos[1] // chunk_size)
    cz = int(world_pos[2] // chunk_size)
    
    # 2. Check World Bounds
    if not (0 <= cx < WORLD_W and 0 <= cy < WORLD_H and 0 <= cz < WORLD_D):
        return None
        
    # 3. Compute Chunk Index
    world_area = WORLD_W * WORLD_D
    chunk_index = cx + WORLD_W * cz + world_area * cy
    
    # 4. Compute Local Coordinates
    lx = world_pos[0] - cx * chunk_size
    ly = world_pos[1] - cy * chunk_size
    lz = world_pos[2] - cz * chunk_size
    
    # 5. Compute Local Voxel Index
    local_voxel_index = lx + chunk_size * lz + CHUNK_AREA * ly
    
    # 6. Retrieve ID (Placeholder for actual chunk access)
    # voxel_id = chunks[chunk_index].voxels[local_voxel_index]
    
    return {
        "chunk_index": chunk_index,
        "local_voxel_index": local_voxel_index,
        "local_pos": np.array([lx, ly, lz]),
        "chunk_coords": (cx, cy, cz)
    }

def check_roi_inclusion(voxel_center, p0, n, t, tv, epsilon, shape_test_func):
    """
    Checks if a voxel is included in an annotation ROI (Rule M).
    """
    # Depth Check
    depth_dist = abs(np.dot(voxel_center - p0, n))
    depth_threshold = (t + tv) / 2.0 - epsilon
    
    if depth_dist >= depth_threshold:
        return False
        
    # In-Shape Check
    # Project voxel center onto the plane through P0 with normal n
    # Projection = voxel_center - ((voxel_center - p0) . n) * n
    projection = voxel_center - np.dot(voxel_center - p0, n) * n
    
    if not shape_test_func(projection):
        return False
        
    return True
```

### Parameters
*   **$v_{phys}$**: Physical size of each voxel along each axis (e.g., [1.0, 1.0, 1.0] mm) [S1, unofficial].
*   **$N_{vox}$**: Voxel grid dimensions (count per axis) [S1, unofficial].
*   **$g\_useCubeVoxels$**: Boolean flag to enforce uniform voxel dimensions across all axes [S2, unofficial].
*   **$CHUNK\_SIZE$**: Dimensions of a single chunk (assumed cubic) [S4, unofficial].
*   **$T$**: Annotation thickness in mm. Defaults to $T_v$ when absent [S3, unofficial].
*   **$t$**: Viewport slab thickness in mm [S3, unofficial].
*   **$\epsilon$**: Relative epsilon, $T_v \times 10^{-5}$ [S3, unofficial].

### Edge Cases and Pitfalls
*   **Boundary Misses:** Triangles exactly on the boundary may be missed without padding. A padding of 2 units in voxel space is added to the extent to prevent this [S2, unofficial].
*   **Canvas-Space Sampling Failure:** Sampling in canvas space fails due to depth collapse (one pixel corresponds to multiple voxels along the view normal) and conversion/rounding drift. Index-space iteration is required for accurate statistics [S3, unofficial].
*   **Floating-Point Noise:** Without the $-\epsilon$ term in the strict inequality for Rule M, floating-point noise can non-deterministically include three layers instead of one when $T = T_v$ centered on a voxel [S3, unofficial].
*   **L1 vs L2 Norm:** $T_v$ is calculated as an L1 norm ($\sum |d_i \cdot n| \cdot s_i$), not the L2 length. For 1x1x3 mm voxels at 45°, L1 is $2\sqrt{2} \approx 2.83$ mm vs L2's $\sqrt{5} \approx 2.24$ mm [S3, unofficial].
*   **Nested Plane Restriction:** In some implementations, `Viewport.getViewReference` may incorrectly build a nested `planeRestriction.planeRestriction`, corrupting in-plane vectors [S3, unofficial].

## Subtopics

### [Spherical Voxel Grid Setup](3883-spherical-voxel-grid-setup.md)
Initializes geometric data structures for ray casting in a spherical coordinate system. It builds on [Voxel Space Setup](3520-voxel-space-setup.md) by defining a spherical bounding volume and precomputing traversal constants. Choose this when the scene or object is naturally spherical and uniform angular resolution is preferred over Cartesian.

### [Incremental Back-Rotation for Voxel Mapping](6759-incremental-back-rotation-for-voxel-mapping.md)
Determines the source voxel position for each destination voxel during 3D rotation, eradicating holes produced by forward rotation. It sets itself apart from naive inverse rotation by employing an incremental scanning procedure that updates coordinates using constant increments of sine and cosine, reducing computational cost. Choose this when rotating voxel data without gaps is required.

### [Coordinate Conversion Utilities](6766-coordinate-conversion-utilities.md)
Maps continuous world-space coordinates to discrete voxel grid indices and reconstructs physical positions from indices. It focuses on runtime arithmetic for index/position translation rather than bounding box initialization [G]. Choose this for simple point-in-voxel queries without full grid setup.

### [Volume Normalization to Unit Cube](7949-volume-normalization-to-unit-cube.md)
Rescales and translates a voxel grid's world-space bounding box to fit within a unit cube centered at the origin. It differs from [Spherical Voxel Grid Setup](3883-spherical-voxel-grid-setup.md) by enforcing a Cartesian cubic domain and from [Incremental Back-Rotation for Voxel Mapping](6759-incremental-back-rotation-for-voxel-mapping.md) by handling global spatial transform [G]. Choose this when consistent rendering parameters across different scene scales are needed [G].

### [PixelGrid2D Construction](9430-pixelgrid2d-construction.md)
Constructs a 2D grid structure from a bounding box, voxel dimensions, and a pre-computed bit array. It maps spatial coordinates to boolean occupancy flags initialized from a flat bit stream, differing from dynamic methods like [Incremental Back-Rotation for Voxel Mapping](6759-incremental-back-rotation-for-voxel-mapping.md) by using a static pre-calculated set of active voxels [G]. It provides the spatial index foundation for [Voxel Center Precomputation](10731-voxel-center-precomputation.md) [G].

### [Voxel Center Precomputation](10731-voxel-center-precomputation.md)
Precomputes the 3D world coordinates of voxel centers for a regular grid defined by its origin, physical size, and dimensions. Choose this when frequent world-space lookups of voxel centers are needed, avoiding repeated matrix multiplications.

### [Voxel Grid Construction from AABB](12627-voxel-grid-construction-from-aabb.md)
Constructs a uniform voxel grid from an Axis-Aligned Bounding Box (AABB) and a target resolution, ensuring uniform voxel size by scaling based on the longest axis and clamping zero-extent axes. It differs from [Spherical Voxel Grid Setup](3883-spherical-voxel-grid-setup.md) by enforcing axis-aligned uniformity and from [Incremental Back-Rotation for Voxel Mapping](6759-incremental-back-rotation-for-voxel-mapping.md) by computing static grid geometry [G]. Choose this for standard rectangular voxelization.

### [World-Space Voxel Resolution for Remeshing](19151-world-space-voxel-resolution-for-remeshing.md)
Ensures voxel resolution is defined in world units rather than the mesh's local coordinate frame, preventing resolution artifacts caused by object scale transforms. It differs from standard implementations (e.g., Blender's native remesh modifier) by explicitly decoupling the voxel grid construction from the object's local coordinate system. Choose this when geometric fidelity must be consistent regardless of object scale/rotation.

### OpenVDB Density Grid Loading
Loads a heterogeneous density field from an OpenVDB file to provide spatial density queries for participating media [S5, unofficial]. It uses `getBounds()` to compute the AABB from the active voxel bounding box and `GridSampler` with `BoxSampler` to interpolate density at world positions [S5, unofficial]. Choose this for complex, sparse density fields [S5, unofficial].

### Ray Tracing Volume Data Setup
Typical simplifications include integral mapping of voxel address space to pixel address space (1-1 is easiest) and arbitrary mapping requiring interpolation [S6, unofficial]. It assumes a rectilinear, uniformly spaced sampling lattice where pixel spacing is less than voxel spacing, using one ray per pixel with parallel projection [S6, unofficial]. Choose this for simplified ray tracing setups [S6, unofficial].

### Voxel Space Setup — AABB to Voxel Grid Mapping
A function in `lacunr` that converts voxel data (such as a `lasmetrics3d` object) into an array representation [S7]. It passes the object to `bounding_box()` to convert it into an array, requiring a column `N` recording the number of points in each voxel [S7]. Choose this for LiDAR point cloud voxelization in R [S7].

### BoundedVolume Access
Provides access to a volume within a bounding box, converting between voxel indices, fractional coordinates, and world units [S8, unofficial]. It converts world position to fractional volume position via $pos_v = (pos_w - bbox.Min()) / bbox.Size()$, performs trilinear interpolation, and computes outward normals via backward difference derivatives [S8, unofficial]. Choose this for smooth volume queries within a bounded region [S8, unofficial].

### Voxel Rotation
A compute shader that rotates voxel data based on a transformation matrix and writes the result to a rotated buffer [S9, unofficial]. It checks bounds, extracts color indices, applies the transformation matrix, subtracts min bounds, swizzles coordinates, and writes to the new index using atomic operations [S9, unofficial]. Choose this for GPU-accelerated voxel rotation [S9, unofficial].

## Operating characteristics
*   **Time Complexity:**
    *   Uniform Grid Setup: $O(1)$ for matrix computation. Point conversion: $O(1)$ [S1, S2, unofficial].
    *   Chunked Lookup: $O(1)$ for coordinate arithmetic, assuming constant-time chunk access [S4, unofficial].
    *   ROI Statistics: Proportional to the voxel boundary rather than the enclosed volume, using index-space iteration [S3, unofficial].
*   **Memory Complexity:**
    *   Uniform Grid: $O(N_x N_y N_z)$ for the voxel array, plus $O(1)$ for matrices [S2, unofficial].
    *   Chunked: $O(N_{chunks})$ for chunk metadata, plus $O(CHUNK\_SIZE^3)$ per loaded chunk [S4, unofficial].
*   **Measured Performance:**
    *   Chunk Generation: ~5ms per 16x16x16 chunk [S4, unofficial].
    *   Render Time: ~2ms at 12 chunk distance [S4, unofficial].
*   **Scaling:**
    *   Uniform grids scale linearly with resolution but suffer from memory explosion for large volumes. Chunked structures scale better by loading only active chunks [S4, unofficial].
    *   ROI iteration scales with the surface area of the ROI in index space, not the volume [S3, unofficial].
*   **Strengths:**
    *   Direct index access is fast [S1, unofficial].
    *   Chunking allows for infinite procedural worlds [S4, unofficial].
    *   Index-space iteration avoids canvas-space artifacts [S3, unofficial].
*   **Limitations:**
    *   Uniform grids waste memory on empty space [S2, unofficial].
    *   Chunked lookups require boundary checks and index arithmetic [S4, unofficial].
    *   Oblique views require complex L1 norm calculations for thickness [S3, unofficial].
*   **When to Use:**
    *   Use uniform grids for dense, small volumes [S2, unofficial].
    *   Use chunked structures for large, sparse, or procedural worlds [S4, unofficial].
    *   Use index-space iteration for accurate statistical analysis in oblique views [S3, unofficial].
*   **When Not to Use:**
    *   Avoid canvas-space sampling for statistics [S3, unofficial].
    *   Avoid forward rotation for voxel mapping if gaps are unacceptable [S2, unofficial].

## Background
Voxel space setup is a fundamental technique in volume rendering and 3D computer graphics, originating from the need to map continuous 3D data to discrete grid structures for efficient processing [S2, S6, unofficial]. Early methods focused on simple AABB to voxel grid mapping for ray casting [S2, S6, unofficial]. The field has evolved to include chunked structures for procedural generation [S4, unofficial], oblique view handling for medical imaging (e.g., MPR) [S3, unofficial], and GPU-accelerated rotation [S9, unofficial]. It is widely used in medical imaging (Cornerstone.js), procedural world generation (PYVOXEL), and volumetric path tracing (volpt) [S3, S4, S5, unofficial].

## Sources
[S1] jwbuurlage/TPT, https://github.com/jwbuurlage/TPT, fetched 2026-10-26 (unofficial)
[S2] michschw/GpuPro3Vox, https://github.com/michschw/GpuPro3Vox, fetched 2026-10-26 (unofficial)
[S3] [Feature Request] Define voxel-relative annotation statistics and implement a shared oblique-capable voxel iterator, https://github.com/cornerstonejs/cornerstone3D/issues/2889, fetched 2026-10-27 (unofficial)
[S4] GitHub - Shubhayu15/PYVOXEL-Procedural-World: A Python-based procedural ..., https://github.com/Shubhayu15/PYVOXEL-Procedural-World, fetched 2026-10-29 (unofficial)
[S5] GitHub - yumcyaWiz/volpt: Volumetric path tracer written in C++, https://github.com/yumcyaWiz/volpt, fetched 2026-10-27 (unofficial)
[S6] PDF Direct Volume Rendering, https://www.cs.unh.edu/~cs880/lectureNotes/DVR.pdf, fetched 2026-10-28 (unofficial)
[S7] Interfacing with lidR, https://cran.rstudio.org/web/packages/lacunr/vignettes/working-with-lidR.html, fetched 2026-10-27
[S8] Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, https://github.com/Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, fetched 2026-10-26 (unofficial)
[S9] knosvoxel/voxel-meshing-v2, https://github.com/knosvoxel/voxel-meshing-v2, fetched 2026-10-26 (unofficial)
