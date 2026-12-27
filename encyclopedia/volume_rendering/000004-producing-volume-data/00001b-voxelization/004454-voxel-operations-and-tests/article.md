# Voxel Operations and Tests


## Overview
This family defines the mechanisms for querying, testing, and manipulating discrete voxel data structures after they have been generated [G]. It solves the problem of mapping continuous geometric primitives, point clouds, or logical operations onto a discrete volumetric grid to determine occupancy, connectivity, or attribute values [G]. It differs from its siblings in [Voxelization](12-voxelization.md) by focusing on post-generation analysis (e.g., "is this point inside?") and data manipulation (e.g., block transfers) rather than the initial rasterization or marching cubes process that creates the grid [G].

## Shared principles
All methods in this family operate on a discrete 3D domain defined by a grid structure [G]. The core mechanism involves:
1.  **Coordinate Mapping**: Converting continuous world coordinates $(x, y, z)$ into discrete integer indices $(i, j, k)$ using a defined origin and voxel spacing [G].
2.  **Boundary Validation**: Checking if the mapped indices fall within the valid extents of the grid $[0, W) \times [0, H) \times [0, D)$ [G].
3.  **Data Access**: Retrieving or modifying the value stored at the specific voxel index, which may be a binary occupancy flag, a density value, or a color attribute [G].

## Subtopics

### [Voxel Occupancy Test](1281-voxel-occupancy-test.md)
Determines whether discrete query points lie within occupied voxels of a pre-constructed 3D grid, returning a binary mask indicating inclusion. It solves the problem of mapping continuous point clouds or sample positions onto a discrete volumetric representation for spatial analysis. It differs from [Voxel Collision Test](5774-voxel-collision-test.md) which tests continuous volumes or primitives against the grid, and from [Sparse AABB Collision Test](3047-sparse-aabb-collision-test.md) by operating on direct grid lookups rather than bounding volume hierarchies [G].

*   **Inputs**:
    1.  **Voxel Grid**: A discrete 3D structure representing occupied space [G].
    2.  **Query Points**: An $(N, 3)$ array of continuous 3D coordinates $(x, y, z)$ representing the points to test.
*   **Outputs**:
    1.  **Occupancy Mask**: A boolean array or binary `UInt8` array of length $N$, where index $i$ is `1` (or `True`) if the $i$-th query point lies within an occupied voxel, and `0` (or `False`) otherwise. Duplicate points or multiple points mapping to the same voxel collapse to a single `1` in the mask output.
*   **Data Structures**:
    *   **Voxel Grid**: The specific layout depends on the implementation [G].
        *   *Sparse/Grid Object*: A hash map or tree structure mapping voxel indices to occupied status.
        *   *Dense/Texture Style*: A 3D array or texture where `voxel_world[i][j][k]` stores occupancy data, often packed as `UInt8` or bitmasks.
    *   **Query Array**: A contiguous buffer of coordinates storing $x, y, z$ for each point.
*   **Steps**:
    1.  **Coordinate Transformation**: Convert continuous world coordinates $(x, y, z)$ to discrete voxel indices $(i, j, k)$ by subtracting the grid origin and dividing by the voxel spacing [G].
    2.  **Boundary Check**: Verify if the computed indices fall within the valid bounds of the voxel grid $[0, W) \times [0, H) \times [0, D)$ [G]. If any index is $< 0$ or $\ge$ the dimension size, the point is outside the grid [G].
    3.  **Occupancy Lookup**: Query the grid structure to see if a voxel exists at $(i, j, k)$. For dense textures, read the value at the corresponding index and apply a bitwise mask to ensure binary output.
    4.  **Result Evaluation**: Set the output mask for the corresponding point index to `1` if the voxel is occupied, and `0` otherwise.
*   **Formulas**:
    *   Index mapping: $i = \lfloor (x - x_{\text{origin}}) / s \rfloor$, $j = \lfloor (y - y_{\text{origin}}) / s \rfloor$, $k = \lfloor (z - z_{\text{origin}}) / s \rfloor$, where $s$ is the voxel spacing [G].
    *   Sphere inclusion test (for kernel generation variants): $\sqrt{x^2 + y^2 + z^2} < r$, where $r = CS / 2$.
*   **Parameters**:
    *   **Voxel Size/Spacing**: The physical size of one voxel unit, critical for correct index mapping [G].
    *   **Origin**: The world coordinate of the $(0,0,0)$ voxel index, defaulting to $\{0,0,0\}$.
*   **Edge Cases and Pitfalls**:
    *   **Out-of-Bounds Points**: Points outside the grid bounds are silently dropped with no warning, resulting in `0` in the mask.
    *   **Non-Finite Coordinates**: Points with `NaN` or `Inf` coordinates are skipped and marked as not occupied.
    *   **I/O Performance**: If the output mask is written in point order and the input point cloud is spatially unsorted, writes to the output buffer (especially in out-of-core storage) can be I/O-bound; pre-sorting the point cloud spatially helps.
    *   **Mismatched Geometry**: Incorrect origin or spacing parameters produce an all-zero mask with no warning.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxel_occupancy_test(voxel_grid, query_points, origin, voxel_size, dimensions):
    """
    Tests if query points lie within occupied voxels.
    
    Args:
        voxel_grid: Object with method 'contains(i, j, k)' or 'get(i, j, k)'.
                   For dense grids, this might be a 3D array.
        query_points: List of (x, y, z) tuples.
        origin: (x0, y0, z0) world coordinates of the grid origin.
        voxel_size: Physical size of one voxel unit.
        dimensions: (W, H, D) grid extents in voxel indices.
        
    Returns:
        List of integers (0 or 1) indicating occupancy.
    """
    n = len(query_points)
    mask = [0] * n
    for idx in range(n):
        x, y, z = query_points[idx]
        # Skip non-finite coordinates
        if x != x or y != y or z != z or abs(x) == float('inf') or abs(y) == float('inf') or abs(z) == float('inf'):
            mask[idx] = 0
            continue
        # Transform to voxel indices (floor to match mathematical definition)
        ix = math.floor((x - origin[0]) / voxel_size)
        iy = math.floor((y - origin[1]) / voxel_size)
        iz = math.floor((z - origin[2]) / voxel_size)
        # Boundary check
        if ix < 0 or ix >= dimensions[0] or iy < 0 or iy >= dimensions[1] or iz < 0 or iz >= dimensions[2]:
            mask[idx] = 0
            continue
        # Occupancy lookup
        is_occupied = False
        if hasattr(voxel_grid, 'contains'):
            is_occupied = voxel_grid.contains(ix, iy, iz)
        elif hasattr(voxel_grid, 'get'):
            val = voxel_grid.get(ix, iy, iz)
            if val is not None:
                # Ensure binary output as per source specification
                is_occupied = (val & 0xFF) > 0
        else:
            # Dense array access (source uses zyx order for textures)
            is_occupied = (voxel_grid[iz, iy, ix] & 0xFF) > 0
        mask[idx] = 1 if is_occupied else 0
    return mask
```

### [Specific Primitives and Techniques](11228-specific-primitives-and-techniques.md)
This family defines specialized geometric primitives and filtering techniques applied during or after the voxelization process to handle specific data characteristics, such as porosity, connectivity constraints for curves, or localized memory optimization [G]. Unlike standard binary voxelization which retains all computed voxels, these methods introduce selective retention (porosity), specific intersection targets (crosshairs), or parametric sampling strategies (line segments) to optimize for performance, connectivity, or memory usage [G].

#### 6-Separating Plane Voxelization
*   **Definition**: An overlap test criterion to create 6-separating voxelization, adapted from Huang et al. [1998], using specific offsets for plane tests [S1].
*   **Step**: Optimize computations by taking the dominant axis of the triangle's normal into account [S1]. Adapt the determination of the considered voxel range in a voxel column to the modified plane overlap test by projecting a voxel column's center (in the xy plane) along the z axis onto the triangle's plane and taking the according voxel(s) [S1].
*   **Formula**: 
    $$d_1 = \langle \mathbf{n}, \frac{1}{2} \Delta \mathbf{p} - \mathbf{v}_0 \rangle + \frac{1}{2} \Delta \mathbf{p}_{\perp} |\mathbf{n}_{\perp}| \quad \text{with } \diamond = \arg \max_{|\mathbf{n}_{\perp}| = \square, x, y, z}$$
    $$d_2 = \langle \mathbf{n}, \frac{1}{2} \Delta \mathbf{p} - \mathbf{v}_0 \rangle - \frac{1}{2} \Delta \mathbf{p}_{\perp} |\mathbf{n}_{\perp}|$$
    [S1]
*   **Pitfall**: If the projection touches two voxels, more than one voxel needs to be considered [S1].
*   **Comparison**: In contrast to conservative voxelization, 1D and 2D bounding boxes additionally require plane overlap testing, so specializations for them are omitted [S1].

#### Voxelization for Boolean Operations
*   **Definition**: A technique to voxelize surface meshes for volume rendering and boolean operations to create occlusion-free multi-field visualizations [S2, unofficial].
*   **Usage**: Used to perform binary operations on sets of single-field features in multi-field visualization [S2, unofficial].

#### Voxel Block Transfer (Voxblt)
*   **Definition**: A 3D counterpart to bitblt operations, supporting the transfer of cuboidal voxel blocks with voxel-by-voxel operations between source and destination blocks [S3, unofficial].
*   **Step**: Perform block-based operations on neighboring voxels during the voxelization stage [S3, unofficial].

#### Volume Data Access and Modification
*   **Definition**: Helper functions to read and write voxel data from `osg::Image` objects, including boundary checks and type conversion [S4, unofficial].
*   **Step**: `setVoxel`: Check if color is < 0 (set to 0) or > 255 (print warning). Check if pos is inside the image. Set `data[0]` to `(unsigned char)color` [S4, unofficial].
*   **Pitfall**: Data Type Handling: `getVoxel(osg::Vec3f pos)` handles both `GL_UNSIGNED_BYTE` and `GL_UNSIGNED_SHORT` data types, reading intensity and occlusion from `data[0]` and `data[1]` respectively [S4, unofficial].

#### Half-Open Digital Plane Depth Test
*   **Definition**: A method for determining if a voxel belongs to a slice's slab using a half-open interval test, ensuring every voxel is assigned to exactly one slice without gaps or overlaps, even at critical angles like 45 degrees [S5, unofficial].
*   **Formula**: Assignment rule: voxel index $m = \lfloor (d - \text{min}) / T_v \rfloor$, where $d$ is the depth of the voxel center along the normal, min is the reference origin (focal point), and $T_v$ is the L1 voxel thickness [S5, unofficial].
*   **Pitfall**: Using a symmetric strict open interval test ($|d| < h - \epsilon$) for the slab depth causes voxels with centers exactly on the slab boundaries to be excluded, leading to missing planes (e.g., 50% loss at 45 degrees) [S5, unofficial].
*   **Comparison**: The half-open test (floor-based) assigns each voxel to exactly one slice, whereas the symmetric strict test excludes boundary voxels, causing gaps [S5, unofficial].

## Background
Voxel operations are fundamental to the transition from continuous geometric representations to discrete volumetric data [G]. The concept of voxel block transfer (Voxblt) was introduced in the context of volume visualization to support efficient block-based operations on raster data [S3, unofficial]. The mathematical rigor for separating plane voxelization was established by Huang et al. [1998], providing criteria for 6-separating and 4-separating discretizations [S1]. Specific pitfalls in depth testing, such as the loss of voxels at 45-degree angles due to strict interval tests, have been documented in recent viewport implementations [S5, unofficial].

## Sources
[S1] Fast parallel surface and solid voxelization on GPUs, https://doi.org/10.1145/1882261.1866201, fetched 2026-11-03
[S2] Multi-Field Visualization, https://kluedo.ub.rptu.de/files/2291/_diss.pdf, fetched 2026-10-27 (unofficial)
[S3] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S4] MPanknin/volume-occlusion-editor, https://github.com/MPanknin/volume-occlusion-editor, fetched 2026-10-26 (unofficial)
[S5] A volume viewport steps an oblique slice by the L2 spacing, and shows the same voxels on two slices, https://github.com/cornerstonejs/cornerstone3D/issues/2912, fetched 2026-10-27 (unofficial)
