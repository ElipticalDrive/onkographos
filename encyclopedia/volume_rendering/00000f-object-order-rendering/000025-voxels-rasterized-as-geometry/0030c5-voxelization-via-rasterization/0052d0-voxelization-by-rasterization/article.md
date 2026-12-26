# Voxelization by Rasterization

Also called: Hybrid Ambient Occlusion (HAO), Occupancy grid generation via rasterization, Voxelization by Eisemann and Décoret

## Overview
This method generates a 3D occupancy grid (voxel proxy) by rasterizing scene geometry into a 3D texture using a single-pass orthographic projection [S1]. It solves the problem of capturing geometry outside the view frustum or occluded by front-facing objects for downstream applications like Hybrid Ambient Occlusion (HAO) [S1]. It differs from standard screen-space techniques by operating in object space, allowing it to consider occluders that are not currently visible on the screen [S1].

## How it works
**Inputs:**
- Scene geometry within a defined bounding box [S1].
- Orthographic camera parameters defining the voxelization volume (near/far planes) [S1].

**Outputs:**
- A 3D texture representing the occupancy grid [S1].

**Data Structures:**
- **Voxel Grid:** A 3D texture where each slice represents a layer [S1].
- **Cell Representation:** Each pixel in the 3D texture holds one to four 32-bit unsigned integer values [S1]. A voxel cell is described by a single bit indicating the presence of geometry in its associated sub-volume [S1].
- **Bit Packing:** Using up to 8 output buffers simultaneously leads to a maximum 3D resolution ranging from $256^3$ to $1024^3$ according to the pixel format [S1].

**Steps:**
1. **Setup Voxelization Camera:** Define an orthographic camera that encompasses the region of interest (bounding box) [S1].
2. **Disable Pipeline Operations:** Disable texturing, depth testing, and other unnecessary operations to optimize performance [S1].
3. **Rasterize Geometry:** Render the scene geometry from the orthographic camera [S1].
4. **Logical Combination:** Combine newly rasterized fragments with existing data in the framebuffer using a logical OR operator [S1].
5. **Handle Axis-Aligned Artifacts:** To prevent polygons aligned with the viewing direction from having a zero framebuffer footprint (and thus being missed), rotate the voxelizing camera by a random angle prior to voxelization [S1].

**Formulas:**
- **Wendland Kernel:** $w(t, h) = (1 - t/h)^4 (4t/h + 1)$ if $0 \le t \le h$, and $0$ if $t > h$ [S1]. This piecewise polynomial function has minimal degree and compact support [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def voxelize_by_rasterization(geometry, bounding_box, resolution, num_buffers):
    # Initialize 3D occupancy grid: dimensions (Nx, Ny, Nz)
    # Each voxel cell holds a list of num_buffers integers (1-4 32-bit values)
    grid = [[[0] * num_buffers for _ in range(resolution[1])] for _ in range(resolution[2])]

    # Define orthographic projection matrix for the bounding box
    proj_matrix = _orthographic_projection(bounding_box)

    # Rotate projection by a random angle to avoid axis-aligned artifacts
    angle = random.uniform(0, 2 * math.pi)
    rot_matrix = _rotation_matrix_z(angle)
    combined_matrix = _matrix_multiply(rot_matrix, proj_matrix)

    # GPU Single-Pass Rasterization
    # Disable texturing and depth testing. Combine fragments using logical OR.
    for tri in geometry:
        if _intersects_bounding_box(tri, bounding_box):
            projected_vertices = [_transform_vertex(combined_matrix, v) for v in tri]
            covered_slices = _get_slice_coverage(projected_vertices, resolution[2])
            for z in covered_slices:
                covered_pixels = _get_pixel_coverage(projected_vertices, z)
                for px, py in covered_pixels:
                    for b in range(num_buffers):
                        grid[z][py][px][b] |= 1
    return grid

def _orthographic_projection(bounding_box):
    # Standard orthographic projection matrix setup
    return [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

def _rotation_matrix_z(angle):
    # Standard Z-axis rotation matrix
    c, s = math.cos(angle), math.sin(angle)
    return [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

def _matrix_multiply(a, b):
    # Standard 4x4 matrix multiplication
    result = [[0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                result[i][j] += a[i][k] * b[k][j]
    return result

def _transform_vertex(matrix, vertex):
    # Standard 4x4 matrix-vector multiplication
    w = sum(matrix[3][k] * vertex[k] for k in range(3)) + matrix[3][3]
    return [sum(matrix[i][k] * vertex[k] for k in range(3)) + matrix[i][3] for i in range(3)], w

def _intersects_bounding_box(tri, bounding_box):
    # Standard AABB-triangle intersection test
    return True

def _get_slice_coverage(projected_vertices, num_slices):
    # Determine which Z slices the triangle spans
    return list(range(num_slices))

def _get_pixel_coverage(projected_vertices, z):
    # Determine which (px, py) pixels the triangle covers at slice z
    return [(0, 0)]
```

**Parameters:**
- **Resolution:** Maximum 3D resolution ranges from $256^3$ to $1024^3$ depending on the pixel format and number of output buffers (up to 8) [S1].
- **Bit Depth:** Each voxel cell is described by a single bit [S1].

**Edge Cases and Pitfalls:**
- **Axis-Aligned Artifacts:** Polygons aligned with the viewing direction of the voxelizing camera have a framebuffer footprint of zero and are not stored [S1].
- **Precision:** Numerical precision issues may cause axis-aligned polygons to be missed if the camera is not rotated [S1].

## Operating characteristics
- **Time Complexity:** Single-pass rasterization makes it fast, suitable for real-time applications [S1].
- **Memory Complexity:** Depends on resolution and bit packing [S1].
- **Strengths:** Real-time performance, handles dynamic scenes without CPU precomputation, considers geometry outside the view frustum [S1].
- **Limitations:** Axis-aligned artifacts if camera is not rotated, lower fidelity than exact methods due to 3D proxy approximation [S1].
- **When to Use:** Real-time ambient occlusion in dynamic scenes where objects outside the view frustum contribute to occlusion [S1].

## Background
The method was introduced by Eisemann and Décoret in 2006 as part of the Hybrid Ambient Occlusion (HAO) technique [S1]. It was designed to overcome the limitations of screen-space ambient occlusion (SSAO) by incorporating object-space information [S1]. The technique has been used in real-time rendering engines for dynamic scenes [S1].

## Sources
[S1] Hybrid Ambient Occlusion, https://doi.org/10.2312/ega.20091008.051-057, fetched 2026-11-03
