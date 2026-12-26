# Polyhedron Rasterization Voxelization

Also called: 3D Polyhedron to Voxel Conversion, 3D Solid-to-Voxel Stage 1, Stage 1 (3D)

## Overview
Polyhedron Rasterization Voxelization converts 3D polyhedral boundaries into a discrete voxel grid by projecting planar faces onto a 2D plane and rasterizing them to determine vertical extents [S1]. It serves as the first stage of a two-stage solid voxelization pipeline, producing a sparse boundary grid that encodes surface intersections via XOR operations [S1]. Unlike methods that fill volumes directly or use ray casting, this approach explicitly represents only the faces separating solids or background, deferring the determination of interior solid values to a subsequent prefix-scan stage [S1].

## How it works
**Inputs:** A set of 3D polyhedra defined by planar faces with $(x,y,z)$ vertices, and a background value (typically 0) [S1]. A target 3D grid resolution and dataset extent [S1].
**Outputs:** A 3D voxel grid where each voxel contains an integer value representing the XOR difference between adjacent solids or between a solid and the background [S1].

**Data Structures:**
*   **3D Grid:** A 3D integer array initialized to zero, sized according to the dataset extent and desired resolution [S1].
*   **2D Projection Grid:** A temporary 2D array used for rasterizing individual face projections [S1].

**Steps:**
1.  **Initialize Grid:** Create an empty 3D grid filled with zero values, sized according to the dataset extent and desired resolution [S1].
2.  **Iterate Faces:** Process each planar face of the input polyhedra individually [S1].
3.  **Project and Rasterize:** Determine the extent of the horizontal $(x,y)$ coordinates of the face's vertices and form the smallest possible 2D grid surrounding these coordinates [S1]. Rasterize the projection of the face into the $(x,y)$-plane into this 2D grid, creating an area filled with 1s surrounded by 0s, following standard 2D rasterization rules [S1].
4.  **Map to 3D:** Shift the $(row, column)$ coordinates of the 1s to the horizontal grid coordinates of the 3D grid [S1].
5.  **Calculate Z-Coordinate:** Determine the third (vertical/z) grid coordinate for each $(x,y)$ position based on the plane equation of the face, derived from its 3D vertex coordinates [S1].
    *   Let the plane equation be $Ax + By + Cz + D = 0$ [G].
    *   Solve for $z$: $z = -(Ax + By + D) / C$ (assuming $C \neq 0$) [G].
    *   Convert the continuous $z$ to the discrete grid index using rounding [G].
6.  **Insert XOR Value:** At the resulting 3D index $(x,y,z)$, insert the XOR of the values of the two solids (or solid and background) into the 3D grid; if a value exists, XOR it with the new value [S1]. The geometric boundary is encoded because the face is processed once for each adjacent region, and the XOR operation combines them upon insertion [S1].
    *   Formula: $Grid[x,y,z] = Grid[x,y,z] \oplus (Value_{solid1} \oplus Value_{solid2})$ [S1].
7.  **Handle Non-Planar Primitives:** For primitives like hemispheres, parametrize them using center $(x_0, y_0, z_0)$, radius $R$, vertical scale $e$, and value $v$ [S1]. For each $(x,y)$ within distance $R$ from $(x_0, y_0)$, calculate $z$ using the scaled hemisphere equation: $z = z_0 + e \cdot \sqrt{R^2 - (x-x_0)^2 - (y-y_0)^2}$ [S1]. Insert $v \oplus \text{background}$ at $(x,y,z)$ [S1].

**Parameters:**
*   **Scan Direction:** The method typically uses a top-to-bottom scan direction for the vertical axis, though left-to-right or front-to-back are possible [S1].
*   **Solid Values:** Arbitrary identifiers for each solid region that are combined via XOR [S1].

**Edge Cases and Pitfalls:**
*   **Vertical Walls:** In a top-to-bottom scan, vertical walls do not explicitly appear in the sparse boundary grid. They are represented solely by their top and bottom XOR values [S1].
*   **Non-Planar Faces:** The core algorithm requires planar faces. Non-planar surfaces must be parametrized as described above [S1].
*   **Precision:** Floating-point to integer conversion for $z$ coordinates must be handled consistently to avoid gaps or overlaps [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cross_product(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def dot_product(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def rasterize_2d_polygon(vertices, width, height):
    # Standard 2D scanline fill algorithm [G]
    grid = [[0] * width for _ in range(height)]
    for dy in range(height):
        for dx in range(width):
            inside = False
            j = len(vertices) - 1
            for i in range(len(vertices)):
                xi, yi = vertices[i]
                xj, yj = vertices[j]
                if ((yi > dy) != (yj > dy)) and (dx < (xj - xi) * (dy - yi) / (yj - yi) + xi):
                    inside = not inside
                j = i
            if inside:
                grid[dy][dx] = 1
    return grid

def polyhedron_rasterization_voxelization(faces, grid_dims, background_value=0):
    # Initialize 3D grid with zeros [S1]
    grid = [[[0] * grid_dims[2] for _ in range(grid_dims[1])] for _ in range(grid_dims[0])]

    for face in faces:
        vertices = face.vertices # List of (x, y, z) tuples in grid coordinates [S1]

        # Determine extent of horizontal grid coordinates [S1]
        min_x = min(v[0] for v in vertices)
        max_x = max(v[0] for v in vertices)
        min_y = min(v[1] for v in vertices)
        max_y = max(v[1] for v in vertices)

        width = int(math.ceil(max_x)) - int(math.floor(min_x)) + 1
        height = int(math.ceil(max_y)) - int(math.floor(min_y)) + 1
        face_grid = rasterize_2d_polygon([(v[0], v[1]) for v in vertices], width, height)

        # Calculate plane equation from 3D vertices [S1]
        p1, p2, p3 = vertices[0], vertices[1], vertices[2]
        normal = cross_product((p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]),
                               (p3[0]-p1[0], p3[1]-p1[1], p3[2]-p1[2]))
        A, B, C = normal
        D = -dot_product(normal, p1)

        # Iterate over rasterized pixels [S1]
        for dy in range(height):
            for dx in range(width):
                if face_grid[dy][dx] == 1:
                    # Shift 2D coordinates to 3D horizontal grid coordinates [S1]
                    x = int(math.floor(min_x)) + dx
                    y = int(math.floor(min_y)) + dy

                    # Calculate z from plane equation [S1]
                    if C == 0:
                        continue # Vertical face, skipped in top-to-bottom scan [S1]
                    z_float = -(A * x + B * y + D) / C
                    z = round(z_float)

                    # Check bounds
                    if 0 <= x < grid_dims[0] and 0 <= y < grid_dims[1] and 0 <= z < grid_dims[2]:
                        # Determine XOR value [S1]
                        xor_val = face.solid_id ^ background_value

                        # XOR into grid [S1]
                        grid[x][y][z] ^= xor_val

    return grid
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Explicitly handles complex solid boundaries; efficient for sparse boundaries; clear separation of surface representation from volume filling [S1].
*   **Limitations:** Requires planar faces; vertical walls are not explicitly stored in the boundary grid; requires a second stage to resolve solid interiors [S1].
*   **When to Use:** When explicit boundary representation is needed before volume filling; for CAD-like models with planar faces [S1].
*   **When Not to Use:** For non-planar surfaces without parametrization; when immediate solid volume is required without post-processing [S1].

## Background
The method was described in the context of rasterizing and voxelizing two- and three-dimensional space partitionings, particularly for land use maps and building models [S1]. It extends 2D rasterization techniques to 3D by using faces as boundaries between solids [S1]. The approach was demonstrated on a historical land use map of Adelaide, Australia, containing 192 polygons, 24 classes, 1296 vertices, and 424 boundary lines, rasterized into a 708 x 929 pixel grid [S1].

## Sources
[S1] RASTERIZATION AND VOXELIZATION OF TWO- AND THREE-DIMENSIONAL SPACE PARTITIONINGS, https://doi.org/10.5194/isprs-archives-xli-b4-283-2016, fetched 2026-10-26
