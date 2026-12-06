# Structured Grid Triangle List Generation

Also called: Quad to Triangle Indexing, Terrain Index Generation

## Overview
Generates triangle indices for a grid of vertices, outputting two triangles per quad in a specific winding order [S1, unofficial]. It precomputes vertex index arrays for triangle lists representing surfaces parallel to the xy, yz, and xz planes on a regular 3D grid [S2, unofficial]. This method differs from general mesh generation by assuming a strict regular grid topology, allowing for static, precomputed index buffers that are independent of the scalar field values, relying instead on the geometric structure of the coordinate grid [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Grid dimensions $n_x, n_y, n_z$ (number of vertices along each axis) [S2, unofficial].
*   **Output:** Three index arrays containing vertex indices for triangle lists [S2, unofficial].

**Data Structures:**
*   **Index Array:** An integer array storing vertex indices [S2, unofficial].
    *   Size for xy-plane: $6(n_x-1)(n_y-1)$ [S2, unofficial].
    *   Size for yz-plane: $6(n_y-1)(n_z-1)$ [S2, unofficial].
    *   Size for xz-plane: $6(n_z-1)(n_x-1)$ [S2, unofficial].
*   **Vertex Layout:** Vertices are stored in a linear array with z-major ordering, where the index of a vertex at $(x, y, z)$ is calculated as $idx(x, y, z) = x + y \cdot n_x + z \cdot n_x \cdot n_y$ [S3, unofficial].

**Parameters:**
*   $n_x, n_y, n_z$: Grid dimensions in x, y, z directions [S2, unofficial].
*   $n_{xy} = n_x \cdot n_y$: Product used for stride calculations [S2, unofficial].

**Algorithm Steps:**
The method generates indices for three orthogonal planes [S2, unofficial].

1.  **XY-Plane Triangles (Parallel to Z=0):**
    *   Initialize index pointer $k=0$.
    *   Loop $i$ from $0$ to $n_y - 2$.
    *   Loop $j$ from $0$ to $n_x - 2$.
    *   Calculate base vertex index for the current quad: $base = n_x \cdot i + j$.
    *   Assign 6 indices for two triangles:
        *   Triangle 1: $base$, $base + 1$, $base + n_x + 1$.
        *   Triangle 2: $base$, $base + n_x + 1$, $base + n_x$.
    *   Increment $k$ by 6.
    *   *Note:* When rendering a specific slice at height $z$, add the index of the grid point at the z-axis of the corresponding surface to the triangle list of the x-y plane [S2, unofficial].

2.  **YZ-Plane Triangles (Parallel to X=0):**
    *   Initialize index pointer $k=0$.
    *   Loop $i$ from $0$ to $n_z - 2$.
    *   Set $m = i \cdot n_{xy}$.
    *   Loop $j$ from $0$ to $n_y - 2$.
    *   Assign 6 indices:
        *   Triangle 1: $m$, $m + n_x$, $m + n_x + n_{xy}$.
        *   Triangle 2: $m$, $m + n_x + n_{xy}$, $m + n_{xy}$.
    *   Increment $m$ by $n_x$ for the next row in the Y direction.
    *   Increment $k$ by 6.

3.  **XZ-Plane Triangles (Parallel to Y=0):**
    *   Initialize index pointer $k=0$.
    *   Loop $i$ from $0$ to $n_z - 2$.
    *   Set $m = i \cdot n_{xy}$.
    *   Loop $j$ from $0$ to $n_x - 2$.
    *   Assign 6 indices:
        *   Triangle 1: $m$, $m + 1$, $m + 1 + n_{xy}$.
        *   Triangle 2: $m$, $m + 1 + n_{xy}$, $m + n_{xy}$.
    *   Increment $m$ by $1$ for the next column in the X direction.
    *   Increment $k$ by 6.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_structured_grid_triangle_lists(nx, ny, nz):
    """
    Generates triangle indices for a structured grid.
    Returns three lists: indices_xy, indices_yz, indices_xz.
    """
    indices_xy = []
    indices_yz = []
    indices_xz = []

    # 1. XY-Plane Triangles (Normal along Z)
    for i in range(ny - 1):
        for j in range(nx - 1):
            base = i * nx + j
            
            # Triangle 1: (i,j), (i,j+1), (i+1,j+1)
            indices_xy.append(base)
            indices_xy.append(base + 1)
            indices_xy.append(base + nx + 1)
            
            # Triangle 2: (i,j), (i+1,j+1), (i+1,j)
            indices_xy.append(base)
            indices_xy.append(base + nx + 1)
            indices_xy.append(base + nx)

    # 2. YZ-Plane Triangles (Normal along X)
    for i in range(nz - 1):
        m = i * (nx * ny)
        for j in range(ny - 1):
            v0 = m
            v1 = m + nx
            v2 = m + nx * ny
            
            # Triangle 1: v0, v1, v1+v2
            indices_yz.append(v0)
            indices_yz.append(v1)
            indices_yz.append(v1 + v2)
            
            # Triangle 2: v0, v1+v2, v2
            indices_yz.append(v0)
            indices_yz.append(v1 + v2)
            indices_yz.append(v2)
            
            m += nx

    # 3. XZ-Plane Triangles (Normal along Y)
    for i in range(nz - 1):
        m = i * (nx * ny)
        for j in range(nx - 1):
            v0 = m
            v1 = m + 1
            v2 = m + nx * ny
            
            # Triangle 1: v0, v1, v1+v2
            indices_xz.append(v0)
            indices_xz.append(v1)
            indices_xz.append(v1 + v2)
            
            # Triangle 2: v0, v1+v2, v2
            indices_xz.append(v0)
            indices_xz.append(v1 + v2)
            indices_xz.append(v2)
            
            m += 1

    return indices_xy, indices_yz, indices_xz
```

**Edge Cases and Pitfalls:**
*   **Z-Axis Offset:** Indices generated for the xy-plane only cover the $z=0$ plane. To render surfaces at $z > 0$, all indices must be offset by the index of the grid point at the z-axis of the corresponding surface [S2, unofficial].
*   **Degenerate Grids:** If any dimension is 1, the number of quads in that direction is 0, resulting in empty index lists for planes involving that dimension as a span [G]. The loops range from 0 to $N-2$, so if $N=1$, the range is empty [G].

## Subtopics

### Structured Grid Cell Generation
Generates the volume mesh (hexahedra or quads) for a structured grid, returning a list of vertex indices per cell in z-major order [S3, unofficial]. It constructs hexahedra for 3D grids or quads for 2D/1D degenerate cases [S3, unofficial]. The vertex index is calculated as $idx(x, y, z) = x + y \cdot dX + z \cdot dX \cdot dY$ [S3, unofficial]. For a 3D grid, it iterates $z$ from $0$ to $dZ-2$, $y$ from $0$ to $dY-2$, $x$ from $0$ to $dX-2$, creating 8-vertex cells [S3, unofficial]. If $dZ=1$, it creates quads; if $dY=1$, quads; if $dX=1$, quads [S3, unofficial]. Choose this when volume rendering requires explicit cell connectivity rather than just surface triangles [G].

### Structured Grid Surface Generation
Generates the surface mesh (quads) for a structured grid by iterating over the boundary faces of the voxel grid defined by dimensions $dX, dY, dZ$ [S3, unofficial]. It calculates effective loop counts clamped to minimum 1: $cx = \max(1, dX - 1)$, etc. [S3, unofficial]. For 3D, it generates 6 faces (front/back, left/right, bottom/top) [S3, unofficial]. For 2D planar cases ($dZ=1$, $dY=1$, or $dX=1$), it generates a single quad plane by looping over the remaining two dimensions [S3, unofficial]. Choose this when only the exterior boundary of a structured volume is needed, rather than internal slices or full triangulation [G].

### Voxel Grid Surface Triangulation
Processes the voxel grid slice by slice in 3 directions (X, Y, Z) to cover each voxel cube completely by overlaying three triangle strips parallel to the XY, XZ, and YZ planes [S4, unofficial]. It removes double triangles caused by overlapping strips from different directions [S4, unofficial]. For convex objects, two striping directions are sufficient; for complex objects (e.g., torus), all 3 directions are required to ensure full surface coverage [S4, unofficial]. This method handles the contouring of a scalar field (voxel values) rather than just the grid topology, often involving sparse representations to avoid processing empty space [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Rendering uses precomputed triangle lists [S2, unofficial].
*   **Strengths:** Simple implementation, minimal runtime overhead, cache-friendly for regular grid access [G].
*   **Limitations:** Only applies to regular structured grids. Does not handle isosurfaces directly (requires marching cubes or similar for scalar fields) [G]. High memory usage for large grids if all three planes are stored [G].
*   **When to use:** When rendering the explicit geometry of a structured coordinate grid (e.g., terrain heightmaps, structured volume boundaries) where the topology is static [S1, S2, unofficial].
*   **When not to use:** When rendering isosurfaces from scalar data (use Marching Cubes or [Voxel Grid Surface Triangulation](12359-voxel-grid-surface-triangulation.md) if applicable) [G].

## Background
The method originates from techniques for visualizing surfaces and 3D vector fields on regular grids [S2, unofficial]. It is used in terrain generation [S1, unofficial] and structured volume visualization [S2, unofficial]. The specific indexing scheme ensures consistent winding for back-face culling and correct normal calculation [G].

## Sources
[S1] vittoboa/procedural-terrain-generation, https://github.com/vittoboa/procedural-terrain-generation, fetched 2026-10-27 (unofficial)
[S2] Visualization of Surfaces and 3D Vector Fields, https://digital.library.unt.edu/ark:/67531/metadc3235/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
[S3] thermeng/SciRender, https://github.com/thermeng/SciRender, fetched 2026-10-26 (unofficial)
[S4] , https://www.scitepress.org/PublishedPapers/2007/20798/pdf/index.html, fetched 2026-10-27 (unofficial)
