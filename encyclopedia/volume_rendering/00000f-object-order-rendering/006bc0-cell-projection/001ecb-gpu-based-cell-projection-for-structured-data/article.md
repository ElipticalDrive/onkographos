# GPU-based Cell Projection for Structured Data

Also called: Cell projection algorithm for large volumetric data sets, GPU-based PT for structured grids

## Overview
This method is an interactive volume rendering technique for large, regular (structured) volumetric data sets on GPUs [S1, unofficial]. It solves the performance bottleneck of general Projected Tetrahedra (PT) by eliminating redundant projection and visibility sorting computations through the exploitation of data regularity and orthographic projection [S1, unofficial]. Unlike general PT, which requires expensive cell sorting, this method achieves constant-time traversal order and reuses projection parameters for all voxels, dedicating over 60% of processing time to the rendering pipeline itself [S1, unofficial]. It consumes less memory than Hardware-Based Ray Casting (HARC) while achieving high rendering speeds [S1, unofficial].

## How it works
**Inputs:** A structured 3D volume grid (regular hexahedral cells) and a camera view (orthographic) [S1, unofficial].
**Outputs:** A 2D color image with alpha compositing [S1, unofficial].

**Data Structures:**
1.  **Basis Hexahedron Parameters:** Precomputed for a single reference hexahedron [S1, unofficial]. For each of its 5 constituent tetrahedra, store:
    *   `basis_projection_class`: Integer (0-3) derived from four cross-product tests [S1, unofficial].
    *   `basis_projected_vertices`: Screen coordinates of the 4 projected vertices [S1, unofficial].
    *   `basis_thick_vertex`: Screen coordinates of the "thick" vertex (the one with non-zero depth traversal) [S1, unofficial].
    *   `basis_intersection_params`: Parameters to compute front ($s_f$) and back ($s_b$) scalar values at the thick vertex [S1, unofficial].
    *   `basis_rendering_order`: Integer defining the back-to-front draw order of the 5 tetrahedra [S1, unofficial].
    *   `basis_thickness`: Precomputed ray segment length $l$ for the thick vertex [S1, unofficial].
2.  **Vertex Array:** A structure allocated on the CPU containing volume data [S1, unofficial]. Each entry corresponds to a grid vertex and includes:
    *   3D lattice indices $(i, j, k)$ [S1, unofficial].
    *   Original scalar value $s$ from the volume data [S1, unofficial].
    *   Packed normal vector: $x$-component stores `tetid` (0-4, which tetrahedron), $y$-component stores `vertid` (0-3, which vertex of the tetrahedron) [S1, unofficial].
3.  **Transfer Function:** A 1D texture with 256 positions mapping scalar values to RGBA [S1, unofficial].

**Steps:**

1.  **Preprocessing (CPU):** Subdivide each hexahedron in the volume into five tetrahedra. This set is termed a "volunit" [S1, unofficial].
2.  **Basis Projection (CPU):** Compute projection parameters for a single "basis hexahedron" once [S1, unofficial].
    *   Determine the projection class for each of the 5 basis tetrahedra using four cross-product tests [S1, unofficial].
    *   Compute the thick vertex coordinates, basis projected vertices coordinates, basis intersection parameters (for $s_f, s_b$), basis thickness, and basis rendering order for each tetrahedron [S1, unofficial].
    *   Store these values as global uniforms for the GPU [S1, unofficial].
3.  **Traversal Order (CPU):** Determine the traversal order for the whole volume in constant time [S1, unofficial]. Because the grid is regular and orthographic projection is used, the relative depth order of voxels is fixed and can be computed directly without sorting [S1, unofficial].
4.  **Vertex Array Allocation (CPU):** Allocate volume information into the Vertex Array structure [S1, unofficial]. Pack `tetid` and `vertid` into the vertex normal vector to shift computational load to the GPU [S1, unofficial].
5.  **Rendering (GPU):** Render each tetrahedron as a triangle fan [S1, unofficial].
    *   The basis hexahedron is iteratively displaced to the position of each volunit [S1, unofficial].
    *   The stored basis projected vertices are used to compose the tetrahedra triangles [S1, unofficial].
    *   Each triangle fan is rendered with the number of triangles relative to its basis projection class, following the basis rendering order [S1, unofficial].
    *   The first vertex of the fan (central node) is the basis thick vertex [S1, unofficial].
6.  **Vertex Shader (GPU):**
    *   Compute vertex coordinates on the fly based on 3 integer indices of the vertex in the lattice and the basis hexahedron information stored as global uniform variables [S1, unofficial].
    *   Decode `tetid` and `vertid` from the vertex normal [S1, unofficial].
    *   Compute scalar values ($s_f, s_b$) and thickness ($l$) for each vertex:
        *   For every vertex other than the thick vertex: $s_f = s_b = s$ (original scalar), $l = 0$ [S1, unofficial].
        *   For the thick vertex: Calculate $s_f$ and $s_b$ using the basis intersection parameters. Set $l$ to the basis thickness computed for that basis tetrahedron [S1, unofficial].
7.  **Fragment Shader (GPU):**
    *   Receive trilinearly interpolated vertex colors ($s_f, s_b, l$) for each triangle fragment [S1, unofficial].
    *   Use interpolated scalar values to lookup chromaticity and opacity values in the 1D transfer function texture (256 positions) [S1, unofficial].
    *   Compute opacity: $\alpha = 1 - e^{-\tau \cdot l}$, where $\tau$ is the extinction coefficient from the transfer function and $l$ is the interpolated thickness [S1, unofficial].
    *   Compose fragments in back-to-front order: $C_{fb} = \alpha \cdot C_{new} + (1 - \alpha) C_{fb}$, where $C_{fb}$ is the frame buffer color, and $C_{new}$ is the new fragment color [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Global state (simulating GPU uniforms and memory)
volume_data = [] # 3D array of scalars
transfer_function = [0.0] * 256 # 1D texture mapping scalar -> (R, G, B, tau)
frame_buffer = [] # 2D array of (R, G, B, alpha)
basis_params = {} # dict: tet_id -> {class, projected_verts, thick_vertex, thick_thickness, intersection_params, rendering_order, basis_offset_x, basis_offset_y}

def compute_screen_position(grid_i, grid_j, grid_k, vertid, bp):
    # Orthographic projection preserves relative positions.
    # Displaces the basis hexahedron to the current volunit's grid position.
    base_x, base_y = bp['projected_verts'][vertid]
    return (base_x + bp['basis_offset_x'] + grid_i, base_y + bp['basis_offset_y'] + grid_k)

def get_scalar_at(grid_i, grid_j, grid_k):
    return volume_data[grid_i][grid_j][grid_k]

def lookup_transfer_function(scalar):
    # Map scalar to 0-255 index
    idx = int(max(0, min(255, scalar * 255)))
    return transfer_function[idx]

def vertex_shader(grid_i, grid_j, grid_k, normal_x, normal_y):
    tetid = int(normal_x)
    vertid = int(normal_y)
    
    bp = basis_params[tetid]
    
    # Compute screen coordinates by displacing basis to current grid position
    screen_x, screen_y = compute_screen_position(grid_i, grid_j, grid_k, vertid, bp)
    
    # Identify thick vertex: in a triangle fan, the first vertex (index 0) is the central/thick vertex
    is_thick = (vertid == 0)
    
    if is_thick:
        # Thick vertex: compute sf, sb using basis intersection parameters
        # and set thickness to basis thickness
        sf_param, sb_param = bp['intersection_params']
        sf = sf_param
        sb = sb_param
        l = bp['thick_thickness']
    else:
        # Non-thick vertices: uniform scalar, zero thickness
        s = get_scalar_at(grid_i, grid_j, grid_k)
        sf = s
        sb = s
        l = 0.0
        
    return screen_x, screen_y, sf, sb, l

def fragment_shader(screen_x, screen_y, frag_sf, frag_sb, frag_l):
    # Trilinear interpolation of sf, sb, l happens automatically in rasterization
    # Compute average scalar for color lookup
    avg_scalar = (frag_sf + frag_sb) / 2.0
    
    # Lookup transfer function
    rgba = lookup_transfer_function(avg_scalar)
    C_new = (rgba[0], rgba[1], rgba[2])
    tau = rgba[3]
    
    # Compute opacity
    alpha = 1.0 - math.exp(-tau * frag_l)
    
    # Back-to-front compositing
    C_fb = frame_buffer[screen_x][screen_y]
    C_final = (
        alpha * C_new[0] + (1.0 - alpha) * C_fb[0],
        alpha * C_new[1] + (1.0 - alpha) * C_fb[1],
        alpha * C_new[2] + (1.0 - alpha) * C_fb[2],
        alpha + (1.0 - alpha) * C_fb[3]
    )
    frame_buffer[screen_x][screen_y] = C_final
    return C_final
```

**Edge Cases and Pitfalls:**
*   **Precision:** The method relies on orthographic projection to ensure all volunits are projected identically [S1, unofficial].
*   **Boundary Conditions:** The constant-time traversal order assumes a regular grid [S1, unofficial].
*   **Thick Vertex Identification:** Correctly identifying the "thick vertex" as the first vertex of the triangle fan is critical for computing non-zero thickness and correct scalar interpolation [S1, unofficial].

## Subtopics

### Topological Sort for Cell Projection
Implements a topological sort for visibility ordering. Choose when the data is not a regular grid and constant-time traversal is not possible. [Sorting and Visibility Ordering](21923-sorting-and-visibility-ordering.md)

### Cell Projection with Scan-line Conversion
Uses scan-line conversion for rasterization. Choose when fine-grained control over rasterization is needed or for specific hardware architectures. [Polygon-based scan conversion](21074-polygon-based-scan-conversion.md)

### Cell-Projection Rendering
General cell projection rendering techniques. Choose for a broader overview of the family. [Cell projection](26-cell-projection.md)

### 3D Cube Projection and Rasterization
Focuses on projecting and rasterizing 3D cubes directly. Choose when working with hexahedral grids without tetrahedral subdivision. [Projected Tetrahedra](877-projected-tetrahedra.md)

### Incoherent Projection
Handles incoherent data access patterns. Choose when data locality is poor. [Parallel Cell Projection](875-parallel-cell-projection.md)

## Operating characteristics
*   **Time Complexity:** Projection and sorting are $O(1)$ per voxel due to regularity and orthographic projection [S1, unofficial]. Rendering is dominated by the GPU pipeline [S1, unofficial].
*   **Memory Complexity:** Lower than HARC [S1, unofficial].
*   **Performance:** Achieves rendering speeds of over 5.0 M Tet/s on current graphics hardware [S1, unofficial]. More than 60% of processing time is dedicated to the rendering pipeline, indicating efficient CPU-GPU handoff [S1, unofficial].
*   **Strengths:** High performance for large structured datasets; low memory usage; simple visibility ordering [S1, unofficial].
*   **Limitations:** Restricted to regular (structured) grids; requires orthographic projection for optimal performance; preprocessing step required to split hexahedra into tetrahedra [S1, unofficial].
*   **When to use:** Interactive visualization of large medical or scientific datasets that are structured grids [S1, unofficial].
*   **When not to use:** Irregular/unstructured grids; perspective projection requirements where basis reuse is invalid; scenes requiring highly accurate transparency sorting that cannot be approximated by the grid order [S1, unofficial].

## Background
The method is an implementation of the Projected Tetrahedra (PT) algorithm proposed by Shirley and Tuchman (1990), adapted for GPUs and structured data [S1, unofficial]. It addresses the computational cost of visibility sorting in general PT algorithms, which was previously addressed by works such as Williams (1992), Stein et al. (1994), and Comba et al. (1999) [S1, unofficial]. The first GPU PT implementation, GATOR, was fast but redundant [S1, unofficial]. This method eliminates redundancy by computing projection parameters only once for a basis hexahedron [S1, unofficial]. It is used in medical and scientific visualization for interactive analysis of large 3D data sets, such as those ranging from $256^3$ to $512^3$ voxels [S1, unofficial].

## Sources
[S1] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2007/20825/, fetched 2026-10-29 (unofficial)
