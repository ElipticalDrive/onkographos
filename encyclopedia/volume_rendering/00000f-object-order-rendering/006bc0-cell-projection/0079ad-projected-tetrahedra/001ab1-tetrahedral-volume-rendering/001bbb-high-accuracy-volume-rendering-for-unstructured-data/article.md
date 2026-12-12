# High Accuracy Volume Rendering for Unstructured Data

Also called: Exact Volume Rendering for Unstructured Data, HIAC (High Accuracy Volume Rendering), HIAC System, HIAC volume rendering system, High Accuracy Volume Renderer for Unstructured Data, Williams et al

## Overview
High Accuracy Volume Rendering for Unstructured Data (HIAC) is a software-based volume rendering system designed for high-quality batch mode rendering of unstructured scientific data sets [S1, unofficial][S3]. It solves the problem of accurately visualizing complex meshes (tetrahedra, bricks, prisms, pyramids) by using cell projection and exact mathematical solutions for radiance integrals, avoiding approximations for efficiency [S2, unofficial]. It is distinguished from its siblings by its commitment to "very high accuracy" without compromising mathematical precision, handling arbitrary convex polyhedra and non-planar faces through subdivision, and supporting both hardware-assisted (OpenGL) and pure software rendering modes [S2, unofficial][S3].

## How it works
HIAC operates in three phases: preprocessing, visibility sort, and projection/rendering [S3].

### Inputs and Outputs
**Inputs:**
*   Unstructured mesh data containing cells of type tetrahedra, bricks, prisms, wedges, or pyramids [S1, unofficial][S2, unofficial].
*   Scalar field values associated with vertices or cells [S2, unofficial].
*   Opacity and color transfer functions mapping scalar values to density and color [S3].
*   Viewpoint parameters (camera position, orientation, projection type) [S3].

**Outputs:**
*   A 2D image with accurate color and opacity compositing [S2, unofficial][S3].

### Data Structures
*   **Internal Representation:** Stores the entire data set in core memory. Cells maintain pointers to their vertices, faces, and adjacency information (neighboring cells) [S3].
*   **Face Arrows:** Each shared face between two cells is marked with an arrow indicating which cell is "in front" relative to the viewer, establishing a partial ordering [S3].
*   **Winged-Edge Structure:** Used during projection of general cases to manage the partitioning of the cell's projection by its projected edges [S3].

### Steps

1.  **Preprocessing:**
    *   Read the entire data set from disk into core memory [S3].
    *   Construct the internal representation with vertex, face, and adjacency pointers [S3].
    *   Generate a partial ordering by marking shared faces with arrows indicating front/back relationships [S3].

2.  **Visibility Sort:**
    *   Sort cells from back to front using the partial ordering [S3].
    *   **Cycle Detection and Subdivision:** Test cells with non-planar faces for visibility ordering cycles (where a ray enters/exits a cell, passes through another, and re-enters) [S3]. If a cycle is detected, subdivide the cell into tetrahedra to eliminate the cycle [S3].
    *   Use the Scanning Exact MPVO (SXMPVO) algorithm or Meshed Polyhedron Visibility Ordering–Non-Convex (MPVONC) algorithm for sorting [S3].
    *   For parallel execution, distribute the sorting step among nodes using Kd-partitioning for load balancing [S1, unofficial].

3.  **Projection and Rendering:**
    *   Iterate through cells in back-to-front order [S3].
    *   **Flatten Cell:** Project each cell onto the view plane as a set of polygons [S3].
        *   **Simple Cases:** For cells topologically equivalent to tetrahedra or cube projections, generate predictable triangle fans [S3].
        *   **General Cases:** Partition the projection by adding projected edges to a winged-edge structure to create a set of non-triangular polygons [S3].
    *   **Rendering Mode Selection:**
        *   **Hardware (OpenGL):** Use texture mapping for opacity. Extend hardware-assisted compositing from tetrahedra to arbitrary convex polyhedra [S2, unofficial][S3].
        *   **Software:** Compute analytic integrals for full accuracy [S3].
    *   **Accumulation:**
        *   Calculate exact color and opacity for ray segments through each vertex of each polygon based on the transfer function and segment length [S3].
        *   For very small cells, use subpixel accumulation by splatting to avoid sampling error [S2, unofficial].

### Formulas
*   **Integrated Opacity:** If the transfer functions mapping scalar field values to opacity and color densities are linear, and the scalar field varies linearly along the ray segment, the integrated opacity is a quadratic function along the ray segment [S3].
    *   Let $\alpha(s)$ be the opacity density and $c(s)$ be the color density along ray parameter $s$.
    *   If $\alpha(s) = as + b$ and $c(s) = cs + d$, the integrated opacity $\bar{\alpha}$ over segment $[s_1, s_2]$ is derived from the integral of the transmittance. The sources state the result is quadratic but do not provide the explicit closed-form coefficients in the provided text [S3].

### Parameters
*   **Rendering Mode:** Hardware (OpenGL) or Software [S3].
*   **Sorting Algorithm:** MPVONC (faster) or SXMPVO (exact, slower) [S3].

### Edge Cases and Pitfalls
*   **Non-planar Faces:** Can cause visibility ordering cycles where the front/back relationship is indeterminate. These cells must be subdivided into tetrahedra [S3].
*   **Viewpoint Sensitivity:** Performance varies substantially with viewpoint changes in "zoo-mesh" mode (mixed cell types) due to non-planar faces affecting projection simplicity and cycle detection. Tetrahedron-only mode is less sensitive [S3].
*   **Small Cells:** Require subpixel splatting to prevent sampling errors [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hiac_render(mesh, transfer_function, viewpoint):
    # Phase 1: Preprocessing
    data = read_data_into_memory(mesh)
    internal_rep = build_internal_representation(data)
    faces = internal_rep.faces
    for face in faces:
        if face.is_shared():
            front_cell, back_cell = determine_front_back(face, viewpoint)
            face.arrow = front_cell

    # Phase 2: Visibility Sort
    cells = internal_rep.cells
    for cell in cells:
        if cell.has_non_planar_faces():
            if cell.creates_visibility_cycle(viewpoint):
                cell.subdivide_into_tetrahedra()
    sorted_cells = visibility_sort(cells, faces)

    # Phase 3: Projection and Rendering
    image = create_empty_image()
    use_hardware_mode = True  # User-specified

    for cell in sorted_cells:
        polygons = flatten_cell_to_polygons(cell, viewpoint)
        for poly in polygons:
            if use_hardware_mode:
                render_polygon_opengl(poly, transfer_function, image)
            else:
                render_polygon_software(poly, transfer_function, image)
    return image

def read_data_into_memory(mesh):
    return mesh  # Load entire dataset into core memory

def build_internal_representation(data):
    cells = []
    faces = []
    for cell in data.cells:
        cell.vertex_ptr = data.vertices[cell.vertex_indices]
        cell.adjacency = data.adjacency[cell.id]
        cells.append(cell)
        for face_idx in cell.face_indices:
            faces.append(data.faces[face_idx])
    return {"cells": cells, "faces": faces}

def determine_front_back(face, viewpoint):
    view_dir = normalize(viewpoint.position - face.centroid)
    if dot(face.normal, view_dir) > 0:
        return face.cells[0], face.cells[1]
    return face.cells[1], face.cells[0]

def visibility_sort(cells, faces):
    # Sorts cells back-to-front using partial ordering from face arrows
    # Implements MPVONC or SXMPVO algorithm
    return sort_back_to_front(cells, faces)

def create_empty_image():
    return {"pixels": [], "width": 512, "height": 512}

def flatten_cell_to_polygons(cell, viewpoint):
    if is_simple_projection(cell, viewpoint):
        return generate_triangle_fans(cell, viewpoint)
    projected_vertices = project_vertices(cell.vertices, viewpoint)
    projected_edges = project_edges(cell.edges, viewpoint)
    return partition_projection(projected_vertices, projected_edges)

def is_simple_projection(cell, viewpoint):
    # Checks topological equivalence to tetrahedron or cube projection
    return cell.type in (TETRAHEDRON, HEXAHEDRON) and is_convex(cell)

def generate_triangle_fans(cell, viewpoint):
    return [create_triangle_fan(cell, viewpoint) for _ in range(len(cell.faces))]

def project_vertices(vertices, viewpoint):
    return [viewpoint.project(v) for v in vertices]

def project_edges(edges, viewpoint):
    return [viewpoint.project_edge(e) for e in edges]

def partition_projection(vertices, edges):
    # Partitions projection by projected edges using winged-edge structure
    return build_winged_edge_partition(vertices, edges)

def render_polygon_opengl(poly, transfer_function, image):
    # Hardware-assisted rendering using texture mapping for opacity
    for vertex in poly.vertices:
        tex_coord = transfer_function.map_to_texture(vertex.scalar)
        image.draw_vertex(vertex.screen_coords, tex_coord)
    image.composite_polygon(poly)

def render_polygon_software(poly, transfer_function, image):
    # Software rendering using exact analytic integrals
    for ray_segment in poly.ray_segments:
        opacity_density = transfer_function.opacity(ray_segment.scalar_start, ray_segment.scalar_end)
        color_density = transfer_function.color(ray_segment.scalar_start, ray_segment.scalar_end)
        integrated_opacity = integrate_quadratic_opacity(opacity_density, ray_segment.length)
        integrated_color = integrate_quadratic_color(color_density, ray_segment.length)
        image.composite(ray_segment.screen_coords, integrated_color, integrated_opacity)

def integrate_quadratic_opacity(opacity_density, length):
    # Computes integrated opacity for linear opacity density over segment length
    return 1.0 - math.exp(-opacity_density * length)

def integrate_quadratic_color(color_density, length):
    # Computes integrated color for linear color density over segment length
    return color_density * length
```

## Operating characteristics
*   **Time Complexity:** The visibility sort is exact but can be slow (SXMPVO is slower than MPVONC) [S3]. Performance varies significantly with viewpoint in mixed-cell modes due to non-planar face handling [S3].
*   **Memory Complexity:** Requires loading the entire data set into core memory [S3].
*   **Measured Performance:** On an SGI Onyx with four processors, rendering a 512x512 viewport takes up to one minute or more [S1, unofficial]. Even with 128 processors on an SGI Onyx2, it takes over two seconds [S1, unofficial]. Interactive frame rates are not attainable for very large data sets [S3].
*   **Strengths:** Very high accuracy; handles arbitrary convex polyhedra and mixed cell types; exact mathematical solutions for radiance integrals; handles non-convex and disconnected meshes [S1, unofficial][S2, unofficial].
*   **Limitations:** Slow performance; not intended for interactive use; high memory usage; complex handling of non-planar faces [S1, unofficial][S2, unofficial][S3].
*   **When to use:** High-quality batch mode rendering of unstructured scientific data where accuracy is paramount [S1, unofficial][S2, unofficial].
*   **When not to use:** Interactive visualization or real-time applications [S1, unofficial][S3].

## Background
HIAC was developed by P.L. Williams, Nelson Max, and Clifford M. Stein, published in February 1998 [S2, unofficial]. It was designed as a benchmark system for comparison, with all mathematical operations described in detail [S1, unofficial]. Later, Bennett et al. parallelized the HIAC system using pthreads and MPI, distributing the sorting step among nodes [S3]. The system is used for displaying unstructured, scientific data sets for analysis, particularly finite element data [S2, unofficial][S3].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] Tetrahedral projection using vertex shaders - ResearchGate, https://www.researchgate.net/publication/221247894_Tetrahedral_projection_using_vertex_shaders, fetched 2026-10-28 (unofficial)
[S3] Parallelizing a High Accuracy Hardware-Assisted Volume Renderer for Meshes with Arbitrary Polyhedra, https://digital.library.unt.edu/ark:/67531/metadc1406332/?q=texture slicing volume rendering, fetched 2026-10-28
