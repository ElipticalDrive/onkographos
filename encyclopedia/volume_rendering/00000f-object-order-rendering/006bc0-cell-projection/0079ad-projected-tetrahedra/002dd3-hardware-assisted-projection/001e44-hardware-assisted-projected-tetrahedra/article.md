# Hardware-Assisted Projected Tetrahedra

Also called: CellFast algorithm, Hardware CellFast

## Overview
Hardware-Assisted Projected Tetrahedra (HAPT) is a flexible and highly efficient volume rendering method grounded on the original Projected Tetrahedra (PT) algorithm [S1, S2, S3, unofficial]. It solves the visibility ordering and rasterization bottlenecks of software-based PT by performing the entire rendering pipeline—projection, decomposition, and ray integration—on the GPU in a single pass [S1, S2, unofficial]. Unlike its sibling [GPU-based Projected Tetrahedra](7484-gpu-based-projected-tetrahedra.md) which may rely on different decomposition strategies, HAPT explicitly streams tetrahedra as point primitives to leverage the geometry shader for triangle generation, and unlike [Hardware-Assisted Polyhedron Projection](1453-hardware-assisted-polyhedron-projection.md) which handles general polyhedra, HAPT is specialized for tetrahedral meshes [S2, S3, unofficial]. It builds on [Hardware-Assisted Projection](5625-hardware-assisted-projection.md) by using hardware rasterization to accelerate the volume ray integral evaluation [S2, unofficial].

## How it works
HAPT operates in two main phases: visibility sorting and GPU rendering [S2, S3, unofficial]. The rendering phase is a single-pass pipeline utilizing Vertex, Geometry, and Fragment shaders [S1, S2, unofficial].

### Inputs and Outputs
*   **Input:** An unstructured tetrahedral mesh where each cell has four vertices in 3D space and associated scalar values [S1, S2, unofficial].
*   **Output:** A 2D image with color and opacity values per pixel [S1, S2, unofficial].

### Data Structures
Tetrahedra are streamed as point primitives to avoid GPU memory limits [S1, S2, unofficial]. Each primitive carries:
1.  **Position:** The position of one vertex ($v_0$) [S2, S3, unofficial].
2.  **Texture Coordinates:** The positions of the other three vertices ($v_1, v_2, v_3$) [S2, S3, unofficial].
3.  **Scalar Value:** The scalar value of $v_0$ passed as the $w$ coordinate of the vertex [S2, S3, unofficial].

### Numbered Steps
1.  **Sorting:** Tetrahedra are sorted back-to-front relative to the viewpoint using CPU or GPU methods [S2, S3, unofficial]. Methods include centroid sorting (approximate, fast), MPVONC (exact, CPU), CUDA bitonic sort (GPU, requires power-of-two arrays), and CUDA quicksort (GPU) [S2, S3, unofficial]. Centroid sorting covers only 1/3 of pixels in worst-case inversions but introduces low visual error (~1 RGB unit) [S1, S2, unofficial]. MPVONC requires auxiliary adjacency lists and face normals, increasing CPU memory by ~4x [S2, S3, unofficial].
2.  **Streaming:** Sorted tetrahedra are sent to the GPU as point primitives. If the volume exceeds Vertex Buffer Object (VBO) capacity, data is read back to the CPU and streamed in chunks [S1, S2, unofficial].
3.  **Vertex Shader (VS):** Receives point primitives and passes attributes to the geometry shader [S2, unofficial].
4.  **Geometry Shader (GS):** Decomposes the point primitive into triangles [S2, S3, unofficial]. Classification uses PTINT's strategy: four cross products and a table lookup determine the projection case (1-4) [S2, S3, unofficial]. Vertices are classified as thick or thin [S2, S3, unofficial]. Thick vertices are entry points with maximum traversal length $l$; their scalar values are interpolated and $l$ is computed if not an edge length [S2, S3, unofficial]. Thin vertices are the remaining projected vertices with $s_f = s_b$ (original scalar) and $l = 0$ [S2, S3, unofficial]. For iso-surface rendering, normals are extracted in the GS as flat face normals [S2, unofficial].
5.  **Rasterization:** Hardware rasterizes the triangles, interpolating $s_f$, $s_b$, and $l$ per fragment [S2, S3, unofficial].
6.  **Fragment Shader (FS):** Evaluates the volume ray integral per fragment using partial pre-integration [S2, S3, unofficial]. A pre-computed table is accessed using indices derived from $l$ and the front/back colors (extracted from $s_f/s_b$ via the transfer function) [S2, S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def geometry_shader(point_primitive):
    v0 = point_primitive.position
    v1, v2, v3 = point_primitive.tex_coords
    s0 = point_primitive.scalar_w
    s1, s2, s3 = point_primitive.scalars  # [G] Standard vertex attribute fetch
    scalars = [s0, s1, s2, s3]
    vertices = [v0, v1, v2, v3]

    # Classification: 4 cross products and a table lookup (PTINT strategy)
    case = classify_projection(vertices)

    triangles = []
    if case == 1:
        # [Comment] Ray-plane intersection to find one point in the interior of the back/front face
        p_new = ray_plane_intersection(v0, v1, v2, v3)
        triangles.append([v0, v1, p_new])
        triangles.append([v1, p_new, v2])
        triangles.append([p_new, v2, v0])
    elif case == 2:
        # [Comment] Two line-line intersections for front and back facing edges
        p_front = line_line_intersection(v0, v1, v2, v3, 'front')
        p_back = line_line_intersection(v0, v1, v2, v3, 'back')
        triangles.append([v0, v1, p_front])
        triangles.append([p_front, v1, p_back])
        triangles.append([p_front, p_back, v0])
    elif case == 3:
        # [Comment] One line-line intersection for front/back facing edge
        p_edge = line_line_intersection(v0, v1, v2, v3, 'edge')
        triangles.append([v0, v1, p_edge])
        triangles.append([v1, p_edge, v2])
    elif case == 4:
        # Degenerate: two faces perpendicular to viewpoint, no new vertices
        triangles.append([v0, v1, v2])
        triangles.append([v0, v2, v3])

    output_vertices = []
    for tri in triangles:
        for vertex in tri:
            if is_thick_vertex(vertex, case):
                # Interpolate scalar and compute l if not an edge length
                sf = sb = interpolate_scalar(vertex, vertices, scalars)
                l = compute_traversal_length(vertex, case)
            else:
                # Thin vertex: original scalar, l=0
                sf = sb = get_original_scalar(vertex, vertices, scalars)
                l = 0.0
            # Store sf, sb, l as RGB colors
            output_vertices.append((vertex, sf, sb, l))
    return output_vertices

def fragment_shader(interpolated_sf, interpolated_sb, interpolated_l):
    # Partial pre-integration
    color_f = apply_transfer_function(interpolated_sf)
    color_b = apply_transfer_function(interpolated_sb)
    idx1 = compute_index(interpolated_l)
    idx2 = compute_index(color_f, color_b)
    return pre_integration_table[idx1][idx2]

# Helper functions (standard geometric operations not detailed in sources)
def classify_projection(vertices):
    # [Comment] PTINT strategy: 4 cross products and a table lookup
    pass
def ray_plane_intersection(v0, v1, v2, v3):
    # [Comment] Standard ray-plane intersection math
    pass
def line_line_intersection(v0, v1, v2, v3, side):
    # [Comment] Standard line-line intersection math
    pass
def is_thick_vertex(vertex, case):
    # [Comment] Check if vertex is the entry point with max traversal distance l
    pass
def interpolate_scalar(vertex, vertices, scalars):
    # [Comment] Bilinear/linear interpolation based on vertex position
    pass
def compute_traversal_length(vertex, case):
    # [Comment] Euclidean distance computation, sqrt via lookup table
    pass
def get_original_scalar(vertex, vertices, scalars):
    # [Comment] Return scalar value corresponding to vertex index
    pass
def apply_transfer_function(scalar):
    # [G] Standard transfer function mapping scalar to RGBA
    pass
def compute_index(value):
    # [G] Standard quantization/mapping to table indices
    pass
```

### Parameters and Edge Cases
*   **Sorting Metric:** Centroid sorting is approximate, covering only 1/3 of pixels correctly in worst-case inversions, but is significantly faster than exact sorting [S1, S2, unofficial].
*   **Precision:** The thick vertex scalar value may require interpolation if it is not one of the original vertices [S2, unofficial].
*   **Degenerate Cases:** MPVONC may fail in some degenerated cases, though it works for most meshes [S2, unofficial]. Class 4 in HAPT is a degenerate case with two faces perpendicular to the viewpoint, requiring no new vertices [S4, unofficial].
*   **Time-Varying Data:** Empty tetrahedra (all vertices mapped to zero opacity) can be discarded in the Vertex Shader using an early discard test, but this requires large empty regions to be profitable due to texture fetch overhead [S2, unofficial].

## Subtopics

### [Tetrahedral Projection with Partial Pre-integration](1861-tetrahedral-projection-with-partial-pre-integration.md)
Tetrahedral Projection with Partial Pre-integration (PTINT) is a hybrid volume and isosurface rendering method that projects tetrahedra onto the screen and computes fragment colors using pre-integrated optical depth tables. It solves the performance bottleneck of explicit isosurface extraction by computing isosurfaces per fragment within the rendering pipeline, avoiding the case-handling complexity of marching tetrahedra. Unlike full pre-integration, PTINT uses a transfer-function-independent $\psi$ table, allowing interactive transfer function editing without expensive table recomputation. It builds on [Hardware-Assisted Projected Tetrahedra](1729-hardware-assisted-projected-tetrahedra.md) by leveraging GPU rasterization for cell projection.

## Operating characteristics
*   **Time Complexity:** Visibility ordering is the main disadvantage for cell-projection algorithms [S3, unofficial]. Centroid sorting is $O(N \log N)$ but approximate [G]. Exact sorting (MPVONC) is more expensive [S2, S3, unofficial]. Rendering is $O(N)$ per frame after sorting, as each tetrahedron is processed independently [S1, S2, unofficial].
*   **Memory Complexity:** Low GPU memory consumption [S1, S2, unofficial]. Tetrahedra are streamed via VBOs, avoiding the need to store the entire volume in GPU memory [S1, unofficial]. This allows rendering of volumes with several million tetrahedra [S2, unofficial]. CPU memory for MPVONC increases by ~4x the volume size [S2, unofficial].
*   **Performance:** Achieves over 6 M Tet/s for unstructured datasets using CUDA-based visibility ordering [S1, S2, unofficial].
    *   *Blunt Fin (187K Tet):* 19.2 FPS (DVR), 25.5 FPS (ISO) [S3, unofficial].
    *   *Oxygen Post (513K Tet):* 8.1 FPS (DVR) [S1, S3, unofficial].
    *   *Turbulent Jet (1M Tet/frame):* 17.5 FPS [S1, S3, unofficial].
    *   *SPX2 (828K Tet):* 7.4 FPS (DVR), 8.2 FPS (ISO) [S3, unofficial].
*   **Strengths:** Single-pass GPU rendering, low GPU memory usage, support for direct and indirect (iso-surface) rendering, support for time-varying data [S1, S2, unofficial].
*   **Limitations:** Visibility ordering is still required (unlike ray casting). Centroid sorting introduces small errors (avg ~1 RGB unit, max 1-5% depending on dataset) [S2, S3, unofficial]. Partial pre-integration is slower than simple averaging but provides better quality [S2, unofficial].

## Background
HAPT was introduced by A. Maximo, R. Marroquim, and R. Farias in 2010, published in the Journal of Computer Graphics Techniques [S3, unofficial]. It is an adaptation of the PTINT method, designed to exploit programmable graphics hardware by moving the entire algorithm to the GPU, thereby reducing execution time compared to PTINT's two-pass approach [S1, S2, unofficial]. It builds on the original Projected Tetrahedra (PT) algorithm [ST90] and addresses the visibility ordering problem using fast sorting algorithms like CUDA Quicksort [S3, unofficial].

## Sources
[S1] (PDF) Hardware-Assisted Projected Tetrahedra - ResearchGate, https://www.researchgate.net/publication/220507188_Hardware-Assisted_Projected_Tetrahedra, fetched 2026-10-29 (unofficial)
[S2] PDF Hardware-Assisted Projected Tetrahedra, https://w3.impa.br/~andmax/papers/cgf2010.pdf, fetched 2026-10-28 (unofficial)
[S3] (PDF) Hardware-Assisted Projected Tetrahedra - Academia.edu, https://www.academia.edu/16536671/Hardware_Assisted_Projected_Tetrahedra, fetched 2026-10-28 (unofficial)
[S4] (PDF) An Architecture For Interactive Tetrahedral Volume ..., https://www.researchgate.net/publication/221257851_An_Architecture_For_Interactive_Tetrahedral_Volume_Rendering, fetched 2026-11-01 (unofficial)
