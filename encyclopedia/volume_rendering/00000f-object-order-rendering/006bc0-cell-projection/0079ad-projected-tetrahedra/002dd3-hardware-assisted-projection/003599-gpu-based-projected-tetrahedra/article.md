# GPU-based Projected Tetrahedra

Also called: Tetrahedral Projection using Vertex Shaders, Two-Shader PT, Vertex Shader PT

## Overview
GPU-based Projected Tetrahedra is a method for interactive volume rendering of unstructured scalar data that offloads the classification and decomposition of tetrahedral cells to the graphics processing unit (GPU) using programmable vertex shaders [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial]. It solves the bottleneck of CPU-based sorting and projection by performing volume scan conversion directly on the GPU, allowing for the visualization of large unstructured datasets at interactive frame rates [S1, unofficial][S4, unofficial]. Unlike its sibling [Hardware-Assisted Projected Tetrahedra](1729-hardware-assisted-projected-tetrahedra.md), which may rely on more complex fixed-function or hybrid approaches, this method explicitly uses vertex shaders to implement a finite automata-like classification logic within a fixed-topology basis graph [S2, unofficial][S3, unofficial].

## How it works
The method projects 3D tetrahedral cells into 2D screen space, decomposes them into rasterizable triangles, and composites them using hardware blending in back-to-front order, building on the shared principles of [Hardware-Assisted Projection](5625-hardware-assisted-projection.md) [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial].

### Inputs and Outputs
*   **Inputs:** A set of tetrahedral cells defined by their four 3D vertices and associated scalar values (thickness/density). The model data is stored in texture memory [S1, unofficial].
*   **Outputs:** A composited 2D image in the framebuffer, where each pixel contains the accumulated color and opacity of the tetrahedra intersecting that pixel [S2, unofficial][S3, unofficial][S4, unofficial].

### Data Structures
*   **Basis Graph:** A fixed topology used for all tetrahedra, consisting of four vertices of the cell plus one additional "phantom" vertex [S2, unofficial][S3, unofficial][S4, unofficial].
*   **Triangle Fan:** The geometric primitive sent to the GPU, comprising the four cell vertices and the phantom vertex [S2, unofficial][S3, unofficial][S4, unofficial].
*   **Lookup Table:** A 1D texture or buffer mapping cell thickness (scalar value) to color and opacity values [S2, unofficial][S3, unofficial][S4, unofficial].

### Numbered Steps
1.  **Preparation:** Store the tetrahedral model data in GPU texture memory [S1, unofficial]. No pre-processing of the data or additional data structures are required [S1, unofficial].
2.  **Primitive Submission:** For each tetrahedron, send the four vertices and an invalid phantom vertex to the GPU as a triangle fan [S2, unofficial][S3, unofficial][S4, unofficial].
3.  **Vertex Shader Classification:** A vertex program performs a series of geometric tests on the incoming vertices to determine the classification of the cell relative to the viewpoint [S2, unofficial][S3, unofficial][S4, unofficial].
4.  **Basis Graph Mapping:** Based on the classification results, map the original vertices to the fixed basis graph topology [S2, unofficial][S3, unofficial][S4, unofficial].
5.  **Phantom Vertex Calculation:** Calculate the position and attributes of the phantom vertex. The thickness of the cell at the phantom vertex is determined by linearly interpolating the scalar values of the four vertices [S2, unofficial][S3, unofficial][S4, unofficial].
6.  **Attribute Assignment:** Assign color and opacity to the phantom vertex by querying the lookup table using the calculated thickness [S2, unofficial][S3, unofficial][S4, unofficial].
7.  **Rasterization and Compositing:** Rasterize the modified faces (triangles) and composite them into the framebuffer using hardware blending [S2, unofficial][S3, unofficial][S4, unofficial].

### Pseudocode
The following pseudocode illustrates the vertex shader logic for a single tetrahedron. It assumes standard vector operations and a lookup function `LookupColorAndOpacity(thickness)`.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vertex_shader(tetrahedron_vertices, scalar_values, view_matrix, projection_matrix):
    """
    Processes a single tetrahedron defined by 4 vertices and their scalar values.
    Returns the transformed vertices for the basis graph triangle fan.
    """
    # Step 1: Perform geometric tests to classify the cell
    # This involves checking the winding order and depth of vertices relative to the view
    classification = perform_geometric_tests(tetrahedron_vertices, view_matrix)
    
    # Step 2: Map vertices to the basis graph
    # The basis graph has 5 vertices: v0, v1, v2, v3 (cell vertices) and v4 (phantom)
    basis_graph_vertices = [None] * 5
    
    # Copy original vertices to their positions in the basis graph
    for i in range(4):
        basis_graph_vertices[i] = tetrahedron_vertices[i]
        
    # Step 3: Calculate the phantom vertex (v4)
    # The phantom vertex position is typically derived from the geometry
    # to ensure correct projection and rasterization of the decomposed faces.
    # In many implementations, the phantom vertex is placed at the centroid
    # or a specific projection point to facilitate the triangle fan decomposition.
    # [G] Specific placement depends on the exact decomposition scheme (e.g., 
    # Shirley-Tuchman), but generally it is a function of the 4 vertices.
    phantom_position = calculate_phantom_position(tetrahedron_vertices)
    
    # Step 4: Determine thickness at the phantom vertex
    # Linearly interpolate the scalar values of the four vertices
    scalar_v4 = linear_interpolate_scalars(tetrahedron_vertices, scalar_values, phantom_position)
    
    # Step 5: Assign color and opacity to the phantom vertex
    color_v4, opacity_v4 = LookupColorAndOpacity(scalar_v4)
    
    # Step 6: Transform all basis graph vertices to clip space
    transformed_vertices = []
    for i in range(4):
        transformed_vertices.append(transform_vertex(tetrahedron_vertices[i], view_matrix, projection_matrix))
        
    # Transform phantom vertex and attach its attributes
    transformed_phantom = transform_vertex(phantom_position, view_matrix, projection_matrix)
    # [G] In GLSL/HLSL, these attributes would be passed via varying variables
    # to the fragment shader. Here we represent the final output structure.
    final_output = {
        "vertices": transformed_vertices + [transformed_phantom],
        "phantom_attributes": {"color": color_v4, "opacity": opacity_v4, "scalar": scalar_v4}
    }
    
    return final_output

def perform_geometric_tests(vertices, view_matrix):
    """
    Determines the classification of the tetrahedron based on its position
    relative to the camera. Returns a classification flag.
    """
    # [G] This function implements the logic described in Wylie et al.
    # It typically checks if the tetrahedron is front-facing, back-facing,
    # or if vertices are behind the camera.
    # The exact geometric tests are complex and depend on the specific
    # decomposition algorithm.
    return "CLASSIFIED"

def linear_interpolate_scalars(vertices, scalars, target_point):
    """
    Linearly interpolates the scalar values of the 4 vertices to find
    the scalar value at the target point (phantom vertex).
    """
    # [G] Barycentric coordinates or similar interpolation method
    # is used to find the scalar value at the phantom vertex.
    # This assumes the scalar field is linear within the tetrahedron.
    return interpolate(scalars, vertices, target_point)

def LookupColorAndOpacity(thickness):
    """
    Queries the transfer function (lookup table) to get color and opacity
    for a given scalar thickness value.
    """
    # [G] Standard transfer function lookup
    return color, opacity
```

### Parameters
*   **Transfer Function:** Maps scalar thickness to color and opacity. Typically defined as a 1D texture or lookup table [S2, unofficial][S3, unofficial][S4, unofficial].
*   **Basis Graph Topology:** Fixed for all tetrahedra, ensuring consistent processing [S2, unofficial][S3, unofficial][S4, unofficial].

### Edge Cases and Pitfalls
*   **Topology Constraints:** Current GPUs cannot change the topology of graphics primitives dynamically. Therefore, the most general topology (the basis graph with the phantom vertex) must always be sent, even if the tetrahedron is degenerate or fully back-facing [S2, unofficial][S3, unofficial][S4, unofficial].
*   **Data Persistence:** No data can be saved across vertex primitives. Each primitive must be sent with all relevant data structures, as the GPU does not retain state between different tetrahedra [S2, unofficial][S3, unofficial][S4, unofficial].
*   **Precision:** Linear interpolation of scalar values assumes a linear density field within the tetrahedron, which may introduce artifacts if the transfer function is highly non-linear [S2, unofficial][S3, unofficial][S4, unofficial].

## Subtopics

### [Cell Projection with 3D/2D Textures](1996-cell-projection-with-3d-2d-textures.md)
This method extends GPU-based Projected Tetrahedra by pre-computing volume rendering integrals into texture maps, enabling hardware-accelerated compositing of semi-transparent triangles. It supports arbitrary transfer functions via pre-integration using 3D textures, or approximates integral dependencies linearly using 2D textures to reduce memory usage. The 2D texture approximation is limited to linear transfer functions to avoid artifacts.

### [Hardware Caching for Projected Tetrahedra](2693-hardware-caching-for-projected-tetrahedra.md)
Hardware Caching for Projected Tetrahedra reduces redundant computations during tetrahedral volume rendering by storing geometric attributes and transformation matrices in buffers. It addresses the performance cost of recalculating edge lengths, face areas, and inverse tetrahedron matrices for every cell in a strip or under view changes.

### [On-the-fly Shell Geometry Construction](13927-on-the-fly-shell-geometry-construction.md)
On-the-fly shell geometry construction is a method for generating shell geometry (tetrahedrons or prisms) dynamically on the GPU during runtime, enabling shell mapping techniques to be applied to animated surfaces rather than requiring static, offline CPU preprocessing. It differs from traditional shell mapping by eliminating data-dependent preprocessing steps; instead, it uses a deterministic, data-independent rule based on vertex indices to ensure consistency between adjacent prisms, allowing for full parallelization in compute shaders.

### [Sorted Rasterization of Projected Tetrahedra](23441-sorted-rasterization-of-projected-tetrahedra.md)
Projected Tetrahedra with CUDA is an interactive volume rendering method for scalar data on unstructured tetrahedral grids that offloads the computationally intensive projection and sorting stages to the GPU using CUDA, while retaining OpenGL/GLSL for rasterization and compositing. It solves the bottleneck of CPU-based tetrahedron classification and sorting, enabling the visualization of tens of millions of cells at interactive frame rates. Unlike its sibling [On-the-fly Shell Geometry Construction](13927-on-the-fly-shell-geometry-construction.md), which constructs explicit shell geometry, this method projects tetrahedra directly into screen-space triangles. It differs from Sorted Rasterization of Projected Tetrahedra by using a dedicated CUDA kernel for sorting via the Thrust library rather than relying solely on GPU rasterization order or CPU sorting.

## Operating characteristics
*   **Performance:** Capable of rendering over 2.0 million tetrahedra per second (Tet/s) on contemporary graphics hardware [S1, unofficial].
*   **Memory Footprint:** Occupies a substantially smaller memory footprint compared to ray-casting approaches [S1, unofficial].
*   **Scalability:** Allows interactive viewing of large unstructured datasets on a desktop personal computer [S1, unofficial].
*   **Strengths:** No pre-processing of data is required; no additional data structures are needed; leverages commodity graphics hardware for interactive rates [S1, unofficial].
*   **Limitations:** Requires sending the full basis graph topology for every tetrahedron, which can be bandwidth-intensive; relies on linear interpolation for scalar values at the phantom vertex, which may not capture complex density variations accurately [S2, unofficial][S3, unofficial][S4, unofficial].

## Background
GPU-based Projected Tetrahedra was introduced by Wylie et al. in 2002 as an extension of the Projected Tetrahedra (PT) algorithm [S2, unofficial][S3, unofficial][S4, unofficial]. It was designed to leverage the programmable vertex shaders available on commodity graphics cards to perform volume scan conversion within the GPU [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial]. The method builds on the foundational PT algorithm by Shirley and Tuchman, adapting it for real-time rendering on GPUs [S2, unofficial][S3, unofficial][S4, unofficial]. It is competitive with recent ray-casting approaches in terms of speed while offering better memory efficiency [S1, unofficial].

## Sources
[S1] Volume and Isosurface Rendering with GPU‐Accelerated Cell Projection, https://www.researchgate.net/publication/227523087_Volume_and_Isosurface_Rendering_with_GPU-Accelerated_Cell_Projection, fetched 2026-10-27 (unofficial)
[S2] PDF A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S3] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S4] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
[S5] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S6] Hardware-Accelerated Simulated Radiography, https://digital.library.unt.edu/ark:/67531/metadc876978/?q=front-to-back compositing, fetched 2026-10-29 (unofficial)
