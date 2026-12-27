# Fragment Shader Isosurface Extraction with MRTs

Also called: Fragment Shader Isosurface Extraction, Fragment Shader Isosurface with MRTs

## Overview
This method extracts isosurfaces from unstructured grids by leveraging fragment shaders and Multiple Render Targets (MRTs) to compute vertex data directly on the GPU, allowing results to be reused with render-to-vertex-arrays functionality [S1, unofficial]. It solves the problem of inefficient post-processing by avoiding the transfer of intermediate position data to CPU memory, instead writing extracted vertices directly into GPU memory targets [S2, unofficial]. Unlike [Marching Cubes with Gaussian Deformation](3769-marching-cubes-with-gaussian-deformation.md) which operates on structured grids, this approach is designed for unstructured tetrahedral grids, and unlike [Rasterization-based Isosurface Extraction (Alpha-Test/Stencil)](8487-rasterization-based-isosurface-extraction-alpha-test-stencil.md), it utilizes programmable fragment shaders rather than legacy fixed-function pipeline states [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A tetrahedral mesh represented in a compact texture format following the framework in [66] (as cited in [S1, unofficial]), and marching tetrahedra lookup tables stored as textures [S2, unofficial].
*   **Output:** A set of vertices representing the isosurface, stored in four MRT targets, which are subsequently bound as vertex arrays for rendering [S3, unofficial].

**Data Structures:**
1.  **Mesh Information Texture:** Stores the tetrahedral mesh data [S1, unofficial]. The sources specify a "compact representation" to reduce memory footprint, based on the framework in [66], but do not provide the exact field layout, bit-packing, or size of this texture [S1, unofficial].
2.  **Marching Tetrahedra Table Texture:** Stores the lookup tables required for the marching tetrahedra algorithm [S2, unofficial]. The exact layout (e.g., number of entries, data type per entry) is not specified in the sources [S2, unofficial].

**Numbered Steps:**
1.  Configure the graphics pipeline to write to four distinct render targets [S1, unofficial].
2.  Draw a single quadrilateral for each tetrahedron in the mesh [S2, unofficial].
3.  Inside the fragment shader, each fragment extracts the isosurface for a given tetrahedron, producing up to four vertices [S3, unofficial].
4.  Write the produced vertices into four targets using the Multiple-Render-Targets (MRTs) feature [S1, unofficial].
5.  Bind the resulting targets as vertex arrays and render them to produce the final result [S2, unofficial].

**Formulas:**
*   Linear interpolation along an edge: $P = V_0 + t(V_1 - V_0)$, where $V_0$ and $V_1$ are vertex positions, and $t = \frac{I - S_0}{S_1 - S_0}$ is the normalized distance to the isovalue $I$ given scalar values $S_0$ and $S_1$ [G].
*   Case index calculation: $C = \sum_{i=0}^{3} (S_i \geq I) \cdot 2^i$, where $S_i$ is the scalar value at vertex $i$ [G].

**Parameters:**
*   **Isovalue:** The scalar threshold for surface extraction. Not given in the sources.
*   **MRT Targets:** The method writes extracted vertices into four render targets using the MRTs feature [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Memory Limitations:** The technique is limited by the amount of memory available in the graphics card [S1, unofficial].
*   **Transfer Speed:** Performance is limited by the speed of CPU-GPU memory transfers, particularly if intermediate data were to be copied to CPU memory, which this method aims to avoid [S2, unofficial].
*   **Self-Occlusion:** Isosurfaces often exhibit large amounts of self-occlusion [S3, unofficial]. Extracting the entire isosurface in a view-independent manner generates occluded elements that do not contribute to the final image [S1, unofficial].
*   **Precision:** Standard floating-point precision is assumed for edge intersection calculations [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lerp(v0, v1, t):
    """Linear interpolation between two vectors."""
    return [v0[i] + t * (v1[i] - v0[i]) for i in range(3)]

def edge_intersection(v0, v1, s0, s1, isovalue):
    """Compute intersection point of an edge with the isosurface."""
    if abs(s1 - s0) < 1e-6:
        return None
    t = (isovalue - s0) / (s1 - s0)
    return lerp(v0, v1, t)

def marching_tetrahedra(vertices, scalars, isovalue, table):
    """Compute intersection points for a single tetrahedron."""
    # Determine topology case index
    case = 0
    if scalars[0] >= isovalue: case |= 1
    if scalars[1] >= isovalue: case |= 2
    if scalars[2] >= isovalue: case |= 4
    if scalars[3] >= isovalue: case |= 8

    # Look up edges to connect from table
    # Note: Exact table layout and edge mapping are not specified in sources [S1, unofficial]
    edges = table[case]

    output_vertices = []
    edge_pairs = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
    
    for i in range(0, len(edges), 2):
        e1, e2 = edges[i], edges[i+1]
        v0, v1 = vertices[edge_pairs[e1][0]], vertices[edge_pairs[e1][1]]
        s0, s1 = scalars[edge_pairs[e1][0]], scalars[edge_pairs[e1][1]]
        v2, v3 = vertices[edge_pairs[e2][0]], vertices[edge_pairs[e2][1]]
        s2, s3 = scalars[edge_pairs[e2][0]], scalars[edge_pairs[e2][1]]
        
        p1 = edge_intersection(v0, v1, s0, s1, isovalue)
        p2 = edge_intersection(v2, v3, s2, s3, isovalue)
        
        if p1 is not None and p2 is not None:
            output_vertices.append(p1)
            output_vertices.append(p2)
            
    return output_vertices

def fragment_shader(tetrahedron_vertices, tetrahedron_scalars, isovalue, marching_table, mrt_targets):
    """Fragment shader entry point for MRT-based isosurface extraction."""
    # 1. Access scalar values at the tetrahedron's vertices from the mesh information texture
    scalars = tetrahedron_scalars

    # 2. Determine intersections with isosurface and compute topology
    intersection_points = marching_tetrahedra(tetrahedron_vertices, scalars, isovalue, marching_table)

    # 3. Write the produced vertices into four targets using the Multiple-Render-Targets (MRTs) feature
    for i, vertex in enumerate(intersection_points):
        if i < 4:
            mrt_targets[i].append(vertex)
            
    return mrt_targets
```

## Subtopics

### [Rasterization-based Isosurface Extraction (Alpha-Test/Stencil)](8487-rasterization-based-isosurface-extraction-alpha-test-stencil.md)
This method extracts isosurfaces from unstructured grids by leveraging fixed-function rasterization hardware, specifically the alpha-test and stencil buffer, without relying on programmable fragment shaders. It solves the problem of computing plane-tetrahedron intersections by encoding scalar values in the alpha channel and using bitwise operations to isolate intersection fragments. Unlike modern shader-based approaches, it relies on legacy graphics pipeline states, making it suitable for hardware lacking programmable shading capabilities.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** The method uses a compact representation for mesh information to reduce memory footprint [S2, unofficial]. However, it is limited by the amount of memory available in the graphics card [S3, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S2, unofficial].
*   **Strengths:** Allows results to be reused with render-to-vertex-arrays functionality, avoiding the inefficiency of copying position data to CPU memory for post-processing [S3, unofficial].
*   **Limitations:** Limited by the amount of memory available in the graphics card and the speed of CPU-GPU memory transfers [S1, unofficial].
*   **When to use:** When working with unstructured tetrahedral grids on GPU hardware with MRT support and programmable fragment shaders [S2, unofficial].
*   **When not to use:** When hardware lacks programmable shading capabilities (use [Rasterization-based Isosurface Extraction (Alpha-Test/Stencil)](8487-rasterization-based-isosurface-extraction-alpha-test-stencil.md) instead) or when memory bandwidth is a critical bottleneck [S3, unofficial].

## Background
This technique was proposed in [33] (as cited in [S1, unofficial]) as a solution to compute isosurfaces using fragment shaders. It builds on the framework outlined in [66] (as cited in [S2, unofficial]) for representing mesh information in textures, adapting it to a more compact representation.

## Sources
[S1] PDF A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S2] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S3] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
