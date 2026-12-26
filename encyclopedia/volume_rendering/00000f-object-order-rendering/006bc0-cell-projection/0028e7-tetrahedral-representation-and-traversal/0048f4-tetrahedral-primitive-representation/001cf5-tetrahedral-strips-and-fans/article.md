# Tetrahedral Strips and Fans

Also called: Bandwidth reduction for tetrahedral meshes, Rendering Pattern and Stripification, Tetrahedral Fans, Tetrahedral Fans and Tetrahedral Strips, Tetrahedral Strips, Tetrahedral primitives

## Overview
Tetrahedral Strips and Fans are graphics primitives designed to address the bandwidth bottleneck between main memory and the graphics processor when rendering unstructured tetrahedral meshes [S2, unofficial]. They enable performance improvements in rendering tetrahedral meshes similar to how triangle strips and fans improve triangle mesh rendering [S1, unofficial][S2, unofficial]. Unlike triangle strips, which can be statically computed, tetrahedral decomposition is view-dependent, preventing the use of static strips or display lists when changing viewpoints [S2, unofficial]. These primitives allow a software sorting pass to be unnecessary by moving computations for order-independent transparency and volume scan conversion to graphics hardware [S1, unofficial].

## How it works
**Inputs:** A tetrahedral mesh representing unstructured volume data [S2, unofficial].
**Outputs:** A sequence of drawing commands (strips/fans) transmitted to the GPU [S2, unofficial].

**Data Structures:**
The method groups tetrahedra into sequences [S2, unofficial].
1.  **Tetrahedral Fan:** A sequence of tetrahedra sharing a common edge [S2, unofficial].
2.  **Tetrahedral Strip:** A sequence of tetrahedra connected by shared faces, where not all necessarily share one common edge [S2, unofficial].
    *   **Sequential Strip:** A strip where the new vertex always replaces the least-recently-used (LRU) vertex of the previous tetrahedron [S2, unofficial].
    *   **Generalized Strip:** A strip with no constraints on the direction of the next tetrahedron; vertices may be replaced in any order [S2, unofficial].

**Vertex Transmission Protocol:**
The primitives define specific orders for transmitting vertices to define tetrahedra [S2, unofficial]. The convention follows the pattern that the first two vertices form a shared edge (for fans) or the base of the first tetrahedron [S2, unofficial].

1.  **Tetrahedral Fan:**
    *   Transmit vertices $v_1, v_2$: These form the shared edge [S2, unofficial].
    *   Transmit vertices $v_3, v_4$: These complete the first tetrahedron ($v_1, v_2, v_3, v_4$) [S2, unofficial].
    *   For each subsequent vertex $k$ (where $k \ge 5$): Transmit vertex $v_k$. This defines a new tetrahedron consisting of vertices $v_1, v_2, v_{k-1}, v_k$ [S2, unofficial].
    *   *Note:* The fan does not include the entire neighborhood of any one vertex [S2, unofficial].

2.  **Sequential Tetrahedral Strip:**
    *   Transmit the four vertices of the first tetrahedron ($v_1, v_2, v_3, v_4$) [S2, unofficial].
    *   For each subsequent vertex $k$ (where $k \ge 5$): Transmit vertex $v_k$. This defines a new tetrahedron consisting of vertices $v_{k-3}, v_{k-2}, v_{k-1}, v_k$ [S2, unofficial].
    *   *Note:* This replaces the first vertex of the previous tetrahedron with the new vertex [S2, unofficial].

3.  **Generalized Tetrahedral Strip:**
    *   Transmit the four vertices of the first tetrahedron ($v_1, v_2, v_3, v_4$) [S2, unofficial].
    *   For each subsequent tetrahedron:
        *   Transmit a flag indicating which of the four previous vertices should be replaced by the following vertex. The flag requires 2 bits per vertex [S2, unofficial].
        *   Transmit the new vertex $v_{new}$.
        *   The new tetrahedron is formed by replacing the specified vertex slot with $v_{new}$ [S2, unofficial].

**Algorithm for Strip Generation (Greedy Baseline):**
To generate strips, the mesh is traversed to find sequences of adjacent tetrahedra [S2, unofficial].
1.  Identify unvisited tetrahedra.
2.  Select a starting tetrahedron.
3.  Find a neighbor tetrahedron sharing a face [S2, unofficial].
4.  Determine the vertex replacement order (edge chain analysis) to maintain connectivity [S1, unofficial].
5.  Add the neighbor to the current strip.
6.  Repeat until no valid neighbors remain or a strip length limit is reached [G].
7.  Mark tetrahedra as visited.
8.  Repeat from step 1 for remaining unvisited tetrahedra [S1, unofficial].

**Pseudocode (API Usage):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Define explicit API replacements for the tetrahedral primitives
def begin_tet_fan():
    """Starts a tetrahedral fan primitive."""
    pass  # [G] Maps to glBegin(GL_TET_FAN_EXT)

def end_tet_fan():
    """Ends a tetrahedral fan primitive."""
    pass  # [G] Maps to glEnd()

def begin_sequential_tet_strip():
    """Starts a sequential tetrahedral strip primitive."""
    pass  # [G] Maps to glBegin(GL_SEQUENTIAL_TET_STRIP_EXT)

def end_sequential_tet_strip():
    """Ends a sequential tetrahedral strip primitive."""
    pass  # [G] Maps to glEnd()

def begin_generalized_tet_strip():
    """Starts a generalized tetrahedral strip primitive."""
    pass  # [G] Maps to glBegin(GL_GENERAL_TET_STRIP_EXT)

def end_generalized_tet_strip():
    """Ends a generalized tetrahedral strip primitive."""
    pass  # [G] Maps to glEnd()

def transmit_vertex(v):
    """Transmits a vertex to the current primitive's vertex buffer."""
    pass  # [G] Maps to glVertex()

def replace_vertex_slot(slot_index):
    """
    Specifies which of the four previous vertex slots (1-4) 
    should be replaced by the next transmitted vertex.
    """
    pass  # [G] Maps to glReplaceVertexEXT(REPLACE_VERTEX_EXT_N)

# Example: Rendering a Tetrahedral Fan
def render_tetrahedral_fan(vertices):
    """
    vertices: List of vertex objects [v1, v2, v3, ...]
    v1, v2: Shared edge
    v3, v4: Complete first tetrahedron (v1, v2, v3, v4)
    vk (k>=5): Defines tetrahedron (v1, v2, v(k-1), vk)
    """
    begin_tet_fan()
    for v in vertices:
        transmit_vertex(v)
    end_tet_fan()

# Example: Rendering a Sequential Tetrahedral Strip
def render_sequential_tet_strip(vertices):
    """
    vertices: List of vertex objects [v1, v2, v3, ...]
    v1..v4: First tetrahedron
    vk (k>=5): Replaces the first vertex of the previous tetrahedron.
               Tet k-1: (v(k-4), v(k-3), v(k-2), v(k-1))
               Tet k:   (v(k-3), v(k-2), v(k-1), vk)
    """
    begin_sequential_tet_strip()
    for v in vertices:
        transmit_vertex(v)
    end_sequential_tet_strip()

# Example: Rendering a Generalized Tetrahedral Strip
def render_generalized_tet_strip(vertices, replacement_flags):
    """
    vertices: List of vertex objects [v1, v2, v3, ...]
    replacement_flags: List of integers [1, 2, 3, 4] indicating which slot
                       (1-based index of the previous tetrahedron's vertices)
                       is replaced by the current vertex.
    """
    begin_generalized_tet_strip()
    # First 4 vertices define the base tetrahedron
    for i in range(4):
        transmit_vertex(vertices[i])
    
    # Subsequent vertices replace a specific slot
    for i in range(4, len(vertices)):
        replace_vertex_slot(replacement_flags[i - 4])
        transmit_vertex(vertices[i])
    end_generalized_tet_strip()
```

**Edge Cases and Pitfalls:**
*   **View Dependency:** Static strips cannot be used because tetrahedral decomposition is view-dependent. Strips must be regenerated or reordered when the viewpoint changes [S2, unofficial].
*   **Bandwidth Overhead:** Generalized strips incur an added expense of transmitting 2 bits for the replacement flag per vertex [S2, unofficial].
*   **Precision:** A drawback is that since it is based on Shirley and Tuchman’s projected tetrahedra algorithm, it suffers some of the inaccuracies that algorithm may produce [S2, unofficial].

## Subtopics

### [Greedy Strip Generation Algorithm](2626-greedy-strip-generation-algorithm.md)
The Greedy Strip Generation Algorithm converts a tetrahedral mesh into a sequence of tetrahedral strips and fans to optimize data transmission to graphics hardware. It addresses the bandwidth bottleneck between main memory and the GPU by reducing the number of vertices required to render each tetrahedron. Unlike triangle strips, tetrahedral strips require computing a correctly-ordered list of vertex replacements from the tetrahedra in the strip, often involving edge chain analysis. The baseline algorithm is distinguished by its simplicity: it selects the first available unvisited neighbor without complex heuristics, serving as the foundational reference for more advanced variants.

## Operating characteristics
**Time and Memory Complexity:**
*   The generation of strips requires a software sorting pass or adjacency analysis, which is generally $O(N)$ where $N$ is the number of tetrahedra, depending on the heuristic used [S1, unofficial][S2, unofficial].
*   Rendering complexity is proportional to the number of strips and the number of vertices transmitted [S2, unofficial].

**Measured Performance:**
*   The primitives achieve transmission rates approaching 1.2 vertices per tetrahedron [S2, unofficial].
*   Rendering tetrahedra requires 50-60% more bandwidth than rendering individual triangles even with fans [S2, unofficial].
*   The combined effect of the architecture and new primitives results in a 72 to 85 times increase in performance over triangle graphics hardware approaches [S1, unofficial].
*   Strip generation methods vary in efficiency:
    *   Method 2 achieves the best results with mean strip lengths of 29 tetrahedra per strip and median lengths over 10 tetrahedra per strip on the 'phoenix' dataset (tmean 29.4, tmed 10, tstd 46.4, tmax 347, vpert 1.10) and 'langley' dataset (tmean 49.0, tmed 13, tstd 86.8, tmax 865, vpert 1.06) [S2, unofficial].
    *   Method 4 follows with a mean of 15.4 tetrahedra per strip [S2, unofficial].
    *   Method 1 follows with a mean of 11.4 tetrahedra per strip [S2, unofficial].
    *   Method 3 is last with a mean of 10.9 tetrahedra per strip [S2, unofficial].
    *   New techniques for generating tetrahedral strips achieve, on average, strip lengths of 17 on representative datasets [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Reduces bandwidth significantly; makes software sorting unnecessary; allows interactive rendering of volumetric tetrahedral meshes [S1, unofficial]. Tetrahedral stripping is inherently more efficient than triangle stripping, with gains greater than expected [S2, unofficial].
*   **Limitations:** Requires hardware support for the specific primitives or middleware to manage vertex arrays; view-dependent decomposition prevents static caching; generalized strips have higher transmission overhead due to flags [S2, unofficial].

**When to Use:**
*   Use when rendering unstructured tetrahedral meshes on hardware that supports these primitives or when optimizing bandwidth for software-based vertex array updates [S2, unofficial].
*   Use when interactive frame rates are required for large volumetric datasets [S1, unofficial].

## Background
Tetrahedral Strips and Fans were introduced to address the bandwidth bottleneck between main memory and the graphics processor in the context of interactive tetrahedral volume rendering [S1, unofficial][S2, unofficial]. The method builds on the shared principles of [Cell projection](26-cell-projection.md) and [Tetrahedral Primitive Representation](12385-tetrahedral-primitive-representation.md) [G]. It was proposed as part of an architecture for interactive tetrahedral volume rendering, aiming to provide the same advantages for volume data that triangle-processing hardware provides for surfaces [S1, unofficial][S2, unofficial]. The work is associated with the development of the R-buffer hardware architecture and extensions to the OpenGL API [S2, unofficial].

## Sources
[S1] (PDF) Image-space visibility ordering for cell projection volume ..., https://www.researchgate.net/publication/8193687_Image-space_visibility_ordering_for_cell_projection_volume_rendering_of_unstructured_data, fetched 2026-10-29 (unofficial)
[S2] (PDF) An Architecture For Interactive Tetrahedral Volume ..., https://www.researchgate.net/publication/221257851_An_Architecture_For_Interactive_Tetrahedral_Volume_Rendering, fetched 2026-11-01 (unofficial)
[S3] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
