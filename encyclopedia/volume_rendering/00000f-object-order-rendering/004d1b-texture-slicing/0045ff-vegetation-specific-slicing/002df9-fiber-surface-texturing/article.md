# Fiber Surface Texturing
## Overview
Fiber Surface Texturing is a method for applying texture parameters to fiber surfaces defined on Fiber Surface Control Polygon (FSCP) segments to control fiber visibility and coloration [S1]. It solves the problem of uniformly texturing complex surfaces by mapping local segment parameters to a global $[0,1]$ range for texture lookup [S1]. It sets itself apart from standard parametric texturing by explicitly parameterizing each FSCP segment separately before scaling vertices to a unified texture domain [S1].
## How it works
**Inputs:** A Fiber Surface Control Polygon (FSCP) defined by edge segments, specifically vertices $u$ and $v$ for each segment [S1]. A texture map containing the texturing data [S1].
**Outputs:** Textured fiber surface geometry [S1].

**Data Structures:**
*   **Texture Map:** A 1D or 2D texture where pixel values determine fiber presence [S1]. Black values indicate a fiber to be drawn, and white values indicate no fiber [S1].

**Steps:**
1.  **Parameter Assignment:** For each segment of the FSCP, assign the starting vertex $u$ a parameter $t=0$ and the ending vertex $v$ a parameter $t=1$ [S1].
2.  **Vertex Mapping:** Map the vertex parameters to a global range of $[0,1]$ for texture lookup, consistent with general texture-based surface enhancement methods [S1].
3.  **Texture Lookup:** Sample the texture map using the mapped global parameter [S1]. If the texture stores a dotted line, the sampled value determines whether the fiber is rendered (black) or omitted (white) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def texture_fiber_surface(fscp_segments, texture_map):
    """
    Textures a fiber surface defined by FSCP segments.
    
    Args:
        fscp_segments: List of segments, each containing start vertex u and end vertex v.
        texture_map: A function or array mapping [0,1] to color/alpha.
    
    Returns:
        List of vertices with texture parameters and draw flags.
    """
    textured_vertices = []
    
    for segment in fscp_segments:
        u, v = segment.u, segment.v
        
        # Step 1: Assign parameters based on position on FSCP edge
        t_u, t_v = 0.0, 1.0
        
        # Step 2: Map to global range [0, 1]
        # The source states vertices are mapped to the global range [0,1]
        global_t_u, global_t_v = t_u, t_v
        
        # Step 3: Sample texture map
        # Black values (0.0) indicate fiber, white values (1.0) indicate no fiber
        val_u = texture_map(global_t_u)
        val_v = texture_map(global_t_v)
        
        # Threshold for black vs white is assumed binary [G]
        draw_u = val_u < 0.5
        draw_v = val_v < 0.5
        
        textured_vertices.append({'vertex': u, 't': global_t_u, 'draw': draw_u})
        textured_vertices.append({'vertex': v, 't': global_t_v, 'draw': draw_v})
        
    return textured_vertices
```

**Parameters:**
*   Texture resolution: Not given in the sources.
*   Threshold for black/white: Not given in the sources (assumed binary or thresholded) [G].

**Edge Cases and Pitfalls:**
*   **Sharp Bends:** Regions where the original fiber surface algorithm is inaccurate are precisely at sharp bends in the polygon [S1].
*   **Topological Insight:** The development of fibers across the surface indicates that topological analysis of the fibers is likely to provide further insight [S1].
## Subtopics

### [KRS Texturing](10157-krs-texturing.md)
KRS Texturing is a shading technique for Kernel-Reflection Sequences (KRS) that applies procedural or triplanar textures to kernel solids to eliminate observable repetitiveness. It sets itself apart from standard parametric texturing by handling complex or reflective kernels where simple $u,v$ parametrization is not feasible. Choose it when rendering kernel-based vegetation where uniform coordinate assignment causes visible tiling or symmetry artifacts. See [KRS Texturing](10157-krs-texturing.md).

## Operating characteristics
*   **Strengths:** Simultaneously shows how fibers change across the surface and maps regions to domain values; indicates potential for topological analysis [S1].
*   **Limitations:** Inaccurate at sharp bends in the polygon [S1].
*   **Performance:** Not given in the sources.
*   **Complexity:** Not given in the sources.
## Background
The method is described in the context of Fast and Exact Fiber Surfaces for Tetrahedral Meshes [S1]. The broader context of volumetric texturing for fur and hair originated with Kajiya and Kay, and was later extended by Neyret for foliage, grass, and hair [S2, book].
## Sources
[S1] Fast and Exact Fiber Surfaces for Tetrahedral Meshes, https://hal.science/hal-01206120v2, fetched 2026-10-26
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
