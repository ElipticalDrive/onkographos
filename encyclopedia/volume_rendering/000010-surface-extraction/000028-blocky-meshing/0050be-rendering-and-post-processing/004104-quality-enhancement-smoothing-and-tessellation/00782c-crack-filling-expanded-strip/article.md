# Crack Filling: Expanded Strip

Also called: Expanded Strip

## Overview
It eliminates visible seams at boundaries between mesh regions of differing voxel resolutions by intentionally expanding the crack and filling it with a greater number of triangles to maintain finite width and smooth normals [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A blocky mesh containing a crack (a gap or T-junction) between a high-resolution cell face and a low-resolution cell face [S1, unofficial].
*   **Output:** A modified mesh where the crack is filled with a dense strip of triangles that blend smoothly with the adjacent surfaces [S1, unofficial].

**Data Structures**
The implementation operates on the existing mesh vertex and index buffers [G]. No new complex data structures are required beyond standard triangle lists [G]. The key modification is the generation of new vertex positions and indices for the filling strip [G].

**Steps**
1.  **Identify the Crack Boundary:** Locate the vertices on the high-resolution cell face that border the crack and the corresponding vertices on the low-resolution cell face [G].
2.  **Expand the Crack:** Instead of connecting the high-resolution vertices directly to the low-resolution vertices, the algorithm expands the area of the fill beyond the exact geometric gap [S1, unofficial].
3.  **Generate Filling Triangles:** Create a strip of triangles to fill the expanded area, using a greater number of triangles than the exact patch method [S1, unofficial].
4.  **Smooth Normals:** Compute or interpolate normals across the new triangles to enable smoother shading and texturing [S1, unofficial].

**Pitfalls**
*   **Complexity:** Using a greater number of triangles increases the geometric complexity of the mesh compared to simpler patching methods [S1, unofficial].
*   **Satisfaction:** The source notes that even sophisticated methods discussed in that section were found unsatisfactory for all cases, with only a robust solution presented in Chapter 4 of the dissertation [S1, unofficial].

## Subtopics

### Crack Patching
Generates new polygons to fill two-dimensional holes formed on the shared face between cells triangulated at different voxel resolutions [S1, unofficial]. It directly fills the geometric hole [S1, unofficial]. However, it introduces polygons with harshly contrasting surface normals, making it unsuitable for complex shading and shadow rendering [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** The method increases the triangle count compared to exact patching due to the "greater number of triangles" used for the fill [S1, unofficial].
*   **Strengths:** Enables smoother shading and texturing by maintaining finite width and smooth normals [S1, unofficial].
*   **Limitations:** More complex than simple patching; the sources note that while it alleviates shading problems, it is part of a broader discussion where even sophisticated methods were found unsatisfactory for all cases, with only a robust solution presented in a later chapter of the source [S1, unofficial].
*   **When to use:** When smooth shading and texturing are critical and the visual artifact of cracks is unacceptable [S1, unofficial].
*   **When not to use:** When computational resources are extremely limited and simple lighting is sufficient, or when the specific robust solution described in the source's Chapter 4 is available and preferred [S1, unofficial].

## Background
The method is described in the context of voxel-based terrain rendering for real-time virtual simulations [S1, unofficial]. It is presented as an improvement over earlier techniques like the exact patch method and simple patching, which suffered from shading discontinuities [S1, unofficial]. The source discusses various approaches, including attaching “skirts” and “flanges,” noting that while skirts suffer from the same shading problems as simple patches, flanges alleviate them slightly by extending outward [S1, unofficial]. However, the source ultimately suggests that none of the methods discussed in that section are fully satisfactory, pointing to a more robust solution in Chapter 4 of the dissertation [S1, unofficial].

## Sources
[S1] Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
