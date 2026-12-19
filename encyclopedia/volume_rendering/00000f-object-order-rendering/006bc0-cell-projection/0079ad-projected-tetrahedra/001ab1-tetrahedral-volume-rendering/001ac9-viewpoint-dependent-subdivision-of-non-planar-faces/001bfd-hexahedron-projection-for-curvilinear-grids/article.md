# Hexahedron Projection for Curvilinear Grids
## Overview
Hexahedron Projection is a direct volume rendering method that classifies the 2D projections of hexahedral cells from curvilinear grids into specific topological cases, then renders them as pre-defined triangle fans or strips [S1, unofficial]. It solves the problem of rendering non-planar quadrilateral faces in curvilinear grids without the computational geometry complexity of general line-sweep subdivision [S1, unofficial]. Unlike its parent [Viewpoint-dependent subdivision of non-planar faces](835-viewpoint-dependent-subdivision-of-non-planar-faces.md), which subdivides problematic cells into tetrahedra, this method keeps the hexahedron intact whenever possible, offering a significant speedup by requiring fewer vertex and fragment operations [S1, unofficial].

## How it works
**Inputs:** A curvilinear grid hexahedron defined by 8 vertices $V_0 \dots V_7$ and their 3D coordinates; a camera projection matrix (perspective or orthogonal) [S1, unofficial].
**Outputs:** A sequence of triangle fan and triangle strip primitives ready for hardware rasterization [S1, unofficial].

**Data Structures:**
*   **Hexahedron:** Array of 8 vertices, each with $(x, y, z)$ coordinates [S1, unofficial].
*   **Projection Case:** Integer `count` (0, 1, 2, or 4) and a list of new intersection vertices $V_8, V_9, \dots$ [S1, unofficial].
*   **Primitive Indices:** List of vertex indices for fans/strips [S1, unofficial].

**Vertex Indexing Convention:**
The hexahedron vertices are numbered according to the standard cube topology [S1, unofficial]. The base face used for testing is defined by vertices $V_0, V_1, V_2, V_3$ [S1, unofficial]. The "other four" vertices are $V_4, V_5, V_6, V_7$ [S1, unofficial].

**Algorithm Steps:**

1.  **Bow-Tie and Degeneracy Check:**
    For each of the six quadrilateral faces of the hexahedron:
    *   Compute the line equations for the four projected edges [S1, unofficial].
    *   For each edge line, check the positions of the other two vertices of that face relative to the line [S1, unofficial].
    *   If any vertex lies on a different side of the line than the other, the face projection is a self-intersecting "bow-tie" [S1, unofficial].
    *   If a bow-tie is found, or if the cell is degenerate (vertices coincide), subdivide the hexahedron into five tetrahedra and render using Shirley-Tuchman triangle fans [S1, unofficial].

2.  **Containment Test (Count Calculation):**
    For non-degenerate, non-bow-tie cells:
    *   Select a reference face (initially $V_0, V_1, V_2, V_3$) [S1, unofficial].
    *   Compute line equations for the four projected edges of this face [S1, unofficial].
    *   Test the four non-face vertices ($V_4, V_5, V_6, V_7$) against these four line equations to determine if they lie inside the projected quadrilateral [S1, unofficial].
    *   Count the number of contained vertices [S1, unofficial]. This count can be 0, 1, 2, or 4 (a count of 3 implies a bow-tie, which is already handled) [S1, unofficial].

3.  **Vertex Permutation:**
    *   Permute vertex indices so that the face containing the projected vertices has indices $0, 1, 2, 3$ [S1, unofficial].
    *   Apply further rotation permutations to ensure:
        *   In the `count=1` case, the contained vertex is index $7$ [S1, unofficial].
        *   In the `count=2` case, the contained vertices are indices $6$ and $7$ [S1, unofficial].

4.  **Case-Specific Rendering:**
    Based on the `count`, generate triangle fans/strips using the following index lists [S1, unofficial]. New intersection vertices are denoted $V_8, V_9, \dots$ [S1, unofficial].

    **Case: Count = 1 (Standard)**
    *   Find $V_8$ at the intersection of edges $V_7V_4$ and $V_0V_1$ [S1, unofficial].
    *   Find $V_9$ at the intersection of edges $V_7V_6$ and $V_1V_2$ [S1, unofficial].
    *   Fan 1: `8, 1, 5, 4, 0, 3, 7, 1`
    *   Fan 2: `9, 7, 3, 2, 6, 5, 1, 7` [S1, unofficial]

    **Case: Count = 1 (Alternate A)**
    *   Condition: $V_8$ not found at $V_7V_4/V_0V_1$ [S1, unofficial].
    *   Find $V_8$ at intersection of $V_7V_4$ and $V_1V_2$ [S1, unofficial].
    *   Find $V_{10}$ at intersection of $V_7V_4$ and $V_1V_5$ [S1, unofficial].
    *   Fan 1: `9, 6, 2, 3, 7, 8, 10, 5, 6`
    *   Fan 2: `8, 7, 3, 0, 1`
    *   Fan 3: `10, 8, 1, 0, 4, 5` [S1, unofficial]

    **Case: Count = 1 (Alternate B)**
    *   Condition: $V_9$ not found at $V_7V_6/V_1V_5$ [S1, unofficial].
    *   Find $V_9$ at intersection of $V_7V_6$ and $V_0V_1$ [S1, unofficial].
    *   Find $V_{10}$ at intersection of $V_7V_6$ and $V_1V_5$ [S1, unofficial].
    *   Fan 1: `10, 5, 6, 2, 1, 9, 8, 4, 5`
    *   Fan 2: `9, 1, 2, 3, 7`
    *   Fan 3: `8, 9, 7, 3, 0, 4` [S1, unofficial]

    **Case: Count = 1 (Alternate C)**
    *   Condition: $V_{10}$ not found at $V_7V_4/V_1V_5$ (after Alternate A logic) [S1, unofficial].
    *   Find $V_{10}$ at intersection of $V_1V_2$ and $V_4V_0$ [S1, unofficial].
    *   Fan 1: `9, 2, 3, 7, 8, 4, 5, 6, 2`
    *   Fan 2: `10, 7, 3, 0, 1, 5, 4, 8, 7` [S1, unofficial]

    **Case: Count = 1 (Alternate D)**
    *   Condition: $V_{10}$ not found at $V_7V_6/V_1V_5$ (after Alternate B logic) [S1, unofficial].
    *   Find $V_{10}$ at intersection of $V_2V_6$ and $V_1V_5$ [S1, unofficial].
    *   Fan 1: `8, 4, 0, 3, 7, 9, 6, 5, 4`
    *   Fan 2: `10, 6, 9, 7, 3, 2, 1, 5, 6` [S1, unofficial]

    **Case: Count = 4**
    *   No extra vertices needed [S1, unofficial].
    *   Fan 1: `4, 0, 3, 7, 6, 5, 1, 0`
    *   Fan 2: `6, 7, 3, 2, 1, 5` [S1, unofficial]

    **Case: Count = 2**
    *   Find $V_8$ at intersection of $V_7V_4$ and $V_0V_1$ [S1, unofficial].
    *   Find $V_9$ at intersection of $V_6V_5$ and $V_0V_1$ [S1, unofficial].
    *   Fan: `7, 8, 0, 3, 2, 6, 9, 8` [S1, unofficial]
    *   Strip: The source text mentions a triangle strip is used but does not explicitly list the indices for this specific case in the provided excerpt, unlike the count=0 case [S1, unofficial].

    **Case: Count = 0**
    *   The projected vertices form a convex octagon [S1, unofficial].
    *   Permute indices counter-clockwise around the octagon [S1, unofficial].
    *   If vertex 0 connects to vertex 5 (the $i-3$ case), renumber by replacing index $i$ with $8-i$ [S1, unofficial].
    *   Find new vertices:
        *   $V_8$ at intersection of $V_0V_3$ and $V_1V_6$ [S1, unofficial].
        *   $V_9$ at intersection of $V_0V_3$ and $V_2V_5$ [S1, unofficial].
        *   $V_{10}$ at intersection of $V_4V_7$ and $V_2V_5$ [S1, unofficial].
        *   $V_{11}$ at intersection of $V_4V_7$ and $V_1V_6$ [S1, unofficial].
    *   Fan: `8, 0, 1, 2, 9, 10, 11, 7, 0` [S1, unofficial]
    *   Strip: `7, 6, 11, 5, 10, 4, 3, 9, 2` [S1, unofficial]

**Pitfalls:**
*   Floating point precision can cause inconsistent topological tests (e.g., point vs. line) [S1, unofficial]. The method avoids general line-sweep robustness issues by using pre-classified triangle fans for specific projection topologies [S1, unofficial].

## Subtopics

### [Projection-Based Ray Casting for Curvilinear Grids](1756-projection-based-ray-casting-for-curvilinear-grids.md)
A projection-based ray-casting algorithm for curvilinear grids (hexahedra) that finds the first face by scan-converting boundary faces, then projects all faces to find exit points. It is a very fast ray-casting technique exploiting the special topology of curvilinear grids.

### [Depthless Cell Face Projection](6692-depthless-cell-face-projection.md)
Depthless Cell Face Projection is a projection-based direct volume rendering method for curvilinear grids where each data value is mapped to color and opacity, and cell faces are drawn as Gouraud-shaded polygons without considering depth during compositing. It sets itself apart from its parent [Hexahedron Projection for Curvilinear Grids](1111-hexahedron-projection-for-curvilinear-grids.md) by avoiding complex topological classification into triangle fans or strips, opting instead for direct polygonal projection prioritized for speed. Unlike its sibling [Projection-Based Ray Casting for Curvilinear Grids](1756-projection-based-ray-casting-for-curvilinear-grids.md), it projects mesh geometry directly to the screen rather than casting rays through the volume.

## Operating characteristics
**Time Complexity:** Not given in the sources.
**Memory Complexity:** Not given in the sources.
**Measured Performance:** On an 800 MHz Pentium4 Xeon and nVidia 5900FXUltra, rendering 141,960 hexahedra (including 50,352 degenerate and 924 bow-tie) took 5.27 seconds total: 0.13s data read, 3.5s case classification, 1.51s rendering [S1, unofficial].
**Strengths:** Faster than subdividing into five tetrahedra because it requires fewer vertex and fragment operations [S1, unofficial].
**Limitations:** Not given in the sources.

## Background
Originated by Nelson Max at Lawrence Livermore National Laboratory [S1, unofficial]. The work was performed under the auspices of the U.S. Department of Energy [S1, unofficial]. It builds on previous work by Schussman and Max [4] and Wilhelms and Van Gelder [2], addressing the limitations of line-sweep methods which are difficult to implement robustly due to floating point precision issues [S1, unofficial].

## Sources
[S1] Hexahedron Projection for Curvilinear Grids (revision 1), https://www.osti.gov/biblio/862378, fetched 2026-10-26 (unofficial)
