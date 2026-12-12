# Twelve-Triangle Decomposition

Also called: Hexahedral Decomposition (Williams), Williams Decomposition

## Overview
Twelve-Triangle Decomposition renders data on hexahedral grids by decomposing each hexahedral cell into twelve triangles and using barycentric coordinates for data interpolation [S1]. It builds on [Alternating Tetrahedral Decomposition](3183-alternating-tetrahedral-decomposition.md) by projecting seeded vertices into a structured grid and decomposing the resulting hexahedral cells [S1]. It serves as an alternative to tetrahedral decomposition (such as Garrity’s five-tetrahedron split) within software ray casting for irregular grids [S1].

## How it works
**Inputs:** A hexahedral cell defined by eight vertices and associated data values, and a ray [S1].
**Outputs:** Interpolated data value at the ray’s intersection point within the cell [S1].
**Data Structures:** The hexahedral cell is represented as a set of 12 triangular facets [S1]. Each triangle is defined by three vertex indices and the corresponding data values [S1].
**Steps:**
1. Decompose the hexahedral cell into 12 triangles [S1].
2. For each triangle, compute the intersection of the ray with the triangle plane [S1].
3. Verify if the intersection point lies within the triangle boundaries using barycentric coordinates [S1].
4. If the point is inside, compute the barycentric coordinates $(\alpha, \beta, \gamma)$ of the intersection point relative to the triangle's vertices [S1].
5. Interpolate the data value $V$ at the intersection point using the vertex data values $V_i$ and barycentric weights:
   $$ V = \alpha V_1 + \beta V_2 + \gamma V_3 $$
   where $V_1, V_2, V_3$ are the data values at the three vertices of the triangle [S1].
**Parameters:** Not given in the sources. [S1]
**Edge Cases:** Not given in the sources. [S1]

## Subtopics

### Hexahedral Cell Intersection via Triangular Facets
This variant computes ray path lengths through a 3D mesh domain by decomposing hexahedral cells into triangular facets [S2, unofficial]. It differs from the interpolation-focused Williams decomposition by explicitly returning intersection segments for traversal [S2, unofficial].
*   **Definition:** Decomposes each hexahedral cell into 24 triangular facets (six faces per cell with four facets per face) to compute ray path lengths [S2, unofficial].
*   **Steps:**
    1. Loop over all cells in the domain [S2, unofficial].
    2. Decompose each cell into 24 triangular facets [S2, unofficial].
    3. Check each triangular facet for intersection with the ray [S2, unofficial].
    4. After processing all facets of a cell, order the ray/cell intersection set by distance along the ray [S2, unofficial].
    5. Compute intersection path lengths from the ordered intersection set [S2, unofficial].
*   **Layout:** Returns a set of linked lists, one list per input ray, where each list contains all intersection segments between the ray and the mesh domain [S2, unofficial].

## Operating characteristics
Not given in the sources. [S1][S2, unofficial]

## Background
The method was introduced by Williams et al. in the context of software ray casting for irregular grids [S1]. It was one of the first approaches considered for rendering tetrahedral/hexahedral meshes in software, alongside Garrity’s five-tetrahedron decomposition [S1]. The approach is cited in the context of early interactive volume rendering techniques [S1].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] Ray tracing through a hexahedral mesh in HADES, https://digital.library.unt.edu/ark:/67531/metadc1413331/?q=segment tracing, fetched 2026-10-29 (unofficial)
