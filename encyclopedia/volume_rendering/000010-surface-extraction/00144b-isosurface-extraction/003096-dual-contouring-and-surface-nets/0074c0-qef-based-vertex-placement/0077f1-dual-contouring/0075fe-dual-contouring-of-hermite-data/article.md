# Dual Contouring of Hermite Data

Also called: Ju et al. Dual Contouring

## Overview
Dual Contouring of Hermite Data is a surface extraction algorithm that reconstructs polygonal meshes from Hermite data (point-normal pairs) by placing a single vertex inside each grid cell containing an isosurface intersection, determined by minimizing a Quadratic Error Function (QEF) [S1][S2, unofficial]. It sets itself apart from its siblings, such as [Linear Edge Intersection for Dual Contouring](926-linear-edge-intersection-for-dual-contouring.md) and [Occupancy Dual Contouring](3665-occupancy-dual-contouring.md), by relying on exact gradient information to preserve sharp features without requiring explicit feature identification or special-case handling [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Exact Hermite data for each grid cell, defined as positions where grid edges intersect the surface and local normal directions at those positions [S1].
*   **Output:** A triangular mesh where vertices are placed inside cells and connectivity is established between vertices sharing intersected edges [S2, unofficial].

**Data Structures:**
*   **Hermite Data:** A list of point-normal pairs per cell [S1]. Each pair contains a 3D position vector $p_i \in \mathbb{R}^3$ and a 3D normal vector $n_i \in \mathbb{R}^3$ [G].
*   **QEF Matrix:** For each cell, a $3 \times 3$ symmetric matrix $A$ and a 3D vector $b$ are computed to represent the quadratic error function [G].

**Formulas:**
The goal is to find a vertex position $v$ that minimizes the distance to all planes defined by the Hermite data [G]. The plane equation for the $i$-th intersection is $n_i \cdot (x - p_i) = 0$ [G].
The Quadratic Error Function (QEF) is defined as:
$$ E(v) = \sum_i (n_i \cdot (v - p_i))^2 $$
This can be rewritten in matrix form:
$$ E(v) = \| Av - b \|^2 $$
where:
*   $A$ is a matrix where each row $i$ is the normal vector $n_i^T$ [G].
*   $b$ is a vector where each element $i$ is $n_i \cdot p_i$ [G].

**Steps:**
1.  **Identify Active Cells:** Iterate over all grid cells [S2, unofficial]. A cell is active if it exhibits a sign change along at least one edge [S2, unofficial].
2.  **Collect Hermite Data:** For each active cell, collect all point-normal pairs $(p_i, n_i)$ from the intersected edges [S1].
3.  **Construct QEF:** Build the matrix $A$ and vector $b$ from the collected Hermite data [G].
4.  **Solve for Vertex:** Position the vertex at the minimizer of the quadratic function [S2, unofficial].
5.  **Generate Connectivity:** For each edge that exhibits a sign change, generate a quad connecting the minimizing vertices of the four cubes containing that edge [S2, unofficial]. This connectivity scheme is analogous to SurfaceNets [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dual_contouring_hermite(grid, sign_changes):
    vertices = {}
    quads = []
    for cell in grid:
        if cell in sign_changes:
            hermite_data = []
            for edge in cell.edges:
                if edge in sign_changes:
                    p, n = extract_intersection_and_normal(edge)
                    hermite_data.append((p, n))
            A = [n for p, n in hermite_data]
            b = [dot(n, p) for p, n in hermite_data]
            v = solve_linear_system(transpose(A) @ A, transpose(A) @ b)
            vertices[cell] = v
    for edge in grid.edges:
        if edge in sign_changes:
            cells = edge.cubes
            v1, v2, v3, v4 = [vertices[c] for c in cells]
            quads.append([v1, v2, v3, v4])
    return vertices, quads
```
The algorithm iterates over cells and edges to place vertices and generate quads [S2, unofficial]. Standard linear algebra operations handle QEF construction and solving [G].

**Parameters:**
*   **Grid Resolution:** Determines the sampling density of Hermite data [G]. When SDF values are only known on a discrete set of locations, Hermite data can only be loosely approximated [S1].

**Edge Cases and Pitfalls:**
*   **Approximation Error:** If Hermite data is only loosely approximated from discrete Signed Distance Function (SDF) samples (e.g., via finite differences without bisection), the method loses its ability to reconstruct sharp features [S1].
*   **Singular QEF:** If all normals in a cell are parallel or the cell contains no intersections, the QEF minimization may be ill-posed, requiring a fallback strategy [G].
*   **Feature Identification:** Unlike some variants, this method does not explicitly test for sharp features; it relies on the accuracy of the input Hermite data to naturally preserve them [S2, unofficial].

## Subtopics

### [Dual Contouring of Signed Distance Data](14700-dual-contouring-of-signed-distance-data.md)
An algorithm to reconstruct explicit polygonal meshes from discretely sampled Signed Distance Function (SDF) data, designed to recover sharp features without requiring gradient information or data-driven priors. It builds on [Dual Contouring of Hermite Data](23395-dual-contouring-of-hermite-data.md) by solving a quadratic optimization problem to place vertices within grid cells, using SDF samples to constrain the geometry. Unlike Marching Cubes [Lorensen and Cline 1987], it achieves lower Chamfer and Edge Chamfer errors on high-resolution shapes with sharp gradient discontinuities.

### PoNQ (Point-based Neural Quadric)
A point-based surface representation augmented with QEF data [S1]. A network generates PoNQ data from the entire 3D SDF grid [S1]. Surface reconstruction uses Delaunay tetrahedralization of optimal QEF points and graph-cut for interior/exterior tagging [S1]. Requires significant training time and depends on training data [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Produces impressively accurate reconstructions with close-to-perfectly recovered sharp features when exact Hermite data is available [S1]. It is a hybrid of EMC (feature vertex rule) and SurfaceNets (connectivity) [S2, unofficial].
*   **Limitations:** Requires exact Hermite data (positions and normals). If this data is approximated from discrete SDF samples, sharp feature recovery degrades significantly [S1].
*   **When to Use:** When exact gradient information is available or can be accurately computed (e.g., via bisection and finite differences) and sharp feature preservation is critical [S1].
*   **When Not to Use:** Not given in the sources [G].

## Background
The method was proposed by Ju et al. in 2002 [S1][S2, unofficial]. It was inspired by and mathematically related to earlier work on dual contouring [S1]. Follow-up work improved stability and geometric properties, including contributions by Ju and Udeshi (2006), Schaefer et al. (2007), Schaefer and Warren (2002), and Trettner and Kobbelt (2020) [S1]. The method is part of a broader family of geometry processing algorithms that use Quadratic Error Functions (QEFs), a technique also used in mesh simplification [Garland and Heckbert 1998] [S1].

## Sources
[S1] Dual Contouring of Signed Distance Data, https://arxiv.org/pdf/2604.00157, fetched 2026-10-26
[S2] PDF Dual Contouring of Hermite Data - Rice University, https://www.cs.rice.edu/~jwarren/papers/dualcontour.pdf, fetched 2026-10-27 (unofficial)
