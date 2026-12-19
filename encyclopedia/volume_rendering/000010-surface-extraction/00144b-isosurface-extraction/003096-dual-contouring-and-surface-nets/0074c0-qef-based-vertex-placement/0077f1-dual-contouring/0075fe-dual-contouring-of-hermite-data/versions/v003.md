# Dual Contouring of Hermite Data

Also called: Ju et al. Dual Contouring

## Overview
Dual Contouring of Hermite Data is a surface extraction algorithm that reconstructs polygonal meshes from Hermite data (point-normal pairs) by optimizing vertex placement within each grid cell using a Quadratic Error Function (QEF) [S1][S2, unofficial]. It sets itself apart from siblings like [Surface Nets](921-surface-nets.md) by determining vertex positions via optimization rather than direct placement, and relies on pre-computed Hermite constraints rather than on-the-fly intersection testing [G]. It builds on [Dual Contouring and Surface Nets](6319-dual-contouring-and-surface-nets.md) by using QEF minimization for position and SurfaceNets-style connectivity for topology [S2, unofficial].

## How it works
**Inputs:** A regular grid where each cell is classified as intersecting the isosurface [G]. For each intersecting cell, the input is the set of Hermite data: for every grid edge intersecting the surface, the exact intersection point $p_i$ and the local surface normal $n_i$ at that point [S1].
**Outputs:** A mesh consisting of vertices placed inside cells, with connectivity determined by SurfaceNets-style rules connecting vertices across shared grid edges [S2, unofficial].
**Data Structures:**
*   `Grid`: 3D array of cell states (intersecting/non-intersecting) [G].
*   `HermiteData`: For each intersecting cell $C$, a list of constraints. Each constraint $i$ consists of:
    *   $p_i \in \mathbb{R}^3$: Intersection point on a grid edge.
    *   $n_i \in \mathbb{R}^3$: Normal vector at $p_i$ [S1].
**Algorithm Steps:**
1.  **Identify Intersecting Cells:** Iterate over all grid cells [G]. A cell intersects the isosurface if its vertices have mixed signs [G].
2.  **Collect Hermite Constraints:** For each intersecting cell $C$, identify all grid edges that cross the isosurface [G]. For each such edge, retrieve the intersection point $p_i$ and normal $n_i$ [S1].
3.  **Construct QEF:** For cell $C$, define the Quadratic Error Function $E(v)$ for a candidate vertex position $v \in \mathbb{R}^3$:
    $$ E(v) = \sum_{i \in \text{constraints}(C)} ((v - p_i) \cdot n_i)^2 $$
    [G] This can be written in matrix form as $E(v) = v^T A v + b^T v + c$, where:
    *   $A = \sum_{i} n_i n_i^T$ (a $3 \times 3$ symmetric matrix) [G].
    *   $b = -2 \sum_{i} (n_i \cdot p_i) n_i$ [G].
    *   $c = \sum_{i} (p_i \cdot n_i)^2$ (constant, irrelevant for minimization) [G].
4.  **Minimize QEF:** Solve for $v$ that minimizes $E(v)$ [G]. This yields the linear system:
    $$ A v = -\frac{1}{2} b = \sum_{i} (n_i \cdot p_i) n_i $$
    [G] Solve using a standard linear algebra solver [G].
5.  **Place Vertex:** Set the vertex for cell $C$ to the minimizer $v$ [S2, unofficial].
6.  **Connect Vertices (SurfaceNets Connectivity):** For each grid edge that intersects the isosurface, generate a quad connecting the minimizing vertices of the four cubes containing that edge [S2, unofficial].
**Parameters:**
*   Grid resolution: Not given in the sources [G].
*   Threshold: Not given in the sources [G].
**Edge Cases and Pitfalls:**
*   **Singular QEF:** If all intersection normals in a cell are collinear, $A$ is rank-deficient [G]. Use least-squares pseudo-inverse [G].
*   **Approximate Hermite Data:** If Hermite data is only loosely approximated from discrete SDF samples, the method loses its ability to reconstruct sharp features [S1].
*   **Feature Identification:** The method avoids explicit feature identification by positioning all vertices at the QEF minimizer, though it can generate contours containing sharp vertices and edges [S2, unofficial].

## Subtopics

### [Dual Contouring of Signed Distance Data](14700-dual-contouring-of-signed-distance-data.md)
Dual Contouring of Signed Distance Data (DCSDD) is an algorithm for reconstructing explicit polygonal meshes from discretely sampled Signed Distance Function (SDF) data, specifically designed to recover sharp features. It builds on [Dual Contouring and Surface Nets](6319-dual-contouring-and-surface-nets.md) by solving a quadratic optimization problem to determine optimal vertex placement within each grid cell, relying solely on discrete SDF samples without requiring gradient information or arbitrary function access. Unlike [Dual Contouring](778-dual-contouring.md) which typically requires Hermite data (positions and normals) as input, DCSDD derives the necessary constraints directly from the SDF values, setting a new state of the art for medium and high-resolution SDF reconstruction.

### PoNQ (Point-based Neural Quadric)
PoNQ is a point-based surface representation augmented with QEF data [S1]. A network generates PoNQ data from the entire 3D SDF grid [S1]. Surface reconstruction uses Delaunay tetrahedralization of optimal QEF points and graph-cut for interior/exterior tagging [S1]. It requires significant training time and depends on training data [S1].

## Operating characteristics
*   **Time Complexity:** [G] $O(N)$ where $N$ is the number of grid cells, assuming constant-time QEF solution (3x3 linear system).
*   **Memory Complexity:** [G] $O(N)$ to store grid state and Hermite data.
*   **Strengths:** Produces high-quality meshes with sharp features if Hermite data is accurate. Topologically robust via SurfaceNets connectivity [S2, unofficial].
*   **Limitations:** Highly sensitive to the accuracy of Hermite data. Inaccurate normals or intersection points lead to poor reconstruction, especially near sharp features [S1]. Requires exact Hermite data as input, which may be expensive to compute from raw SDFs [S1].
*   **When to use:** When exact Hermite data is available or can be accurately computed, and sharp feature preservation is critical [S1].
*   **When not to use:** When only discrete SDF samples are available without gradient access, or when Hermite data is only loosely approximated, as the method loses its ability to reconstruct sharp features [S1].

## Background
The method was proposed by Ju et al. in 2002 [S1][S2, unofficial]. Follow-up work by Ju and Udeshi (2006), Schaefer et al. (2007), Schaefer and Warren (2002), and Trettner and Kobbelt (2020) improved its stability and geometric properties [S1]. It is part of the broader family of geometry processing algorithms using Quadratic Error Functions, similar to mesh simplification [Garland and Heckbert 1998] [S1].

## Sources
[S1] Dual Contouring of Signed Distance Data, https://arxiv.org/pdf/2604.00157, fetched 2026-10-26
[S2] PDF Dual Contouring of Hermite Data - Rice University, https://www.cs.rice.edu/~jwarren/papers/dualcontour.pdf, fetched 2026-10-27 (unofficial)
