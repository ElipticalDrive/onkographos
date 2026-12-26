# Vertex Clustering for Adaptive DC

Also called: Dual Contouring with Topology-Preserving Simplification (Zhang et al.), Zhang et al. Vertex Clustering for Adaptive DC, Zhang's adaptive DC variant

## Overview
Vertex Clustering for Adaptive DC is a modified dual contouring algorithm that employs topology-preserving simplification to maintain disconnected surface components within octree cells during isosurface extraction [S1]. Unlike standard adaptive dual contouring which may merge distinct components or fail to preserve topology under simplification, this method uses an enhanced cell representation to ensure that multiple disconnected contour patches are handled separately, improving adaptivity for complex geometries [S1]. It differs from later manifold-preserving variants by allowing multiple components per cell but lacking the strict 2-manifold guarantees of those successors [S2, unofficial].

## How it works
**Inputs:** A scalar field defined on a grid and an octree structure representing the adaptive subdivision of the domain [S1].
**Outputs:** A triangle mesh approximating the isosurface, containing vertices and connectivity information [S1].
**Data Structures:**
*   **Enhanced Cell:** A structure representing an octree leaf or internal node where each surface component is represented by a vertex and its connectivity information [S1].
*   **Vertex Octree:** A hierarchical structure built by clustering vertices from finer resolution levels into coarser levels while preserving the topological separation of disconnected components [S1].
*   Exact layouts, field sizes, and bit packing: Not given in the sources.
**Numbered Steps:**
1.  **Enhanced Cell Representation:** Identify isosurface components within each cell and represent each disconnected component as a vertex with associated connectivity data in an enhanced cell structure [S1].
2.  **Topology-Preserving Vertex Clustering:** Apply a vertex clustering algorithm to build a vertex octree, simplifying the representation by clustering vertices across octree levels while preserving topological separation [S1].
3.  **Connectivity-Guided Simplification:** Use a connectivity-guided vertex clustering algorithm to simplify the isosurface components, ensuring the simplification process respects the connectivity of the surface patches [S1].
4.  **Enhanced Dual Contouring Extraction:** Employ an enhanced dual contouring algorithm to extract error-bounded multi-resolution isosurfaces from the vertex octree, preserving the finest resolution isosurface topology [S1].
**Formulas:** Not given in the sources.
**Parameters:**
*   Error bound: Determines the level of detail and simplification [S1].
*   Maximum intersections per edge: Restricted to 2 [S2, unofficial].
**Edge Cases and Pitfalls:**
*   **Non-Manifold Geometry:** The method can generate non-manifold edges and vertices in adaptive settings [S2, unofficial].
*   **Intersection Cap:** The method restricts the maximum number of intersections between the contour and each cell edge to 2, which limits the complexity of contours that can be handled [S2, unofficial].
*   **Implementation Complexity:** Requires non-trivial coding-vector operations for the connectivity-guided clustering [S2, unofficial].

## Subtopics

### [Adaptive Contouring via Octree Vertex Clustering](2142-adaptive-contouring-via-octree-vertex-clustering.md)
A method for adaptive contouring using octree vertex clustering. It differs by offering simpler implementation and no limit on intersections per edge. Choose it when simpler implementation and less restrictive simplification are prioritized.

### [Adaptive Dual Contouring](3664-adaptive-dual-contouring.md)
General adaptive dual contouring without specific topology-preserving simplification. It differs by lacking the enhanced cell representation and connectivity-guided clustering. Choose it for basic adaptive extraction.

### [Kdtree-based Iso-surface Extraction](3816-kdtree-based-iso-surface-extraction.md)
Uses a k-d tree instead of an octree for spatial partitioning. It differs by employing a different hierarchical structure. Choose it for different spatial partitioning needs.

### [Mesh Extraction from K-D Tree](4607-mesh-extraction-from-k-d-tree.md)
Focuses on mesh extraction specifically from k-d tree structures. It differs by targeting k-d tree inputs directly. Choose it when working with k-d tree representations.

### [Intersection-Free Dual Contouring](5313-intersection-free-dual-contouring.md)
Ensures intersection-free contours during extraction. It differs by adding robustness against self-intersections. Choose it for robustness against self-intersections.

### [Octree Construction for Dual Contouring](5913-octree-construction-for-dual-contouring.md)
Focuses on the octree construction phase for dual contouring. It differs by isolating the hierarchical grid building step. Choose it when octree construction is the primary concern.

### [Minimal Edge Dual Contouring Rule](23389-minimal-edge-dual-contouring-rule.md)
Applies a minimal edge rule to dual contouring. It differs by optimizing edge usage in the contouring process. Choose it when minimal edge configurations are required.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1][S2, unofficial].
*   **Performance:** Results in much better adaptivity than standard Dual Contouring [S1].
*   **Strengths:** Preserves disconnected surface components, improving adaptivity for complex geometries [S1].
*   **Limitations:** Can generate non-manifold geometry; restricted to max 2 intersections per edge; requires complex coding-vector operations [S2, unofficial].
*   **When to use:** When preserving disconnected components is more important than strict manifoldness, and the geometry does not exceed 2 intersections per edge [S2, unofficial].
*   **When not to use:** When manifoldness is required, or when the contour has more than 2 intersections per edge [S2, unofficial].

## Background
Proposed by Zhang et al. as a modification to the original Dual Contouring algorithm by Ju et al. [S1]. The original DC algorithm used an octree for adaptive representation, but Zhang et al. aimed to improve performance by preserving disconnected surface components during simplification [S1]. This method was an early attempt to handle multiple components per cell in adaptive dual contouring, preceding later manifold-preserving variants [S2, unofficial].

## Sources
[S1] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S2] PDF Manifold Dual Contouring, https://people.engr.tamu.edu/schaefer/research/dualsimp_tvcg.pdf, fetched 2026-10-27 (unofficial)
