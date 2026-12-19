# Conservative Cage Mesh Decimation
Also called: Conservative Mesh Simplification, Inclusion-preserving Mesh Decimation

## Overview
Conservative Cage Mesh Decimation is a mesh simplification technique that reduces the vertex count of a surface mesh while strictly enforcing the inclusion of a target 3D selection volume [S1]. Unlike standard edge collapse methods that may shrink the mesh inside the selection boundary, this method adds linear constraints to guarantee that the simplified cage always encloses the original region [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D binary grid indicating the simplified selection volume [S1].
*   **Output:** A simplified triangular mesh (the cage) that is constrained to enclose the selection volume during decimation, though post-processing may slightly alter the final boundary [S1].

**Data Structures:**
*   **Binary Grid:** A 3D array of voxels where `1` indicates inclusion in the selection and `0` indicates exclusion [S1].
*   **Triangle Compactness Metric:** A scalar value measuring the shape quality of a triangle, used to reject collapses that create thin triangles (exact formula not given in the sources [S1]).

**Algorithm Steps:**
1.  **Initial Mesh Extraction:** Generate an initial surface mesh from the input binary grid using the Marching Cubes algorithm [S1].
2.  **Candidate Evaluation:** For each candidate edge collapse, evaluate the following conditions:
    *   **Inclusion Constraint:** Apply a linear constraint to ensure the collapse does not violate the strict inclusion of the selected volume [S1]. This is implemented using the Progressive Hulls algorithm, which solves a quadratic programming problem based on the dual method to maintain the hull property [S1].
    *   **Manifold Check:** Test the canonical link condition to ensure the mesh remains a manifold after the collapse [S1].
    *   **Valence Bound:** Check the valence (number of connected edges) of the resulting vertex [S1]. Reject the collapse if the valence exceeds the user-defined upper bound [S1].
    *   **Compactness Check:** Measure the compactness of the triangles involved in the collapse [S1]. Reject the collapse if it increases the compactness of any involved triangle, thereby preventing the formation of thin, degenerate triangles [S1].
3.  **Edge Collapse:** If all conditions are met, perform the edge collapse [S1].
4.  **Post-Processing:** Apply MeshFix to remove holes, self-intersections, and degenerate elements [S1].

**Formulas:**
*   Triangle compactness: Not given in the sources [S1].

**Parameters:**
*   **Valence Bound:** The maximum allowed valence for any vertex. Default value is 12, but it is user-adjustable [S1].

**Edge Cases and Pitfalls:**
*   **Volume Alteration:** The MeshFix post-processing step may slightly alter the cage volume, potentially causing the final mesh to no longer perfectly bound the selection [S1]. In rare cases where this causes issues, manual adjustment is required [S1].

## Subtopics

### Cage Building Geometry Processing
This variant refers to the specific implementation details used in NeRFshop for constructing the initial cage and performing the simplification [S1]. It utilizes the C++ library libigl with direct bindings to TetGen for tetrahedralization [S1]. The simplification itself relies on an existing implementation of the Progressive Hulls algorithm and a reimplementation of the quadratic programming solver by Goldfarb and Idnani based on the dual method [S1]. This setup is designed to support interactive editing within a user interface built with Dear ImGui and OpenGL [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** The method is designed to enable intuitive editing and ensure interactivity, though specific performance metrics are not provided in the sources [S1].
*   **Strengths:** Guarantees strict inclusion of the selection volume during decimation; prevents unintuitive editing behavior by limiting valence; prevents thin triangles via compactness checks [S1].
*   **Limitations:** Post-processing with MeshFix can violate the strict inclusion property; requires quadratic programming solver for inclusion constraints [S1].
*   **When to use:** When a simplified mesh is needed for interactive editing or tetrahedralization where the mesh must strictly enclose a specific volume [S1].
*   **When not to use:** When perfect volume preservation after post-processing is required, or when the mesh must remain perfectly manifold without post-processing intervention [S1].

## Background
The method was introduced in the context of NeRFshop, a system for interactive neural radiance field editing [S1]. It addresses the problem that naive mesh simplification violates the property that the cage encloses the selected region [S1]. The approach builds on standard practices for constrained mesh simplification, specifically citing Deng et al. 2011, Platis and Theoharis 2003, and Sander et al. 2000 [S1]. The inclusion of the canonical link condition is inspired by Platis and Theoharis 2003 [S1]. The implementation uses libigl and TetGen for geometry processing [S1].

## Sources
[S1] NeRFshop, https://doi.org/10.1145/3585499, fetched 2026-10-26
