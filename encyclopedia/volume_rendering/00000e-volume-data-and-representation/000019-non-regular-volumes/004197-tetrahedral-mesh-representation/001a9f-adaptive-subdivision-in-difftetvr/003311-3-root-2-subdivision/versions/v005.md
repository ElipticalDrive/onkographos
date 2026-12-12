# 3-root-2 Subdivision

Also called: 3-subdivision, 3√2 subdivision, $\sqrt{2}$ subdivision

## Overview
3-root-2 subdivision is a hierarchical volume representation scheme that refines a 3D grid by doubling the total number of vertices per step, offering finer granularity than octree refinement which multiplies vertices by eight [S1, unofficial]. It provides intermediate refinement levels between coarse and fine resolutions, enabling more efficient data rendering for a target visualization quality [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A hierarchical volume dataset organized on a 3D grid, typically structured-rectilinear or tetrahedral [S1, unofficial].
*   **Output:** A refined mesh with increased vertex density and updated data values at each vertex [S1, unofficial].

**Data Structures:**
The scheme relies on a hierarchical connectivity structure that tracks polyhedral elements across refinement levels [S1, unofficial]. For structured-rectilinear grids, vertices are arranged in a cuboid lattice where eight cuboids share a vertex and maintain uniform size [S1, unofficial].

**Steps:**
The subdivision of a single cuboid element requires three sequential steps to achieve the geometric equivalent of one octree refinement step [S1, unofficial]:
1.  **Centroid Insertion:** Insert the centroid of the original cuboid and connect it to all old vertices [S1, unofficial].
2.  **Face Center Insertion:** Insert the centers of the faces of the original cuboid, which form the centroids of the octahedra created by the previous step [S1, unofficial]. Connect each face center to the adjacent old vertices, and delete old edges except for those inserted in the last subdivision step [S1, unofficial].
3.  **Edge Midpoint Insertion:** Insert the midpoints of the edges of the original cuboid [S1, unofficial]. Connect these midpoints to the adjacent old vertices, and delete edges from previous steps that are no longer boundary edges of the new elements [S1, unofficial].

**Averaging Step (Data Update):**
After splitting, data values at old vertices must be updated to maintain consistency across levels of detail [S1, unofficial]. For an old vertex $v$, the update rule is:
$$ v_{new} = \alpha v_{old} + (1 - \alpha) w $$
Where $v_{old}$ is the original data value at the vertex, $w$ is the centroid of the data values of the adjacent new vertices created in the splitting step, and $\alpha$ is a weighting parameter [S1, unofficial].

**Parameters:**
*   **$\alpha$ (Alpha):** The blending factor in the averaging step [S1, unofficial]. The literature provides no analysis of averaging steps for dimensions larger than two, and the authors explicitly state that they cannot provide a solution for the choice of $\alpha$ in the update rule for $n=3$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Structured-Rectilinear Grids:** When eight cuboids share a vertex and maintain uniform size, the averaging step does not change the position of the vertices regardless of the specific $\alpha$ value [S1, unofficial].
*   **Wavelet Artifacts:** Wavelets based on 3-root-2 subdivision create over- and undershoots, which can cause isosurfaces or isosurface components to vanish when increasing resolution [S1, unofficial].
*   **Tetrahedral Grids:** For tetrahedral grids, the splitting step is based on the bisection of the longest edge, analogous to the cuboid splitting step, but a full subdivision scheme analogous to the cuboid case is not provided in the literature [S1, unofficial].

## Subtopics

### [n-variate B-spline Wavelet Lifting Scheme](7903-n-variate-b-spline-wavelet-lifting-scheme.md)
A multiresolution transform applied to hierarchical volume data organized via $\sqrt[3]{2}$ subdivision. It sets itself apart from standard B-spline wavelets by employing narrow filters that localize wavelet coefficients, preventing excessive support width that influences distant neighbors. Choose this scheme when view-dependent visualization and efficient adaptive refinement are required while maintaining the vertex-doubling efficiency of the underlying subdivision.

## Operating characteristics
*   **Granularity:** Provides finer granularity than octree refinement because three 3-root-2 subdivision steps produce the same result as one octree step, but allow intermediate levels where the vertex count doubles at each step (factor of $\sqrt[3]{2}$ per dimension) [S1, unofficial].
*   **Efficiency:** The main advantage is that the number of vertices is only doubled in each subdivision step compared to a factor of eight for octree refinement, allowing the mesh to approach a required element size with fewer total steps and potentially rendering less data for desired quality [S1, unofficial].
*   **Limitations:** The lack of a defined $\alpha$ parameter for 3D averaging steps limits direct application of the standard update rule for tetrahedral grids without empirical tuning [S1, unofficial]. The tendency to create over- and undershoots requires the use of B-spline wavelets with narrow filters to avoid artifacts like vanishing isosurfaces [S1, unofficial].

## Background
The 3-root-2 subdivision scheme was introduced to address the limitations of quadtree ($n=2$) and octree ($n=3$) organizations in hierarchical volume representation [S1, unofficial]. It generalizes the subdivision scheme to arbitrary dimension $n$ [S1, unofficial]. The method is particularly relevant for volumetric imaging data sets where structured rectilinear grids are common [S1, unofficial]. It was developed in conjunction with n-variate B-spline wavelets to provide better approximations for each level of detail and to enable view-dependent visualization and adaptive refinement [S1, unofficial].

## Sources
[S1] Hierarchical Volume Representation with 3{radical}2 Subdivision and Trivariate B-Spline Wavelets, https://digital.library.unt.edu/ark:/67531/metadc1411654/?q=multiresolution volume rendering, fetched 2026-10-28 (unofficial)
