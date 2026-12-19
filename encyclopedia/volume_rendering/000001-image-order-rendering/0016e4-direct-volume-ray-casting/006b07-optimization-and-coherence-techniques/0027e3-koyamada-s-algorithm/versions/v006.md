# Koyamada's Algorithm

Also called: Koyamada algorithm, Koyamada's DVR algorithm, Koyamada's Ray-Casting Algorithm, Ray-casting with mid-point sampling, Sequential DVR Algorithm

## Overview
Koyamada's Algorithm is a direct volume ray-casting method for unstructured tetrahedral grids that exploits both image-space coherence (via scan conversion of external faces) and object-space coherence (via cell connectivity) to minimize intersection tests [S1][S2, unofficial][S3, unofficial]. It differs from conventional ray casting by using the exit point of one cell as the entry point for the next, reducing the average number of intersection tests per cell from three to two, and employs a hybrid 2D/1D interpolation scheme for scalar evaluation [S3, unofficial].

## How it works
**Inputs:** A tetrahedral volume dataset (nodes with coordinates and scalar values; cells with vertex indices and neighbor connectivity) [S2, unofficial], a camera view (pixel grid, ray origins/directions) [G], and transfer functions mapping scalar values to color and opacity [S3, unofficial].
**Outputs:** A 2D image where each pixel holds a composited color and opacity value [G].

**Data Structures:**
1.  **VertexArray:** Stores per-vertex data.
    *   `scalar`: Scalar value at the vertex.
    *   `WSC`: World Space Coordinates $(x, y, z)$ [S2, unofficial].
    *   `NPC`: Normalized Projection Coordinates $(x, y)$ on the screen plane [S2, unofficial].
2.  **CellArray:** Stores per-cell connectivity [S2, unofficial].
    *   `vertices[4]`: Indices of the four vertices of the tetrahedron [S2, unofficial].
    *   `neighborCells[4]`: Indices of the four neighboring cells sharing the four faces. For internal faces, this stores the index of the neighbor cell [S2, unofficial]. For external (boundary) faces, a sentinel value (e.g., -1) is used [S2, unofficial].
3.  **RayBuffer:** A 2D virtual array (one entry per pixel) [S2, unofficial]. Each entry holds a linked list of composited ray-segments [S2, unofficial].
    *   `ZDepth`: The $z$-coordinate (or depth) of the exit point of the ray-segment. Lists are maintained in increasing order of this value [S2, unofficial].
    *   `Color-Opacity`: The composited RGB color and opacity accumulated for this segment [S2, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Initialize `RayBuffer` for all pixels as empty lists [S2, unofficial]. Identify all **front-facing (ff) external faces** (faces where the neighbor cell index is the sentinel value and the face normal points toward the camera) [S2, unofficial][S3, unofficial].
2.  **Ray-Segment Generation (Scan Conversion):** Iterate through each ff-external face in any order [S2, unofficial]. Scan convert the projected area of the face onto the screen pixel grid [S1]. For each pixel $(x_r, y_r)$ covered by the face's projection:
    *   Generate a ray segment starting at the entry point $P$ on the face [S2, unofficial].
    *   The entry point $P$ is determined by the intersection of the ray from $(x_r, y_r)$ with the face plane [S1].
    *   Initialize the ray-segment composition state: $R=0, G=0, B=0, O=0$ [S3, unofficial].
    *   Set the current cell to the cell adjacent to the ff-external face [S2, unofficial].
    *   Set entry point $P$ and entry scalar $s_P$, which are determined during the scan conversion of the ff-external face [S1].
3.  **Ray Tracing (Object-Space Coherence):** While the current cell is valid (not sentinel):
    *   **Determine Exit Face:** The ray enters the current cell at point $P$ (known) and must exit through one of the three remaining faces of the tetrahedron [S3, unofficial]. For each candidate face (defined by vertices $A, C, D$), perform an intersection test to find point $Q$ where the ray intersects the plane of the face [S1]. The ray is defined by pixel coordinates $(x_r, y_r)$, thus $Q_x = x_r$ and $Q_y = y_r$ [S3, unofficial]. Express vector $\vec{AQ}$ as a linear combination of vectors $\vec{AC}$ and $\vec{AD}$:
        $$ \vec{AQ} = \alpha \vec{AC} + \beta \vec{AD} $$
        Solve for $\alpha$ and $\beta$ using the 2x2 linear system derived from the $x$ and $y$ components (NPC or screen coordinates):
        $$ \begin{bmatrix} x_C - x_A & x_D - x_A \\ y_C - y_A & y_D - y_A \end{bmatrix} \begin{bmatrix} \alpha \\ \beta \end{bmatrix} = \begin{bmatrix} x_r - x_A \\ y_r - y_A \end{bmatrix} $$
        where $(x_A, y_A), (x_C, y_C), (x_D, y_D)$ are the NPC coordinates of the face vertices [S2, unofficial].
        **Validation:** Check if $\alpha > 0$, $\beta > 0$, and $\alpha + \beta < 1$ [S2, unofficial].
        *   If true, $Q$ lies inside the triangle $ACD$; this is the exit face, and no further face tests are needed for this cell [S2, unofficial][S3, unofficial].
        *   If false, $Q$ is outside the triangle [S2, unofficial]. Test the next candidate face [S2, unofficial].
    *   **Calculate Exit Point Properties:** Calculate the $z$-coordinate of $Q$:
        $$ z_Q = z_A + \alpha(z_C - z_A) + \beta(z_D - z_A) $$
        [S2, unofficial][S3, unofficial]. Calculate the scalar value $s_Q$ at $Q$ using 2D inverse distance interpolation (barycentric coordinates) on the exit face:
        $$ s_Q = \alpha s_C + \beta s_D + (1 - \alpha - \beta) s_A $$
        where $s_A, s_C, s_D$ are the scalar values at the vertices of the exit face [S2, unofficial][S3, unofficial].
    *   **Resampling and Compositing:** Perform resampling along the segment $PQ$ [S3, unofficial]. Koyamada's algorithm uses **mid-point sampling** [S3, unofficial]. Calculate the scalar at the mid-point $M$:
        $$ s_M = \frac{s_P + s_Q}{2} $$
        [S3, unofficial]. Map $s_M$ to color $(Ar, Ag, Ab)$ and opacity $Ao$ using transfer functions [S3, unofficial]. Composite the result into the current ray-segment state using front-to-back blending:
        $$ O_{new} = O_{old} + Ao \cdot (1 - O_{old}) $$
        $$ R_{new} = \frac{R_{old} \cdot O_{old} + Ar \cdot Ao \cdot (1 - O_{old})}{O_{new}} $$
        (Similar for G and B) [S3, unofficial].
        Update entry point: $P \leftarrow Q$, $s_P \leftarrow s_Q$ [S1].
    *   **Move to Next Cell:** Use the `neighborCells` array to find the next cell [S2, unofficial]. The exit face of the current cell corresponds to a specific face index [S1]. The neighbor cell index and the corresponding face index in that neighbor cell are retrieved from the `CellArray` [S2, unofficial]. If the neighbor is a sentinel (external face), the ray-segment is complete [S2, unofficial].
4.  **Final Composition:** After tracing, the composited color and opacity for the ray-segment are stored in the `RayBuffer` for pixel $(x_r, y_r)$, along with the exit depth $z_Q$ [S2, unofficial]. Since faces were processed in arbitrary order, multiple ray-segments may exist for a single pixel (e.g., if the volume is non-convex or rays enter/exit multiple times) [S3, unofficial]. Sort the linked list in `RayBuffer` for each pixel by `ZDepth` in increasing order (front-to-back) [S2, unofficial][S3, unofficial]. Composite the sorted ray-segments together to produce the final pixel color and opacity [S3, unofficial]. If a pixel has no ray-segments, assign the background color [S3, unofficial].

**Parameters:**
*   **Sampling Schema:** Mid-point sampling is used for speed and insensitivity to cell size variation [S3, unofficial]. Equi-distant sampling is also possible if $\Delta s$ is small enough to ensure at least one sample per cell [S2, unofficial].
*   **Initial State:** $R=0, G=0, B=0, O=0$ [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Sorting Error:** Sorting ff-external faces by centroid $z$-coordinate is an approximation that can lead to incorrect compositing order [S3, unofficial]. The modified approach (scan conversion in any order + RayBuffer sorting) avoids this [S2, unofficial][S3, unofficial].
*   **Perpendicular Faces:** If the projection of vectors $\vec{AC}$ and $\vec{AD}$ are parallel (face perpendicular to screen), the intersection test fails or is degenerate [S1]. Skip this face and test another [S1][S2, unofficial].
*   **Precision:** Floating point precision in solving the linear system and checking barycentric conditions ($\alpha, \beta$) should be handled carefully to avoid missing intersections or false positives [S2, unofficial][S3, unofficial].

## Subtopics

### [Local Rendering Phase](4496-local-rendering-phase.md)
The distributed rendering step in Koyamada's Algorithm where each processor renders its assigned screen region using ray casting through locally available volume clusters. It solves the problem of redundant computation that arises when treating locally assigned clusters as independent subvolumes; by treating the set of local clusters on a processor as a single contiguous subvolume, it avoids generating redundant ray-segments for pseudo-boundary faces shared between those clusters. It differs from independent cluster rendering by leveraging inter-cluster connectivity to traverse across cluster boundaries as if they were a single convex volume, thereby maintaining the coherence benefits of the parent algorithm.

## Operating characteristics
*   **Time Complexity:** The algorithm performs approximately 2 intersection tests per cell on average, compared to 3 in conventional methods, due to object-space coherence (exit point of one cell is entry of the next) [S3, unofficial].
*   **Memory Complexity:** Requires storage for `VertexArray`, `CellArray`, and `RayBuffer` [S1]. The `RayBuffer` size is proportional to the number of pixels and the average number of ray-segments per pixel [S2, unofficial].
*   **Performance:** Fast due to reduced intersection tests and efficient 2D/1D interpolation instead of expensive 3D tetrahedral interpolation [S3, unofficial]. Mid-point sampling reduces the number of resampling points to one per cell, making it fast and unaffected by cell size variation [S3, unofficial].
*   **Strengths:** Efficient for unstructured grids; leverages both image and object space coherence; simple interpolation [S3, unofficial].
*   **Limitations:** Original sorting heuristic is flawed (mitigated by RayBuffer); requires connectivity information; performance depends on the efficiency of scan conversion and ray-buffer management [S2, unofficial][S3, unofficial].
*   **When to use:** Unstructured tetrahedral volumes where connectivity is available and image/object space coherence can be exploited [S1][S3, unofficial].
*   **When not to use:** Structured grids where simpler methods may be more efficient [G].

## Background
Koyamada's Algorithm was introduced by Koyamada as a ray-casting approach for direct volume rendering on unstructured grids [S1][S2, unofficial]. It was designed to address the inefficiencies of conventional ray casting on unstructured data by exploiting image-space coherence (for ray generation) and object-space coherence (for ray traversal) [S1][S3, unofficial]. Subsequent works analyze its parallelization and performance optimizations [S2, unofficial][S3, unofficial].

## Sources
[S1] Direct volume rendering of unstructured grids, https://doi.org/10.1016/s0097-8493(03)00034-7, fetched 2026-10-24
[S2] Parallel direct volume rendering of unstructured grids based on object-space decomposition, http://hdl.handle.net/11693/17897, fetched 2026-10-26 (unofficial)
[S3] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
