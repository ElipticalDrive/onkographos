# Tetrahedral Splatting

Also called: TetSplat

## Overview
Tetrahedral Splatting (TetSplat) is a point-based technique for the real-time rendering of large, unstructured tetrahedral meshes [S1, unofficial]. It maps each tetrahedron to a single spherical or ellipsoid splat to approximate the volume integral, utilizing hierarchical data structures for efficient culling of back faces and occlusion [S1, unofficial]. Unlike voxel-based methods that depend on grid resolution, TetSplat operates directly on the mesh topology but requires a static mesh and a one-time preprocessing step to partition the volume and remove degenerate elements [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A static, unstructured tetrahedral mesh $T = \{t_1, \dots, t_N\}$, where each tetrahedron $t_i$ is defined by four vertices $\mathbf{v}_{i,0}, \dots, \mathbf{v}_{i,3}$ and associated attributes (e.g., density, color).
*   **Output:** A 2D image buffer with accumulated color and opacity.

**Data Structures:**
1.  **Partitioned Mesh:** The mesh is divided into two sets:
    *   **Shell ($T_{shell}$):** The non-convex boundary tetrahedra.
    *   **Solid ($T_{solid}$):** The internal tetrahedra [S1, unofficial].
2.  **Splat Representation:** Each tetrahedron $t_i$ is mapped to a single geometric primitive (splat) $S_i$.
    *   For spherical splats: Center $\mathbf{c}_i$ (e.g., centroid) and radius $r_i$ (e.g., circumradius or equivalent volume radius).
    *   For ellipsoidal splats: Center $\mathbf{c}_i$, orientation matrix $\mathbf{R}_i$, and scale axes $\mathbf{a}_i, \mathbf{b}_i, \mathbf{c}_i$ [S1, unofficial].
3.  **Hierarchical Culling Structure:** A spatial hierarchy (e.g., BVH or octree) built over the splats to enable efficient back-face and occlusion culling [S1, unofficial].

**Steps:**
1.  **Preprocessing (Static):**
    *   Identify and eliminate degenerate tetrahedra (needles, spindles, slivers, caps) using edge collapse [S1, unofficial].
    *   Partition the remaining mesh into $T_{shell}$ and $T_{solid}$ [S1, unofficial].
    *   Generate splat parameters ($\mathbf{c}_i, r_i$ or ellipsoid parameters) for each $t_i \in T_{shell} \cup T_{solid}$.
    *   Build the hierarchical culling structure [S1, unofficial].
2.  **Rendering Loop (Per Frame):**
    1.  **Culling:** Use the hierarchical structure to cull splats that are back-facing or occluded by previously rendered splats [S1, unofficial].
    2.  **Projection:** Transform splat centers $\mathbf{c}_i$ from object space to screen space using the Model-View-Projection (MVP) matrix and perspective division [G].
    3.  **Rasterization:** For each visible splat $S_i$:
        *   Determine the screen-space bounding box.
        *   Iterate over pixels $(u,v)$ in the bounding box.
        *   Evaluate the footprint function $F(u,v)$ for the splat shape (spherical or ellipsoidal) [S1, unofficial].
    4.  **Compositing:** Accumulate the splat's contribution into the image buffer using front-to-back alpha blending:
        $$ \alpha_{splat} = \alpha_i \cdot F(u,v) $$
        $$ C_{out} = C_{in} \cdot (1 - \alpha_{splat}) + C_i \cdot \alpha_{splat} $$
        $$ \alpha_{out} = \alpha_{in} \cdot (1 - \alpha_{splat}) + \alpha_{splat} $$
        where $\alpha_i$ and $C_i$ are the opacity and color attributes of the tetrahedron [G].

**Parameters:**
*   **Splat Shape:** Spherical or Ellipsoidal. Ellipsoids provide better fit for non-uniform tetrahedra but are more complex to evaluate [S1, unofficial].
*   **Radius/Scale:** Typically derived from the tetrahedron's circumradius or an equivalent sphere volume [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Degenerate Tetrahedra:** Must be removed during preprocessing; otherwise, they are difficult to represent with standard splats [S1, unofficial].
*   **Visible Gaps:** Using a single splat per tetrahedron can result in visible gaps between splats, even with ellipsoidal adaptation, particularly in small meshes [S1, unofficial].
*   **Dynamic Meshes:** The method assumes a static mesh. Dynamic objects require re-execution of the preprocessing step, which is not supported in the current implementation [S1, unofficial].

## Subtopics

### [TetSplat Pre-processing: Mesh Partitioning](7483-tetsplat-pre-processing-mesh-partitioning.md)
Partitions the volume into Shell (boundary) and Solid (internal) parts to handle normals differently; Shell uses vertex normals, Solid uses CSG probe normals.

## Operating characteristics
*   **Time Complexity:** Dominated by the preprocessing step ($O(N)$ or $O(N \log N)$ depending on hierarchy construction) and per-frame culling/rasterization. Culling efficiency depends on the hierarchy depth and scene complexity [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for storing splat parameters and the hierarchy [S1, unofficial].
*   **Performance:** Enables real-time rendering of large tetrahedral meshes due to efficient culling [S1, unofficial].
*   **Strengths:** Real-time capability; handles unstructured meshes directly without voxelization [S1, unofficial].
*   **Limitations:** Static mesh requirement; quality issues due to single-splat-per-tetrahedron representation (gaps); incompatibility with dynamic topology changes (e.g., smoke integration) due to degenerate element removal [S1, unofficial].
*   **When to Use:** Real-time visualization of static, large-scale unstructured tetrahedral volumes where approximate rendering is acceptable [S1, unofficial].
*   **When Not to Use:** Dynamic volumes (smoke/flame integration) where topology must be preserved and degenerate elements are common [S1, unofficial].

## Background
Tetrahedral Splatting was introduced as a point-based technique for real-time rendering of large tetrahedral meshes [S1, unofficial]. It addresses the limitations of volume texture (voxel) approaches by avoiding grid resolution dependencies, while aiming for higher performance than ray-tracing based volume rendering [S1, unofficial]. The method relies on hierarchical culling to manage the complexity of large meshes [S1, unofficial].

## Sources
[S1] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
