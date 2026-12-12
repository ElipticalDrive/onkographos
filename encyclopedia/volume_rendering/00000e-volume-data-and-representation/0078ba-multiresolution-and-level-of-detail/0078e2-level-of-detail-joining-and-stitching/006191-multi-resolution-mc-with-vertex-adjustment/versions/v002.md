# Multi-resolution MC with Vertex Adjustment

Also called: Shekhar et al. (1996) method, Shekhar et al. Vertex Adjustment

## Overview
Multi-resolution MC with Vertex Adjustment extracts crack-free isosurfaces from hierarchical AMR data by adjusting finer-level triangulation vertices to coincide with the coarse-level edge approximations [S1, unofficial]. It resolves geometric discontinuities that occur at resolution boundaries [S1, unofficial]. Unlike methods that snap vertices to a coarse grid, this approach moves fine vertices to lie on the line segments defined by the coarse edges [S2, unofficial].

## How it works
**Inputs:**
*   A hierarchical AMR dataset with cells at multiple resolution levels [S1, unofficial].
*   Scalar field values at cell vertices [G].
*   An isovalue threshold for surface extraction [G].

**Outputs:**
*   A triangle mesh representing the isosurface [G].

**Data Structures:**
*   Cell hierarchy with resolution level tags [S1, unofficial].
*   Edge intersection points computed per cell [G].
*   Exact memory layouts and bit-packing schemes are Not given in the sources.

**Algorithm Steps:**
1.  **Identify Boundary Faces:** Iterate through the cell hierarchy to find faces shared between a high-resolution cell (Level $H$) and a low-resolution neighbor (Level $L$, where $H > L$) [S2, unofficial].
2.  **Compute Coarse Intersections:** For each low-resolution cell on a shared face, compute standard Marching Cubes edge intersection points for all edges on that face [G].
3.  **Compute Fine Intersections:** For each high-resolution cell on the shared face, compute standard Marching Cubes edge intersection points for all edges on that face [G].
4.  **Adjust Fine Vertices:** Move vertices on the faces of the high-resolution cell so that they are collinear with the endpoints of corresponding edges on the shared face of the low-resolution cell [S2, unofficial]. Replace each fine edge intersection point with the corresponding coarse edge intersection point [S2, unofficial].
5.  **Generate Triangles:** Generate triangles for the high-resolution cell using the adjusted vertices [G].
6.  **Handle T-Junctions:** If seam artifacts are unacceptable, add vertices to the low-resolution edges where T-junctions occur to split coarse triangles into smaller ones matching the fine mesh topology [S2, unofficial].

**Formulas:**
Let the scalar field values at the endpoints of a coarse edge be $f_1$ and $f_2$, and the isovalue be $v$. The intersection point $I_{coarse}$ on the edge is computed via linear interpolation [G]:
$$ I_{coarse} = P_1 + \frac{v - f_1}{f_2 - f_1} (P_2 - P_1) $$
The fine vertex is adjusted to this position, overriding the local fine-grid scalar field values [S1, unofficial].

**Parameters:**
*   **Isovalue:** The threshold for surface extraction. Not given in the sources.
*   **Resolution Levels:** The hierarchy depth. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Ambiguous Faces:** The method fails if a crack results from the resolution of an ambiguous face in the finer level [S1, unofficial]. It assumes the coarse level's topology is correct.
*   **Trivial Low-Resolution Cells:** If the low-resolution cell is trivial (generates no edges) but neighboring high-resolution cells are nontrivial, large holes appear in the mesh [S2, unofficial].
*   **Surface Morphing:** Triangles in high-resolution cells are deformed when neighboring cells are at a lower resolution, causing unwanted surface morphing when the boundary moves with a dynamic camera [S2, unofficial].
*   **Rendering Artifacts:** The adjustment creates T-junctions, which produce seams in the mesh when rendered with complex shading [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Simple to implement; effectively removes cracks between resolution levels; preserves the linear interpolation of the coarse surface [S2, unofficial].
*   **Limitations:** Creates T-junctions; deforms fine triangles; fails on ambiguous faces and trivial coarse cells; causes surface morphing with dynamic cameras [S1, unofficial][S2, unofficial].
*   **When to Use:** When a simple, crack-free mesh is required and T-junctions or minor surface deformation are acceptable [S2, unofficial].
*   **When Not to Use:** When high-quality shading without seams is required, or when the scalar field has ambiguous faces that need robust resolution [S1, unofficial][S2, unofficial].

## Background
The method was developed by Shekhar et al. in 1996 as a multi-resolution Marching Cubes approach to remove cracks in AMR data [S1, unofficial]. Westermann, Kobbelt & Ertl (1999) later modified the approach by replacing coarse triangles with a triangle fan that matches the polyline in the finer level [S1, unofficial]. Lengyel discusses the technique in the context of voxel-based terrain rendering [S2, unofficial]. It is a foundational technique for hierarchical surface extraction, though it has been superseded by more robust methods like [Transition Cell Stitching](23916-transition-cell-stitching.md) and [Snap Marching Cubes](2181-snap-marching-cubes.md) in many modern applications [S2, unofficial].

## Sources
[S1] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
[S2] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
