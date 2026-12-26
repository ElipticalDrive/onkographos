# Face Coverage Mask Culling

Also called: Bitmask Culling, Culling Limitations, Partial Shape Culling

## Overview
Face Coverage Mask Culling is a voxel mesh optimization method that determines face visibility using discrete bitmasks instead of boolean solid flags [S2, unofficial]. It solves the visibility ambiguity of partial shapes (stairs, slabs, leaves) where a single face contains both covered and uncovered regions [S2, unofficial]. Unlike sibling methods that rely on continuous geometric clipping or complex placement logic, this approach uses a matrix of precomputed integer bitmasks to perform fast, deterministic occlusion tests that cull entire faces when fully covered by neighbors [S1][S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** The current block state (shape, rotation, face index) and the immediate neighbor's state [S2, unofficial].
*   **Output:** A binary decision to emit or cull the face geometry [S2, unofficial]. If the face is only partially occluded, the output depends on the implementation's chosen strategy for handling remaining geometry [S2, unofficial].

**Data Structures**
The core representation is `FaceMask`, a 16-bit unsigned integer that maps a 4×4 grid of cells onto a single face boundary [S2, unofficial]. Two constants define the coverage extremes: `FULL` (0xFFFF, all bits set) for completely opaque faces, and `EMPTY` (0x0000, all bits unset) for completely empty faces [S2, unofficial]. Block states store occlusion data in a lookup table indexed by rotation and face: `shape.occlusion[rotation][face]` returns a `FaceMask` [S2, unofficial]. Precomputing rotation variants eliminates runtime rotation logic from the meshing hot loop [S1].

**Algorithm Steps**
1. **Retrieve Masks:** Fetch the coverage mask for the current block's face and the opposite face of the adjacent block [S2, unofficial].
   ```python
   current_mask = shape.occlusion[rotation][face]
   neighbor_mask = neighbor_shape.occlusion[neighbor_rotation][opposite(face)]
   ```
   The `opposite(face)` function maps a face index to its geometric counterpart on the neighboring block [G].
2. **Test for Full Occlusion:** Evaluate whether the neighbor completely covers the current face's occupied regions [S2, unofficial]. A face is fully occluded when the bitwise AND of the current mask and the bitwise NOT of the neighbor mask yields zero [S2, unofficial].
   ```python
   def fully_occluded(current: FaceMask, neighbor: FaceMask) -> bool:
       # A face is fully occluded when the bitwise AND of the current mask
       # and the bitwise NOT of the neighbor mask yields zero [S2, unofficial].
       return (current.value & (~neighbor.value & 0xFFFF)) == 0
   ```
   Conceptually, this computes `visible = current coverage - neighbor coverage` [S2, unofficial]. If the result is empty, the face is removed [S2, unofficial].
3. **Handle Partial Occlusion:** When `fully_occluded` returns `false`, the face retains some visible area [S2, unofficial]. The implementer must select one of two strategies: keep the original face geometry to simplify the pipeline at the cost of overdraw, or subdivide the geometry to expose only the uncovered region, which reduces polygon count but increases mesher complexity [S2, unofficial].
4. **Boundary Classification:** Neighbor-based culling only applies to geometry lying on the six voxel-cell boundary planes [S2, unofficial]. Internal triangles within complex blocks are excluded from neighbor tests [S2, unofficial]. A polygon is classified as a boundary polygon when all its vertices lie on the same cell boundary plane within a small tolerance [S1][S2, unofficial].

**Parameters**
*   **Grid Resolution:** The bitmask grid size (e.g., 4×4) scales with the engine's shape vocabulary [S2, unofficial].
*   **OcclusionMode:** For transparent materials, an enum (opaque, cutout, translucent, never-occluding) separates geometric coverage from material rendering behavior [S2, unofficial].

**Edge Cases and Pitfalls**
*   **Partial Coverage Artifacts:** When a cube touches a slab, the slab's side is culled but the cube's side remains half-visible, forcing the engine to render the entire side and causing overdraw [S1].
*   **Transparency Issues:** The all-or-nothing culling model exposes underlying geometry when transparent blocks interact, which cannot be resolved algorithmically and requires level design constraints (e.g., avoiding glass slabs) [S1].
*   **Missing Neighbors:** Unavailable neighbor chunks require an explicit policy, such as treating missing data as air, delaying meshing, or using an unknown state [S2, unofficial].
*   **Precision:** The method relies on integer bitmasks, completely avoiding floating-point precision issues inherent to continuous geometric clipping [S1].

## Subtopics

### [Face-Culling Geometry Shader](3928-face-culling-geometry-shader.md)
A GPU geometry shader technique that generates cube faces from point primitives using a bitmask to determine visibility at the primitive generation stage [G]. It sets itself apart by reducing overdraw and vertex processing overhead directly on the GPU. Choose it when vertex throughput is a bottleneck and bitmask data is readily available.

### [Per-face Column-based Face Culling with Opacity Masks](4821-per-face-column-based-face-culling-with-opacity-masks.md)
A face culling technique that uses per-face column arrays and opaque column arrays to determine visibility based on solid and transparent block transitions. It sets itself apart by distinguishing between opaque and transparent surface contributions on partial shapes. Choose it when fine-grained per-face opacity control is required.

### [Boundary Geometry Classification](5435-boundary-geometry-classification.md)
A classification method that ensures neighbor-based culling applies exclusively to geometry on voxel cell boundary planes, leaving internal geometry of complex blocks untouched. It sets itself apart by using vertex alignment tolerance to identify boundary polygons. Choose it when meshing complex multi-block shapes to prevent false neighbor culling.

### [Discrete Polygonal Occlusion via 2D Boundary Coverage](16070-discrete-polygonal-occlusion-via-2d-boundary-coverage.md)
A synchronous mesh baking optimization that reduces polygon count by determining which inner shell polygons of a voxel cell are occluded by adjacent cells using discrete 2D coverage masks. It sets itself apart by replacing exact rational-coordinate geometric clipping with a deterministic, integer-based rasterization approach on a fixed grid. Choose it during model baking to eliminate floating-point precision issues.

### Transparent Material Culling
A method to handle culling for transparent or cutout materials by separating geometric coverage from material occlusion behavior [S2, unofficial]. It uses a `FaceOcclusion` struct containing `coverage: FaceMask` and `mode: OcclusionMode`, where `OcclusionMode` expresses behavior such as opaque, cutout, translucent, or never-occluding [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The core occlusion test runs in $O(1)$ time, requiring a single bitwise AND, NOT, and comparison operation [S2, unofficial]. Precomputing rotation variants eliminates runtime rotation logic from the meshing hot loop, boiling down to simple table lookups [S1].
*   **Memory Complexity:** Requires storage for precomputed bitmask matrices per shape and rotation, scaling linearly with the number of supported block states [S2, unofficial].
*   **Performance:** The method achieves high throughput by using small integers, contiguous block-state storage, and minimal allocation inside the inner loop [S2, unofficial]. It is significantly faster than full CSG operations [S1].
*   **Strengths:** Fast, deterministic, integer-based, and correctly handles partial shapes that boolean flags cannot represent [S1][S2, unofficial].
*   **Limitations:** Cannot perfectly cut faces (all-or-nothing culling), leading to overdraw or complex subdivision requirements [S1][S2, unofficial]. Transparency handling is limited by design [S1].
*   **When to Use:** When meshing throughput is prioritized over perfect geometric clipping, and shapes fit within the bitmask resolution [S1][S2, unofficial].
*   **When Not to Use:** When perfect geometric clipping is required, or when complex transparent interactions are common [S1].

## Background
The method originates from voxel engine implementations such as Minecraft and tools like Voxel Tools, where blocky terrain meshing requires efficient neighbor culling [S1]. It was developed to address the limitations of boolean solid flags for partial shapes, which cause either hidden geometry to be rendered or visible geometry to be incorrectly culled [S2, unofficial]. The approach uses precomputed bitmasks to avoid the computational cost of CSG operations during mesh generation [S1].

## Sources
[S1] Blocky terrains - Voxel Tools documentation, https://voxel-tools.readthedocs.io/en/latest/blocky_terrain/, fetched 2026-10-27
[S2] Face Culling for Voxel Cubes and Partial Shapes, https://ogyrecdev.github.io/posts/face-culling/, fetched 2026-10-28 (unofficial)
