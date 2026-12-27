# Convex Polyhedron Bounding
Also called: PARC (Polygon assisted ray casting)

## Overview
Convex Polyhedron Bounding is a spatial acceleration technique for direct volume rendering that constructs a convex polyhedron around an object to enable space-leaping [S1, unofficial]. It serves as an alternative to bounding boxes for volumes containing only a few objects, building on the general concept of [Bounding Shape Optimization](7750-bounding-shape-optimization.md) [S1, unofficial].

## How it works
**Inputs:** A volumetric dataset containing a few distinct objects; a ray origin and direction [G].
**Outputs:** A traversal state indicating whether the ray intersects the bounding polyhedron, determining if density evaluation is required [G].
**Data Structures:** A pre-computed convex polyhedron representing the object [S1, unofficial]. The exact internal layout (fields, sizes, bit packing) is not specified in the sources [S1, unofficial].
**Steps:**
1. **Preprocessing:** Construct a convex polyhedron around the object's voxel data [S1, unofficial].
2. **Ray-Polyhedron Intersection:** For each ray, determine if it intersects the convex polyhedron [S1, unofficial]. The exact intersection algorithm is not provided in the sources. [Comment: Standard parametric ray-plane intersection tests would be implemented here.]
3. **Traversal Decision:** If the ray intersects the polyhedron, proceed with standard voxel traversal and density evaluation for the intersected segment [S1, unofficial]. If it does not intersect, skip density evaluation for the path through the empty space enclosed by the polyhedron [S1, unofficial].
**Formulas:** Not given in the sources.
**Parameters:** Number of faces/vertices in the convex hull depends on object complexity. Not given in the sources.
**Edge Cases:**
*   **Multiple Objects:** The method is designed for volumes with only a few objects. For scenes with many objects, bounding boxes are typically used for space-leaping instead [S1, unofficial].
*   **Precision:** Floating-point errors in plane tests may cause incorrect intersection results. A small epsilon tolerance may be required [G].
*   **Degenerate Input:** If the object is a single point or line, the convex hull may be degenerate. Standard convex hull algorithms should handle this by returning an empty or minimal structure [G].

## Subtopics

### [Bounding Volume Extrusion](8410-bounding-volume-extrusion.md)
Computes tight convex hulls for caustic beams using a 6-triangle hull, offering better accuracy than planar prism approximations for warped beams. Choose it when rasterizing inscattered light requires minimal fill-rate overhead on strongly warped beams.

### [Implicit Convex Hulls](15694-implicit-convex-hulls.md)
Approximates convex hulls as intersections of half-spaces, reducing the number of planes via clustering for faster SDF ray marching. Choose it when bounding volume distance evaluation speed is prioritized over exact convex polyhedron fidelity.

### [Approximate Convex Decomposition](15700-approximate-convex-decomposition.md)
Decomposes point sets into a union of tighter convex volumes using recursive cutting planes, better fitting concave shapes than a single hull. Choose it when object geometry is highly concave and a single convex hull would be too loose.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Reduces density evaluations by skipping empty space for volumes with few objects [S1, unofficial].
*   **Strengths:** Enables space-leaping for irregular objects [S1, unofficial].
*   **Limitations:** Not suitable for volumes with many objects [S1, unofficial].
*   **When to use:** Volumes with few distinct objects [S1, unofficial].
*   **When not to use:** Volumes with many objects [S1, unofficial].

## Background
The method was introduced in the context of Direct Volume Rendering as part of the PARC (Polygon assisted ray casting) technique [S1, unofficial]. It is described in "Direct Volume Rendering Techniques" [S1, unofficial]. The approach is an extension of space-leaping techniques, aiming to improve rendering performance by reducing the number of density evaluations [S1, unofficial].

## Sources
[S1] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
