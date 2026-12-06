# Cutter Geometry Rendering

Also called: Cutter Geom

## Overview
Cutter Geometry Rendering restricts volume ray casting to the interior or exterior of a specified geometric object, effectively acting as a volumetric mask [S1]. It solves the problem of isolating specific regions of interest within a volume or excluding obstructing data without modifying the underlying voxel grid [S1, S2]. Builds on [Slice-based and Proxy Geometry Rendering](6225-slice-based-and-proxy-geometry-rendering.md), this method intersects viewing rays with a polygonal cutter object to determine valid sampling intervals [S1]. It differs from planar clipping by supporting arbitrary closed surfaces [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Volume dataset (scalar field), transfer function, viewing ray, cutter geometry (polygonal mesh or implicit surface), and boolean flags `usegizmo` and `invgizmo` [S1].
*   **Outputs:** Accumulated color and opacity for pixels along valid sampling intervals [G].

**Data Structures:**
*   **Cutter Geometry:** A set of triangles or a parametric surface defining the boundary. The implementation must support ray-triangle intersection tests [S1, S2].
*   **Ray State:** Current position, direction, and accumulated color/opacity [G].

**Steps:**
1.  **Ray Initialization:** For each pixel, generate a viewing ray $r(t) = o + t \cdot d$ [G].
2.  **Interval Determination:** Determine the valid sampling interval $[a, b]$ along the ray based on the cutter geometry and flags [S1, S2].
    *   If `usegizmo` is false, set $[a, b]$ to the full near-to-far range [S1].
    *   If `usegizmo` is true, set $a$ and $b$ to the entry and exit points of the ray through the cutter geometry, or define them via functions $f_a$ and $f_b$ that depend on geometry or voxel properties [S1, S2].
    *   If `invgizmo` is true, set $[a, b]$ to the regions outside the cutter. Rays that do not intersect the cutter are treated as outside and thus shaded [S1].
3.  **Ray Marching:** Iterate from $t = a$ to $t = b$ with step size $\Delta t$ [S2].
    *   Sample the volume at $r(t)$ [G].
    *   Apply transfer function to get color $C$ and opacity $\alpha$ [G].
    *   Composite using front-to-back accumulation:
        $$ C_{out} = C_{in} + C \cdot \alpha \cdot (1 - \alpha_{in}) $$
        $$ \alpha_{out} = \alpha_{in} + \alpha \cdot (1 - \alpha_{in}) $$
4.  **Fire Lights Handling:** If Fire Lights are enabled, only process light sources located inside the cutter volume [S1].
5.  **Mode Adjustment:** If artifacts appear (e.g., when rendering liquids in containers), switch the render mode to Isosurface instead of Mesh [S1].

**Parameters:**
*   `usegizmo` (boolean): Enable/disable the cutter [S1].
*   `gizmo` (object): The geometric object defining the cutter [S1].
*   `invgizmo` (boolean): Invert the cutter logic (render outside) [S1].
*   `Mode` (enum): Render mode (Mesh or Isosurface). Default is Mesh [S1].

**Edge Cases and Pitfalls:**
*   **Volumetric Geometry Mode:** Cutter Geometry does not work when the render mode is set to Volumetric Geometry [S1].
*   **Non-intersecting Rays:** When `invgizmo` is enabled, rays that do not intersect the cutter are still shaded, treating the space outside the cutter as valid volume [S1].
*   **Refractive Objects:** Rendering liquids inside refractive containers may produce artifacts if Mode is set to Mesh; switching to Isosurface is required [S1].

## Subtopics

### Unified Cutting Tool Framework
A general framework for implementing various cutting tools in volume rendering by defining sampling intervals $[a, b]$ using functions $f_a$ and $f_b$ [S2]. These functions determine the start and end of the sampling interval along the ray and can depend on geometry or voxel properties [S2]. It models conventional tools like planar sections, volumetric cutting objects, oblique/curved sectioning, and sub-volume selection by setting $a$ and $b$ appropriately [S2]. It also supports Closest Vessel Projection (CVP) by setting $f_a$ to the first intersection with the volume ($r_1$) and $f_b$ based on voxel properties like vessel boundary density [S2]. This approach is particularly useful for multimodal data visualization, such as using anatomical data to cut functional data [S2].

## Operating characteristics
*   **Performance:** Cutter Geometry Rendering is reported to be 20-30% faster than the Spherical sampling option in specific contexts (e.g., FireSmoke rendering) [S1].
*   **Complexity:** The complexity depends on the ray-cutter intersection cost and the number of valid sampling steps. Intersection tests are typically $O(N)$ for $N$ triangles, optimized with bounding volumes [G].
*   **Strengths:** Allows precise isolation of internal structures without pre-processing the volume; supports complex, non-planar boundaries [S1, S2].
*   **Limitations:** Cannot be used in Volumetric Geometry mode [S1]; requires valid geometry for intersection; potential artifacts with Mesh mode on refractive surfaces [S1].
*   **When to use:** When the user needs to see inside a container, isolate a specific organ defined by a mesh, or exclude obstructing outer layers [S1, S2].
*   **When not to use:** When Volumetric Geometry mode is required, as the method is incompatible with that mode [S1].

## Background
The concept of using geometric cutters for volume rendering has been integrated into commercial visualization software such as Phoenix for 3ds Max [S1]. The theoretical underpinning for a more generalized approach is found in research on multimodal volume data visualization, specifically the Unified Cutting Tool Framework proposed by [S2] (2002). This framework extends traditional cutting techniques to support interactive inspection of inner structures in medical images and synthetic data [S2].

## Sources
[S1] FireSmoke Rendering - Phoenix for 3ds Max, https://documentation.chaos.com/space/PHX4MAX/124396558, fetched 2026-10-27
[S2] Visualizing inner structures in multimodal volume data, https://doi.org/10.1109/sibgra.2002.1167123, fetched 2026-10-27
