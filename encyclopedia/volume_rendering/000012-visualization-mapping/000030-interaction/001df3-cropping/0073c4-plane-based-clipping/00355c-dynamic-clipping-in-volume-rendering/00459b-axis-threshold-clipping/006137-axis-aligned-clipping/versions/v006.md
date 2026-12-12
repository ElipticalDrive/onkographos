# Axis-Aligned Clipping

Also called: Boundary clipping, Clipping Planes for Planar Regions Outside Volume, Mesh clipping, Six-Plane Axis-Aligned Clipping, Volume boundary clipping, World-space clipping

## Overview
Axis-Aligned Clipping hides portions of a 3D scene or volume by defining up to six axis-aligned clipping planes ($x_{min}, x_{max}, y_{min}, y_{max}, z_{min}, z_{max}$) to expose interior geometry [S1, S2]. It differs from previous "hand-clipping" methods that intersected planes with volume faces to produce 3-6 sided polygons by using standard programmable world-space clipping planes positioned at the volume's six faces [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scene or volume dataset; a set of clipping parameters defining the bounding box [S1, S2].
*   **Output:** A rendered image containing only the geometry or volume data within the defined axis-aligned bounds [S1, S2].

**Data Structures:**
The method relies on a set of clipping plane definitions [S2]. Each plane is defined by a scalar threshold value along a specific axis [S1].
*   **Clipping Planes:** A set of up to 6 planes corresponding to the minimum and maximum bounds along the x, y, and z axes [S1].
*   **Clip Plane Count:** An integer parameter controlling how many of the six possible planes are active [S1].

**Steps:**
1.  **Define Clipping Bounds:** Specify the minimum and maximum values for the x, y, and z axes ($x_{min}, x_{max}, y_{min}, y_{max}, z_{min}, z_{max}$) [S1].
2.  **Position Clipping Planes:** Position six programmable world-space clipping planes at the six faces of the volume [S2].
3.  **Activate Planes:** Set the `clip_plane_count` to the number of active planes (up to 6) [S1]. The client controls which planes are active to restrict the portion of the volume to be drawn [S2].
4.  **Render:** Render the scene or volume. The renderer clips geometry and fragments against the active planes, discarding any parts that lie on the exterior side of each plane [S1, S2]. Only geometry on the interior side of each plane is rendered [S1].

**Formulas:**
A point $(x, y, z)$ is retained if and only if it satisfies all active plane inequalities [S1]:
$$x_{min} \le x \le x_{max}$$
$$y_{min} \le y \le y_{max}$$
$$z_{min} \le z \le z_{max}$$

**Parameters:**
*   $x_{min}, x_{max}, y_{min}, y_{max}, z_{min}, z_{max}$: Scalar values defining the clipping boundaries along each axis [S1].
*   `clip_plane_count`: Integer, $0 \le \text{clip\_plane\_count} \le 6$. Controls the number of active clipping planes [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Ensure that the clipping plane positions are consistent with the coordinate system used for the volume data to avoid gaps or overlaps due to floating-point precision errors [G].
*   **Client Control:** Clipping planes may be controlled by the client to restrict the portion of the volume to be drawn, requiring careful synchronization between client-side parameters and renderer state [S2].

## Subtopics

### [Ray-marching boundary clipping](18415-ray-marching-boundary-clipping.md)
Ray-marching boundary clipping prevents ray-marching from accumulating color and alpha when the ray position is outside a defined clipping box, thereby avoiding the black artifacts caused by discarding fragments in the fragment shader. It differs from fragment-shader discarding by allowing the ray to continue marching through empty space or other volumes without contributing to the final pixel color, preserving the visibility of interior structures.

### AxisClip
AxisClip is a variant that applies clipping using one of three modes: (1) two successive clips with planes parallel to the grid axes, (2) an axis-aligned box, or (3) a quadratic associated with a cylinder [S3, unofficial]. It is used in the context of adaptive mesh refinement (AMR) simulations with rectilinear geometry [S3, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Axis-aligned clipping has been used in various visualization tools. Smokeview, a tool for visualizing fire dynamics simulation data, uses up to six clipping planes to hide portions of a 3D scene and expose interior geometry [S1]. In the context of direct volume rendering with 3D textures, Van Gelder and Rigby proposed using programmable world-space clipping planes to handle rendering regions of planes that lie outside the volume, replacing previous methods that "hand-clipped" planes by intersecting them with volume faces [S2]. AxisClip, a variant used in AMR visualization, employs axis-aligned clipping modes to manage large-scale simulations [S3, unofficial].

## Sources
[S1] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume I : User’s Guide, https://doi.org/10.6028/nist.sp.1017-1, fetched 2026-10-26
[S2] Direct Volume Rendering with Shading via Three- ..., https://www.cg.tuwien.ac.at/~bruckner/ss2004/seminar/A1a/VanGelder1996%20-%20Direct%20Volume%20Rendering%20with%20Shading%20via%20Three-Dimensional%20Textures.pdf, fetched 2026-10-28
[S3] Efficient visualization and analysis of large-scale, tree-based, adaptive mesh refinement simulations with rectilinear geometry, https://cea.hal.science/cea-03501320v1, fetched 2026-10-26 (unofficial)
