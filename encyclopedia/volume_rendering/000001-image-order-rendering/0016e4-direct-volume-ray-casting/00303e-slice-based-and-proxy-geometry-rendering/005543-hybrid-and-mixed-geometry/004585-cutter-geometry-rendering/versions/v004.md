# Cutter Geometry Rendering

Also called: Cutter Geom

## Overview
Cutter Geometry Rendering restricts volume rendering to the interior or exterior of a specified polygonal object, effectively acting as a volumetric mask [S1]. It solves the problem of visualizing specific sub-regions of a volume without altering the underlying data [S1]. The method controls exactly where volume samples are evaluated based on the active cutter state [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Volumetric dataset, camera parameters, a polygonal mesh object (the "gizmo"), and boolean flags `usegizmo` and `invgizmo` [S1].
*   **Output:** Final image with volume samples restricted to the defined region [S1].

**Data Structures:**
*   **Gizmo:** A polygonal mesh representing the cutter boundary [S1].
*   **Ray:** Standard ray casting ray defined by origin $O$ and direction $D$ [G].

**Steps:**
1.  **Ray Initialization:** For each pixel, cast a ray into the volume [G].
2.  **Cutter Intersection Test:** Determine if the ray intersects the gizmo mesh [G].
3.  **Sampling Control:** If `usegizmo` is false, render the entire volume slab [S1]. If `usegizmo` is true, restrict rendering to the interior of the selected geometric object [S1]. If `invgizmo` is true, restrict rendering to the exterior of the cutter, including rays that do not intersect the gizmo at all [S1].
4.  **Volume Sampling:** Perform volume sampling within the active region [S1].
5.  **Fire Lights Handling:** If Fire Lights are enabled, restrict their emission calculation to points inside the cutter [S1].
6.  **Compositing:** Composite the accumulated color and opacity using the standard front-to-back over operator [G].

**Parameters:**
*   `usegizmo` (boolean): Enables the cutter geometry [S1].
*   `gizmo` (object): The polygonal mesh defining the cutter [S1].
*   `invgizmo` (boolean): Inverts the cutter logic to render outside [S1].

**Pitfalls:**
*   **Mode Conflict:** Cutter Geometry does not work when the render mode is set to "Volumetric Geometry" [S1].
*   **Refractive Artifacts:** When using a cutter for liquids contained in refractive objects, the render mode may need to be switched to "Isosurface" to avoid artifacts, as the default "Mesh" mode may fail [S1].
*   **Inversion Distinction:** `invgizmo` is not equivalent to using a mesh with inverted normals; it specifically includes rays that miss the cutter entirely [S1].

## Subtopics

### Unified Cutting Tool Framework
A general framework for implementing various cutting tools by defining sampling intervals $[a, b]$ using functions $f_a$ and $f_b$ [S2]. Cutting tools are implemented by specifying $f_a$ and $f_b$ to determine the start and end of the sampling interval along the ray [S2]. The functions $f_a$ and $f_b$ can depend on geometry only or in combination with voxel properties [S2]. This framework models planar sections, volumetric cutting objects, oblique and curved sectioning, and sub-volume selection [S2]. It is chosen when interactive inspection of inner structures or multimodal data alignment is required [S2]. Closest Vessel Projection (CVP) is implemented by setting $f_a$ to the first intersection point with the volume ($r_1$) and $f_b$ based on a voxel property such as vessel boundary density [S2].

## Operating characteristics
*   **Performance:** Reported to be 20-30% faster than the Spherical sampling option in the context of the FireSmoke renderer [S1].
*   **Limitations:** Incompatible with "Volumetric Geometry" render mode [S1].
*   **Quality:** Visual quality depends on the underlying sampling method; Spherical sampling offers smoother fluid appearance at low resolutions but converges with Linear sampling at high resolutions [S1].

## Background
Cutter Geometry is a feature within the Phoenix for 3ds Max (FireSmoke) rendering pipeline [S1]. It is designed for visual effects workflows involving fluid simulation and fire, allowing artists to isolate specific parts of a volumetric simulation for rendering or lighting calculations [S1]. The Unified Cutting Tool Framework, which generalizes this concept, was proposed for multimodal medical image visualization to allow interactive inspection of inner structures [S2].

## Sources
[S1] FireSmoke Rendering - Phoenix for 3ds Max, https://documentation.chaos.com/space/PHX4MAX/124396558, fetched 2026-10-27
[S2] Visualizing inner structures in multimodal volume data, https://doi.org/10.1109/sibgra.2002.1167123, fetched 2026-10-27
