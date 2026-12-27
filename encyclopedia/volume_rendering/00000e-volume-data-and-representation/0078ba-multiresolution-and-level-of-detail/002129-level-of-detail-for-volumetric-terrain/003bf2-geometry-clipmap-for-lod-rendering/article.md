# Geometry Clipmap for LOD Rendering
Also called: Volumetric terrain clipmap
## Overview
Geometry Clipmap for LOD Rendering is a level-of-detail technique for volumetric terrain that replaces concentric 2D rings with 3D cubical shells to reduce vertex count at distance [S1]. Unlike sibling methods that handle complex 3D mesh topologies directly or project analytic heightmaps, this method operates on world octants of LOD grids, maintaining high frame rates by rendering distant meshes with lower effective resolution [S1, 13078-nested-clip-boxes.md, 15855-analytic-heightfield-clipmap-rendering.md].
## How it works
**Inputs:** Viewer position, terrain volume data, and LOD grid hierarchy [G].
**Outputs:** Rendered mesh geometry for visible shells [G].

**Data Structures:**
*   **LOD Grids:** A hierarchy of volumetric grids where resolution decreases with level [S1].
*   **World Octant:** A cubic region of the terrain defined by its position in the world octree [S1].
*   **Shell:** A cubical volume centered on the viewer, composed of multiple world octants from a specific LOD level [S1].
*   **Octant Key List:** A list of identifiers for world octants currently contained within each shell [S1].
*   **Task Queues:** Two separate queues for volume modification and contouring (mesh generation) [S1].

**Steps:**
1.  **Shell Definition:** Define $N$ concentric cubical shells around the viewer [S1]. The farther away a shell is from the viewer, the higher its LOD level [S1]. The thickness of each shell is a user-adjustable parameter [S1].
2.  **Key Generation:** For each shell, generate a new list of world octant keys that currently fall within that shell's boundaries based on the viewer's position [S1].
3.  **Update Detection:** Compare the new key lists with the current lists for each shell to identify octants that have entered or left the shell [S1].
4.  **Task Queue Management:** Add tasks for newly entered octants to the appropriate queues [S1]. Volume modification tasks take precedence over contouring tasks [S1].
5.  **Mesh Generation:** For each octant in a shell at LOD $L > 0$, create mesh data using local CSG (Constructive Solid Geometry) queues [S1]. The process is identical across all LOD grids, relying on local data availability rather than global accumulation [S1]. Octants at LOD $L$ use data from the underlying volume to create meshes with lower effective resolution [S1].
6.  **Rendering:** Render the generated meshes for all active shells [G].

**Formulas:**
*   $N$: Number of concentric shells [S1].
*   $L$: LOD level, where higher $L$ corresponds to greater distance from the viewer [S1].
*   $T$: Shell thickness, adjustable by the user [S1].

**Parameters:**
*   **Shell Thickness ($T$):** Adjustable by the user [S1].
*   **LOD Levels:** Determined by distance from the viewer, with higher LODs assigned to farther shells [S1].

**Pitfalls:**
*   **Data Accumulation:** It is not feasible to accumulate data from lower LOD grids into a higher LOD grid octant [S1]. Resampling an octant at LOD 8 would require data from $8^7 - 1 = 2,097,152$ child octants from lower levels, leading to exponential processing requirements [S1].

## Subtopics

### [Nested Clip-Boxes](13078-nested-clip-boxes.md)
Caches polygonal mesh geometry in nested cubic volumes centered on the viewpoint to solve real-time visualization of arbitrary-sized 3D terrain functions. Unlike this method, which operates on 2D heightmaps with regular grids, it handles complex, rapidly changing 3D mesh topologies derived directly from volumetric data. Choose it when rendering requires dynamic 3D mesh topology updates rather than static heightmap projections.

### [Analytic Heightfield Clipmap Rendering](15855-analytic-heightfield-clipmap-rendering.md)
Renders distant terrain using nested clipmap rings derived from an analytic heightfield, extending visibility beyond the actively meshed voxel range. Unlike this method's fixed octant shells, it projects analytic heightmaps onto geometry clipmap rings and masks them where voxel chunks are meshed, allowing distant mountain ranges to remain visible. Choose it when terrain extends far beyond the procedural mesh generation bounds.

## Operating characteristics
*   **Time Complexity:** Update time scales with the number of octants entering or leaving shells and the cost of local contouring operations [G]. Avoiding cross-LOD data accumulation keeps per-octant processing constant relative to LOD level, provided target LOD data is available [S1].
*   **Memory Complexity:** Proportional to the number of active octants stored across all shells [G].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Performance degrades linearly with the number of active shells and octants, but remains stable as viewer movement triggers only incremental key-list updates [S1].
*   **Strengths:** Reduces vertex count for distant terrain, making it GPU-friendly and suitable for real-time rendering without preprocessing [S1]. Handles infinite procedural terrain [G].
*   **Limitations:** Requires careful management of separate task queues and cannot leverage lower-LOD data due to exponential resampling costs [S1].
*   **When to use:** Real-time rendering of large-scale volumetric terrain where performance is critical and terrain is procedurally generated [G].
*   **When not to use:** When complex 3D mesh topology changes are frequent and cannot be handled by local CSG queues, or when cross-LOD data reuse is required [G].

## Background
Originated in WebGL-based volumetric terrain rendering [S1]. The method adapts conventional 2D geometry clipmaps (concentric rings) to 3D by using cubical shells composed of world octants [S1]. It is part of a broader effort to enable real-time visualization of arbitrary-sized 3D terrain functions [S1].

## Sources
[S1] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
