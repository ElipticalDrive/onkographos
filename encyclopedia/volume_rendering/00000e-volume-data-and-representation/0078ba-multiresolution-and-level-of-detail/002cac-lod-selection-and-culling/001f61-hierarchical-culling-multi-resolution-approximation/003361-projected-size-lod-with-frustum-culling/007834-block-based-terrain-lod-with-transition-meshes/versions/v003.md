# Block-based Terrain LOD with Transition Meshes

Also called: Block-based terrain rendering, Terrain LOD culling, Transition Rendering (Octree LOD)

## Overview
A rendering technique using an octree of $16 \times 16 \times 16$ cell blocks to manage terrain Level of Detail (LOD), where each level corresponds to a separate mesh resolution [S1, unofficial]. It solves the problem of seamless stitching between meshes of different resolutions by using transition cells and dual-vertex boundary positions [S1, unofficial]. It sets itself apart from simple distance-based LOD by explicitly managing geometric continuity at block boundaries through conditional rendering of transition meshes [S1, unofficial].

## How it works
**Inputs:**
*   Octree structure of terrain blocks ($16 \times 16 \times 16$ cells per block) [S1, unofficial].
*   Camera position and view frustum [S1, unofficial].
*   LOD threshold parameter (projected size) [S1, unofficial].

**Outputs:**
*   Rendered terrain mesh composed of primary meshes and conditional transition meshes [S1, unofficial].

**Data Structures:**
*   **Block Node:** Contains visibility status, LOD level, and references to 8 child blocks [S1, unofficial].
*   **Mesh Parts:** Each non-highest-resolution block mesh consists of up to 7 distinct parts: one primary mesh and up to six transition meshes (one per face where nontrivial transition cells occur) [S1, unofficial].
*   **Vertex Buffer (Boundary Regular Cells):** Stores two positions per vertex on the boundary of low-resolution blocks: `primary_position` (used when adjacent blocks are at the same LOD) and `secondary_position` (used when adjacent blocks are at different LODs) [S1, unofficial].

**Steps:**
1.  Traverse the octree and cull any block not intersecting the view frustum along with its entire subtree [S1, unofficial].
2.  For each visible block, calculate its projected size in the viewport [S1, unofficial].
3.  If the projected size falls below the threshold value, render the block and skip its subtree [S1, unofficial].
4.  During traversal, each selected block determines which of its siblings in the octree are also selected for rendering [S1, unofficial].
5.  If adjacent blocks are at the same LOD, render regular cells normally with no transition cells [S1, unofficial].
6.  If adjacent blocks are at different LODs, regular cells in the lower LOD block must be scaled in one or more directions to make space for transition cells [S1, unofficial].
7.  Disable transition cells along boundaries with non-rendered siblings [S1, unofficial].
8.  Render the primary mesh always, and conditionally render the transition meshes only when adjacent blocks are at different LODs [S1, unofficial].
9.  For boundary vertices in low-resolution blocks, select `primary_position` if no transition cells are active on that face, or `secondary_position` if transition cells are active [S1, unofficial].
10. Secondary positions are calculated by linearly transforming primary positions inside boundary cells so the full-size cell is scaled to a smaller size, allowing space for one to three transition cells depending on the vertex's location relative to block edges and corners [S1, unofficial].

**Formulas:**
Let $C$ be the side length of a full-resolution regular cell. The width of an adjacent transition cell is $T = C/2$ [S1, unofficial].
The secondary vertex position $P_{sec}$ is derived from the primary position $P_{pri}$ via a linear scaling transformation $P_{sec} = P_{pri} \times s$, where the scale factor $s$ depends on the vertex's geometric location (edge or corner) to accommodate 1 to 3 transition cells [S1, unofficial].

**Parameters:**
*   **Threshold Value:** Configurable parameter controlling at what distances LOD transitions occur [S1, unofficial]. Typical values are not given in the sources.

**Edge Cases:**
*   Internal edges of regular cells may lie entirely on boundaries (e.g., secondary triangulations for specific classes), forming saddle-like surfaces in the local region [S1, unofficial].

## Subtopics

### [Vertex Position Selection for LOD Boundaries](23890-vertex-position-selection-for-lod-boundaries.md)
A procedure to select between primary and secondary vertex positions based on the rendering status of adjacent blocks to ensure smooth surface stitching at Level of Detail (LOD) boundaries. It resolves the geometric discontinuities that arise when transition cells are used to bridge meshes of different resolutions, ensuring that vertices on the boundary of a transition region adopt the correct position to maintain surface continuity.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Efficiently selects proper levels of detail for the entire terrain surface and culls invisible subtrees [S1, unofficial].
*   **Limitations:** Requires blocks to be aware of sibling rendering status and pre-computation of secondary vertex positions and transition meshes [S1, unofficial].
*   **When to Use:** Large terrain surfaces requiring multiple mesh resolutions [S1, unofficial].
*   **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
*   **Origin:** Not given in the sources [S1, unofficial].
*   The method uses an octree hierarchy where each block contains exactly eight blocks of the next-highest resolution [S1, unofficial].
*   It addresses the challenge of rendering large terrains with varying levels of detail while maintaining geometric continuity [S1, unofficial].

## Sources
[S1] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
