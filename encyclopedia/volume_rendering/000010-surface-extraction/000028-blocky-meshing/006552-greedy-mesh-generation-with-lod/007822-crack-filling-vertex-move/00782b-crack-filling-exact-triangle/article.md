# Crack Filling: Exact Triangle


## Overview
Crack Filling: Exact Triangle eliminates visual cracks that appear at the boundaries between adjacent terrain meshes of different levels of detail (LOD) during surface extraction [S1, unofficial]. It solves the geometric discontinuity by inserting a single triangle that connects existing vertices from both the higher and lower LOD meshes [S1, unofficial]. Unlike [Crack Filling: Vertex Move](23898-crack-filling-vertex-move.md), which alters vertex positions to merge boundaries, this method preserves the original geometry of both LODs but introduces severe shading discontinuities due to the resulting triangle's orientation [S1, unofficial].

## How it works
**Inputs:** Two adjacent terrain mesh boundaries representing different LODs [S1, unofficial].
**Outputs:** A modified mesh with a single triangle inserted to fill the crack [S1, unofficial].
**Data Structures:** Vertices are stored as 3D coordinates; the crack is defined by the spatial gap between the boundary edges of the two LODs [G].
**Steps:**
1. Identify the vertices on the boundary edge of the higher-detail mesh (LOD-H) adjacent to the crack [G].
2. Identify the corresponding vertices on the boundary edge of the lower-detail mesh (LOD-L) adjacent to the crack [G].
3. Select existing vertices from both LOD-H and LOD-L that form the corners of the crack gap [G].
4. Fill the crack precisely with a single new triangle using these selected vertices [S1, unofficial].
5. Add the new triangle to the mesh [G].
**Formulas:** Not given in the sources.
**Parameters:** Not given in the sources.
**Edge Cases and Pitfalls:** The new triangle's normal vector points horizontally, contrasting starkly with the normal vectors of the surrounding triangles, creating serious difficulties for texturing and shading [S1, unofficial].

## Subtopics

### Crack Filling: Skirt
Attaches extra triangles to the higher-detail mesh that extend straight downward far enough to ensure the crack is completely hidden [S1, unofficial]. It exhibits shading problems similar to the exact triangle method due to horizontal normals [S1, unofficial]. What sets it apart from its siblings and when to choose it are not given in the sources.

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources.
**Measured Performance:** Not given in the sources.
**Scaling:** Not given in the sources.
**Strengths and Limitations:** Preserves original vertex positions but suffers from horizontal normal shading artifacts [S1, unofficial].
**When to Use:** Not given in the sources.
**When Not to Use:** Not given in the sources.

## Background
Discussed in the context of voxel-based terrain rendering for real-time virtual simulations [S1, unofficial].

## Sources
[S1] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
