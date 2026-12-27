# Ashida and Badla Octree Contouring
Also called: Ashida and Badla's method

## Overview
Ashida and Badla Octree Contouring extracts contours directly from octrees with adaptive resolution by identifying cycles of contour faces intersecting each octree cell and creating one vertex for each cycle [S1, unofficial]. It sets itself apart from sibling methods by avoiding uniform grids or dual hexahedral meshes, though it is computationally expensive and may still produce non-manifold edges between neighboring cells [S1, unofficial].

## How it works
**Inputs:** Not given in the sources.
**Outputs:** Not given in the sources.
**Data Structures:** Not given in the sources.
**Steps:**
1. Identify cycles of contour faces intersecting each octree cell [S1, unofficial].
2. Create one mesh vertex for each identified cycle [S1, unofficial].
**Formulas:** Not given in the sources.
**Parameters:** Not given in the sources.
**Edge Cases and Pitfalls:** Non-manifold contour edges may still appear between two neighboring cells despite claims of manifold output [S1, unofficial]. The cycle-identification process is time-consuming [S1, unofficial].

## Subtopics
[Manifold Vertex Clustering](2140-manifold-vertex-clustering.md): A topological constraint applied to vertex clustering during isosurface extraction to ensure the simplified contour remains a closed 2-manifold [S1, unofficial]. It solves the problem of non-manifold artifacts, such as edges shared by four polygons or vertices with non-disk-like neighborhoods, that arise when collapsing multiple finest-level vertices into a single representative vertex based solely on geometric error [S1, unofficial]. It extends the adaptive contouring method by adding a topological constraint to the vertex clustering step [S1, unofficial].

## Operating characteristics
* **Time Complexity:** High, due to the time-consuming cycle-identification process [S1, unofficial].
* **Memory Complexity:** Not given in the sources.
* **Measured Performance and Scaling:** Not given in the sources.
* **Strengths:** Extracts contours directly from octrees with adaptive resolution [S1, unofficial].
* **Limitations:** May produce non-manifold edges between neighboring cells; cycle-identification is time-consuming [S1, unofficial].
* **When to Use:** Scenes requiring adaptive resolution on octrees [S1, unofficial].
* **When Not to Use:** When strict manifold guarantees are required, as non-manifold edges may still appear between neighboring cells [S1, unofficial].

## Background
Proposed by Ashida and Badla as an alternative to contour simplification techniques used in Dual Contouring [S1, unofficial]. It is discussed in the context of manifold dual contouring and compared with other adaptive isosurface extraction techniques, such as Varadhan et al.'s feature-guided adaptive grid and Schaefer et al.'s dual hexahedral mesh approach [S1, unofficial].

## Sources
[S1] Manifold Dual Contouring, https://people.engr.tamu.edu/schaefer/research/dualsimp_tvcg.pdf, fetched 2026-10-27 (unofficial)
