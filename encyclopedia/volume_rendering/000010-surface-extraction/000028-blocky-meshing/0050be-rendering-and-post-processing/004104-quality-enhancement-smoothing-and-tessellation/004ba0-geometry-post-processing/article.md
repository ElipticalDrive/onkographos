# Geometry Post-Processing

Also called: Midpoint Displacement, Triangle Strip Grouping

## Overview
Geometry Post-Processing applies smoothing, synthetic detail generation, and topological cleanup to block-like meshes extracted from volumetric data to improve visual quality and rendering performance [S1, unofficial][S2, unofficial][S3]. It differs from sibling methods like crack filling by encompassing a broader pipeline that includes cache-optimal triangle strip generation and recursive T-junction removal [S1, unofficial][S2, unofficial].

## How it works

### Inputs and Outputs
*   **Input:** A coarse, block-like triangular mesh derived from volumetric data (e.g., voxel data or CT/MRI scans) [S1, unofficial][S3].
*   **Output:** A smoothed, topologically clean mesh suitable for real-time rendering or visualization [S1, unofficial][S3]. Texturing is applied contextually to meet perceptual requirements in medical or VR applications [S3].

### Data Structures
*   **Mesh:** A collection of vertices, edges, and triangles. Rectangular faces are represented by four edges for T-junction processing [S2, unofficial].
*   **Connectivity Graph:** Stores surface-to-surface connectivity information used for triangle strip grouping [S1, unofficial].

### Steps

1.  **Laplacian Smoothing:** Apply Laplacian filtering to the mesh vertices to reduce the block-like appearance caused by initial surface subdivision [S1, unofficial].
    *   *Pitfall:* Low voxel resolutions with many subdivision levels cause smoothing errors near specific voxel patterns [S1, unofficial]. A simple search-and-replace filter detects these critical patterns and replaces them with corrected configurations to stabilize the result [S1, unofficial].

2.  **Random Midpoint Displacement:** Add synthetic details to the geometry to make terrain or surfaces look more natural [S1, unofficial].

3.  **Triangle Strip Grouping:** Group all surfaces into triangle strips to enable cache-optimal rendering [S1, unofficial]. This is achieved via a depth-first search (DFS) that utilizes surface-to-surface connectivity information [S1, unofficial].

4.  **T-Junction Removal (Recursive Splitting):** Eliminate T-junctions in the mesh by splitting rectangular quads into triangles based on edge intersections [S2, unofficial]. Start with four edges for each rectangular face [S2, unofficial]. Segment the edges at locations where T-junctions occur to determine required vertex positions [S2, unofficial]. Recursively split the polygon into two smaller polygons [S2, unofficial].
    *   **Base Case:** If the polygon has 3 points, return a triangle [S2, unofficial].
    *   **Recursive Case:** Choose the split that results in an aspect ratio closest to 1 to avoid long, skinny triangles [S2, unofficial].
    *   *Result:* The resulting mesh contains a specific number of triangles (e.g., 4,408 in the cited example) [S2, unofficial].

5.  **Mesh Optimization and Smoothing (Visualization Context):** For medical or complex geometric structures, apply optimization and simplification operations to prepare the mesh for real-time manipulation [S3]. Relax the whole mesh area paved by rough triangle faces with a mesh smoothing algorithm [S3]. Produce and assign realistic textures to the virtual model to meet perceptual requirements [S3]. CT and MRI technologies do not provide color information, making optimization, correction, refinement, smoothing, mapping, and materialization mandatory tasks [S3].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def geometry_post_processing(mesh, alpha=0.5, displacement_scale=0.1):
    # Step 1: Laplacian Smoothing
    for vertex in mesh.vertices:
        neighbor_sum = sum(n.position for n in vertex.neighbors)
        neighbor_count = len(vertex.neighbors)
        if neighbor_count > 0:
            new_pos = neighbor_sum / neighbor_count
            vertex.position = vertex.position * (1 - alpha) + new_pos * alpha
    # Pitfall: Fix smoothing errors in low-res voxels
    # Search for specific critical patterns in the mesh/voxel boundary and replace them [S1, unofficial]
    # (The exact pattern definition and replacement logic are not provided in the sources)

    # Step 2: Random Midpoint Displacement
    for edge in mesh.edges:
        midpoint = (edge.v1.position + edge.v2.position) / 2.0
        midpoint += displacement_scale * random.uniform(-1, 1)
        # Insert new vertex or displace existing geometry based on midpoint [G]

    # Step 3: T-Junction Removal
    for face in mesh.faces:
        if face.is_quad():
            edges = face.edges
            # Segment edges at T-junction locations to determine vertex positions [S2, unofficial]
            split_points = [e.midpoint() for e in edges] # Geometric intersection logic not provided in sources
            # Recursively split polygon into two smaller polygons [S2, unofficial]
            triangles = []
            if len(face.vertices) == 3:
                triangles.append(face.vertices) # Base case: return triangle [S2, unofficial]
            else:
                # Recursive case: choose split with aspect ratio closest to 1 to avoid long, skinny triangles [S2, unofficial]
                # (Exact recursive splitting algorithm is not provided in the sources)
                pass
            mesh.replace_face(face, triangles)

    # Step 4: Triangle Strip Grouping
    visited = set()
    strips = []
    for face in mesh.faces:
        if face not in visited:
            strip = []
            dfs_stack = [face]
            while dfs_stack:
                current_face = dfs_stack.pop()
                if current_face not in visited:
                    visited.add(current_face)
                    strip.append(current_face)
                    for neighbor in current_face.neighbors:
                        if neighbor not in visited:
                            dfs_stack.append(neighbor)
            strips.append(strip)

    return mesh, strips
```

## Subtopics

### [Gaussian Smoothing for Reconstructed Geometry](20749-gaussian-smoothing-for-reconstructed-geometry.md)
Gaussian smoothing for reconstructed geometry is a post-processing step applied to raw reconstructed geometry to mitigate roughness artifacts caused by inaccurate segmentation masks. It differs from Laplacian smoothing by using a Gaussian kernel for weighted averaging, which can preserve edges better depending on the variance parameter [G]. It is chosen when the input geometry suffers from noise due to segmentation inaccuracies rather than just voxel blockiness. See [Gaussian Smoothing for Reconstructed Geometry](20749-gaussian-smoothing-for-reconstructed-geometry.md).

### [Geometric Mesh Refinement](21382-geometric-mesh-refinement.md)
Geometric Mesh Refinement is a post-processing step that creates a high-detail geometric mesh from a coarse mechanical mesh by refining edges and triangles based on normal angle differences. It solves the problem of insufficient surface resolution in implicit surface rendering by adaptively subdividing triangles where the surface curvature is high. Unlike red-green schemes which may not be anisotropic, this method produces anisotropic geometry suited to curvature directions, though it can introduce "ghost" points (T-vertices) in specific split cases. See [Geometric Mesh Refinement](21382-geometric-mesh-refinement.md).

### T-Junction Removal via Recursive Splitting
A post-processing step to eliminate T-junctions in the mesh by splitting rectangular quads into triangles based on edge intersections [S2, unofficial]. It starts with four edges for each rectangular face, segments them at T-junction locations, and recursively splits the polygon into two smaller polygons until triangles are formed [S2, unofficial]. The split is chosen to maximize aspect ratio (closest to 1) to avoid skinny triangles [S2, unofficial]. T-junctions are removed because they can be problematic for rendering pipelines [S2, unofficial].

### Mesh Optimization and Smoothing for Visualization
A post-processing step applying optimization and simplification operations to prepare complex geometric structures for real-time manipulation and perceptual acceptance [S3]. It involves relaxing the mesh area paved by rough triangle faces and assigning realistic textures [S3]. Unlike mixed photogrammetry and video technologies, CT/MRI technologies do not provide color information, making optimization, correction, refinement, smoothing, mapping, and materialization mandatory tasks [S3].

## Operating characteristics

*   **Time Complexity:** Triangle strip grouping using DFS is generally linear with respect to the number of faces. T-junction removal offers a thousand-fold improvement over the naive approach [S2, unofficial]. Smoothing and displacement operations scale linearly with the number of vertices and edges.
*   **Memory Complexity:** Higher than conventional heightmap-based methods (e.g., geometry clip-maps) because it is based on full volume data [S1, unofficial]. The triangle strip grouping uses only 2% of the memory of visible-faces approaches [S2, unofficial].
*   **Performance:** Groups surfaces into triangle strips for cache-optimal rendering [S1, unofficial]. Visual quality is greatly improved by smoothing and displacement [S1, unofficial].
*   **Strengths:** Effective at removing blocky artifacts, improving rendering speed, and adding naturalistic detail.
*   **Limitations:** Low voxel resolutions can lead to smoothing errors that require additional filtering [S1, unofficial]. T-junction removal can increase triangle count (e.g., from 1483 faces to 4,408 triangles in one example) [S2, unofficial].
*   **When to Use:** When visual quality and rendering performance are critical for blocky voxel meshes.
*   **When Not to Use:** When memory is extremely constrained and volume data cannot be fully loaded, or when the input geometry is already smooth and high-resolution.

## Background

Originating from techniques for visualizing large procedural volumetric terrains and medical imaging, Geometry Post-Processing combines methods from terrain generation (midpoint displacement) and mesh optimization (strip grouping, smoothing) [S1, unofficial][S3]. It is applied in contexts like medical visualization and virtual reality education where perceptual acceptance and real-time interaction are required [S3]. The method evolved to include T-junction removal and specific filtering for smoothing errors to handle the artifacts inherent in low-resolution volumetric data [S1, unofficial][S2, unofficial].

## Sources

[S1] Visualizing Large Procedural Volumetric Terrains Using Nested Clip-Boxes, https://waseda.repo.nii.ac.jp/records/19543, fetched 2026-10-26 (unofficial)
[S2] Voxel Rendering Techniques - Medium, https://medium.com/@fogleman/voxel-rendering-techniques-fa8d869457ca, fetched 2026-10-27 (unofficial)
[S3] A New Technique of the Virtual Reality Visualization of Complex Volume Images from the Computer Tomography and Magnetic Resonance Imaging, https://link.springer.com/chapter/10.1007/978-3-030-87595-4_28, fetched 2026-10-28
