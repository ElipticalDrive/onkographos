# Geometry Post-Processing

Also called: Midpoint Displacement, Triangle Strip Grouping

## Overview
Geometry Post-Processing is a suite of techniques applied to raw, block-like meshes extracted from volumetric data to improve visual quality, rendering performance, and perceptual realism [S1, unofficial]. It addresses the artifacts inherent in low-resolution voxel conversions, such as stair-stepping and T-junctions, by applying smoothing, synthetic detail generation, and topological cleanup [S1, unofficial][S2, unofficial]. Unlike sibling methods that focus solely on crack filling or specific smoothing kernels, this method encompasses a broader pipeline including cache-optimal strip generation and terrain-specific displacement [S1, unofficial].

## How it works

### Inputs and Outputs
*   **Input:** A coarse, block-like triangular mesh derived from volumetric data (e.g., voxel data or CT/MRI scans) [S1, unofficial][S3].
*   **Output:** A smoothed, topologically clean, and potentially texturized mesh suitable for real-time rendering or visualization [S1, unofficial][S3].

### Data Structures
*   **Mesh:** A collection of vertices and triangles. In the context of T-junction removal, rectangular faces are represented by four edges [S2, unofficial].
*   **Connectivity Graph:** Used for triangle strip grouping, storing surface-to-surface connectivity information [S1, unofficial].

### Steps

1.  **Laplacian Smoothing:** Apply Laplacian filtering to the mesh vertices to reduce the block-like appearance caused by initial surface subdivision [S1, unofficial].
    *   *Pitfall:* Low voxel resolutions with many subdivision levels can cause smoothing errors near specific voxel patterns [S1, unofficial]. A simple search-and-replace filter detects these critical patterns (e.g., specific local vertex configurations) and replaces them with corrected configurations to stabilize the result [S1, unofficial].

2.  **Random Midpoint Displacement:** Add synthetic details to the geometry to make terrain or surfaces look more natural and less artificial [S1, unofficial]. This step introduces fractal-like details by displacing midpoints of edges or faces based on a random noise function [S1, unofficial].

3.  **Triangle Strip Grouping:** Group all surfaces into triangle strips to optimize rendering performance [S1, unofficial].
    *   This is achieved via a depth-first search (DFS) that utilizes surface-to-surface connectivity information [S1, unofficial].
    *   This approach offers a significant improvement over naive approaches and uses only a small fraction of the memory required by visible-faces approaches [S2, unofficial].

4.  **T-Junction Removal (Recursive Splitting):** Eliminate T-junctions in the mesh to ensure topological correctness [S2, unofficial].
    *   Start with four edges for each rectangular face [S2, unofficial].
    *   Segment the edges at locations where T-junctions occur to determine required vertex positions [S2, unofficial].
    *   Recursively split the polygon into two smaller polygons [S2, unofficial].
    *   **Base Case:** If the polygon has 3 points, return a triangle [S2, unofficial].
    *   **Recursive Case:** Choose the split that results in an aspect ratio closest to 1 to avoid long, skinny triangles [S2, unofficial].
    *   *Result:* The resulting mesh contains a specific number of triangles (e.g., 4,408 in the cited example) [S2, unofficial].

5.  **Mesh Optimization and Smoothing (Visualization Context):** For medical or complex geometric structures, apply optimization and simplification operations to prepare the mesh for real-time manipulation [S3].
    *   Relax the whole mesh area paved by rough triangle faces with a mesh smoothing algorithm [S3].
    *   Produce and assign realistic textures to the virtual model to meet perceptual requirements [S3].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def geometry_post_processing(mesh, voxel_data=None):
    """
    Applies post-processing steps to a block-like mesh.
    """
    # Step 1: Laplacian Smoothing
    mesh = laplacian_smooth(mesh)
    
    # Pitfall Handling: Fix smoothing errors in low-res voxels
    mesh = fix_smoothing_errors(mesh, voxel_data)
    
    # Step 2: Random Midpoint Displacement (if terrain/natural look desired)
    mesh = random_midpoint_displacement(mesh)
    
    # Step 3: T-Junction Removal (if topological cleanliness required)
    mesh = remove_t_junctions(mesh)
    
    # Step 4: Triangle Strip Grouping (for rendering optimization)
    strips = group_into_triangle_strips(mesh)
    
    return mesh, strips

def laplacian_smooth(mesh):
    """
    Applies Laplacian filtering to smooth the mesh.
    """
    for vertex in mesh.vertices:
        # Calculate average position of neighbors
        neighbor_sum = sum(n.position for n in vertex.neighbors)
        neighbor_count = len(vertex.neighbors)
        if neighbor_count > 0:
            new_pos = neighbor_sum / neighbor_count
            # Blend original and smoothed position (relaxation factor)
            vertex.position = blend(vertex.position, new_pos, alpha=0.5)
    return mesh

def fix_smoothing_errors(mesh, voxel_data):
    """
    Detects and replaces problematic voxel patterns that cause smoothing artifacts.
    """
    # Search for specific critical patterns in the mesh/voxel boundary
    # and replace them with corrected configurations.
    # Implementation depends on the specific pattern definition from [S1, unofficial].
    pass

def random_midpoint_displacement(mesh):
    """
    Adds synthetic details using random midpoint displacement.
    """
    for edge in mesh.edges:
        midpoint = (edge.v1.position + edge.v2.position) / 2.0
        # Add random displacement based on noise function
        displacement = random_noise() * scale_factor
        midpoint += displacement
        # Insert new vertex or displace existing geometry
        pass
    return mesh

def remove_t_junctions(mesh):
    """
    Removes T-junctions by recursively splitting rectangular quads.
    """
    for face in mesh.faces:
        if face.is_quad():
            edges = face.edges
            # Segment edges at T-junction locations
            split_points = find_t_junction_segments(edges)
            
            # Recursive splitting
            triangles = recursive_split(face.vertices, split_points)
            
            # Replace quad with triangles
            mesh.replace_face(face, triangles)
    return mesh

def recursive_split(vertices, split_points):
    """
    Recursively splits a polygon into triangles.
    """
    if len(vertices) == 3:
        return [vertices]
    
    # Choose split with aspect ratio closest to 1
    best_split = find_best_split(vertices, split_points)
    
    # Split polygon into two smaller polygons
    poly1, poly2 = split_polygon(vertices, best_split)
    
    return recursive_split(poly1, split_points) + recursive_split(poly2, split_points)

def group_into_triangle_strips(mesh):
    """
    Groups surfaces into triangle strips using depth-first search.
    """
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
                    # Add neighbors to stack based on connectivity
                    for neighbor in current_face.neighbors:
                        if neighbor not in visited:
                            dfs_stack.append(neighbor)
            strips.append(strip)
    return strips
```

## Subtopics

### [Gaussian Smoothing for Reconstructed Geometry](20749-gaussian-smoothing-for-reconstructed-geometry.md)
Gaussian smoothing for reconstructed geometry is a post-processing step applied to raw reconstructed geometry to mitigate roughness artifacts caused by inaccurate segmentation masks. It differs from Laplacian smoothing by using a Gaussian kernel for weighted averaging, which can preserve edges better depending on the variance parameter. It is chosen when the input geometry suffers from noise due to segmentation inaccuracies rather than just voxel blockiness. See [Gaussian Smoothing for Reconstructed Geometry](20749-gaussian-smoothing-for-reconstructed-geometry.md).

### [Geometric Mesh Refinement](21382-geometric-mesh-refinement.md)
Geometric Mesh Refinement is a post-processing step that creates a high-detail geometric mesh from a coarse mechanical mesh by refining edges and triangles based on normal angle differences. It solves the problem of insufficient surface resolution in implicit surface rendering by adaptively subdividing triangles where the surface curvature is high. Unlike red-green schemes which may not be anisotropic, this method produces anisotropic geometry suited to curvature directions, though it can introduce "ghost" points (T-vertices) in specific split cases. See [Geometric Mesh Refinement](21382-geometric-mesh-refinement.md).

### T-Junction Removal via Recursive Splitting
A post-processing step to eliminate T-junctions in the mesh by splitting rectangular quads into triangles based on edge intersections [S2, unofficial]. It starts with four edges for each rectangular face, segments them at T-junction locations, and recursively splits the polygon into two smaller polygons until triangles are formed. The split is chosen to maximize aspect ratio (closest to 1) to avoid skinny triangles. This method ensures topological correctness for rendering engines that do not support T-junctions.

### Mesh Optimization and Smoothing for Visualization
A post-processing step applying optimization and simplification operations to prepare complex geometric structures for real-time manipulation and perceptual acceptance [S3]. It involves relaxing the mesh area paved by rough triangle faces and assigning realistic textures. Unlike mixed photogrammetry and video technologies, CT/MRI technologies do not provide color information, making optimization, correction, refinement, smoothing, mapping, and materialization mandatory tasks [S3].

## Operating characteristics

*   **Time Complexity:** Triangle strip grouping using DFS is generally linear with respect to the number of faces, offering a "thousand-fold improvement" over naive approaches [S2, unofficial]. Smoothing and displacement are linear with respect to the number of vertices/edges. T-junction removal is recursive but bounded by the number of quads.
*   **Memory Complexity:** Higher than conventional heightmap-based methods (e.g., geometry clip-maps) because it is based on full volume data [S1, unofficial]. The triangle strip grouping uses only 2% of the memory of visible-faces approaches [S2, unofficial].
*   **Performance:** Significantly improves rendering performance through cache-optimal triangle strips [S1, unofficial]. Visual quality is greatly improved by smoothing and displacement [S1, unofficial].
*   **Strengths:** Effective at removing blocky artifacts, improving rendering speed, and adding naturalistic detail.
*   **Limitations:** Low voxel resolutions can lead to smoothing errors that require additional filtering [S1, unofficial]. T-junction removal can increase triangle count (e.g., from 1483 faces to 4,408 triangles in one example) [S2, unofficial].
*   **When to Use:** When visual quality and rendering performance are critical for blocky voxel meshes.
*   **When Not to Use:** When memory is extremely constrained and volume data cannot be fully loaded, or when the input geometry is already smooth and high-resolution.

## Background

Originating from techniques for visualizing large procedural volumetric terrains and medical imaging, Geometry Post-Processing combines methods from terrain generation (midpoint displacement) and mesh optimization (strip grouping, smoothing) [S1, unofficial][S3]. It was developed to address the visual and performance limitations of direct voxel-to-mesh conversion, particularly in contexts like virtual reality education and medical visualization where perceptual acceptance and real-time interaction are required [S3]. The method evolved to include T-junction removal and specific filtering for smoothing errors to handle the artifacts inherent in low-resolution volumetric data [S1, unofficial][S2, unofficial].

## Sources

[S1] Visualizing Large Procedural Volumetric Terrains Using Nested Clip-Boxes, https://waseda.repo.nii.ac.jp/records/19543, fetched 2026-10-26 (unofficial)
[S2] Voxel Rendering Techniques - Medium, https://medium.com/@fogleman/voxel-rendering-techniques-fa8d869457ca, fetched 2026-10-27 (unofficial)
[S3] A New Technique of the Virtual Reality Visualization of Complex Volume Images from the Computer Tomography and Magnetic Resonance Imaging, https://link.springer.com/chapter/10.1007/978-3-030-87595-4_28, fetched 2026-10-28
