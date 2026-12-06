# Surface Subdivision

Also called: 4-to-1 Subdivision, Loop Subdivision (basic step)

## Overview
Surface Subdivision is a mesh refinement technique that increases mesh density by subdividing each triangle into four smaller triangles by connecting the midpoints of its edges [S1]. It is used to produce smoother surfaces when combined with the surfaceSmoothing option [S1].

## How it works
**Inputs:** A triangular mesh (vertices and faces); an integer `subdivisionLevels` ($j$) [S1].
**Outputs:** A refined triangular mesh with $4^j$ times the original number of triangles [S1].

**Data Structures:**
*   `vertices`: List of 3D coordinates [G].
*   `faces`: List of triplets of vertex indices [G].
*   `edge_midpoints`: Map from normalized edge keys to new vertex indices [G].

**Steps:**
1.  Initialize the current mesh with the input vertices and faces [G].
2.  Repeat $j$ times (where $j$ is `subdivisionLevels`): for each existing triangle, find the midpoints of its three edges; create four new triangles using the original vertices and the three new midpoint vertices [S1].

**Formulas:**
*   Midpoint position: $p = 0.5 \times (v_1 + v_2)$ [S3, unofficial].
*   Triangle count factor: $4^j$ [S1].

**Parameters:**
*   `subdivisionLevels` ($j$): Number of times to subdivide. Default is 1 [S1].

**Edge Cases and Pitfalls:**
*   Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def surface_subdivision(vertices, faces, subdivision_levels):
    current_vertices = list(vertices)
    current_faces = list(faces)
    
    for _ in range(subdivision_levels):
        new_vertices = []
        new_faces = []
        edge_midpoint_map = {}
        
        for v1, v2, v3 in current_faces:
            edges = [(v1, v2), (v2, v3), (v3, v1)]
            for u, v in edges:
                key = (min(u, v), max(u, v))
                if key not in edge_midpoint_map:
                    p1 = current_vertices[u]
                    p2 = current_vertices[v]
                    midpoint = [(p1[i] + p2[i]) * 0.5 for i in range(3)]
                    edge_midpoint_map[key] = len(current_vertices) + len(new_vertices)
                    new_vertices.append(midpoint)
            m12 = edge_midpoint_map[(min(v1, v2), max(v1, v2))]
            m23 = edge_midpoint_map[(min(v2, v3), max(v2, v3))]
            m31 = edge_midpoint_map[(min(v3, v1), max(v3, v1))]
            new_faces.append([v1, m12, m31])
            new_faces.append([v2, m23, m12])
            new_faces.append([v3, m31, m23])
            new_faces.append([m12, m23, m31])
            
        current_vertices.extend(new_vertices)
        current_faces = new_faces
        
    return current_vertices, current_faces
```

## Subtopics

### Nonlinear Subdivision
A technique used when rendering datasets with higher-order elements to set the subdivision level for triangulating them [S2]. Higher values produce smoother edges at the cost of more triangles and increased rendering time [S2].

### Midpoint Subdivision
A simple subdivision scheme that places new vertices at the midpoint of edges, preserving planarity [S3, unofficial]. For any edge, the new vertex position is computed as $p = 0.5 \times (v_1 + v_2)$ [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Each iteration processes all current triangles [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Rendering time increases with the number of triangles [S2].
*   **Strengths:** Simple to implement; effectively increases mesh density [S1].
*   **Limitations:** Can lead to very large meshes if $j$ is high [S1].
*   **When to use:** When visual smoothness is required for triangular meshes [S1].
*   **When not to use:** When memory or rendering performance is critical and high triangle counts are prohibitive [S2].

## Background
Surface Subdivision is implemented in visualization tools such as UCSF ChimeraX and ParaView [S1, S2]. In ChimeraX, it is controlled by the `subdivideSurface` and `subdivisionLevels` commands, often used in conjunction with `surfaceSmoothing` [S1]. In ParaView, it is relevant for rendering higher-order elements via the `Nonlinear Subdivision Level` property [S2].

## Sources
[S1] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
[S2] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
[S3] prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, https://github.com/prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, fetched 2026-10-26 (unofficial)
