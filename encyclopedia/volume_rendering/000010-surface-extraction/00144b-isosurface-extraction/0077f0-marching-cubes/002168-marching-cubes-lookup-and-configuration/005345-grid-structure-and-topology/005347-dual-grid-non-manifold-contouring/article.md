# Dual-Grid Non-Manifold Contouring

Also called: Dual-grid approach, Voxel-based contouring

## Overview
Dual-Grid Non-Manifold Contouring extracts non-manifold meshes from segmented volumes containing multiple materials by associating material attributes with voxel centers rather than grid cells [S1]. Unlike generalized marching cubes methods that require large lookup tables for multi-material topological cases, this approach avoids complex combinatorial logic by generating quadrilateral faces at the boundaries between adjacent voxels [S1]. It is specifically designed for scenarios with many materials where traditional cell-based contouring becomes computationally prohibitive due to the explosion of topological configurations [S1].

## How it works
The method operates on a segmented volume where each voxel is assigned a discrete material ID [S1]. The core innovation is the shift from a primal grid (where data is in cells) to a dual grid (where data is in voxels/centers), allowing boundaries to be treated as faces between voxels rather than intersections within cells [S1].

### Inputs and Outputs
*   **Input:** A 3D grid of voxels. Each voxel $v$ at integer coordinates $(i, j, k)$ holds a material attribute $m(v) \in \mathcal{M}$, where $\mathcal{M}$ is the set of material IDs [S1]. A priority ordering $P: \mathcal{M} \rightarrow \mathbb{R}$ is defined, where higher values indicate higher priority [S1].
*   **Output:** A non-manifold mesh composed of quadrilateral faces. Each face is tagged with the two material IDs of the adjacent voxels [S1]. Vertices may be duplicated to resolve topological ambiguities [S1].

### Data Structures
1.  **Voxel Grid:** A 3D array storing material IDs [S1].
2.  **Face List:** A list of quadrilaterals. Each quadrilateral is defined by geometric positions and a pair of material IDs $(m_1, m_2)$ [S1].
3.  **Vertex Map:** A mapping from geometric vertex positions to a list of "topological vertices." This handles splitting: a single geometric point may correspond to multiple distinct vertices in the mesh if it belongs to different material components [G].

### Steps
1.  **Grid Shift:** Conceptually, the hexahedral grid is shifted by half a cell width in each direction [S1]. Material attributes are associated with the centers of these shifted voxels [S1].
2.  **Face Generation:** Iterate over all pairs of adjacent voxels in the 6-neighborhood (sharing a face) [S1]. For each pair of voxels $v_a$ and $v_b$ with different material attributes $m_a \neq m_b$:
    *   Create a quadrilateral face representing the common boundary between $v_a$ and $v_b$ [S1].
    *   Tag the face with the material pair $\{m_a, m_b\}$ [S1].
3.  **Initial Vertex Creation:** For every grid cell (defined by the original primal grid structure) that is intersected by a surface component, generate one initial vertex [S1]. In the dual-grid context, this corresponds to the geometric center of the face generated in Step 2 [S1].
4.  **Ambiguity Resolution via Priority:**
    *   The method must resolve cases where multiple sheets of the same material intersect or touch, which creates topological ambiguity (e.g., should they merge or separate?) [S1].
    *   A global priority ordering $P$ of materials is established [S1].
    *   For any face between materials $m_1$ and $m_2$, the "virtual movement" direction is determined by the priority [S1]. The mesh component of the lower-priority material is virtually moved toward the higher-priority material [S1]. Since every face has two distinct materials, this direction is unique [S1].
5.  **Vertex Splitting:**
    *   Examine vertices incident to faces.
    *   If a vertex is incident to faces where the virtual movement directions are opposite (e.g., one face pulls the vertex toward material A, another toward material B), the vertex is split into multiple topological vertices, each associated with a specific mesh component [S1].
    *   **Guard:** Do not perform vertex splitting if at least one polygon (face) incident to the vertex contains both components of the split [S1]. This ensures that only quadrilateral faces are generated and prevents degenerate triangles or non-manifold edges in regions with three or more adjacent materials [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dual_grid_contouring(voxel_grid, priorities):
    """
    voxel_grid: 3D list/array of material IDs.
    priorities: dict mapping material_id -> float (higher is higher priority).
    """
    faces = []
    vertex_map = {}  # key: geometric position, value: list of (face_idx, direction_material)

    nx = len(voxel_grid)
    ny = len(voxel_grid[0])
    nz = len(voxel_grid[0][0])

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                m_v = voxel_grid[i][j][k]
                # Check 6-neighbors (only positive directions to avoid duplicates)
                for di, dj, dk in [(1,0,0), (0,1,0), (0,0,1)]:
                    ni, nj, nk = i+di, j+dj, k+dk
                    if ni < nx and nj < ny and nk < nz:
                        m_u = voxel_grid[ni][nj][nk]
                        if m_v != m_u:
                            # Face geometry: center of the shared boundary between voxels
                            center = (i + 0.5 + di*0.5, j + 0.5 + dj*0.5, k + 0.5 + dk*0.5)
                            face_idx = len(faces)
                            faces.append({'center': center, 'materials': (m_v, m_u), 'topo_vertices': []})
                            # Direction: virtual movement is toward the lower priority material
                            if priorities[m_v] > priorities[m_u]:
                                direction = m_u
                            else:
                                direction = m_v
                            if center not in vertex_map:
                                vertex_map[center] = []
                            vertex_map[center].append((face_idx, direction))

    final_faces = []
    final_vertices = []
    next_vid = 0

    for center, incident_info in vertex_map.items():
        directions = set(d for _, d in incident_info)

        # Guard: Do not split if any incident face spans both split components (prevents non-quadrilateral faces in 3+ material regions) [S1].
        # In this face-based generation, each face only has one direction, so it naturally cannot span both components.
        # We split only if directions differ.
        if len(directions) > 1:
            # Split vertex into multiple topological vertices
            dir_to_vid = {}
            for d in directions:
                dir_to_vid[d] = next_vid
                final_vertices.append(center)
                next_vid += 1
            for face_idx, d in incident_info:
                faces[face_idx]['topo_vertices'].append(dir_to_vid[d])
        else:
            # No split needed
            vid = next_vid
            final_vertices.append(center)
            next_vid += 1
            for face_idx, _ in incident_info:
                faces[face_idx]['topo_vertices'].append(vid)

    for face in faces:
        final_faces.append({'vertices': face['topo_vertices'], 'materials': face['materials']})

    return final_faces, final_vertices
```

### Parameters and Edge Cases
*   **Priority Ordering:** The method requires a total ordering of materials. If priorities are not defined, the topology is ambiguous [S1].
*   **Three or More Materials:** In regions where three or more materials meet, the simple face-based generation may produce vertices incident to faces with conflicting directions. The guard condition (do not split if a polygon contains both components) prevents the generation of non-quadrilateral faces [S1].
*   **Precision:** The method relies on discrete material IDs and geometric face centers. Topological decisions are made via integer comparisons and priority lookups, avoiding interpolation during the contouring phase [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxel faces, i.e., $O(N)$ where $N$ is the number of voxels, as each voxel face is processed once [G].
*   **Memory Complexity:** Linear with respect to the number of surface faces. The vertex map may increase memory usage if significant vertex splitting occurs [G].
*   **Strengths:** Avoids the combinatorial explosion of lookup tables required for multi-material marching cubes. For 3 materials, generalized marching cubes requires 58 topological triangulations, whereas this method uses a uniform quadrilateral generation scheme [S1].
*   **Limitations:** The resulting mesh is non-manifold. It requires a post-processing fairing step (e.g., Laplacian smoothing) to improve geometric quality, as the initial mesh may have irregular valences and geometry [S1]. It is not suitable for continuous scalar fields without segmentation [S1].

## Background
The method was proposed for extracting non-manifold meshes from segmented volumes with multiple materials [S1]. It was developed to overcome the limitations of generalized marching cubes [HSSZ97], which requires large lookup tables for multi-material cases (58 cases for 3 materials vs. 14 for binary) [S1]. The approach builds on the concept of dual grids used in earlier works [Gib98, Nie04] but adapts it specifically for multi-material contouring with priority-based ambiguity resolution [S1].

## Sources
[S1] Non-manifold Mesh Extraction from Time-varying Segmented Volumes used for Modeling a Human Heart, https://doi.org/10.2312/vissym/eurovis05/199-206, fetched 2026-10-26
