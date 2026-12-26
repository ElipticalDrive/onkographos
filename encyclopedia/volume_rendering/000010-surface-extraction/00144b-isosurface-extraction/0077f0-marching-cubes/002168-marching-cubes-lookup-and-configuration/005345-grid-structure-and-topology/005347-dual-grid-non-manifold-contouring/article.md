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
2.  **Face List:** A list of quadrilaterals. Each quadrilateral is defined by geometric positions, a pair of material IDs $(m_1, m_2)$, and a virtual movement direction [S1].
3.  **Vertex Map:** A mapping from primal cell centers to a list of face indices, used to group incident faces for vertex splitting [G].

### Steps
1.  **Grid Shift:** Conceptually, the hexahedral grid is shifted by half a cell width in each direction [S1]. Material attributes are associated with the centers of these shifted voxels [S1].
2.  **Face Generation:** Iterate over all pairs of adjacent voxels in the 6-neighborhood (sharing a face) [S1]. For each pair of voxels $v_a$ and $v_b$ with different material attributes $m_a \neq m_b$:
    *   Create a quadrilateral face representing the common boundary between $v_a$ and $v_b$ [S1].
    *   Tag the face with the material pair $\{m_a, m_b\}$ [S1].
3.  **Initial Vertex Creation:** For every primal grid cell intersected by a surface component, generate one initial vertex [S1]. In the dual-grid formulation, this vertex is positioned at the center of the primal grid cell [S1].
4.  **Ambiguity Resolution via Priority:**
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
    voxel_grid: 3D array of material IDs.
    priorities: dict mapping material_id -> float (higher is higher priority).
    """
    nx, ny, nz = voxel_grid.shape
    faces = []
    cell_to_faces = {}

    # Step 2: Face Generation
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                m_v = voxel_grid[i, j, k]
                # Check 6-neighbors (positive directions only)
                for di, dj, dk in [(1,0,0), (0,1,0), (0,0,1)]:
                    ni, nj, nk = i+di, j+dj, k+dk
                    if ni < nx and nj < ny and nk < nz:
                        m_u = voxel_grid[ni, nj, nk]
                        if m_v != m_u:
                            # Face geometry: center of the shared boundary
                            center = (i + 0.5 + di*0.5, j + 0.5 + dj*0.5, k + 0.5 + dk*0.5)
                            # Determine virtual movement direction (toward lower priority)
                            direction = m_u if priorities[m_v] > priorities[m_u] else m_v
                            f_idx = len(faces)
                            faces.append({
                                'center': center, 
                                'materials': (m_v, m_u), 
                                'direction': direction, 
                                'cell': None
                            })

    # Step 3: Initial Vertex Creation & Cell Association
    # Primal cell (i,j,k) spans voxels i..i+1, j..j+1, k..k+1
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                cell_center = (i + 0.5, j + 0.5, k + 0.5)
                cell_to_faces[cell_center] = []
                # Find faces touching this cell
                for f_idx, face in enumerate(faces):
                    fc = face['center']
                    # Face belongs to cell if cell center is adjacent to face center
                    if abs(fc[0] - cell_center[0]) <= 0.5 and abs(fc[1] - cell_center[1]) <= 0.5 and abs(fc[2] - cell_center[2]) <= 0.5:
                        faces[f_idx]['cell'] = cell_center
                        cell_to_faces[cell_center].append(f_idx)

    topo_vertices = []
    next_vid = 0

    # Step 4 & 5: Priority, Splitting, Guard
    for cell_center, f_indices in cell_to_faces.items():
        if not f_indices:
            continue
        directions = set(faces[f_idx]['direction'] for f_idx in f_indices)

        # Guard: Do not split if any incident face contains both components of the split
        should_split = len(directions) > 1
        if should_split:
            for f_idx in f_indices:
                m1, m2 = faces[f_idx]['materials']
                if m1 in directions and m2 in directions:
                    should_split = False
                    break

        if should_split:
            dir_to_vid = {}
            for d in directions:
                dir_to_vid[d] = next_vid
                topo_vertices.append(cell_center)
                next_vid += 1
            for f_idx in f_indices:
                faces[f_idx]['vertex'] = dir_to_vid[faces[f_idx]['direction']]
        else:
            vid = next_vid
            topo_vertices.append(cell_center)
            next_vid += 1
            for f_idx in f_indices:
                faces[f_idx]['vertex'] = vid

    final_faces = [{'vertices': [faces[f_idx]['vertex']], 'materials': faces[f_idx]['materials']} for f_idx in range(len(faces))]
    return final_faces, topo_vertices
```

### Parameters and Edge Cases
*   **Priority Ordering:** A total ordering of materials is required to resolve topological ambiguity [S1].
*   **Three or More Materials:** In regions where three or more materials meet, incident faces may have conflicting directions [S1]. The guard condition prevents vertex splitting when a face spans both split components, ensuring only quadrilateral faces are generated [S1].
*   **Precision:** The method relies on discrete material IDs and geometric face centers, with topological decisions driven by priority-based virtual movement rather than interpolation [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels, as each voxel face is processed once [G].
*   **Memory Complexity:** Linear with respect to the number of surface faces and vertices [G].
*   **Strengths:** Avoids the combinatorial explosion of lookup tables required for multi-material marching cubes. For three materials, generalized marching cubes requires 58 topological triangulations, whereas this method uses a uniform quadrilateral generation scheme [S1].
*   **Limitations:** The resulting mesh is non-manifold and typically requires a post-processing fairing step (e.g., Laplacian smoothing) to improve geometric quality [S1]. The method operates exclusively on segmented volumes with discrete material attributes, as it does not rely on continuous material probabilities [S1].

## Background
The method was proposed for extracting non-manifold meshes from segmented volumes with multiple materials [S1]. It was developed to overcome the limitations of generalized marching cubes [HSSZ97], which requires large lookup tables for multi-material cases (58 cases for 3 materials vs. 14 for binary) [S1]. The approach builds on the concept of dual grids used in earlier works [Gib98, Nie04] but adapts it specifically for multi-material contouring with priority-based ambiguity resolution [S1].

## Sources
[S1] Non-manifold Mesh Extraction from Time-varying Segmented Volumes used for Modeling a Human Heart, https://doi.org/10.2312/vissym/eurovis05/199-206, fetched 2026-10-26
