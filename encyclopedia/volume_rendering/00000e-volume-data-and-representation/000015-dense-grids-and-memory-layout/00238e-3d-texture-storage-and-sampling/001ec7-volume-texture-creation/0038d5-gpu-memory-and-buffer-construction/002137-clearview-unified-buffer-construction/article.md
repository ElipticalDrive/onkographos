# ClearView Unified Buffer Construction

Also called: ClearView Buffer Construction

## Overview
ClearView Unified Buffer Construction is a preprocessing technique that converts a hexahedral mesh (positions, connectivity, scalars) into four GPU-friendly texture buffers (vertices, edges, faces, cellScalar) for the ClearView volume rendering pipeline [S1, unofficial]. It differs from standard volume texture creation by explicitly encoding topological relationships (face-vertex and face-edge mappings) and scalar-derived LOD information into structured 2D textures, enabling efficient fragment-based rendering passes rather than pure ray-marching [S1, unofficial].

## How it works
**Inputs:**
- Hexahedral mesh with $N_c$ cells.
- Vertex positions: array of size $8 N_c \times 3$ (Float32) [G].
- Cell scalars: array of size $8 N_c$ (Float32), one per vertex [G].
- Hexahedron face definition: 6 faces per cell, each with 4 corners and 4 edges [G].

**Outputs:**
1. `vertexTex`: Texture containing vertex positions.
2. `edgeTex`: Texture containing edge attributes and LOD.
3. `facesTex`: Texture containing face vertex and edge indices.
4. `cellScalarTex`: Texture containing cell scalar averages.

**Data Structures and Layouts:**

1.  **Vertices (`vertexTex`)**:
    -   Format: `RGBA32F` (or equivalent 4-component float).
    -   Dimensions: Width $W_v$, Height $H_v$ such that $W_v \times H_v \ge 8 N_c$.
    -   Layout: Linear index $i = c \times 8 + v$ maps to texel $(i \% W_v, \lfloor i / W_v \rfloor)$.
    -   Content: Vertex position $(x, y, z)$ in `.rgb`, unused `.a` (or padding).

2.  **Edges (`edgeTex`)**:
    -   Format: `RG32F` (2-component float).
    -   Dimensions: Width $W_e$, Height $H_e$ determined by `texDims(edgeCount)` [S1, unofficial].
    -   Layout: Linear index $i = c \times 12 + e$ maps to texel $(i \% W_e, \lfloor i / W_e \rfloor)$.
    -   Content:
        -   `.r`: `max(scalars[pia], scalars[pib])` where $p_i, p_j$ are the two vertices of edge $e$ in cell $c$ [G].
        -   `.g`: `edgeLod` (computed below).

3.  **Faces (`facesTex`)**:
    -   Format: `RG32UI` (2-component unsigned int).
    -   Dimensions: Width $W_f = 2$, Height $H_f = 6 N_c$.
    -   Layout: Each face occupies 2 consecutive texels. Face ID $f_{id} = c \times 6 + f$.
        -   Texel 0: Vertex indices.
        -   Texel 1: Edge indices.
    -   Content:
        -   Texel 0 (`.rgba`): `c*8 + face.corners[0..3]` (4 vertex indices) [S1, unofficial].
        -   Texel 1 (`.rgba`): `c*12 + face.edges[0..3]` (4 edge indices) [S1, unofficial].

4.  **Cell Scalar (`cellScalarTex`)**:
    -   Format: `R32F` (1-component float).
    -   Dimensions: Width $W_s$, Height $H_s$ determined by `texDims(faceCount)` [S1, unofficial].
    -   Layout: Linear index $i = c \times 6 + f$ maps to texel $(i \% W_s, \lfloor i / W_s \rfloor)$.
    -   Content: `cellScalarAvg` (computed below).

**Algorithm Steps:**

1.  **Compute Scalar Range**:
    $$ s_{min} = \min(\text{mesh.scalars}) $$
    $$ s_{max} = \max(\text{mesh.scalars}) $$
    $$ s_{range} = \max(s_{max} - s_{min}, 10^{-9}) $$

2.  **Compute Cell Scalar Average and Normalization**:
    For each cell $c$:
    $$ \text{cellScalarAvg}_c = \frac{1}{8} \sum_{v=0}^{7} \text{scalars}[c \times 8 + v] $$
    $$ \text{normScalar}_c = \frac{\text{cellScalarAvg}_c - s_{min}}{s_{range}} $$

3.  **Compute Edge LOD**:
    For each cell $c$:
    $$ \text{edgeLod}_c = 1 - \text{normScalar}_c $$
    *Note: This LOD value is constant for all 12 edges of a given cell.*

4.  **Populate Vertex Texture**:
    For each cell $c$ and vertex $v \in \{0..7\}$:
    $$ \text{index} = c \times 8 + v $$
    $$ \text{texel} = (\text{index} \% W_v, \lfloor \text{index} / W_v \rfloor) $$
    $$ \text{vertexTex}[\text{texel}] = \text{positions}[c \times 8 + v] $$

5.  **Populate Edge Texture**:
    For each cell $c$ and edge $e \in \{0..11\}$:
    $$ \text{index} = c \times 12 + e $$
    $$ \text{texel} = (\text{index} \% W_e, \lfloor \text{index} / W_e \rfloor) $$
    Let $p_a, p_b$ be the vertex indices of edge $e$ in cell $c$ [G].
    $$ \text{edgeTex}[\text{texel}].r = \max(\text{scalars}[p_a], \text{scalars}[p_b]) $$
    $$ \text{edgeTex}[\text{texel}].g = \text{edgeLod}_c $$

6.  **Populate Face Texture**:
    For each cell $c$ and face $f \in \{0..5\}$:
    $$ f_{id} = c \times 6 + f $$
    $$ \text{texel0} = (f_{id} \% 2, \lfloor f_{id} / 2 \rfloor) $$
    $$ \text{texel1} = (\text{texel0}.x, \text{texel0}.y + 1) $$
    Let $\text{corners} = \text{HEX\_FACES}[f].\text{corners}$ and $\text{edges} = \text{HEX\_FACES}[f].\text{edges}$ [G].
    $$ \text{facesTex}[\text{texel0}].r = c \times 8 + \text{corners}[0] $$
    $$ \text{facesTex}[\text{texel0}].g = c \times 8 + \text{corners}[1] $$
    $$ \text{facesTex}[\text{texel0}].b = c \times 8 + \text{corners}[2] $$
    $$ \text{facesTex}[\text{texel0}].a = c \times 8 + \text{corners}[3] $$
    $$ \text{facesTex}[\text{texel1}].r = c \times 12 + \text{edges}[0] $$
    $$ \text{facesTex}[\text{texel1}].g = c \times 12 + \text{edges}[1] $$
    $$ \text{facesTex}[\text{texel1}].b = c \times 12 + \text{edges}[2] $$
    $$ \text{facesTex}[\text{texel1}].a = c \times 12 + \text{edges}[3] $$

7.  **Populate Cell Scalar Texture**:
    For each cell $c$ and face $f \in \{0..5\}$:
    $$ f_{id} = c \times 6 + f $$
    $$ \text{texel} = (f_{id} \% W_s, \lfloor f_{id} / W_s \rfloor) $$
    $$ \text{cellScalarTex}[\text{texel}] = \text{cellScalarAvg}_c $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_clearview_buffers(mesh):
    """
    mesh: object with .positions (N_v * 3), .scalars (N_v), .num_cells (N_c)
    Returns: vertexTex, edgeTex, facesTex, cellScalarTex
    """
    N_c = mesh.num_cells
    scalars = mesh.scalars
    positions = mesh.positions
    
    # 1. Scalar Range
    s_min = min(scalars)
    s_max = max(scalars)
    s_range = max(s_max - s_min, 1e-9)
    
    # 2. Precompute Cell Averages and Normals
    cell_avg = [0.0] * N_c
    cell_norm = [0.0] * N_c
    cell_lod = [0.0] * N_c
    
    for c in range(N_c):
        s_sum = 0.0
        for v in range(8):
            s_sum += scalars[c * 8 + v]
        cell_avg[c] = s_sum / 8.0
        cell_norm[c] = (cell_avg[c] - s_min) / s_range
        cell_lod[c] = 1.0 - cell_norm[c]
        
    # 3. Determine Texture Dimensions
    # Helper to find smallest power-of-2 or suitable dimension
    def tex_dims(count):
        # Simple linear mapping for implementation clarity; 
        # in practice, width/height might be optimized for cache.
        # Here we assume a 1D-like layout mapped to 2D for compatibility.
        width = count
        height = 1
        return width, height

    W_v, H_v = tex_dims(8 * N_c)
    W_e, H_e = tex_dims(12 * N_c)
    # FacesTex is fixed width 2
    W_f = 2
    H_f = 6 * N_c
    W_s, H_s = tex_dims(6 * N_c)
    
    # 4. Allocate Textures (simulated as arrays)
    vertexTex = [0.0] * (W_v * H_v * 4) # RGBA
    edgeTex = [0.0] * (W_e * H_e * 2)   # RG
    facesTex = [0] * (W_f * H_f * 4)    # RG32UI (stored as 4 ints per 2-texel block? No, 2 texels * 4 components = 8 ints)
    # Correction: facesTex layout is 2 texels per face. Each texel is 4 components.
    # Total components = 6 * N_c * 2 * 4 = 48 * N_c.
    # Let's store as flat array of components.
    facesTex = [0] * (6 * N_c * 8) 
    
    cellScalarTex = [0.0] * (W_s * H_s) # R
    
    # 5. Fill Vertex Texture
    for c in range(N_c):
        for v in range(8):
            idx = c * 8 + v
            tx = idx % W_v
            ty = idx // W_v
            base = (ty * W_v + tx) * 4
            vertexTex[base + 0] = positions[idx * 3 + 0]
            vertexTex[base + 1] = positions[idx * 3 + 1]
            vertexTex[base + 2] = positions[idx * 3 + 2]
            vertexTex[base + 3] = 0.0 # Padding
            
    # 6. Fill Edge Texture
    # Hexahedron edge definitions: 12 edges per cell.
    # Edge indices map to vertex pairs. Standard hexahedron edge list:
    # 0: 0-1, 1: 1-2, 2: 2-3, 3: 3-0 (bottom)
    # 4: 4-5, 5: 5-6, 6: 6-7, 7: 7-4 (top)
    # 8: 0-4, 9: 1-5, 10: 2-6, 11: 3-7 (vertical)
    HEX_EDGES_VERTICES = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    
    for c in range(N_c):
        for e in range(12):
            idx = c * 12 + e
            tx = idx % W_e
            ty = idx // W_e
            base = (ty * W_e + tx) * 2
            
            v_a = c * 8 + HEX_EDGES_VERTICES[e][0]
            v_b = c * 8 + HEX_EDGES_VERTICES[e][1]
            
            edgeTex[base + 0] = max(scalars[v_a], scalars[v_b])
            edgeTex[base + 1] = cell_lod[c]
            
    # 7. Fill Face Texture
    # Hexahedron face definitions: 6 faces per cell.
    # Face indices map to 4 corners and 4 edges.
    # Corners (CCW from outside):
    # 0: 0,1,2,3 (bottom)
    # 1: 4,5,6,7 (top)
    # 2: 0,4,7,3 (back)
    # 3: 1,5,6,2 (front)
    # 4: 0,1,5,4 (left)
    # 5: 3,2,6,7 (right)
    # Edges for each face (indices into the 12-edge list):
    # 0: 0,1,2,3
    # 1: 4,5,6,7
    # 2: 8,11,7,4
    # 3: 9,5,6,10
    # 4: 8,0,9,4
    # 5: 11,2,6,10
    HEX_FACES_CORNERS = [
        (0, 1, 2, 3), (4, 5, 6, 7), (0, 4, 7, 3),
        (1, 5, 6, 2), (0, 1, 5, 4), (3, 2, 6, 7)
    ]
    HEX_FACES_EDGES = [
        (0, 1, 2, 3), (4, 5, 6, 7), (8, 11, 7, 4),
        (9, 5, 6, 10), (8, 0, 9, 4), (11, 2, 6, 10)
    ]
    
    for c in range(N_c):
        for f in range(6):
            f_id = c * 6 + f
            # Each face takes 2 texels. 
            # Texel 0: Vertices. Texel 1: Edges.
            # Linear texel index in the 2-wide texture:
            tex_idx = f_id
            tx = tex_idx % W_f
            ty = tex_idx // W_f
            
            # Base component index for this face in the flat array
            # 2 texels * 4 components = 8 components per face
            base_comp = f_id * 8
            
            # Texel 0 (Vertices)
            corners = HEX_FACES_CORNERS[f]
            facesTex[base_comp + 0] = c * 8 + corners[0]
            facesTex[base_comp + 1] = c * 8 + corners[1]
            facesTex[base_comp + 2] = c * 8 + corners[2]
            facesTex[base_comp + 3] = c * 8 + corners[3]
            
            # Texel 1 (Edges)
            edges = HEX_FACES_EDGES[f]
            facesTex[base_comp + 4] = c * 12 + edges[0]
            facesTex[base_comp + 5] = c * 12 + edges[1]
            facesTex[base_comp + 6] = c * 12 + edges[2]
            facesTex[base_comp + 7] = c * 12 + edges[3]
            
    # 8. Fill Cell Scalar Texture
    for c in range(N_c):
        for f in range(6):
            f_id = c * 6 + f
            tx = f_id % W_s
            ty = f_id // W_s
            cellScalarTex[ty * W_s + tx] = cell_avg[c]
            
    return vertexTex, edgeTex, facesTex, cellScalarTex
```

**Edge Cases and Pitfalls:**
-   **Zero Scalar Range**: If $s_{max} = s_{min}$, $s_{range}$ is clamped to $10^{-9}$ to avoid division by zero [S1, unofficial].
-   **Texture Dimensions**: The source uses `texDims` which implies a specific mapping strategy [S1, unofficial].
-   **Index Consistency**: Vertex and edge indices in `facesTex` are absolute indices into the global vertex/edge arrays, not local to the cell [S1, unofficial].

## Operating characteristics
-   **Time Complexity**: $O(N_c)$ for preprocessing, where $N_c$ is the number of cells. Each cell is processed a constant number of times (8 vertices, 12 edges, 6 faces) [G].
-   **Memory Complexity**: $O(N_c)$. The total memory is proportional to the number of cells, with constants determined by the texture formats (4 floats for vertices, 2 floats for edges, 8 ints for faces, 1 float for cell scalar) [G].
-   **Strengths**: Explicit topological encoding simplifies the rendering shaders. LOD information is precomputed and readily available [G].
-   **Limitations**: Requires a hexahedral mesh. Not directly applicable to tetrahedral or unstructured grids without conversion. The preprocessing step adds CPU overhead [G].

## Background
ClearView Unified Buffer Construction is part of the ClearView volume rendering pipeline, specifically designed for the "geresim" project [S1, unofficial]. It was developed to enable efficient fragment-based rendering of hexahedral meshes by converting them into GPU-friendly textures [S1, unofficial].

## Sources
[S1] Amory0709/geresim-spike, https://github.com/Amory0709/geresim-spike, fetched 2026-10-27 (unofficial)
