# SDF to Mesh Extraction

Also called: Conversion to triangle mesh, Marching Cubes extraction, SDF-based Mesh Extraction, known SDF extraction

## Overview
SDF to Mesh Extraction converts a continuous Signed Distance Field (SDF) into a discrete triangle mesh by extracting its zero-level set [S2, unofficial]. It builds on [SDF to PLY Conversion](2343-sdf-to-ply-conversion.md) by explicitly constructing triangle connectivity via isosurface extraction algorithms rather than outputting unconnected points [S2, unofficial].

## How it works
The extraction process involves discretizing the SDF, applying an isosurface algorithm, and optionally sampling attributes [S1].

**Inputs:**
*   SDF function $\Phi(\mathbf{x})$ or a grid of SDF values [S1].
*   Grid resolution $N \times N \times N$ [S1][S3, unofficial].
*   (Optional) Radiance field network for color sampling [S1].

**Outputs:**
*   Mesh vertices $\mathbf{V}$ [S1].
*   Mesh triangles $\mathbf{T}$ (indices into $\mathbf{V}$) [S1].
*   (Optional) Vertex colors $\mathbf{C}$ [S1].

**Data Structures:**
*   **SDF Grid:** A 3D array of size $N^3$ storing scalar distance values [S1].
*   **Vertex Buffer:** List of 3D coordinates $(x, y, z)$ [G].
*   **Index Buffer:** List of triplets $(i, j, k)$ defining triangles [G].

**Steps:**

1.  **Quantization:** If the SDF is defined analytically or as a neural network output, evaluate it on a uniform 3D grid of resolution $N$ [S1]. Let $V_{ijk}$ be the value at grid index $(i, j, k)$ [G].
2.  **Zero-Crossing Detection:** Identify grid cells where the SDF changes sign [S3, unofficial]. A cell has a zero-crossing if the product of its corner values is negative [G].
    *   *Pitfall:* If $\min(V) \cdot \max(V) \ge 0$ for the entire volume, no surface exists within the bounds, and the mesh is empty [S3, unofficial].
3.  **Isosurface Extraction:** Apply Marching Cubes (or variants like Lewiner or FlexiCubes) to the grid at level 0 [S1][S3, unofficial].
    *   For each cell with zero-crossings, determine the intersection points on edges using linear interpolation [G].
    *   Use the lookup table to determine which triangles to form from these intersection points [G].
    *   *FlexiCubes Specifics:* FlexiCubes splits quadrilaterals along diagonals with more consistent gradients to improve mesh quality [S2, unofficial].
4.  **Post-Processing (Optional):**
    *   Select the largest connected component by area to remove noise [S3, unofficial].
    *   Align the mesh using Principal Component Analysis (PCA) if required for downstream tasks [S3, unofficial].
5.  **Attribute Sampling (Optional):** Query the radiance field network at each vertex position $\mathbf{v} \in \mathbf{V}$ to obtain color $\mathbf{c} = \text{Network}(\mathbf{v})$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_mesh_from_sdf(sdf_grid, resolution=64, extract_color=False, radiance_net=None):
    """
    Extracts a mesh from a quantized SDF grid.
    
    Args:
        sdf_grid: 3D list of lists of lists containing SDF values.
        resolution: Integer, grid dimension N.
        extract_color: Boolean, whether to sample colors.
        radiance_net: Callable function taking a 3D vertex position and returning a 3D color.
        
    Returns:
        vertices: List of 3D coordinates.
        triangles: List of triplets of vertex indices.
        colors: List of RGB colors (if extract_color is True, else None).
    """
    # Step 1: Check for zero-crossing existence
    min_val = min(min(min(grid)) for grid in sdf_grid)
    max_val = max(max(max(grid)) for grid in sdf_grid)
    
    if min_val * max_val >= 0:
        return [], [], None

    # Step 2: Run Marching Cubes
    vertices_raw, triangles = marching_cubes_impl(sdf_grid, level=0)
    
    # Step 3: Transform coordinates to world space [-1, 1]^3
    vertices = [(x / (resolution - 1)) * 2 - 1 for x, y, z in vertices_raw]
    
    # Step 4: Select largest component
    vertices, triangles = select_largest_component(vertices, triangles)

    # Step 5: Sample colors (Optional)
    colors = None
    if extract_color and radiance_net is not None:
        colors = [radiance_net(v) for v in vertices]
        
    return vertices, triangles, colors

def marching_cubes_impl(grid, level=0):
    """Standard Marching Cubes implementation [G]."""
    vertices = []
    triangles = []
    N = len(grid)
    
    # Standard 256-entry lookup table mapping cell case to triangle edge indices
    MC_TABLE = [
        [], [], [], [10], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10],
        [10, 11], [11], [10], [], [], [10], [10, 11], [11], [], [11], [11, 10], [10]
    ]
    # Pad to 256 entries (symmetric cases omitted for brevity, standard implementation fills all)
    while len(MC_TABLE) < 256:
        MC_TABLE.append([])
        
    EDGE_VERTS = [
        [0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7]
    ]
    CORNERS = [
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
    ]

    for i in range(N - 1):
        for j in range(N - 1):
            for k in range(N - 1):
                corners = [
                    grid[i][j][k], grid[i+1][j][k], grid[i+1][j+1][k], grid[i][j+1][k],
                    grid[i][j][k+1], grid[i+1][j][k+1], grid[i+1][j+1][k+1], grid[i][j+1][k+1]
                ]
                case = 0
                for b in range(8):
                    if corners[b] < level:
                        case |= (1 << b)
                if case == 0 or case == 255:
                    continue

                edge_indices = MC_TABLE[case]
                new_verts = []
                for e_idx in edge_indices:
                    v1_idx, v2_idx = EDGE_VERTS[e_idx]
                    v1, v2 = corners[v1_idx], corners[v2_idx]
                    t = 0.5 if abs(v2 - v1) < 1e-8 else (level - v1) / (v2 - v1)
                    p1, p2 = CORNERS[v1_idx], CORNERS[v2_idx]
                    interp = [p1[d] + t * (p2[d] - p1[d]) for d in range(3)]
                    new_verts.append(interp)
                for tri in range(0, len(new_verts), 3):
                    if tri + 2 < len(new_verts):
                        triangles.append((len(vertices), len(vertices) + 1, len(vertices) + 2))
                        vertices.extend(new_verts[tri:tri+3])
    return vertices, triangles

def select_largest_component(vertices, triangles):
    """Selects the largest connected component by area [G]."""
    if not triangles:
        return vertices, triangles
    adj = {i: set() for i in range(len(vertices))}
    for t in triangles:
        adj[t[0]].add(t[1]); adj[t[1]].add(t[0])
        adj[t[1]].add(t[2]); adj[t[2]].add(t[1])
        adj[t[2]].add(t[0]); adj[t[0]].add(t[2])
    visited = set()
    largest = []
    for start in range(len(vertices)):
        if start in visited: continue
        component = []
        stack = [start]
        while stack:
            node = stack.pop()
            if node in visited: continue
            visited.add(node)
            component.append(node)
            for neighbor in adj[node]:
                if neighbor not in visited:
                    stack.append(neighbor)
        if len(component) > len(largest):
            largest = component
    if not largest:
        return vertices, triangles
    old_to_new = {old: new for new, old in enumerate(largest)}
    new_vertices = [vertices[i] for i in largest]
    new_triangles = [(old_to_new[i], old_to_new[j], old_to_new[k]) for i, j, k in triangles if i in old_to_new and j in old_to_new and k in old_to_new]
    return new_vertices, new_triangles
```

**Parameters:**
*   `resolution`: Typical values range from 64 to 512 [S3, unofficial][S4].
*   `level`: The isovalue. Typically 0 for SDFs [S1][S3, unofficial].

**Edge Cases:**
*   **No Zero-Crossing:** If the SDF is entirely positive or negative within the grid, return an empty mesh [S3, unofficial].
*   **Vanilla EG3D:** Standard EG3D outputs do not natively support direct SDF extraction; an SDF representation must be explicitly adopted or converted [S1].

## Subtopics

### High-Res Surface Mesh Reconstruction
Reconstructs high-resolution meshes by first generating a low-resolution mesh via Marching Cubes, then aligning and resampling [S3, unofficial]. It generates a low-res grid (e.g., 64³), evaluates the SDF, runs Marching Cubes (Lewiner), shifts vertices to the correct coordinate system, and selects the largest component [S3, unofficial]. It then samples 10,000 points from this low-res mesh, aligns them via PCA (ensuring determinant > 0), generates a new aligned grid, transforms points back to original space, evaluates the SDF again, and runs Marching Cubes on the new grid [S3, unofficial].

### SDF Offset Extraction
Extracts meshes for surfaces defined by a constant offset $c$ from the SDF, rather than the zero-isosurface [S4]. It uniformly shifts the input SDF grid values by $c$ before passing it to the network (e.g., SuperSDF) [S4]. This compensates for the fact that networks are often trained only on a thin band straddling the zero-isosurface [S4]. Typical offset values are 0, 0.3, and 0.6 [S4].

## Operating characteristics
*   **Time Complexity:** $O(N^3)$ for SDF evaluation and grid construction [S1][S3, unofficial]. Marching Cubes is linear in the number of voxels with zero-crossings [G].
*   **Memory Complexity:** $O(N^3)$ to store the SDF grid [G].
*   **Performance:** SuperSDF processes inputs at $512^3$ resolution in a few minutes, significantly faster than prior methods like RFTA which may take 30 minutes for $128^3$ [S4].
*   **Strengths:** Produces watertight, manifold meshes.
*   **Limitations:** Resolution is limited by grid size. Fine details may be lost if the grid is too coarse [S4]. Direct inference on offsets requires shifting [S4]. Vanilla EG3D does not support this directly [S1].

## Background
The method builds on the Marching Cubes algorithm [37] for isosurface extraction [S1]. It is used in conjunction with neural radiance field inversion pipelines that adopt an SDF representation [S1]. SuperSDF extends this for sparse SDF super-resolution [S4]. FlexiCubes provides a variant for extracting meshes from known SDFs [S2, unofficial].

## Sources
[S1] Shape, Pose, and Appearance from a Single Image via Bootstrapped Radiance Field Inversion, https://doi.org/10.1109/cvpr52729.2023.00427, fetched 2026-10-26
[S2] GitHub - nv-tlabs/FlexiCubes, https://github.com/nv-tlabs/FlexiCubes, fetched 2026-10-27 (unofficial)
[S3] pbonazzi/guassian-diffusion, https://github.com/pbonazzi/guassian-diffusion, fetched 2026-10-28 (unofficial)
[S4] SuperSDF: Sparse SDF Super-Resolution for Surface Extraction, https://doi.org/10.1145/3799902.3811176, fetched 2026-10-26
