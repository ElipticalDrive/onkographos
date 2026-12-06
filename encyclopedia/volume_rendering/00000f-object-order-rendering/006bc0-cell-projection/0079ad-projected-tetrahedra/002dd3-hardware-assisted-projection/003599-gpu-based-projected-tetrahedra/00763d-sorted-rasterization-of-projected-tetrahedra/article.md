# Sorted Rasterization of Projected Tetrahedra

Also called: CUDA tetrahedra projection, GPU DVR for unstructured data via sorted PT, GPU-based cell projection, Hardware Rasterization and Sorting (King et al.), Projected Tetrahedra with CUDA, Radiance Mesh Rendering via Hardware Rasterization, Tet-by-Tet Ray Casting

## Overview
Projected Tetrahedra with CUDA is an interactive volume rendering method for scalar data on unstructured tetrahedral grids that offloads the computationally intensive projection and sorting stages to the GPU using CUDA, while retaining OpenGL/GLSL for rasterization and compositing [S4, unofficial]. It solves the bottleneck of CPU-based tetrahedron classification and sorting, enabling the visualization of tens of millions of cells at interactive frame rates [S4, unofficial]. Unlike its sibling [On-the-fly Shell Geometry Construction](13927-on-the-fly-shell-geometry-construction.md), which constructs explicit shell geometry, this method projects tetrahedra directly into screen-space triangles [S4, unofficial]. It differs from [Sorted Rasterization of Projected Tetrahedra](3018-sorted-rasterization-of-projected-tetrahedra.md) by using a dedicated CUDA kernel for sorting via the Thrust library rather than relying solely on GPU rasterization order or CPU sorting [S4, unofficial].

## How it works
The algorithm is divided into four distinct stages: Projection (CUDA kernel), Sorting (Thrust library), Index Formation (CUDA kernel), and Rendering (OpenGL/GLSL) [S4, unofficial]. All data preparation occurs on the GPU to avoid CPU-GPU memory transfers [S4, unofficial].

### Inputs and Outputs
*   **Inputs:** Tetrahedral mesh (node coordinates and scalar field values), camera parameters (view and projection matrices), and a transfer function mapping scalars to color and opacity [S4, unofficial][G].
*   **Outputs:** Final composited image in the color screen buffer [S4, unofficial].

### Data Structures
The method utilizes several arrays and buffers in GPU global memory:
1.  **Node Data:** Struct containing coordinates $(x, y, z)$ and scalar value $s$ for each mesh node [S4, unofficial].
2.  **Tetrahedron Data:** Struct containing indices to the four nodes of each tetrahedron [S4, unofficial].
3.  **Projection Output:** For each tetrahedron, an array storing the classification class, depth of the tetrahedron center, vertex indices for the resulting primitive, and scalar values/ray length parameters for the "thick" vertex [S4, unofficial].
4.  **Index Arrays for Rendering:** `count` array (stores vertices per primitive), `indices` array (stores vertex indices in a GPU VBO), and `pindices` array (pointers/offsets for `glMultiDrawElements`, filled once during initialization) [S4, unofficial].
5.  **Vertex Buffers (VBOs):** Buffer 1 (vertex coordinates), Buffer 2 (scalar field values and tetrahedron thickness/ray length at each vertex), Buffer 3 (indices referencing Buffers 1 and 2) [S4, unofficial].

### Definitions
*   **Thick Vertex:** The vertex of the projected tetrahedron where the ray length passing through the original tetrahedron is maximal [S4, unofficial]. For this vertex, the entry and exit point coordinates, the ray length $l$, and the scalar values at the front ($s_f$) and back ($s_b$) faces are computed [S4, unofficial].
*   **Thin Vertices:** Vertices where the ray length is zero [S4, unofficial]. These correspond to the original cell nodes [S4, unofficial]. Their scalar values and coordinates are known directly from the mesh data [S4, unofficial].

### Formulas
The color change $\Delta \mathbf{C}_k$ and opacity $\alpha_k$ for each tetrahedron $k$ are computed using the closed-form solution for constant density:
$$\Delta \mathbf{C}_k = \left(1 - \frac{\alpha_k}{d_k}\right) \mathbf{c}_k^{\text{in}} + \left(\frac{\alpha_k}{d_k} - e^{-d_k}\right) \mathbf{c}_k^{\text{out}}, \quad d_k = (t_k^{\text{out}} - t_k^{\text{in}}) \sigma_k, \quad \alpha_k = 1 - e^{-d_k}$$
where $\mathbf{c}_k^{\text{in}}$ and $\mathbf{c}_k^{\text{out}}$ are the colors at the entry and exit points of the ray through the tetrahedron [S1, unofficial]. The final pixel color is composited using the additive blending equation $I_{new} = Color + (1 - Alpha) \times I$, where $I$ is the buffer color, and $Color$/$Alpha$ are the calculated fragment values [S4, unofficial].

### Numbered Steps

#### Stage 1: Projection (CUDA Kernel)
Each CUDA thread processes one tetrahedron [S4, unofficial]. The kernel performs the following actions:
1.  Load node coordinates from global memory [S4, unofficial].
2.  Project node coordinates to screen space and compute tetrahedron center depth [S4, unofficial].
3.  Classify tetrahedron based on position relative to observer; classification determines the number of resulting triangles and vertices in the projection [S4, unofficial].
4.  Sort projection vertices.
5.  Compute intersection parameters of projected faces [S4, unofficial].
6.  Compute coordinates of the "thick" vertex and ray length $l$ at that point [S4, unofficial].
7.  Compute scalar values $s_f$ and $s_b$ for the "thick" vertex [S4, unofficial].
8.  Form output data structure containing classification, depth, and vertex indices [S4, unofficial].

#### Stage 2: Sorting (Thrust Library)
To correctly handle semi-transparent objects, tetrahedra must be sorted back-to-front (near-to-far) [S4, unofficial].
1.  Create a key array containing the depth of the center of each tetrahedron [S4, unofficial].
2.  Create a value array containing the ordinal indices (original IDs) of the tetrahedra [S4, unofficial].
3.  Use key-value sort to sort the keys (depths) in ascending order (near to far) [S4, unofficial].
4.  Permute the value array (indices) according to the sorted keys to reorder tetrahedron data for subsequent stages [S4, unofficial].

#### Stage 3: Index Formation (CUDA Kernel)
A CUDA kernel generates index arrays for `glMultiDrawElements` [S4, unofficial]. For each output primitive:
1.  Select tetrahedron index from the sorted array [S4, unofficial].
2.  Read tetrahedron classification info.
3.  Write number of vertices for the corresponding primitive to the `count` array [S4, unofficial].
4.  Write vertex indices to the `indices` array according to the projection class [S4, unofficial].

#### Stage 4: Rendering (OpenGL/GLSL)
1.  Copy `count` array to CPU memory.
2.  Update `indices` array in GPU VBO.
3.  Bind VBOs: coordinates, scalar/thickness values, and indices [S4, unofficial].
4.  Execute `glMultiDrawElements` with `GL_TRIANGLE_FAN` [S4, unofficial].
5.  **Vertex Shader:** Standard transformation and interpolation of $s_f, s_b$, and $l$ across the triangle [S4, unofficial].
6.  **Fragment Shader:** Interpolate $s_f, s_b, l$; sample color from 1D texture palette based on scalars; compute fragment color/transparency using radiation intensity integral; composite into screen buffer using $I_{new} = Color + (1 - Alpha) \times I$, where $I$ is the buffer color, and $Color$/$Alpha$ are calculated values [S4, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sorted_rasterization_projection_tetrahedra(nodes, scalars, view_proj_matrix, num_tets):
    # Stage 1: Projection (CUDA Kernel)
    # Each CUDA thread processes one tetrahedron [S4, unofficial].
    projection_data = []
    for i in range(num_tets):
        # 1. Load node coordinates from global memory [S4, unofficial].
        tet_nodes = [nodes[i].nodes[j] for j in range(4)]
        # 2. Project node coordinates to screen space and compute tetrahedron center depth [S4, unofficial].
        screen_coords = [project_to_screen_4x4(node.coord, view_proj_matrix) for node in tet_nodes]
        center = [(sum(c) / 4.0) for c in zip(*[node.coord for node in tet_nodes])]
        depth = project_to_screen_4x4(center, view_proj_matrix)[2]
        
        # 3. Classify tetrahedron based on position relative to observer; classification determines the number of resulting triangles and vertices in the projection [S4, unofficial].
        # Source does not specify exact classification logic; standard view-frustum tests apply.
        classification = classify_tetrahedron(screen_coords)
        
        # 4. Sort projection vertices.
        # Source does not specify exact sorting logic; typically by depth or winding order.
        sorted_indices = sort_projection_vertices(screen_coords)
        
        # 5. Compute intersection parameters of projected faces [S4, unofficial].
        # Source does not specify exact intersection parameter computation.
        intersection_params = compute_face_intersections(screen_coords)
        
        # 6. Compute coordinates of the "thick" vertex and ray length l at that point [S4, unofficial].
        # Source does not specify exact thick vertex computation.
        thick_vertex, ray_length = compute_thick_vertex(tet_nodes, screen_coords)
        
        # 7. Compute scalar values sf and sb for the "thick" vertex [S4, unofficial].
        # Source does not specify exact scalar interpolation logic.
        s_f, s_b = compute_scalar_values(thick_vertex, tet_nodes)
        
        # 8. Form output data structure containing classification, depth, and vertex indices [S4, unofficial].
        projection_data.append({
            'depth': depth,
            'classification': classification,
            'sorted_indices': sorted_indices,
            'thick_vertex': thick_vertex,
            'ray_length': ray_length,
            's_f': s_f,
            's_b': s_b
        })
        
    # Stage 2: Sorting (Thrust Library)
    # To correctly handle semi-transparent objects, tetrahedra must be sorted back-to-front (near-to-far) [S4, unofficial].
    # 1. Create a key array containing the depth of the center of each tetrahedron [S4, unofficial].
    keys = [d['depth'] for d in projection_data]
    # 2. Create a value array containing the ordinal indices (original IDs) of the tetrahedra [S4, unofficial].
    values = list(range(len(projection_data)))
    # 3. Use key-value sort to sort the keys (depths) in ascending order (near to far) [S4, unofficial].
    sorted_pairs = sorted(zip(keys, values))
    sorted_indices = [p[1] for p in sorted_pairs]
    sorted_projection_data = [projection_data[i] for i in sorted_indices]
    
    # Stage 3: Index Formation (CUDA Kernel)
    # A CUDA kernel generates index arrays for glMultiDrawElements [S4, unofficial].
    count_array = []
    indices_array = []
    for tet in sorted_projection_data:
        # 1. Select tetrahedron index from the sorted array [S4, unofficial].
        # 2. Read tetrahedron classification info.
        # 3. Write number of vertices for the corresponding primitive to the count array [S4, unofficial].
        count_array.append(tet['classification']['num_vertices'])
        # 4. Write vertex indices to the indices array according to the projection class [S4, unofficial].
        indices_array.extend(tet['classification']['vertex_indices'])
        
    # Stage 4: Rendering (OpenGL/GLSL)
    # 1. Copy count array to CPU memory.
    # 2. Update indices array in GPU VBO.
    # 3. Bind VBOs: coordinates, scalar/thickness values, and indices [S4, unofficial].
    # 4. Execute glMultiDrawElements with GL_TRIANGLE_FAN [S4, unofficial].
    # 5. Vertex Shader: Standard transformation and interpolation of sf, sb, and l across the triangle [S4, unofficial].
    # 6. Fragment Shader: Interpolate sf, sb, l; sample color from 1D texture palette based on scalars; compute fragment color/transparency using radiation intensity integral; composite into screen buffer using I_new = Color + (1 - Alpha) * I [S4, unofficial].
    return count_array, indices_array

def project_to_screen_4x4(coord, view_proj_matrix):
    w = sum(c * view_proj_matrix[i][3] for i, c in enumerate(coord)) + view_proj_matrix[3][3]
    return [(sum(c * view_proj_matrix[i][j] for i, c in enumerate(coord)) + view_proj_matrix[3][j]) / w for j in range(3)]
```

### Parameters
*   **Sorting Direction:** Near-to-far (back-to-front) [S4, unofficial]. This is required for the additive blending equation $I_{new} = Color + (1 - Alpha) \times I$ to correctly composite semi-transparent objects [S4, unofficial].
*   **Primitive Type:** `GL_TRIANGLE_FAN` [S4, unofficial]. Each tetrahedron is converted into a fan of triangles defined by vertices $v_1, v_2, \dots, v_n$. The triangles are formed as: 1st: $v_1, v_2, v_3$; 2nd: $v_1, v_3, v_4$; $i$-th: $v_1, v_{i+1}, v_{i+2}$ [S4, unofficial].

### Edge Cases and Pitfalls
*   **CUDA-only Rendering:** An alternative implementation that replaces OpenGL/GLSL with a CUDA kernel for primitive drawing was tested but resulted in performance one order of magnitude lower than the OpenGL/GLSL approach [S4, unofficial].
*   **Precision:** Ray intersection calculations for the "thick" vertex require careful handling of floating-point precision to avoid artifacts in the scalar interpolation [G].
*   **Boundary Conditions:** Vertices on the boundary of the view frustum must be correctly clipped or handled to prevent invalid projections [G].

## Operating characteristics
*   **Performance:** The method achieves approximately 23 million tetrahedra/cells per second on an NVIDIA GeForce GTX 570 (1280MB) with a Pentium IV 3.0 GHz CPU and 4GB RAM [S4, unofficial].
    *   Set 1 (4374k cells): 23.072 M cells/sec.
    *   Set 2 (10764k cells): 23.574 M cells/sec.
    *   Set 3 (5760k cells): 23.693 M cells/sec.
    *   Set 4 (3198.5k cells): 22.465 M cells/sec.
    *   Set 5 (533k cells): 19.389 M cells/sec [S4, unofficial].
*   **Time Complexity:** The projection and sorting stages are $O(N)$ and $O(N \log N)$ respectively, where $N$ is the number of tetrahedra. The sorting is performed on the GPU using Thrust [S4, unofficial].
*   **Memory Complexity:** Requires storage for node data, tetrahedron data, projection output, and index arrays. All data is kept in GPU memory to avoid CPU-GPU transfers [S4, unofficial].
*   **Strengths:** High performance for large unstructured grids; interactive frame rates; efficient use of GPU parallelism for projection and sorting [S4, unofficial].
*   **Limitations:** Relies on OpenGL for rendering, which may limit portability to non-OpenGL environments; performance drops significantly if CUDA-only rendering is attempted [S4, unofficial].

## Background
The method was proposed by V.V. Titov from GDT Software Group, Tula, in a 2012 paper titled "Volume Visualization of Gas Dynamics Modeling Results by the Projected Tetrahedra Method Using CUDA Technology" [S4, unofficial]. It extends the traditional Projected Tetrahedra algorithm by leveraging CUDA for the parallel projection and sorting stages, addressing the limitations of CPU-based approaches for interactive visualization of large-scale gas dynamics simulation results [S4, unofficial].

## Subtopics

### Polygonal View-Independent Spherical Shell Proxies
A method for GPU DVR algorithms for unstructured data using polygonal view-independent spherical shell proxies [S3, unofficial]. It serves as an alternative to sorted rasterization when view-dependent projection artifacts are unacceptable, trading geometric accuracy for consistent visual quality across all camera angles [S3, unofficial].

## Sources
[S1] Radiance Meshes for Volumetric Reconstruction, https://arxiv.org/abs/2512.04076v1, fetched 2026-10-26 (unofficial)
[S2] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S3] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S4] объемная визуализация результатов, https://hpc-education.unn.ru/files/conference_hpc/2012/files/411.pdf, fetched 2026-10-30 (unofficial)
