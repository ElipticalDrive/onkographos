# Gaussian Sorting

Also called: Gaussian Depth Sorting

## Overview
Gaussian Sorting is the process of ordering 3D Gaussian splats by their depth relative to the camera to ensure correct alpha blending during rasterization [S1][S3, S4, unofficial]. Unlike [Radix Sort for Splat Depth](1207-radix-sort-for-splat-depth.md), which sorts projected 2D splats using a 2-pass radix sort on float bit patterns, Gaussian Sorting typically operates on the 3D camera-space depth or projected depth of the Gaussian primitives themselves, often employing algorithms like Bitonic Sort or standard radix sorts on index buffers [S1][S2, unofficial]. It solves the problem of transparency artifacts by guaranteeing that back-to-front rendering order is maintained [S3, unofficial].

## How it works
The method transforms Gaussian positions to camera space, computes a depth metric, sorts the indices based on this metric, and generates a final index buffer for the vertex shader [S1][S2, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   `positions`: Array of 3D positions for $N$ Gaussians [S2, unofficial].
    *   `projMatrix`: Projection matrix [S2, unofficial].
    *   `viewMatrix`: View matrix used to transform positions to camera space [S4, unofficial].
*   **Outputs:**
    *   `indexBuffer`: A buffer containing sorted indices, expanded to vertex indices for rendering quads [S1][S2, unofficial].

### Data Structures
*   **Depth Buffer:** An array of $N_{padded}$ 32-bit floats ($f32$), where $N_{padded}$ is the smallest power of two greater than or equal to $N$ [S2, unofficial].
*   **Index Buffer:** An array of $N \times 6$ 32-bit integers ($u32$), where each Gaussian index is replicated 6 times to define the 6 vertices of the billboard quad [S2, unofficial].
*   **Sorter State:** Maintains an `indicesBuffer` of size $N_{padded}$ storing the permutation indices [S2, unofficial].

### Steps
1.  **Transform and Compute Depth:**
    *   Transform each Gaussian position $p_i$ to camera space using the view matrix: $p_{cam} = V \cdot p_i$ [S4, unofficial].
    *   Compute the projected depth by transforming with the projection matrix and extracting the $z$-component: $projPos = P \cdot [p_i, 1]^T$, then $d_i = projPos.z$ [S2, unofficial].
    *   *Note:* Computing the full projection matrix multiplication $(x, y, z, w)$ when only $z$ is needed for sorting wastes bandwidth [S2, unofficial].
2.  **Pad Depth Buffer:**
    *   Let $N$ be the number of Gaussians.
    *   Let $N_{padded} = 2^{\lceil \log_2 N \rceil}$ [S2, unofficial].
    *   Initialize `depthBuffer` of size $N_{padded}$ [S2, unofficial].
    *   For $i < N$, set `depthBuffer[i]` to $d_i$ [S2, unofficial].
    *   For $i \ge N$, set `depthBuffer[i]` to a large positive value ($10^{20}$) to push unpadded elements to the end of the sort [S2, unofficial].
3.  **Sort Indices:**
    *   Perform a stable sort on `depthBuffer` to produce a permutation of indices [S2, unofficial].
    *   **Bitonic Sort:** Used in WebGPU implementations; requires $N_{padded}$ to be a power of two [S2, unofficial].
    *   **Radix Sort:** Used in Vulkan implementations; sorts indices based on computed distances [S1].
    *   The result is a sorted list of indices stored in `indicesBuffer` [S2, unofficial].
4.  **Expand to Vertex Indices:**
    *   Create `indexBuffer` of size $N \times 6$ [S2, unofficial].
    *   For each sorted Gaussian index $idx$ at position $k$ in the sorted list:
        *   Set `indexBuffer[k*6 + 0]` to $idx \times 6 + 0$ [S2, unofficial].
        *   Set `indexBuffer[k*6 + 1]` to $idx \times 6 + 1$ [S2, unofficial].
        *   Set `indexBuffer[k*6 + 2]` to $idx \times 6 + 2$ [S2, unofficial].
        *   Set `indexBuffer[k*6 + 3]` to $idx \times 6 + 3$ [S2, unofficial].
        *   Set `indexBuffer[k*6 + 4]` to $idx \times 6 + 4$ [S2, unofficial].
        *   Set `indexBuffer[k*6 + 5]` to $idx \times 6 + 5$ [S2, unofficial].
    *   This maps the sorted Gaussian order to the 6 vertices of its billboard quad [S2, unofficial].
5.  **Render:**
    *   Dispatch the vertex shader with the `indexBuffer` [S1].
    *   The vertex shader accesses Gaussian attributes from a storage buffer using the sorted indices [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gaussian_sort(positions, view_matrix, proj_matrix, num_gaussians):
    """
    Sorts Gaussians by depth and expands indices for rendering.
    
    Args:
        positions: List of vec3, length N.
        view_matrix: 4x4 matrix.
        proj_matrix: 4x4 matrix.
        num_gaussians: Integer N.
        
    Returns:
        sorted_vertex_indices: List of u32, length N * 6.
    """
    N = num_gaussians
    
    # 1. Pad to next power of two
    N_padded = 1
    while N_padded < N:
        N_padded *= 2
        
    # 2. Compute depths
    depths = [0.0] * N_padded
    for i in range(N):
        # Transform to camera space
        pos_homogeneous = [positions[i][0], positions[i][1], positions[i][2], 1.0]
        pos_cam = mat_vec_mul(view_matrix, pos_homogeneous)
        
        # Compute projected depth (z-component)
        proj_pos = mat_vec_mul(proj_matrix, pos_homogeneous)
        depths[i] = proj_pos[2]
        
    # Pad with infinity
    INF = 1e20
    for i in range(N, N_padded):
        depths[i] = INF
        
    # 3. Sort indices
    # Initialize indices array [0, 1, ..., N_padded-1]
    indices = list(range(N_padded))
    
    # Sort indices based on depths
    indices = sorted(indices, key=lambda i: depths[i])
    
    # 4. Expand to vertex indices
    # Each Gaussian i corresponds to 6 vertices: i*6 to i*6+5
    vertex_indices = []
    for i in range(N):
        gaussian_idx = indices[i]
        base = gaussian_idx * 6
        for j in range(6):
            vertex_indices.append(base + j)
            
    return vertex_indices

def mat_vec_mul(matrix, vector):
    """Multiplies a 4x4 matrix by a 4-element vector."""
    res = [0.0] * 4
    for r in range(4):
        acc = 0.0
        for c in range(4):
            acc += matrix[r][c] * vector[c]
        res[r] = acc
    return res
```

### Parameters
*   **Padding Value:** $10^{20}$ [S2, unofficial].
*   **Thread Count:** 2048 threads per workgroup/dispatch in WebGPU implementations [S2, unofficial].
*   **Buffer Type:** Regular buffers are preferred over sparse residency buffers due to limited hardware support (<33% desktop, ~10% Android) and indirection lookup overhead [S1].

### Edge Cases and Pitfalls
*   **Power of Two Requirement:** Bitonic Sort requires the buffer size to be a power of two, necessitating padding with infinity [S2, unofficial].
*   **Bandwidth Waste:** Computing the full projection matrix multiplication $(x, y, z, w)$ when only $z$ is needed for sorting wastes bandwidth [S2, unofficial].
*   **Sparse Residency:** Using sparse buffers adds indirection lookup overhead for UV coordinates and has poor hardware support [S1].
*   **Alpha Channel Bugs:** Some implementations report bugs in the alpha channel output of the rasterizer after sorting [S3, unofficial].

## Subtopics

### [Temporal Coherence Heuristic for Gaussian Sorting](7339-temporal-coherence-heuristic-for-gaussian-sorting.md)
A method that introduces a temporal coherence heuristic into the tile sorting phase of Gaussian Splatting rasterization, avoiding re-sorting of Gaussians whose depth order has not changed between frames. It sets itself apart from standard per-frame sorting by relying on frame-to-frame motion continuity to skip redundant operations [G].

### Front-to-Back Rendering for Alpha Blending
An ordering technique that sorts draw calls front-to-back based on the dot product of the vector between chunk positions and the camera position, reducing z-buffer burden and increasing speed for alpha blending [S5, unofficial]. It uses a weak ordering: `dot(b.pos - a.pos, cam::pos) < 0` returns true, with tie-breaking by base vertex index [S5, unofficial].

### Z-order Sorting for Training Optimization
Sorts Gaussians in z-order at regular intervals during training to resolve cache contention in the alpha blending backward pass [S6, unofficial]. It significantly slows down training when the number of Gaussians is small due to massive atomic contention and false sharing in cache lines [S6, unofficial].

### Sort Distance Calculation
A GPU compute shader for calculating sort distances (depth) for each splat, using a thread group size of 256 [S7, unofficial]. It inputs a `ViewDataBuffer` and outputs `DistanceBuffer` and `KeyBuffer` [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S2, unofficial].
*   **Performance:** Regular buffers are faster than sparse residency buffers on supported hardware [S1].
*   **Strengths:** Ensures correct transparency rendering [S3, unofficial]. Simple to implement with standard sorting primitives [S2, unofficial].
*   **Limitations:** Sorting overhead increases with $N$. Padding to power of two wastes memory for non-power-of-two counts [S2, unofficial]. Full projection matrix computation is inefficient [S2, unofficial].

## Background
Gaussian Sorting is a fundamental step in 3D Gaussian Splatting rasterization, introduced alongside the original 3DGS method [S1][S3, unofficial]. It ensures that the alpha blending order is correct by sorting Gaussians back-to-front [S3, unofficial]. Implementations vary, with some using compute shaders for radix sorting [S1] and others using Bitonic Sort in WebGPU contexts [S2, unofficial].

## Sources
[S1] Virtual memory for 3D Gaussian Splatting, https://zenodo.org/records/19690968, fetched 2026-10-26
[S2] WebGPU Viewer for 3D Gaussian Splatting Real-Time Radiance Field Rendering, https://github.com/cvlab-epfl/gaussian-splatting-web, fetched 2026-10-26 (unofficial)
[S3] dendenxu/fast-gaussian-rasterization, https://github.com/dendenxu/fast-gaussian-rasterization, fetched 2026-10-26 (unofficial)
[S4] thomasantony/splat, https://github.com/thomasantony/splat, fetched 2026-10-27 (unofficial)
[S5] High Performance Voxel Engine (2021), https://nickmcd.me/2021/04/04/high-performance-voxel-engine/, fetched 2026-10-26 (unofficial)
[S6] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26 (unofficial)
[S7] YuanBaoSMadLab/OpenSplat4D, https://github.com/YuanBaoSMadLab/OpenSplat4D, fetched 2026-10-27 (unofficial)
