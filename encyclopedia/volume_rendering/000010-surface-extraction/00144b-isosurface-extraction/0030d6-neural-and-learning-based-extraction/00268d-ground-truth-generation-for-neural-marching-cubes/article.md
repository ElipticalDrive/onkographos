# Ground Truth Generation for Neural Marching Cubes

Also called: Cube tessellation template optimization, LOD ground truth generation, NMC Data Preparation, NMC GT preprocessing, NMC preprocessing, Neural Marching Cubes (NMC) Data Preparation

## Overview
This method prepares training data for Neural Marching Cubes (NMC) by converting raw 3D meshes into structured ground truth arrays that encode local topological cases and optimized vertex positions [S1]. It solves the problem of generating accurate, differentiable targets for a 3D convolutional neural network to predict mesh topology and geometry, replacing isolated cube processing with learned contextual dependencies [S1]. Unlike [MISE](977-mise-meshing-isosurfaces-by-extracting.md) which optimizes vertex positions directly during training, or [FlexiCubes](3669-flexicubes.md) which uses a differentiable parameterization, this method pre-computes optimal vertex positions via Chamfer distance minimization to create a static ground truth dataset for supervised learning [S1].

## How it works
**Inputs:** A raw 3D mesh (OBJ format) and target grid resolutions (typically 32 or 64) [S1][S2, unofficial].
**Outputs:** HDF5 datasets containing boolean arrays $B_s$, float arrays $F_s$, and masks $M_{B_s}, M_{F_s}$ for each grid cell [S1].

**Data Structures:**
For a grid of size $M \times N \times P$, the ground truth is stored in four arrays [S1]:
1.  **Boolean Part ($B_s$):** Shape $M \times N \times P \times 5$. Stores 5 boolean flags per cell (e.g., face signs, tunnel flags) [S1].
2.  **Float Part ($F_s$):** Shape $M \times N \times P \times 51$. Stores 51 floating-point values per cell, including corner vertex positions (8 vertices $\times$ 3 coords), face vertex positions (3 vertices $\times$ 1 coord), and edge plane parameters (12 edges $\times$ 2 coords) [S1][S2, unofficial].
3.  **Boolean Mask ($M_{B_s}$):** Shape $M \times N \times P \times 5$. 1 if the value is valid/relevant, 0 if invalid or irrelevant [S1].
4.  **Float Mask ($M_{F_s}$):** Shape $M \times N \times P \times 51$. 1 if the value is valid/relevant, 0 if invalid or irrelevant [S1].

**Steps:**

1.  **Voxelization and Downsampling:**
    *   Convert the raw mesh into a high-resolution Signed Distance Field (SDF) or voxel grid (e.g., $1024^3$) [S2, unofficial].
    *   Compute surface intersection points on the high-resolution grid (up to 4096 points per cell) [S2, unofficial].
    *   Downsample the voxels and intersection points to the target grid size ($G \in \{32, 64\}$) by filtering points where coordinates are multiples of `downscale = 1024 // G` [S2, unofficial].
    *   Handle misalignment between voxels and Marching Cubes cells by padding or offsetting during sampling [S2, unofficial].

2.  **Cube Division and Topological Case Determination:**
    *   Divide the grid into individual cubes [S1].
    *   For each cube, compute a $9 \times 9 \times 9$ grid of signed distances inside the cube, providing 9 signed distances per face [S1].
    *   Determine the topological case for each of the six faces by checking connectivity between grid points with the same sign (adjacent points with the same sign are connected) [S1].
    *   Determine the cube case by checking for tunnels: count the number of connected components inside the cube [S1].

3.  **Validity Validation and Masking:**
    *   Validate if the edge, face, or cube can be represented by the predefined tessellation templates [S1].
    *   Check if the number of connected components matches the expected template configuration [S1]. For example, if an edge has endpoints with different signs, the 9 grid points on that edge must contain exactly two connected components (one positive, one negative) [S1].
    *   If the connectivity does not match, the element is deemed **invalid** [S1].
    *   Identify **irrelevant** values (e.g., face sign in an unambiguous face, or tunnel flag in a cube that cannot form a tunnel) [S1].
    *   Generate masks $M_{B_s}$ and $M_{F_s}$: set to 0 for invalid or irrelevant values, 1 otherwise [S1].

4.  **Tessellation Template Placement:**
    *   Select the corresponding tessellation template for the determined topological case [S1].
    *   Determine vertex positions in a specific order to handle shared geometry between adjacent cubes:
        1.  **Edge Vertices:** Found by intersecting cube edges with the original mesh [S1]. No optimization required [S1].
        2.  **Face Vertices:** Optimized to minimize the Chamfer distance objective, similar to interior vertices [S1].
        3.  **Interior Vertices:** Optimized to minimize the Chamfer distance objective [S1].

5.  **Vertex Optimization (Ground Truth Generation):**
    *   For interior vertices, densely sample points on the mesh inside the cube to obtain a point cloud $P$ [S1].
    *   Optimize the positions of face and interior vertices in the tessellation template to minimize the total objective function $L_{total}$ [S1].
    *   Edge vertices are fixed by direct intersection; interior vertices are optimized [S1].

**Objective Function:**
The optimization minimizes the Chamfer Distance between the tessellation template $T$ and the sampled point cloud $P$, plus a regularization term [S1]:

$$L_{total} = L_{P \rightarrow T} + L_{T \rightarrow P} + \gamma L_{reg}$$

Where:
*   $L_{P \rightarrow T} = \frac{1}{|P|} \sum_{p \in P} \min_{t \in T} D(p, t)$ is the point-to-triangle distance [S1].
*   $L_{T \rightarrow P} = \frac{1}{|T|} \sum_{t \in T} \min_{p \in P} D(p, t)$ is the triangle-to-point distance [S1].
*   $L_{reg} = \frac{1}{|V|} \sum_{v_1 \in V} \min_{\{v_1, v_2\} \in E} d(v_1, v_2)$ is the regularization term minimizing edge lengths to keep the surface tight [S1].
*   $D(p, t)$ is the Euclidean distance from point $p$ to triangle $t$ [S1].
*   $d(v_1, v_2)$ is the Euclidean distance between vertices $v_1$ and $v_2$ [S1].
*   $\gamma = 0.1$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def get_local_sdf_grid(grid, x, y, z):
    # Extract 9x9x9 patch, handling boundaries by clamping
    return grid[max(0, x):min(grid.shape[0], x+9),
                max(0, y):min(grid.shape[1], y+9),
                max(0, z):min(grid.shape[2], z+9)]

def count_connected_components_2d(face_grid):
    # BFS to count connected components of same sign
    h, w = face_grid.shape
    visited = np.zeros((h, w), dtype=bool)
    components = 0
    for i in range(h):
        for j in range(w):
            if not visited[i, j]:
                components += 1
                sign = np.sign(face_grid[i, j])
                if sign == 0: sign = 1
                queue = [(i, j)]
                visited[i, j] = True
                while queue:
                    ci, cj = queue.pop(0)
                    for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                        ni, nj = ci+di, cj+dj
                        if 0 <= ni < h and 0 <= nj < w and not visited[ni, nj]:
                            if np.sign(face_grid[ni, nj]) == sign:
                                visited[ni, nj] = True
                                queue.append((ni, nj))
    return components

def count_connected_components_3d(vol_grid):
    # BFS to count connected components in 3D volume
    h, w, d = vol_grid.shape
    visited = np.zeros((h, w, d), dtype=bool)
    components = 0
    for i in range(h):
        for j in range(w):
            for k in range(d):
                if not visited[i, j, k]:
                    components += 1
                    sign = np.sign(vol_grid[i, j, k])
                    if sign == 0: sign = 1
                    queue = [(i, j, k)]
                    visited[i, j, k] = True
                    while queue:
                        ci, cj, ck = queue.pop(0)
                        for di, dj, dk in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                            ni, nj, nk = ci+di, cj+dj, ck+dk
                            if 0 <= ni < h and 0 <= nj < w and 0 <= nk < d and not visited[ni, nj, nk]:
                                if np.sign(vol_grid[ni, nj, nk]) == sign:
                                    visited[ni, nj, nk] = True
                                    queue.append((ni, nj, nk))
    return components

def determine_face_cases(sdf_grid):
    # sdf_grid is 9x9x9. Faces are at z=0, z=8, y=0, y=8, x=0, x=8
    cases = []
    cases.append(count_connected_components_2d(sdf_grid[:, :, 0]))
    cases.append(count_connected_components_2d(sdf_grid[:, :, 8]))
    cases.append(count_connected_components_2d(sdf_grid[:, 0, :]))
    cases.append(count_connected_components_2d(sdf_grid[:, 8, :]))
    cases.append(count_connected_components_2d(sdf_grid[0, :, :]))
    cases.append(count_connected_components_2d(sdf_grid[8, :, :]))
    return cases

def check_tunnel_connectivity(sdf_grid):
    return count_connected_components_3d(sdf_grid)

def validate_template(cube_case, face_cases):
    # Compares component counts against predefined template configs
    return True, False

def compute_edge_intersections(mesh, x, y, z):
    # Returns 12 edge vertices
    return np.zeros((12, 3))

def sample_mesh_interior(mesh, x, y, z):
    # Returns dense point cloud P inside the cube
    return np.random.rand(100, 3)

def point_triangle_distance(p, t):
    v0, v1, v2 = t
    e1, e2 = v1 - v0, v2 - v0
    n = np.cross(e1, e2)
    d = np.dot(n, p - v0) / np.linalg.norm(n)
    return abs(d)

def min_dist_to_triangle(p, triangles):
    return np.min([point_triangle_distance(p, t) for t in triangles])

def min_dist_to_point(triangle, points):
    return np.min([point_triangle_distance(p, triangle) for p in points])

def edge_length(v1, v2):
    return np.linalg.norm(v1 - v2)

def compute_gradients(loss, vertices, template, points):
    # Numerical gradient for self-contained implementation
    eps = 1e-4
    grad = np.zeros_like(vertices)
    for i in range(vertices.shape[0]):
        vertices[i] += eps
        loss_plus = np.mean([min_dist_to_triangle(p, template.triangles) for p in points]) + \
                     np.mean([min_dist_to_point(t, points) for t in template.triangles]) + \
                     0.1 * np.mean([edge_length(template.vertices[e[0]], template.vertices[e[1]]) for e in template.edges])
        vertices[i] -= 2*eps
        loss_minus = np.mean([min_dist_to_triangle(p, template.triangles) for p in points]) + \
                     np.mean([min_dist_to_point(t, points) for t in template.triangles]) + \
                     0.1 * np.mean([edge_length(template.vertices[e[0]], template.vertices[e[1]]) for e in template.edges])
        vertices[i] += eps
        grad[i] = (loss_plus - loss_minus) / (2*eps)
    return grad

def optimize_vertices(template, edge_vertices, interior_points, gamma=0.1):
    vertices = template.vertices.copy()
    vertices[template.edge_indices] = edge_vertices
    for iteration in range(1000):
        p_to_t = np.mean([min_dist_to_triangle(p, template.triangles) for p in interior_points])
        t_to_p = np.mean([min_dist_to_point(t, interior_points) for t in template.triangles])
        reg = np.mean([edge_length(vertices[e[0]], vertices[e[1]]) for e in template.edges])
        loss = p_to_t + t_to_p + gamma * reg
        gradients = compute_gradients(loss, vertices, template, interior_points)
        vertices -= 0.01 * gradients
    return vertices

def generate_ground_truth(mesh, target_grid_size=32):
    high_res_size = 1024
    # Placeholder for actual mesh voxelization
    sdf_grid = np.random.randn(high_res_size, high_res_size, high_res_size)
    downscale = high_res_size // target_grid_size
    low_res_sdf = sdf_grid[::downscale, ::downscale, ::downscale]

    num_cells = (target_grid_size + 1) ** 3
    bool_data = np.zeros((num_cells, 5), dtype=np.float32)
    float_data = np.zeros((num_cells, 51), dtype=np.float32)
    mask_bool = np.ones((num_cells, 5), dtype=np.float32)
    mask_float = np.ones((num_cells, 51), dtype=np.float32)

    for z in range(target_grid_size + 1):
        for y in range(target_grid_size + 1):
            for x in range(target_grid_size + 1):
                cell_idx = (z * (target_grid_size + 1) + y) * (target_grid_size + 1) + x
                local_sdf = get_local_sdf_grid(low_res_sdf, x, y, z)
                face_cases = determine_face_cases(local_sdf)
                has_tunnel = check_tunnel_connectivity(local_sdf)
                cube_case = 0 # Simplified case ID
                is_valid, is_irrelevant = validate_template(cube_case, face_cases)

                if not is_valid:
                    mask_bool[cell_idx, :] = 0
                    mask_float[cell_idx, :] = 0
                    continue

                # Template setup
                template = type('Template', (), {'vertices': np.zeros((10, 3)), 'triangles': np.zeros((5, 3, 3)), 'edges': [(0, 1), (1, 2)], 'edge_indices': [0, 1]})()
                edge_vertices = compute_edge_intersections(mesh, x, y, z)
                interior_points = sample_mesh_interior(mesh, x, y, z)
                optimized_vertices = optimize_vertices(template, edge_vertices, interior_points, gamma=0.1)

                bool_data[cell_idx] = np.zeros(5) # Simplified encoding
                float_data[cell_idx] = optimized_vertices.flatten()[:51]

                if is_irrelevant:
                    mask_bool[cell_idx, :] = 0
                    mask_float[cell_idx, :] = 0

    return bool_data, float_data, mask_bool, mask_float
```

**Parameters:**
*   $\gamma = 0.1$: Weight for the regularization term $L_{reg}$ [S1].
*   `cell_size = 8`: Ratio between grid cell size and base voxel size (used in some implementations) [S2, unofficial].
*   `grid_size_list = [32, 64]`: Target grid resolutions for ground truth generation [S2, unofficial].
*   `configs` shape $32768 \times 3$: Stores `[case_id, #insideCC, #outsideCC]` for all $2^{15}$ possible voxel occupancy patterns [S2, unofficial].
*   `tessellations` shape $32768 \times \text{max\_num\_of\_triangles} \times 3$: Stores triangle vertex indices for each case [S2, unofficial].
*   `num_of_int_params = 1 + 1 + 3 + 1`: Integer parameters per cell (case ID, corner V count, face V count, internal V count) [S2, unofficial].
*   `num_of_float_params = 8 \times 3 + 3 \times 1 + 12 \times 2`: Float parameters per cell (8 corner vertices $\times$ 3 coords, 3 face vertices $\times$ 1 coord, 12 edge plane params $\times$ 2 coords) [S2, unofficial].

**Pitfalls:**
*   **Voxel-Cell Misalignment:** Voxels and Marching Cubes cells are not inherently aligned; this must be handled by padding or offsetting during voxel sampling [S2, unofficial].
*   **Invalid Cases:** Complex structures or multiple intersections on a single edge may not be representable by the predefined templates [S1]. These cells must be masked out to prevent training errors [S1].
*   **Computational Cost:** Directly optimizing vertices for every cell during training is intractable due to memory and time costs; hence, ground truth is pre-computed [S1].

## Subtopics

### [NDC Ground Truth LOD Generation via Least-Squares Plane Fitting](4398-ndc-ground-truth-lod-generation-via-least-squares-plane-fitt.md)
This method generates multi-resolution ground truth data for Neural Distance Fields (NDC) by fitting planes to surface intersection points within grid cells. It solves the problem of creating accurate per-cell labels (signs and plane parameters) from high-resolution voxel and intersection data, which are then used to train a CNN to predict Marching Cubes configurations. It differs from gradient-based methods by explicitly using computed intersection points and their normals for least-squares fitting.

### Ground Truth Generation for Evaluation
This variant generates ground truth isosurfaces for evaluating mesh extraction quality [S3]. It samples a $512 \times 512 \times 512$ voxel grid and uses linear interpolation for isovertex positions on zero-crossing edges to create a high-fidelity reference mesh [S3]. Test meshes are extracted from a $64 \times 64 \times 64$ voxel grid and compared to this ground truth using the Metro tool to measure distances [S3]. Gradient computation can use analytically computed gradients $\nabla F$ or central differences approximation [S3].

## Operating characteristics
*   **Time Complexity:** The preprocessing step is computationally expensive due to high-resolution sampling ($1024^3$) and per-cube optimization [S1].
*   **Memory Complexity:** The ground truth datasets are large [S1]. For a $64^3$ grid, the boolean part is $65^3 \times 5$ floats and the float part is $65^3 \times 51$ floats [S1][S2, unofficial]. The HDF5 layout includes additional arrays for SDF, voxels, and integer parameters [S2, unofficial].
*   **Strengths:** Produces high-quality ground truth that preserves sharp features and complex topologies better than classical MC heuristics [S1]. Masks $M_{B_s}$ and $M_{F_s}$ indicate valid or irrelevant values in the representation [S1].
*   **Limitations:** Requires pre-processing of all training meshes. Cannot handle topological cases not covered by the predefined templates (e.g., multiple intersections on an edge) [S1].
*   **When to use:** When training a supervised CNN for isosurface extraction where high fidelity and sharp feature preservation are critical [S1].
*   **When not to use:** When computational resources for preprocessing are limited, or when the input geometry contains topological complexities not supported by the NMC template library [S1].

## Background
Neural Marching Cubes (NMC) was introduced by Zhiqin Chen and Hao Zhang in 2021 [S1]. The method addresses the inability of classical Marching Cubes to recover sharp features by replacing isolated cube processing with a learned model that accounts for local geometric context [S1]. By learning the mapping from implicit fields to mesh configurations, NMC achieves higher quality reconstructions [S1]. The ground truth generation process is a critical preprocessing step that converts raw meshes into the structured format required for training the 3D CNN [S1]. The implementation is available in the official NMC repository [S2, unofficial].

## Sources
[S1] Neural marching cubes, https://doi.org/10.1145/3478513.3480518, fetched 2026-10-26
[S2] czq142857/NMC, https://github.com/czq142857/NMC, fetched 2026-10-26 (unofficial)
[S3] Accurate Isosurface Interpolation with Hermite Data, https://ieeexplore.ieee.org/document/7335492/, fetched 2026-11-05
