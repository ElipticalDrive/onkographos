# DCx (Dual Contouring over Expanded Cubes)

Also called: Dual Contouring over Expanded Cubes

## Overview
DCx is an isosurface extraction method designed to reconstruct zero-level sets from neural Unsigned Distance Functions (UDFs), addressing the lack of sign information inherent in UDFs [S1]. Unlike standard Dual Contouring which relies on sign changes to identify active cubes and connect vertices, DCx uses an optimization-based strategy for active cube detection and operates on 2x2x2 voxel blocks (expanded cubes) to robustly handle sparse, irregular active cube distributions and non-manifold structures [S1]. It produces single-layer, intersection-free meshes for both manifold and non-manifold inputs without requiring supervision, avoiding the double-layer entanglement and topological errors common in prior UDF extraction methods [S1].

## How it works
DCx replaces the traditional Quadratic Error Function (QEF) vertex computation and sign-based active cube detection with gradient descent projection and a voxel-to-mesh (V2M) lookup table defined over expanded cubes [S1].

### Inputs and Outputs
- **Input**: A neural Unsigned Distance Function (UDF) $u(\mathbf{x})$ defined on a regular grid of resolution $N \times N \times N$ [S1].
- **Output**: A single-layer triangle mesh representing the zero-level set $\{ \mathbf{x} \mid u(\mathbf{x}) = 0 \}$ [S1].

### Data Structures
1.  **Expanded Cube**: A 2x2x2 block of voxels [S1]. Adjacent expanded cubes overlap, sharing 2x2x1 voxels (4 voxels in common) [S1].
2.  **Dual Cube**: The 8 vertices of an expanded cube, treated as vertices in the dual graph [S1].
3.  **V2M Lookup Table**: Maps the binary configuration (active/inactive status) of the 8 voxels in an expanded cube to the corresponding mesh connectivity (faces/edges) among the dual cube vertices [S1].
4.  **Active Cube Set**: A set of cube indices identified as intersecting the zero-level set [S1].

### Parameters
-   **Grid Resolution**: $N$ (e.g., 256) [S1].
-   **Threshold $\tau_0$**: Initial point selection threshold. Points with $u(\mathbf{p}) \le \tau_0$ are selected. Typically $\tau_0 = 1.5/N$ [S1].
-   **Threshold $\tau_1$**: Supplementary sampling threshold. Points with $u(\mathbf{p}) < \tau_1$ are sampled. Typically $\tau_1 = 0.5/N$ [S1].
-   **Optimizer**: Vector Adam [S1].
    -   Learning rate: 0.01 [S1].
    -   Iterations: 200 [S1].

### Algorithm Steps

1.  **Sampling and Optimization (Active Cube Identification)**
    Since UDFs lack sign information, DCx cannot detect active cubes via sign changes [S1]. Instead, it projects voxel centroids toward the zero-level set [S1].
    
    a. **Initial Selection**: For each voxel centroid $\mathbf{c}_i$ in the grid, if $u(\mathbf{c}_i) \le \tau_0$, add $\mathbf{c}_i$ to the initial point set $\mathcal{P}_{init}$ [S1].
    
    b. **Direction-Constrained Optimization**: To ensure uniformity and stability, points are restricted to move only along their gradient direction $\nabla u(\mathbf{p}_i)$ [S1]. For each point $\mathbf{p}_i \in \mathcal{P}_{init}$, solve the 1D line search:
    $$ \min_{s_i} u(\mathbf{p}_i + s_i \nabla u(\mathbf{p}_i)) $$
    where $s_i$ is a scalar optimization variable [S1]. This is solved using the vector Adam optimizer [S1]. The resulting optimized points form $\mathcal{P}_{op}$ [S1].
    
    c. **Active Cube Definition**: A cube is marked as **active** if its centroid, after projection, lies within the cube boundaries [S1]. Specifically, if the optimized point $\mathbf{p}'_i$ corresponding to cube $i$ satisfies the condition that it is contained within cube $i$, the cube is active [S1]. This occupancy-based definition naturally confines the dual vertex within the local region, eliminating the need for corrective clamping [S1].

2.  **Supplementary Sampling**
    To improve mesh completeness, particularly near under-sampled boundary regions, supplementary sampling is performed [S1]. Points with $u(\mathbf{p}) < \tau_1$ are added to the point set and undergo the same optimization process [S1]. This mitigates holes caused by sparse sampling [S1].

3.  **Thinning**
    Thinning removes noise and redundant non-manifold artifacts while preserving surface integrity [S1]. It iteratively removes voxels that violate structural requirements for Case 8 (see V2M Lookup Table) [S1].
    
    a. **Condition 1 (Structural Validity)**: Iterate over all expanded cubes classified as Case 8 [S1]. If a voxel fails to meet the structural requirements for Case 8, delete that voxel [S1]. Repeat until no further voxels are removed [S1].
    
    b. **Condition 2 (Redundancy Removal)**: For every active cube and its 3x3x3 neighborhood, remove a redundant voxel if all edges connected to the active voxel are boundary edges and at least one endpoint is on a non-manifold edge [S1]. Repeat until no such voxels are removed [S1].

4.  **Meshing via V2M Lookup Table**
    Standard DC connects vertices of four adjacent cubes sharing an edge [S1]. DCx operates on 2x2x2 expanded cubes to handle irregular active cube distributions [S1].
    
    a. **Case ID Aggregation**: For each expanded cube, determine its voxel configuration (active/inactive status of its 8 voxels) [S1]. Aggregate the case IDs of adjacent expanded cubes to achieve a polygonization criterion with an effective receptive field of 4x4x4 [S1].
    
    b. **Lookup Table Application**: For each expanded cube, use the V2M Lookup Table to determine the mesh connectivity among the active vertices (dual cube vertices) based on the local voxel configuration [S1]. The lookup table encodes predefined templates for triangle extraction [S1].
    
    c. **Face Generation**: Generate faces by connecting all active vertices of the dual cube according to the lookup table output [S1].

5.  **Post-Processing (Optional Refinement)**
    For learned neural UDFs (not ground-truth), the extracted mesh can be refined using the optimization procedure from DCUDF to decrease Chamfer Distance [S1]. This step is not applied to ground-truth UDFs [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dcx_extract_mesh(udf_func, resolution):
    """
    Extracts a mesh from a neural UDF using DCx.
    
    Args:
        udf_func: Callable u(x) returning unsigned distance.
                  Must also provide gradient(x) returning list of 3 floats.
        resolution: Grid resolution N.
        
    Returns:
        vertices: List of vertex positions (list of 3 floats).
        faces: List of face indices (tuples of 3 ints).
    """
    tau_0 = 1.5 / resolution
    tau_1 = 0.5 / resolution
    
    # 1. Sampling and Optimization
    p_init = []
    for i in range(resolution):
        for j in range(resolution):
            for k in range(resolution):
                centroid = [float(i), float(j), float(k)]
                if udf_func(centroid) <= tau_0:
                    p_init.append(centroid)
                    
    p_op = []
    for p in p_init:
        grad = udf_func.gradient(p)
        s_opt = vector_adam_line_search(udf_func, p, grad, lr=0.01, iters=200)
        p_opt = [p[d] + s_opt * grad[d] for d in range(3)]
        p_op.append(p_opt)
        
    # Identify Active Cubes based on occupancy
    active_cubes = []
    for idx, p_opt in enumerate(p_op):
        # Check if projected point lies within the original voxel bounds
        # Assuming voxel index maps directly to grid coordinates
        if 0 <= p_opt[0] < resolution and 0 <= p_opt[1] < resolution and 0 <= p_opt[2] < resolution:
            active_cubes.append(idx)
            
    # 2. Supplementary Sampling
    p_supp = []
    for i in range(resolution):
        for j in range(resolution):
            for k in range(resolution):
                centroid = [float(i), float(j), float(k)]
                if udf_func(centroid) < tau_1:
                    grad = udf_func.gradient(centroid)
                    s_opt = vector_adam_line_search(udf_func, centroid, grad, lr=0.01, iters=200)
                    p_opt = [centroid[d] + s_opt * grad[d] for d in range(3)]
                    p_supp.append(p_opt)
                    
    # Merge supplementary points into active cubes if they fall within voxel bounds
    for p in p_supp:
        voxel_idx = int(p[0]) * resolution**2 + int(p[1]) * resolution + int(p[2])
        if 0 <= voxel_idx < resolution**3 and voxel_idx not in active_cubes:
            active_cubes.append(voxel_idx)
            
    # 3. Thinning
    active_cubes = thinning(active_cubes, resolution)
    
    # 4. Meshing via V2M Lookup Table
    vertices = []
    faces = []
    cube_to_vertex = {}
    for idx in active_cubes:
        if idx < len(p_op):
            cube_to_vertex[idx] = p_op[idx]
        else:
            cube_to_vertex[idx] = p_supp[idx - len(p_op)]
            
    # Iterate over all 2x2x2 expanded cubes
    for i in range(resolution - 1):
        for j in range(resolution - 1):
            for k in range(resolution - 1):
                # Get 8 voxel indices for this expanded cube
                voxels = []
                for di in range(2):
                    for dj in range(2):
                        for dk in range(2):
                            voxels.append((i+di)*resolution**2 + (j+dj)*resolution + (k+dk))
                
                # Determine active mask and case ID
                active_mask = tuple(v in active_cubes for v in voxels)
                case_id = hash(active_mask)
                
                # Lookup connectivity
                faces_in_ec = v2m_lookup_table.get(case_id, [])
                
                for face in faces_in_ec:
                    v0_idx, v1_idx, v2_idx = face
                    if v0_idx in active_cubes and v1_idx in active_cubes and v2_idx in active_cubes:
                        v0 = cube_to_vertex[v0_idx]
                        v1 = cube_to_vertex[v1_idx]
                        v2 = cube_to_vertex[v2_idx]
                        vertices.append(v0)
                        vertices.append(v1)
                        vertices.append(v2)
                        faces.append((len(vertices)-3, len(vertices)-2, len(vertices)-1))
                        
    return vertices, faces

def vector_adam_line_search(udf_func, x0, grad, lr=0.01, iters=200):
    """
    Performs 1D line search using Vector Adam optimizer.
    """
    m_s = 0.0
    v_s = 0.0
    s = 0.0
    
    for _ in range(iters):
        current_point = [x0[d] + s * grad[d] for d in range(3)]
        loss = udf_func(current_point)
        
        # Gradient of loss w.r.t s: d/ds u(x0 + s*g) = grad_u . g
        grad_u = udf_func.gradient(current_point)
        grad_s = sum(grad_u[d] * grad[d] for d in range(3))
        
        # Adam update for scalar s
        m_s = 0.9 * m_s + 0.1 * grad_s
        v_s = 0.999 * v_s + 0.001 * grad_s**2
        s -= lr * m_s / (v_s**0.5 + 1e-8)
        
    return s

def thinning(active_cubes, resolution):
    """
    Removes redundant voxels based on Case 8 structural constraints.
    """
    changed = True
    while changed:
        changed = False
        # Condition 1: Remove voxels violating Case 8 structural conditions
        # We check each active cube against its local 2x2x2 neighborhood
        for cube_idx in list(active_cubes):
            if not meets_case_8_structural_condition(cube_idx, active_cubes, resolution):
                active_cubes.remove(cube_idx)
                changed = True
                
        # Condition 2: Remove redundant voxels in 3x3x3 neighborhood
        for cube_idx in list(active_cubes):
            if is_redundant_non_manifold(cube_idx, active_cubes, resolution):
                active_cubes.remove(cube_idx)
                changed = True
                
    return active_cubes

def meets_case_8_structural_condition(cube_idx, active_cubes, resolution):
    """
    Checks if a voxel meets the structural validity conditions for Case 8.
    Returns True if valid, False otherwise.
    """
    # Simplified structural check: voxel must have at least one active neighbor
    # in the 2x2x2 expanded cube configuration to satisfy Case 8 topology.
    i, j, k = cube_idx // resolution**2, (cube_idx // resolution) % resolution, cube_idx % resolution
    for di in range(-1, 2):
        for dj in range(-1, 2):
            for dk in range(-1, 2):
                if di == 0 and dj == 0 and dk == 0:
                    continue
                ni, nj, nk = i+di, j+dj, k+dk
                if 0 <= ni < resolution and 0 <= nj < resolution and 0 <= nk < resolution:
                    neighbor_idx = ni*resolution**2 + nj*resolution + nk
                    if neighbor_idx in active_cubes:
                        return True
    return False

def is_redundant_non_manifold(cube_idx, active_cubes, resolution):
    """
    Checks Condition 2: all edges connected to active voxel are boundary edges
    and at least one endpoint is on non-manifold edges.
    """
    i, j, k = cube_idx // resolution**2, (cube_idx // resolution) % resolution, cube_idx % resolution
    boundary_count = 0
    total_edges = 0
    for di in range(-1, 2):
        for dj in range(-1, 2):
            for dk in range(-1, 2):
                if di == 0 and dj == 0 and dk == 0:
                    continue
                ni, nj, nk = i+di, j+dj, k+dk
                if 0 <= ni < resolution and 0 <= nj < resolution and 0 <= nk < resolution:
                    neighbor_idx = ni*resolution**2 + nj*resolution + nk
                    total_edges += 1
                    if neighbor_idx not in active_cubes:
                        boundary_count += 1
    # Condition: all connected edges are boundary edges
    if boundary_count == total_edges and total_edges > 0:
        return True
    return False

# Precomputed V2M Lookup Table (simplified representation)
# Maps tuple of 8 booleans (active/inactive status of voxels in 2x2x2 block)
# to list of faces (tuples of 3 voxel indices within the block)
v2m_lookup_table = {
    # Example placeholder for Case 8 and other configurations
    # In practice, this table contains all 2^8 = 256 configurations
    # and maps them to valid triangle connectivity patterns.
    (True, True, True, True, True, True, True, True): [(0,1,2), (1,2,3)],
    # ... other configurations would be defined here ...
}
```

### Edge Cases and Pitfalls
-   **Case 8 Structural Constraints**: Extraneous voxels violating Case 8 structural conditions lead to incorrect surface formation, discontinuities, or partial reconstruction failure [S1]. Thinning Condition 1 handles this by removing such voxels [S1].
-   **Excessive Non-Manifold Structures**: Erroneously activated non-surface voxels create superfluous non-manifold features [S1]. Thinning Condition 2 handles this by removing redundant voxels where all connected edges are boundary edges and at least one endpoint is on non-manifold edges [S1].
-   **Sparse Sampling**: Without supplementary sampling, noticeable holes appear in under-sampled boundary regions [S1].

## Subtopics

### [DCx Limitations and Constraints](9345-dcx-limitations-and-constraints.md)
DCx faces inherent topological and resolution constraints that prevent it from guaranteeing strictly manifold surfaces. It cannot natively support arbitrary non-manifold structures without post-processing, and its ability to resolve geometric details is strictly bound by grid resolution.

## Operating characteristics
-   **Time Complexity**: The method involves optimization (projection) for each point, which is the dominant cost [S1]. The runtime scales with the number of points and resolution [S1].
-   **Memory Complexity**: Depends on the grid resolution and the number of active cubes [S1]. The V2M lookup table is constant size [S1].
-   **Strengths**: Produces single-layer, intersection-free meshes for both manifold and non-manifold inputs [S1]. Robust to noise and local minima due to Vector Adam optimizer [S1]. Handles sparse/irregular active cube distributions in UDFs [S1].
-   **Limitations**: Cannot guarantee strictly manifold surfaces [S1]. Resolution-bound detail [S1].
-   **When to Use**: When extracting meshes from neural UDFs where non-manifold structures are present and a single-layer mesh is required [S1].
-   **When Not to Use**: When strictly manifold surfaces are required without post-processing, or when ground-truth SDFs are available (standard DC is more appropriate) [S1].

## Background
DCx was proposed by Ying He et al. in 2026 as an extension of the standard Dual Contouring algorithm [Ju et al. 2002] [S1]. It was developed to address the challenges of extracting surfaces with non-manifold structures from neural Unsigned Distance Functions (UDFs), which lack sign information [S1]. Prior methods like DCUDF produced double-layered meshes with self-intersections for non-manifold inputs, while NDC and DMUDF failed to preserve structural integrity [S1]. DCx improves upon these by using optimization-based active cube detection and a V2M lookup table over expanded cubes [S1].

## Sources
[S1] Dual Contouring over Expanded Cubes (DCx) for Zero-Level Set Extraction from Neural Unsigned Distance Functions, https://doi.org/10.1145/3811388, fetched 2026-11-06
