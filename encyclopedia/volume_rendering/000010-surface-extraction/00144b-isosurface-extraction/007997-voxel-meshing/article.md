# Voxel Meshing

Also called: Sparse Voxel Marching Cubes

## Overview
Voxel Meshing is a surface extraction method that computes a Signed Distance Function (SDF) at the corners of voxels within a hybrid voxel-octree to find a zero level-set $\mathcal{S}$ [S1]. Unlike standard TSDF-based methods that assign a single scalar value per voxel and require uniform resolution for consistent meshing, Voxel Meshing supports voxels of varying levels (sparse octree) by evaluating SDFs at multiple corner points per voxel [S1]. This allows for accurate surface reconstruction across varying voxel densities without altering the underlying octree structure [S1].

## How it works
**Inputs:**
- A hybrid voxel-octree structure where leaf nodes represent voxels at different levels $L$.
- A point cloud $\mathcal{P}$ containing points $q$ with associated normal vectors $\mathbf{n}_q$, representing the zero level-set $\mathcal{S}$ [S1].
- A minimum distance threshold $\mathcal{T}_{min}$ for neighbor search [S1].

**Outputs:**
- A triangular mesh representing the isosurface $\mathcal{S}$ [S1].

**Data Structures:**
- **Hybrid Voxel-Octree:** Nodes are indexed by Morton codes for $O(1)$ access to a leaf node and its 26 adjacent neighbors [S1].
- **Leaf Node Properties:** Each leaf node has an associated voxel level $L$ and edge length. For indoor scenes, the leaf node edge length is typically 0.05 m [S1].
- **Corner Points:** For a voxel at level $L$, there are $(L+1)^3$ corner points $p_i$, where $i \in [0, (L+1)^3 - 1]$ [S1].

**Parameters:**
- $L$: The level of the voxel, determining the granularity of the corner grid.
- $\mathcal{T}_{min}$: The search radius for nearest neighbors. In the source implementation, $\mathcal{T}_{min} = 0.02$ m [S1].

**Algorithm Steps:**

1.  **Iterate over Leaf Nodes:** For each leaf node in the hybrid voxel-octree, identify its level $L$ and the geometric bounds of the voxel cube [S1].

2.  **Compute Corner SDFs:** For each corner point $p_i$ of the voxel cube:
    a. Find the nearest neighbor point $q$ in the input point cloud $\mathcal{P}$ such that the distance $|p_i - q| < \mathcal{T}_{min}$ [S1].
    b. Compute the Signed Distance Function value $SDF(p_i)$ using the formula:
       $$SDF(p_i) = \mathbf{n}_q^T (q - p_i)$$
       where $\mathbf{n}_q$ is the normal vector of point $q$ [S1].
    c. Store $SDF(p_i)$ for all $i \in [0, (L+1)^3 - 1]$ [S1].

3.  **Extract Triangular Faces:** Identify vertices on the voxel boundaries where the SDF changes sign [S1].
    a. **Same-Level Adjacency:** If adjacent voxels are at the same level $L$, the corner divisions are consistent. Vertices $p_0$ to $p_6$ and $q_0$ to $q_6$ (representing shared boundaries) are identical [S1].
    b. **Different-Level Adjacency:** If adjacent voxels are at different levels (e.g., a high-level voxel adjacent to a low-level voxel), linearly approximate the vertices of the low-level voxel using the vertices of the high-level voxel. Specifically, use vertices $p_0$ to $p_6$ of the high-level voxel to approximate vertices $q_0$ to $q_6$ of the low-level voxel, resulting in modified vertices $p'_0$ to $p'_6$ [S1]. This ensures vertex position consistency across the mesh [S1].

4.  **Mesh Generation:** Construct triangular faces based on the consistent vertex positions and the computed SDF signs at the corners [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_meshing(octree, point_cloud, t_min):
    """
    Extracts a triangular mesh from a hybrid voxel-octree using SDF corner evaluation.
    
    Args:
        octree: A hybrid voxel-octree structure with leaf nodes containing level L.
        point_cloud: A list of points q with normals n_q.
        t_min: Maximum distance for nearest neighbor search.
        
    Returns:
        mesh: A triangular mesh object.
    """
    mesh = Mesh()
    
    # Iterate over all leaf nodes in the octree
    for leaf in octree.leaf_nodes():
        L = leaf.level
        voxel_bounds = leaf.get_bounds()
        
        # Generate corner points p_i for the voxel cube
        # Number of corners is (L+1)^3
        corners = generate_cube_corners(voxel_bounds, L)
        
        sdf_values = []
        
        # Compute SDF for each corner
        for i, p_i in enumerate(corners):
            # Find nearest neighbor q in point_cloud within t_min
            q, n_q = find_nearest_neighbor(p_i, point_cloud, t_min)
            
            if q is not None:
                # SDF formula: n_q^T * (q - p_i)
                sdf_val = dot(n_q, subtract(q, p_i))
                sdf_values.append(sdf_val)
            else:
                # If no neighbor found, handle as outside or undefined
                # [G] Default to positive SDF (outside) or skip if strictly bounded
                sdf_values.append(1.0) 
        
        # Extract faces for this voxel
        # Note: The specific topology mapping from SDF signs to triangles
        # depends on the chosen Marching Cubes variant adapted for sparse grids.
        # The source emphasizes consistency at boundaries rather than the 
        # specific lookup table.
        
        faces = extract_faces_from_sdf(corners, sdf_values, L)
        mesh.add_faces(faces)
        
    # Handle boundary consistency between different level voxels
    # The source describes linear approximation for low-level vertices
    # based on high-level neighbors. This is typically handled during
    # the face extraction or a post-processing merge step.
    mesh.ensure_boundary_consistency(octree)
    
    return mesh

def find_nearest_neighbor(p, point_cloud, t_min):
    """
    Finds the nearest point q in point_cloud to p such that |p - q| < t_min.
    Returns (q, n_q) or (None, None).
    """
    best_q = None
    best_n = None
    min_dist = t_min
    
    # [G] In practice, use a spatial index (e.g., KD-Tree) for efficiency.
    # Here we assume a linear scan for clarity as per source description.
    for q in point_cloud:
        dist = length(subtract(p, q))
        if dist < min_dist:
            min_dist = dist
            best_q = q
            best_n = q.normal
            
    return best_q, best_n

def generate_cube_corners(bounds, L):
    """
    Generates (L+1)^3 corner points for a voxel cube defined by bounds.
    """
    corners = []
    # bounds is typically min_corner and max_corner
    min_c = bounds.min
    max_c = bounds.max
    
    # Step size for level L
    # If L=0, 1 point? No, L determines granularity.
    # Source says (L+1)^3 corners. 
    # If L=0, 1 corner? Usually L=0 implies 1 voxel, 8 corners.
    # The source formula i in [0, (L+1)^3] suggests indices.
    # Let's assume L is a subdivision index.
    # If L=0, 1x1x1 grid -> 8 corners? Or 1 corner?
    # Source: "number of corner point p_i is determined by the voxel's level L"
    # and "i in [0, (L+1)^3]". This implies (L+1)^3 points.
    # If L=0, 1 point. If L=1, 8 points.
    # This suggests L is the number of subdivisions minus 1?
    # Or L=0 is a single point?
    # Standard Marching Cubes uses 8 corners.
    # Let's assume L=0 corresponds to 1x1x1 (8 corners) is NOT the case here.
    # The source says "(L+1)^3".
    # If L=0, 1 corner. This is unusual for MC.
    # However, the source explicitly states: "i in [0, (L+1)^3]".
    # And "p_i represents the corner of the cube".
    # We will follow the source's count strictly.
    
    steps = L + 1
    dx = (max_c.x - min_c.x) / (steps - 1) if steps > 1 else 0
    dy = (max_c.y - min_c.y) / (steps - 1) if steps > 1 else 0
    dz = (max_c.z - min_c.z) / (steps - 1) if steps > 1 else 0
    
    for i in range(steps):
        for j in range(steps):
            for k in range(steps):
                x = min_c.x + i * dx
                y = min_c.y + j * dy
                z = min_c.z + k * dz
                corners.append(Point(x, y, z))
                
    return corners
```

**Edge Cases and Pitfalls:**
- **No Neighbor Found:** If a corner $p_i$ has no nearest neighbor within $\mathcal{T}_{min}$, the SDF is undefined. The implementation must handle this, e.g., by assigning a default sign or skipping the voxel [G].
- **Boundary Consistency:** When adjacent voxels have different levels, naive extraction leads to gaps or overlaps. The linear approximation of low-level vertices using high-level vertices is critical for watertightness [S1].
- **Precision:** The SDF calculation relies on the accuracy of the normal vector $\mathbf{n}_q$. Noisy normals can lead to incorrect SDF signs and topological errors [S1].

## Operating characteristics
- **Time Complexity:** Voxel indexing is $O(1)$ using Morton codes [S1]. Nearest neighbor search is the dominant cost; with a spatial index, it can be close to $O(\log N)$ per corner, otherwise $O(N)$ per corner [S1].
- **Memory Complexity:** Depends on the size of the hybrid voxel-octree and the point cloud. The octree stores only leaf nodes and necessary internal nodes [S1].
- **Strengths:** Supports sparse, multi-resolution data (hybrid voxel-octree) without requiring uniform resolution. Improves surface accuracy in complex regions compared to uniform TSDF methods [S1].
- **Limitations:** Requires a point cloud with normals. More complex to implement than standard Marching Cubes due to boundary handling between different voxel levels [S1].

## Background
Voxel Meshing, also known as Sparse Voxel Marching Cubes, was introduced in the context of incremental mesh reconstruction using a hybrid voxel-octree. It addresses the limitations of TSDF-based methods like VoxelHashing, which require uniform voxel sizes for consistent meshing [S1]. The method was presented in the paper "HVOFusion: Incremental Mesh Reconstruction Using Hybrid Voxel Octree" [S1]. It is used in 3D reconstruction pipelines, particularly for indoor scenes, where it combines neural and volumetric methods or serves as a surface extraction step from point clouds [S1].

## Sources
[S1] HVOFusion: Incremental Mesh Reconstruction Using Hybrid Voxel Octree, https://doi.org/10.24963/ijcai.2024/757, fetched 2026-10-26
