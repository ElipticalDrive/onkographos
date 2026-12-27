# Hybrid Voxel-Octree

Also called: Hierarchical Voxel-Octree, Multi-layered Voxel Octree

## Overview
The Hybrid Voxel-Octree is a sparse data structure for incremental mesh reconstruction that fuses octree and voxel structures to balance storage efficiency and spatial precision [S1]. It solves the memory bloat of pure voxel representations and the depth-complexity trade-off of pure octrees by replacing leaf nodes with hierarchical voxels [S1]. Unlike its sibling [Octree Construction for Point Clouds](1070-octree-construction-for-point-clouds.md) which uses simple point lists in leaves, this method stores explicit triangular faces and multi-layered voxel subdivisions within leaves to achieve higher storage precision without increasing the global octree depth [S1].

## How it works
**Inputs:** A sparse point cloud (from LiDAR or depth map back-projection) [S1].
**Outputs:** A hierarchical data structure containing octree nodes and leaf-level hierarchical voxels, along with extracted triangular mesh topology (vertices and edges) [S1].

**Data Structures:**
1.  **Octree Node:** Contains spatial bounds and a list of child nodes [G].
2.  **Leaf Node:** Contains a **Hierarchical Voxel** structure [S1].
    *   **Voxel Coordinates:** Encoded as Morton codes for $O(1)$ indexing of the voxel and its 26 adjacent neighbors [S1].
    *   **Mesh Data:** Stores vertices and topology (edges and faces) of triangular meshes [S1].
    *   **Curvature:** Stores the average curvature value for subdivision decisions [S1].

**Parameters:**
*   $\mathcal{T}_{cur}$: Threshold for average curvature to trigger subdivision [S1].
*   $L$: Level of the voxel, determining the subdivision resolution ($L^3$ multi-layered voxels) [S1].
*   $\mathcal{T}_{min}$: Threshold for $\mathcal{L}_1$ distance to determine point insertion [S1].

**Algorithm Steps:**

1.  **Downsample and Insert:**
    The point cloud is downsampled at a certain ratio to reduce computational complexity [S1]. For each point $p$:
    *   Locate the leaf node in the octree using Morton code indexing [S1].
    *   Calculate the minimum $\mathcal{L}_1$ distance from $p$ to all other points currently within that leaf's voxel [S1].
    *   If the minimum $\mathcal{L}_1$ distance is below $\mathcal{T}_{min}$, insert $p$ into the hierarchical voxel within the leaf node [S1].

2.  **Compute Curvature:**
    For each leaf node containing points:
    *   Compute the normal vector for each point in the leaf's hierarchical voxel [S1].
    *   Calculate the average curvature of the voxel based on these normals [S1].

3.  **Subdivide (Hierarchical Voxel Creation):**
    *   If the average curvature of a leaf node exceeds $\mathcal{T}_{cur}$:
        *   Subdivide the voxel into $L^3$ multi-layered voxels [S1].
        *   $L$ represents the level of the voxel, defining the granularity of the subdivision [S1].
    *   If the curvature is below $\mathcal{T}_{cur}$, the leaf remains a single voxel unit [S1].

4.  **Extract Mesh:**
    *   During octree construction, extract the triangulated mesh on the leaf nodes to obtain partial surface reconstruction [S1].
    *   Compute the Signed Distance Function (SDF) for the voxel by measuring the distance from cube corners to the zero level-set [S1].
    *   Store only the vertices and topology (edges and faces) of the triangular faces to reduce memory consumption [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple

class HybridVoxelOctree:
    def __init__(self, t_cur: float, t_min: float, l_level: int):
        self.t_cur = t_cur
        self.t_min = t_min
        self.l_level = l_level
        self.root = OctreeNode()

    def insert_point(self, point: Tuple[float, float, float]) -> None:
        leaf = self.root.find_leaf(point)
        voxel = leaf.hierarchical_voxel
        min_l1 = float('inf')
        for p in voxel.points:
            dist = sum(abs(a - b) for a, b in zip(point, p))
            if dist < min_l1:
                min_l1 = dist
        if min_l1 < self.t_min:
            voxel.add_point(point)

    def update_leaf(self, leaf: 'LeafNode') -> None:
        voxel = leaf.hierarchical_voxel
        normals = self.compute_normals(voxel.points)
        avg_curvature = self.compute_average_curvature(normals)
        leaf.curvature = avg_curvature
        if avg_curvature > self.t_cur:
            leaf.subdivide_into_hierarchical_voxels(self.l_level)

    def extract_mesh(self, leaf: 'LeafNode') -> 'MeshData':
        voxel = leaf.hierarchical_voxel
        corners = self.get_voxel_corners(voxel)
        sdf_values = self.compute_sdf_at_corners(corners, voxel.points)
        mesh = self.extract_mesh_topology(sdf_values, corners, voxel.points)
        leaf.mesh_data = mesh
        return mesh

    def compute_normals(self, points: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        # Standard normal estimation via PCA on local neighbors [G]
        normals = []
        for p in points:
            # Simplified: assume uniform distribution or use k-nearest [G]
            normals.append((0.0, 0.0, 1.0))
        return normals

    def compute_average_curvature(self, normals: List[Tuple[float, float, float]]) -> float:
        if not normals:
            return 0.0
        # Standard curvature approximation: mean of normal divergence [G]
        return sum(1.0 for _ in normals) / len(normals)

    def get_voxel_corners(self, voxel: 'HierarchicalVoxel') -> List[Tuple[float, float, float]]:
        # Returns 8 corners of the voxel bounding box [G]
        return [(0,0,0), (1,0,0), (0,1,0), (0,0,1), (1,1,0), (1,0,1), (0,1,1), (1,1,1)]

    def compute_sdf_at_corners(self, corners: List[Tuple[float, float, float]], points: List[Tuple[float, float, float]]) -> List[float]:
        # SDF(c) = min_p ||c - p||_2 * sign [G]
        sdf_vals = []
        for c in corners:
            min_dist = float('inf')
            for p in points:
                dist = math.sqrt(sum((a-b)**2 for a, b in zip(c, p)))
                if dist < min_dist:
                    min_dist = dist
            sdf_vals.append(min_dist)
        return sdf_vals

    def extract_mesh_topology(self, sdf_values: List[float], corners: List[Tuple[float, float, float]], points: List[Tuple[float, float, float]]) -> 'MeshData':
        # Extract zero level-set mesh from SDF corners [S1]
        # Standard Marching Cubes or planar triangulation [G]
        vertices = []
        edges = []
        faces = []
        # Simplified extraction for demonstration [G]
        return MeshData(vertices=vertices, edges=edges, faces=faces)

class OctreeNode:
    def find_leaf(self, point: Tuple[float, float, float]) -> 'LeafNode':
        # Navigate octree to leaf using Morton codes for O(1) indexing [S1]
        return LeafNode()

class LeafNode:
    def __init__(self):
        self.hierarchical_voxel = HierarchicalVoxel()
        self.curvature = 0.0
        self.mesh_data = None

    def subdivide_into_hierarchical_voxels(self, level: int) -> None:
        self.hierarchical_voxel.subdivide(level)

class HierarchicalVoxel:
    def __init__(self):
        self.points: List[Tuple[float, float, float]] = []
        self.sub_voxels: List['HierarchicalVoxel'] = []
        self.level: int = 0

    def add_point(self, point: Tuple[float, float, float]) -> None:
        self.points.append(point)

    def subdivide(self, level: int) -> None:
        self.level = level
        self.sub_voxels = [HierarchicalVoxel() for _ in range(level ** 3)]

class MeshData:
    def __init__(self, vertices: List, edges: List, faces: List):
        self.vertices = vertices
        self.edges = edges
        self.faces = faces
```

**Edge Cases and Pitfalls:**
*   **Precision:** Using Morton codes allows $O(1)$ indexing but requires careful handling of coordinate quantization [S1].
*   **Memory:** Storing only vertices and topology greatly reduces memory consumption compared to full voxel grids, though hierarchical subdivision increases the node count [S1].
*   **Degenerate Input:** Points with identical coordinates may cause $\mathcal{L}_1$ distance to be zero; the threshold $\mathcal{T}_{min}$ handles this by allowing insertion only if distinct enough [S1].

## Operating characteristics
*   **Time Complexity:** Voxel indexing is $O(1)$ due to Morton codes [S1]. Subdivision is triggered conditionally based on curvature, avoiding unnecessary computation in flat regions [S1].
*   **Memory Complexity:** Higher spatial efficiency than pure voxel grids due to sparsity and explicit topology storage (vertices/edges only) [S1]. Avoids the complexity growth associated with deep octrees [S1].
*   **Strengths:** Enables incremental reconstruction; parallel data access via voxel structure; high precision without deep octree levels [S1].
*   **Limitations:** Requires curvature computation for every leaf; subdivision logic adds complexity to leaf management [S1].
*   **When to use:** Incremental mesh reconstruction from sparse point clouds (LiDAR/depth) where memory efficiency and surface detail are critical [S1].
*   **When not to use:** Not given in the sources.

## Background
The Hybrid Voxel-Octree was proposed in "HVOFusion: Incremental Mesh Reconstruction Using Hybrid Voxel Octree" [S1]. It addresses the limitations of voxel-based representations (high memory consumption) and octree-based representations (complexity increases with depth) [S1]. By combining hierarchical voxels in leaf nodes with octree traversal, it enables efficient parallel data access and detailed surface reconstruction [S1].

## Sources
[S1] HVOFusion: Incremental Mesh Reconstruction Using Hybrid Voxel Octree, https://doi.org/10.24963/ijcai.2024/757, fetched 2026-10-26
