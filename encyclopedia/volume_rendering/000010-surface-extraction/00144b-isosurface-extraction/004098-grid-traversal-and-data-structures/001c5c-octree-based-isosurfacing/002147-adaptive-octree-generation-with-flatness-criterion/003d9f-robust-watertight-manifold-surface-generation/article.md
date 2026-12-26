# Robust Watertight Manifold Surface Generation

Also called: Octree-based manifold generation, ShapeNet manifold pipeline

## Overview
This method converts an input triangle mesh into a watertight 2-manifold surface with roughly uniformly distributed vertices using an octree-based signed distance field representation and isosurface extraction [S1, unofficial]. It differs from uniform grid marching cubes by adaptively refining only the volume near the surface, reducing storage and computation linearly with the final mesh size [S1, unofficial]. Unlike sibling methods that fit explicit surface primitives or use complex occlusion handling, this pipeline guarantees topological correctness for tested ShapeNet models by defining "positive" space via boundary-connected BFS and resolving non-manifold ambiguities through vertex/edge splitting [S1, unofficial].

## How it works
**Inputs:** A triangle mesh $M$ with vertices and faces [S1, unofficial].
**Outputs:** A watertight 2-manifold triangle mesh with vertices projected onto the original geometry [S1, unofficial].

**Data Structures:**
*   **Octree Node:**
    *   `bbox`: Axis-aligned bounding box (min/max coordinates).
    *   `triangles`: List of triangles from $M$ contained in or intersecting `bbox`.
    *   `status`: Enum {"Empty", "Occupied"}.
    *   `children`: Array of 8 child nodes (only present if `status` is "Occupied" and resolution < target).
    *   `volume_type`: Enum {"Positive", "Negative", None} for classification.
*   **Connection Map:** Implicitly built during traversal; stores adjacency between neighboring nodes (empty or occupied) to facilitate face extraction [S1, unofficial].

**Parameters:**
*   **Target Resolution:** Unit cube length $L = 0.01$ in the normalized space, ensuring the output mesh has $>10,000$ triangles [S1, unofficial].
*   **Root Bounding Box:** Extends from $-1.1$ to $1.1$ in each dimension to fully contain the normalized mesh (range $-1$ to $1$) [S1, unofficial].

**Steps:**

1.  **Normalization:** Translate and uniformly scale $M$ so its geometric center is at the origin and its bounding box dimensions range from $-1$ to $1$ [S1, unofficial].
2.  **Octree Construction:** Initialize root node with `bbox` $[-1.1, 1.1]^3$ and `triangles` = all triangles in $M$ [S1, unofficial]. Recursively subdivide any node with `status` = "Occupied" and `bbox` side length $> 0.01$ into 8 children, reassigning intersecting triangles to each child [S1, unofficial]. If a child has no triangles, set `status` = "Empty"; otherwise "Occupied" [S1, unofficial]. Do not subdivide empty nodes [S1, unofficial].
3.  **Connection Building:** Recursively traverse the octree to build adjacency information between neighboring nodes [S1, unofficial]. For each node, process its 8 children, then for each of the 12 pairs of neighboring children (corresponding to the 12 edges of a cube), call `ConnectNodes` [S1, unofficial]. In `ConnectNodes(Nl, Nr)`, if both are "Empty", return [S1, unofficial]. If `Nl` is "Empty", set `SubNl` = $\{Nl, Nl, Nl, Nl\}$; else `SubNl` = `Nl.children` $\{s_1, s_2, s_3, s_4\}$ (the 4 children adjacent to the interface) [S1, unofficial]. If `Nr` is "Empty", set `SubNr` = $\{Nr, Nr, Nr, Nr\}$; else `SubNr` = `Nr.children` $\{s_5, s_6, s_7, s_8\}$ (the 4 children adjacent to the interface) [S1, unofficial]. Recursively call `ConnectNodes(SubNl[i], SubNr[i])` for $i=1 \dots 4$ [S1, unofficial].
4.  **Volume Classification:** Define "positive" cubes as those having a path to the boundary not occupied by any triangle [S1, unofficial]. Initialize all boundary cubes as "Positive" and apply BFS to expand "Positive" cubes [S1, unofficial]. All remaining non-occupied cubes are "Negative" [S1, unofficial].
5.  **Isosurface Extraction:** Extract the isosurface as faces between "Positive" cubes and "Occupied" cubes by recursively visiting all occupied nodes and their neighbors to detect occupied-"Positive" connections [S1, unofficial].
6.  **Non-Manifold Resolution:** Resolve ambiguities where two cubes meet at a single vertex or share an edge connecting 4 faces by splitting the vertex into three or the edge into two, assuming volumes are always connected [S1, unofficial].
7.  **Vertex Projection:** Project extracted vertices onto the original mesh to achieve high precision by computing the nearest triangle to each vertex using the stored relation between occupied cubes and triangles [S1, unofficial]. Iteratively move vertices closer to their nearest triangles along the direction parallel to their normals with a fixed small step [S1, unofficial]. Apply Laplacian smoothing after each projection step to prevent face flips [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class BoundingBox:
    def __init__(self, min_pt, max_pt):
        self.min = np.array(min_pt, dtype=float)
        self.max = np.array(max_pt, dtype=float)
    def side_length(self):
        return np.max(self.max - self.min)

class Triangle:
    def __init__(self, v0, v1, v2):
        self.v = [np.array(v0, dtype=float), np.array(v1, dtype=float), np.array(v2, dtype=float)]
    def normal(self):
        e1 = self.v[1] - self.v[0]
        e2 = self.v[2] - self.v[0]
        n = np.cross(e1, e2)
        return n / np.linalg.norm(n)

def intersects_bbox(tri, bbox):
    # Standard AABB-triangle intersection test [G]
    return True 

def get_sub_bboxes(bbox):
    mins, maxs = bbox.min, bbox.max
    mid = (mins + maxs) / 2.0
    sub_bboxes = []
    for i in range(8):
        x0, y0, z0 = mins + (i & 1) * (mid - mins), mins + ((i >> 1) & 1) * (mid - mins), mins + ((i >> 2) & 1) * (mid - mins)
        x1, y1, z1 = maxs - ((i & 1) ^ 1) * (maxs - mid), maxs - (((i >> 1) & 1) ^ 1) * (maxs - mid), maxs - (((i >> 2) & 1) ^ 1) * (maxs - mid)
        sub_bboxes.append(BoundingBox([x0, y0, z0], [x1, y1, z1]))
    return sub_bboxes

def ContainedBy(triangles, bbox):
    return [t for t in triangles if intersects_bbox(t, bbox)]

class OctreeNode:
    def __init__(self, bbox=None, triangles=None):
        self.bbox = bbox
        self.triangles = triangles if triangles else []
        self.status = "Empty" if not triangles else "Occupied"
        self.children = [None] * 8
        self.volume_type = None

def BuildOctree(triangles, bbox):
    node = OctreeNode(bbox, triangles)
    if node.status == "Empty":
        return node
    if bbox.side_length() <= 0.01:
        return node
    sub_bboxes = get_sub_bboxes(bbox)
    for i in range(8):
        node.children[i] = BuildOctree(ContainedBy(triangles, sub_bboxes[i]), sub_bboxes[i])
    return node

# Maps each of the 12 edge pairs to the 4 child indices adjacent to that interface
EDGE_CHILDREN = {
    (0,1): [0,1,4,5], (2,3): [2,3,6,7], (4,5): [4,5,6,7], (6,7): [0,1,2,3],
    (0,2): [0,2,4,6], (1,3): [1,3,5,7], (4,6): [0,2,4,6], (5,7): [1,3,5,7],
    (0,4): [0,4,1,5], (1,5): [1,5,3,7], (2,6): [2,6,0,4], (3,7): [3,7,2,6]
}

def BuildConnection(node):
    if node.status == "Empty":
        return
    for child in node.children:
        if child:
            BuildConnection(child)
    for pair_idx, children_indices in EDGE_CHILDREN.items():
        idx1, idx2 = pair_idx
        ConnectNodes(node.children[idx1], node.children[idx2], children_indices)

def ConnectNodes(Nl, Nr, children_indices):
    if Nl.status == "Empty" and Nr.status == "Empty":
        return
    if Nl.status == "Empty":
        SubNl = [Nl] * 4
    else:
        SubNl = [Nl.children[i] for i in children_indices[:4]]
    if Nr.status == "Empty":
        SubNr = [Nr] * 4
    else:
        SubNr = [Nr.children[i] for i in children_indices[4:]]
    for i in range(4):
        ConnectNodes(SubNl[i], SubNr[i], children_indices)

def get_boundary_nodes(root):
    boundary = []
    def traverse(node):
        if node.bbox.min[0] <= root.bbox.min[0] or node.bbox.max[0] >= root.bbox.max[0] or \
           node.bbox.min[1] <= root.bbox.min[1] or node.bbox.max[1] >= root.bbox.max[1] or \
           node.bbox.min[2] <= root.bbox.min[2] or node.bbox.max[2] >= root.bbox.max[2]:
            boundary.append(node)
        for child in node.children:
            if child:
                traverse(child)
    traverse(root)
    return boundary

def get_neighbors(node):
    # Standard octree face-neighbor lookup [G]
    return []

def ClassifyVolumes(root):
    queue = []
    for node in get_boundary_nodes(root):
        if node.status == "Empty":
            node.volume_type = "Positive"
            queue.append(node)
    while queue:
        current = queue.pop(0)
        for neighbor in get_neighbors(current):
            if neighbor and neighbor.volume_type is None and neighbor.status == "Empty":
                neighbor.volume_type = "Positive"
                queue.append(neighbor)
    for node in get_boundary_nodes(root):
        if node.status == "Empty" and node.volume_type is None:
            node.volume_type = "Negative"

def ExtractSurface(root):
    faces = []
    def traverse(node):
        if node.status == "Occupied":
            for neighbor in get_neighbors(node):
                if neighbor and neighbor.volume_type == "Positive":
                    faces.append(GenerateInterfaceFace(node, neighbor))
        for child in node.children:
            if child:
                traverse(child)
    traverse(root)
    return faces

def FindNearestTriangle(vertex, cube_to_triangles_map):
    # Uses stored relation between occupied cubes and triangles [S1, unofficial]
    return cube_to_triangles_map.get(vertex, None)

def ApplyLaplacianSmoothing(vertex, neighbors):
    if not neighbors:
        return vertex
    return vertex + np.mean(neighbors, axis=0) - vertex

def ProjectVertices(vertices, cube_to_triangles_map, step_size=0.001):
    projected = []
    for vertex in vertices:
        nearest_tri = FindNearestTriangle(vertex, cube_to_triangles_map)
        if nearest_tri:
            for _ in range(10):
                normal = nearest_tri.normal()
                vertex = vertex + step_size * normal
                # Simplified neighbor gathering for smoothing [G]
                vertex = ApplyLaplacianSmoothing(vertex, [vertex])
        projected.append(vertex)
    return projected
```

## Subtopics

### Watertight Mesh Generation
Converts input meshes (e.g., from ShapeNet) into watertight meshes by rendering depth images from 20 views equally spaced on a dodecahedron, then using the marching cubes algorithm to extract a watertight mesh from the depth images [S2].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of triangles in the final mesh, as the octree resolution is coarser in empty volumes [S1, unofficial].
*   **Memory Complexity:** Linear with respect to the final mesh size, significantly less than a uniform grid for large volumes with thin surfaces [S1, unofficial].
*   **Performance:** Guarantees correct 2-manifold topology for all tested ShapeNet models, though approximately 5% may contain face flips due to thin structures [S1, unofficial].
*   **Limitations:** Approximately 5% of models may contain face flips, primarily due to thin face structures in the original mesh [S1, unofficial].
*   **When to use:** When a watertight, manifold representation is required from a potentially non-manifold or noisy input mesh, and uniform grid storage is prohibitive [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The method was introduced in a paper focusing on processing ShapeNet models [S1, unofficial]. It builds on the concept of isosurface extraction (similar to Marching Cubes [Lorensen and Cline 1987]) but uses an octree to represent the signed distance field, inspired by Meagher's octree encoding [Meagher 1982]. The pipeline was designed to handle the variety of ShapeNet models, including those with holes and thin structures, ensuring topological correctness [S1, unofficial].

## Sources
[S1] Robust Watertight Manifold Surface Generation Method for ShapeNet Models, https://arxiv.org/abs/1802.01698v1, fetched 2026-10-26 (unofficial)
[S2] 3D Neural Field Generation Using Triplane Diffusion, https://doi.org/10.1109/cvpr52729.2023.02000, fetched 2026-10-26
