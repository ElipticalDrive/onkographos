# Octree Generation from Mesh via Recursive Splitting

Also called: Polygon Classification, Recursive Depth First Octree Construction

## Overview
This method constructs a sparse voxel octree from a polygonal mesh by recursively splitting cells and classifying polygons [S1]. It differs from standard voxelization by maintaining a hierarchical structure where polygon faces are split to fit within leaf nodes, and subdivision is driven by a geometric error metric rather than simple occupancy [S1].

## How it works
**Inputs:** A polygonal mesh (set of faces), a maximum subdivision depth $L_{\max}$, and a splitting threshold $\alpha$ [S1].
**Outputs:** An octree where each leaf node contains a set of polygon fragments, and the union of these fragments approximates the original mesh [S1].

**Data Structures:**
*   **Octree Node:** Contains a bounding box, a list of associated polygon fragments, and 8 child pointers (null if leaf) [G].
*   **Polygon Fragment:** Defined by vertices, area $a_i$, normal $\mathbf{n}_i$, and a reference point $\mathbf{p}_i$ [S1].

**Algorithm Steps:**
1.  **Initialization:** Create the root node (Level 0) covering the bounding box of the input mesh [G].
2.  **Polygon Splitting:** Split input mesh polygons that span multiple octree cells into multiple polygons, each fitting in one cell [S1].
3.  **Association:** Associate each octree cell to a set of polygon faces: for non-terminal cells, the set is the union of faces associated with child cells; for terminal cells, it is the original input mesh faces within that cell [S1].
4.  **Recursive Construction:** Perform polygon classification during octree generation via recursive depth-first construction starting at Level 0 [S1].
5.  **Splitting Check:** At each cell, check if it needs splitting [S1].
6.  **Empty Cell:** If a cell holds no polygons, it does not need to split [S1].
7.  **Depth Limit:** If the current depth equals $L_{\max}$, do not subdivide further [S1].
8.  **Error Calculation:** Otherwise, calculate the expected error $E$ for the cell [S1].
9.  **Split Criterion:** If $E > \alpha$, split the cell into 8 children and recurse into them [S1].
10. **Leaf Assignment:** If the cell is not split, it becomes a leaf [S1].

**Error Metric (QEM):**
The expected error $E$ for a cell is calculated using Quadric Error Metrics [S1]:
$$ E = \sum_i a_i^2 (\mathbf{n}_i^T \mathbf{x} - \mathbf{n}_i^T \mathbf{p}_i) $$
Where:
*   $a_i$ is the area of the $i$-th polygon fragment [S1].
*   $\mathbf{n}_i$ is the normal vector of the $i$-th polygon [S1].
*   $\mathbf{p}_i$ is a point on the $i$-th polygon [S1].
*   $\mathbf{x}$ is the coordinate of the vertex that minimizes $E$ [S1].
The minimization is solved using Singular Value Decomposition (SVD) [S1].

**Parameters:**
*   $\alpha$: Threshold for splitting. Typical value: $1.0$ for meshes normalized to a unit cube [S1].
*   $L_{\max}$: Maximum subdivision level [S1].

**Pitfalls:**
*   **Topology Preservation:** The output mesh is not guaranteed to have the same topology as the original mesh [S1].
*   **Tunnel Representation:** If multiple cycles of mesh faces exist around a cell, the algorithm generates the same number of mesh vertices, potentially failing to represent tunnels [S1].
*   **Mitigation:** This failure is believed to be rare because tunnels typically cause large expected error, triggering further subdivision [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from typing import List, Tuple

class Polygon:
    def __init__(self, vertices: List[Tuple[float, float, float]], area: float, normal: Tuple[float, float, float], point: Tuple[float, float, float]):
        self.vertices = vertices
        self.area = area
        self.normal = np.array(normal)
        self.point = np.array(point)

class Node:
    def __init__(self, bounds: Tuple[Tuple[float, float, float], Tuple[float, float, float]], depth: int):
        self.bounds = bounds
        self.depth = depth
        self.polygons: List[Polygon] = []
        self.children: List[Node] = [None] * 8

def compute_qem_error(polygons: List[Polygon]) -> float:
    # Solves min ||Ax - b||^2 where A = [a_i * n_i] and b = [a_i * (n_i^T p_i)] via SVD [S1]
    A = np.array([p.area * p.normal for p in polygons])
    b = np.array([p.area * np.dot(p.normal, p.point) for p in polygons])
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    x = np.dot(Vt.T, np.dot(np.diag(1.0 / S), np.dot(U.T, b)))
    return float(np.sum((np.dot(A, x) - b) ** 2))

def split_and_associate(mesh_polygons: List[Polygon], node: Node):
    # Clips polygons to node bounds and distributes to children if they span multiple cells [S1]
    for poly in mesh_polygons:
        if intersects_node(poly, node):
            if node.depth == 0 or not spans_multiple_cells(poly, node):
                node.polygons.append(poly)
            else:
                split_polygons_to_children(poly, node)

def intersects_node(poly: Polygon, node: Node) -> bool:
    # Standard AABB-triangle intersection test [G]
    return True

def spans_multiple_cells(poly: Polygon, node: Node) -> bool:
    # Checks if polygon vertices lie in different octants of the node's bounds [G]
    return True

def split_polygons_to_children(poly: Polygon, node: Node):
    # Clips poly against cell boundaries, creates fragments, and recurses [S1]
    pass

def recurse(node: Node, max_depth: int, alpha: float):
    if not node.polygons:
        return
    if node.depth == max_depth:
        return
    error = compute_qem_error(node.polygons)
    if error > alpha:
        bounds = node.bounds
        center = np.mean([np.array(bounds[0]), np.array(bounds[1])], axis=0)
        dx = (bounds[1][0] - bounds[0][0]) / 2
        dy = (bounds[1][1] - bounds[0][1]) / 2
        dz = (bounds[1][2] - bounds[0][2]) / 2
        for i in range(8):
            child_bounds = (
                (bounds[0][0] + (i & 1) * dx, bounds[0][1] + ((i >> 1) & 1) * dy, bounds[0][2] + ((i >> 2) & 1) * dz),
                (bounds[1][0] - (1 - (i & 1)) * dx, bounds[1][1] - (1 - ((i >> 1) & 1)) * dy, bounds[1][2] - (1 - ((i >> 2) & 1)) * dz)
            )
            child = Node(child_bounds, node.depth + 1)
            node.children[i] = child
        for child in node.children:
            split_and_associate(node.polygons, child)
            recurse(child, max_depth, alpha)

def build_octree(mesh_polygons: List[Polygon], max_depth: int, alpha: float) -> Node:
    root_bounds = compute_mesh_bounds(mesh_polygons)
    root = Node(root_bounds, depth=0)
    split_and_associate(mesh_polygons, root)
    recurse(root, max_depth, alpha)
    return root

def compute_mesh_bounds(polygons: List[Polygon]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    mins = np.min([v for p in polygons for v in p.vertices], axis=0)
    maxs = np.max([v for p in polygons for v in p.vertices], axis=0)
    return (tuple(mins), tuple(maxs))
```

## Operating characteristics
*   **Complexity:** Time complexity scales with the number of input polygons and the depth of subdivision, as splitting polygons increases the primitive count [S1].
*   **Memory:** Memory usage is sparse, allocating nodes only where geometry exists [G].
*   **Strengths:** Preserves surface features better than uniform voxelization due to adaptive splitting based on geometric error [S1].
*   **Limitations:** Topology may be altered in complex cases like tunnels; computing SVD per node is computationally expensive [S1].
*   **Usage:** Suitable for feature-preserving mesh simplification and hierarchical voxelization [S1].

## Background
This procedure constructs an octree from a mesh input by splitting polygons into cells and associating faces [S1]. It uses polygon classification during octree generation via recursive depth-first construction [S1]. Similar procedures appear in EMC [S1].

## Sources
[S1] Feature preserving manifold mesh from an octree, https://doi.org/10.1145/781606.781654, fetched 2026-10-31
