# R*-tree Initialization

Also called: R*-tree boundary search

## Overview
R*-tree Initialization is a pre-processing step that constructs an R*-tree for boundary elements to accelerate the initialization of ray propagation by finding the first intersecting tetrahedron efficiently [S1]. It solves the problem of high computational cost in brute-force boundary checks, which dominate rendering time for large meshes [S1]. Unlike the quadtree approach by Quinto et al. [S1], this method imposes minimal constraints on input mesh shape, allowing for generic implementation without requiring surface elements to be arranged on a regular mesh or aligned to axes [S1].

## How it works
**Inputs:** A set of boundary tetrahedra (or surface elements) defining the object mesh [S1].
**Outputs:** An R*-tree data structure containing the boundary tetrahedra, ready for ray initialization queries [S1].

**Data Structures:**
The R*-tree is a depth-balanced search tree where each node contains box-shaped bounding regions (Axis-Aligned Bounding Boxes, AABBs) enclosing its children [S1].
*   **Node:** Contains a list of child nodes or leaf entries. Each node has a bounding box covering all children [S1].
*   **Leaf Node:** Contains a list of tetrahedra [S1].
*   **Tetrahedron:** Defined by its 4 vertices.

**Parameters:**
*   Maximum children per node ($M$): 10 [S1].
*   Minimum children per node ($m$): 4 [S1].
These values generate trees that are not too deep but contain a small number of tetrahedra in each leaf node, minimizing the number of tetrahedra checked during the depth-first search [S1].

**Algorithm Steps:**
1.  **Pre-processing (Construction):** Construct the R*-tree from the boundary tetrahedra. The tree is built to minimize the area of each node's bounding box and the overlap between nodes [S1]. The depth balance guarantees similar computational costs for all X-ray paths, which is beneficial for parallel implementations [S1].
2.  **Search (Initialization):** For a given ray, perform a depth-first search on the R*-tree to find the first intersecting tetrahedron [S1].
    *   Start at the root node.
    *   Check for intersection between the ray and the node's bounding box [S1].
    *   If intersected, recursively visit children [S1].
    *   To optimize, visit children in an order that prioritizes those with earlier potential intersections (e.g., sorted by distance to ray origin) [G].
    *   Stop recursion when a leaf node is reached or when a valid intersection is found and no closer intersection is possible in other branches [G].
3.  **Leaf Node Processing:** When a leaf node is reached, check all tetrahedra within that node for intersection with the ray [S1].
    *   Calculate the intersection parameter $t$ for each tetrahedron [S1].
    *   Store the index of the tetrahedron with the minimum intersection parameter (earliest intersection along the ray path) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class BBox:
    def __init__(self, min_val=None, max_val=None):
        self.min = min_val if min_val else [float('inf')] * 3
        self.max = max_val if max_val else [float('-inf')] * 3
    def union(self, other):
        new_min = [min(self.min[i], other.min[i]) for i in range(3)]
        new_max = [max(self.max[i], other.max[i]) for i in range(3)]
        return BBox(new_min, new_max)
    @property
    def area(self):
        return max(0, self.max[0] - self.min[0]) * max(0, self.max[1] - self.min[1]) * max(0, self.max[2] - self.min[2])

class Node:
    def __init__(self):
        self.children = []
        self.bbox = BBox()
        self.is_leaf = False
    def add(self, tetrahedron):
        self.children.append(tetrahedron)
        self.is_leaf = True

def build_r_star_tree(tetrahedra, max_children=10, min_children=4):
    root = Node()
    for tet in tetrahedra:
        insert(root, tet, max_children, min_children)
    return root

def insert(node, tetrahedron, max_children, min_children):
    if node.is_leaf:
        node.add(tetrahedron)
        if len(node.children) > max_children:
            split_node(node, max_children, min_children)
    else:
        best_child = find_best_child(node, tetrahedron)
        insert(best_child, tetrahedron, max_children, min_children)
        update_bounding_box(node)

def find_best_child(node, tetrahedron):
    min_area_increase = float('inf')
    best_child = None
    for child in node.children:
        new_bbox = child.bbox.union(tetrahedron.bbox)
        area_increase = new_bbox.area - child.bbox.area
        if area_increase < min_area_increase:
            min_area_increase = area_increase
            best_child = child
    return best_child

def split_node(node, max_children, min_children):
    # Standard R*-tree split algorithm: choose axis, sort, partition, create new nodes.
    # Not given in the sources.

def update_bounding_box(node):
    if not node.children:
        node.bbox = BBox()
        return
    node.bbox = node.children[0].bbox
    for child in node.children[1:]:
        node.bbox = node.bbox.union(child.bbox)

def initialize_ray(ray_origin, ray_direction, root):
    earliest_tet_idx = None
    min_t = float('inf')
    stack = [(root, 0.0)]
    while stack:
        node, _ = stack.pop()
        t_min, t_max = ray_intersect_bbox(ray_origin, ray_direction, node.bbox)
        if t_max < min_t:
            if node.is_leaf:
                for i, tet in enumerate(node.children):
                    t = ray_intersect_tetrahedron(ray_origin, ray_direction, tet)
                    if t is not None and t < min_t:
                        min_t = t
                        earliest_tet_idx = i
            else:
                children = sorted(node.children, key=lambda c: distance_to_bbox(c.bbox, ray_origin), reverse=True)
                for child in children:
                    stack.append((child, 0.0))
    return earliest_tet_idx

def ray_intersect_bbox(origin, direction, bbox):
    t_min = float('-inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < bbox.min[i] or origin[i] > bbox.max[i]:
                return float('inf'), float('-inf')
        else:
            t1 = (bbox.min[i] - origin[i]) / direction[i]
            t2 = (bbox.max[i] - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_min > t_max:
        return float('inf'), float('-inf')
    return t_min, t_max

def distance_to_bbox(bbox, origin):
    dist_sq = 0.0
    for i in range(3):
        if origin[i] < bbox.min[i]:
            dist_sq += (bbox.min[i] - origin[i]) ** 2
        elif origin[i] > bbox.max[i]:
            dist_sq += (origin[i] - bbox.max[i]) ** 2
    return dist_sq

def ray_intersect_tetrahedron(origin, direction, tet):
    # Standard ray-tetrahedron intersection using plane checks or barycentric coordinates.
    # Not given in the sources.
    return None
```

**Edge Cases and Pitfalls:**
*   **Brute Force Viability:** Brute force initialization is not viable for large meshes because the number of boundary tetrahedra is typically larger than the number of internal intersections, dominating computation time [S1].
*   **Mesh Constraints:** Unlike quadtree approaches, this method does not require surface elements to be arranged on a regular mesh or aligned to axes [S1].
*   **GPU Parallelization:** Depth-first search is chosen specifically because it requires minimal memory allocation per search, which is a critical factor for GPU implementation where thread blocks must complete before new ones are allocated [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The depth balance of R*-trees guarantees similar computational costs for all X-ray paths, which is beneficial in parallel implementations [S1]. The box-shaped bounding regions allow for very fast box-ray intersection checks [S1].
*   **Strengths:** Minimal constraints on input mesh shape; efficient for large meshes; suitable for GPU implementation due to minimal memory allocation per search (depth-first) [S1].
*   **Limitations:** Requires pre-processing step; tree construction overhead [S1].

## Background
R*-tree Initialization was proposed as an alternative to the quadtree approach by Quinto et al. [S1]. Quinto's method requires surface elements to be arranged on a regular mesh with edges aligned to quadtree axes, which strongly constrains the shape and size of elements [S1]. The R*-tree approach, based on the R*-tree data structure [23], was introduced to allow for a generic implementation with minimal constraints on the input mesh shape [S1]. R*-trees are a variation of R-trees [24] that minimize not only the area of each node but also the overlap between nodes [S1].

## Sources
[S1] Numerically robust tetrahedron-based tomographic forward ..., https://eprints.soton.ac.uk/id/eprint/434721/1/ms.pdf, fetched 2026-11-01
