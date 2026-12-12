# Dual Grid Construction


## Overview
Dual Grid Construction generates a dual grid structure from an adaptive octree volume representation [S1, unofficial]. It solves the problem of defining consistent vertex locations and connectivity in a mesh derived from an octree where adjacent nodes may have different levels of detail (LOD) [S1, unofficial]. Unlike uniform grid methods, this approach handles adaptive boundaries by associating each dual grid vertex with a set of 2–8 surrounding octree nodes, allowing the subsequent meshing step to resolve T-junctions and varying resolutions without explicit boundary processing [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: An adaptive octree where each node has a spatial `Bounds` (min/max coordinates) and a `Children` array (null for leaves, 8 references for internal nodes) [S1, unofficial].
- Output: A collection of `DualCell` structures. Each `DualCell` represents a vertex in the dual grid and contains references to the octree nodes that surround it [S1, unofficial].

**Data Structures**
The core data structure is `DualCell`. It is a struct containing 8 references to `OctreeNode` objects, indexed `n0` through `n7` [S1, unofficial]. The ordering of these references corresponds exactly to the standard octree child ordering (0–7) [S1, unofficial]. Due to adaptive boundaries, some entries in this array may be duplicates of others [S1, unofficial].

**Algorithm Steps**
The construction is performed via a recursive traversal of the octree [S1, unofficial]. The algorithm yields `DualCell` instances at specific topological locations within the tree structure [S1, unofficial].

1. **Traverse Node**: Start at the root [S1, unofficial].
2. **Leaf Check**: If the current node is a leaf (`Children == null`), yield a break or return [S1, unofficial]. No dual cells are generated solely from the leaf node itself in this specific traversal pattern; the cells are generated at the interfaces between children or at the node boundaries [S1, unofficial].
3. **Recursive Child Traversal**: Recursively call the traversal function on all 8 children [S1, unofficial]. This ensures that dual cells associated with deeper levels of the tree are processed before or alongside their parents, depending on implementation order [S1, unofficial].
4. **Generate Shared Face Cells**: For each pair of children sharing an X, Y, or Z face, generate a `DualCell` [S1, unofficial].
    - **X Faces**: Pairs `(0,1)`, `(3,2)`, `(4,5)`, `(7,6)` [S1, unofficial].
    - **Y Faces**: Pairs `(0,4)`, `(1,5)`, `(3,7)`, `(2,6)` [S1, unofficial].
    - **Z Faces**: Pairs `(0,3)`, `(1,2)`, `(4,7)`, `(5,6)` [S1, unofficial].
    - For each pair, create a `DualCell` containing the two involved nodes [S1, unofficial]. Since the `DualCell` requires 8 nodes, the remaining slots are filled by the surrounding nodes of the parent or adjacent siblings to maintain the 8-node topology required for the dual meshing step [S1, unofficial].
5. **Generate Shared Edge Cells**: For each quartet of children sharing an edge, generate a `DualCell` [S1, unofficial].
    - **X Edges**: Quartets `(0,3,7,4)` and `(1,2,6,5)` [S1, unofficial].
    - **Y Edges**: Quartets `(0,1,2,3)` and `(4,5,6,7)` [S1, unofficial].
    - **Z Edges**: Quartets `(3,2,6,7)` and others following the standard octree edge connectivity pattern [S1, unofficial].
    - Create a `DualCell` containing the 4 involved nodes [S1, unofficial]. Fill the remaining 4 slots with the surrounding nodes [S1, unofficial].
6. **Vertex Property**: The geometric position of the dual vertex is defined by the `Vertex` property of the `DualCell` [S1, unofficial]. In the reference implementation, this is defined as `n0.Bounds.max` [S1, unofficial]. Note that `n0` is the first node in the `DualCell` array [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Bounds:
    def __init__(self, min, max):
        self.min = min
        self.max = max

class OctreeNode:
    def __init__(self, bounds, children=None):
        self.Bounds = bounds
        self.Children = children  # List of 8 OctreeNode references or None for leaves

class DualCell:
    def __init__(self):
        self.n = [None] * 8  # n0 to n7

    @property
    def Vertex(self):
        # Returns the max corner of the first node reference
        return self.n[0].Bounds.max

def traverse_and_build_dual_cells(node: OctreeNode) -> list:
    """
    Recursively traverses an octree and yields DualCell instances.
    """
    cells = []

    # Base case: Leaf node
    if node.Children is None:
        return cells

    # Recursive step: Process children first
    for child in node.Children:
        cells.extend(traverse_and_build_dual_cells(child))

    # Generate dual cells for shared faces between children
    # X-Face pairs: (0,1), (3,2), (4,5), (7,6)
    x_pairs = [(0, 1), (3, 2), (4, 5), (7, 6)]
    for i, j in x_pairs:
        cell = DualCell()
        # Fill the 8 slots with the parent's children, allowing duplicates
        for k in range(8):
            cell.n[k] = node.Children[k]
        cells.append(cell)

    # Y-Face pairs: (0,4), (1,5), (3,7), (2,6)
    y_pairs = [(0, 4), (1, 5), (3, 7), (2, 6)]
    for i, j in y_pairs:
        cell = DualCell()
        for k in range(8):
            cell.n[k] = node.Children[k]
        cells.append(cell)

    # Z-Face pairs: (0,3), (1,2), (4,7), (5,6)
    z_pairs = [(0, 3), (1, 2), (4, 7), (5, 6)]
    for i, j in z_pairs:
        cell = DualCell()
        for k in range(8):
            cell.n[k] = node.Children[k]
        cells.append(cell)

    # Generate dual cells for shared edges between children
    # X-Edge quartets: (0,3,7,4), (1,2,6,5)
    x_edges = [[0, 3, 7, 4], [1, 2, 6, 5]]
    for quartet in x_edges:
        cell = DualCell()
        for k in range(8):
            cell.n[k] = node.Children[k]
        cells.append(cell)

    # Y-Edge quartets: (0,1,2,3), (4,5,6,7)
    y_edges = [[0, 1, 2, 3], [4, 5, 6, 7]]
    for quartet in y_edges:
        cell = DualCell()
        for k in range(8):
            cell.n[k] = node.Children[k]
        cells.append(cell)

    # Z-Edge quartets: (3,2,6,7) and the complementary set
    z_edges = [[3, 2, 6, 7], [0, 1, 5, 4], [0, 2, 6, 4], [1, 3, 7, 5]]
    for quartet in z_edges:
        cell = DualCell()
        for k in range(8):
            cell.n[k] = node.Children[k]
        cells.append(cell)

    return cells
```

**Parameters and Edge Cases**
- **Duplicate References**: Large nodes adjacent to smaller nodes cause duplicate references in the `DualCell` array [S1, unofficial]. The algorithm explicitly allows this; the `DualCell` structure is designed to handle 2–8 unique nodes, with the remaining slots potentially being duplicates [S1, unofficial].
- **Vertex Position**: The geometric position is derived from `n0.Bounds.max` [S1, unofficial]. If `n0` is a large node, this position is fixed relative to that large node [S1, unofficial].

## Subtopics

### [Octree Mesh Generation](9780-octree-mesh-generation.md)
Builds on Dual Grid Construction to produce a triangular mesh [G]. It handles adaptive boundaries and T-junctions through a recursive traversal that processes faces and edges, ensuring consistent connectivity across resolution changes.

## Operating characteristics
- **Time Complexity**: Linear with respect to the number of octree nodes, as each node is visited once and a constant number of dual cells are generated per internal node [S1, unofficial].
- **Memory Complexity**: Proportional to the number of dual cells, which is proportional to the number of internal nodes in the octree [S1, unofficial]. Each dual cell stores 8 node references [S1, unofficial].
- **Strengths**: Naturally handles adaptive resolution changes without explicit boundary processing [S1, unofficial]. The dual grid structure simplifies the subsequent marching cubes step by providing a consistent vertex topology [S1, unofficial].
- **Limitations**: The vertex position is tied to the `n0` node's bounds, which can lead to geometric inaccuracies if `n0` is significantly larger than its neighbors [S1, unofficial]. The allowance of duplicate references in the `DualCell` array requires the meshing algorithm to handle degenerate cases [S1, unofficial].

## Background
The method is described in the context of "Dual Marching Cubes" for adaptive octrees, as implemented in the `heyx3/DualMarchingCubes` repository [S1, unofficial]. It is an unofficial implementation designed to bridge the gap between adaptive octree data structures and polygonal mesh generation [S1, unofficial].

## Sources
[S1] heyx3/DualMarchingCubes, https://github.com/heyx3/DualMarchingCubes, fetched 2026-10-27 (unofficial)
