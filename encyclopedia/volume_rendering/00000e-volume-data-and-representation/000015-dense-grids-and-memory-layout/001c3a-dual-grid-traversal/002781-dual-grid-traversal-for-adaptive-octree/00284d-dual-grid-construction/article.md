# Dual Grid Construction


## Overview
Dual Grid Construction generates a dual grid structure from an adaptive octree volume representation [S1, unofficial]. It solves the problem of defining consistent vertex locations and connectivity in a mesh derived from an octree where adjacent nodes may have different levels of detail [S1, unofficial]. Unlike uniform grid methods, this approach handles adaptive boundaries by associating each dual grid vertex with a set of 2–8 surrounding octree nodes, allowing the subsequent meshing step to resolve T-junctions and varying resolutions without explicit boundary processing [S1, unofficial].

## How it works
**Inputs and Outputs**
- Input: An adaptive octree where each node has a spatial `Bounds` (min/max coordinates) and a `Children` array (null for leaves, 8 references for internal nodes) [S1, unofficial].
- Output: A collection of `DualCell` structures. Each `DualCell` represents a vertex in the dual grid and contains references to the octree nodes that surround it [S1, unofficial].

**Data Structures**
The core data structure is `DualCell`. It is a struct containing 8 references to `OctreeNode` objects, indexed `n0` through `n7` [S1, unofficial]. The ordering of these references corresponds exactly to the standard octree child ordering (0–7) [S1, unofficial]. Due to adaptive boundaries, some entries in this array may be duplicates of others [S1, unofficial]. The geometric position of the dual vertex is defined by the `Vertex` property, which returns `n0.Bounds.max` [S1, unofficial].

**Algorithm Steps**
The construction is performed via a recursive traversal of the octree [S1, unofficial]. The algorithm yields `DualCell` instances at specific topological locations within the tree structure [S1, unofficial].

1. **Traverse Node**: Start at the root [S1, unofficial].
2. **Leaf Check**: If the current node is a leaf (`Children == null`), yield break [S1, unofficial].
3. **Recursive Child Traversal**: Recursively call the traversal function on all 8 children [S1, unofficial].
4. **Generate Shared Face Cells**: For each pair of children sharing an X, Y, or Z face, generate a `DualCell` [S1, unofficial].
    - **X Faces**: Pairs `(0,1)`, `(3,2)`, `(4,5)`, `(7,6)` [S1, unofficial].
    - **Y Faces**: Pairs `(0,4)`, `(1,5)`, `(3,7)`, `(2,6)` [S1, unofficial].
    - **Z Faces**: Pairs `(0,3)`, `(1,2)`, `(4,7)`, `(5,6)` [S1, unofficial].
5. **Generate Shared Edge Cells**: For each quartet of children sharing an edge, generate a `DualCell` [S1, unofficial].
    - **X Edges**: Quartets `(0,3,7,4)` and `(1,2,6,5)` [S1, unofficial].
    - **Y Edges**: Quartets `(0,1,2,3)` and `(4,5,6,7)` [S1, unofficial].
    - **Z Edges**: Quartets `(3,2,6,7)` and the complementary quartet following the standard octree edge connectivity pattern [S1, unofficial].
6. **Cell Population**: For each face or edge, a `DualCell` is yielded containing the involved nodes [S1, unofficial]. The remaining slots in the 8-node array are filled with duplicates of the involved nodes, as the algorithm explicitly allows duplicate references to handle adaptive boundaries [S1, unofficial].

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

    children = node.Children

    def make_cell(indices):
        cell = DualCell()
        # Populate with involved nodes, fill remaining with duplicates as per evidence
        for i in range(8):
            if i in indices:
                cell.n[i] = children[i]
            else:
                cell.n[i] = children[indices[0]]
        return cell

    # X-Face pairs
    for i, j in [(0, 1), (3, 2), (4, 5), (7, 6)]:
        cells.append(make_cell({i, j}))
    # Y-Face pairs
    for i, j in [(0, 4), (1, 5), (3, 7), (2, 6)]:
        cells.append(make_cell({i, j}))
    # Z-Face pairs
    for i, j in [(0, 3), (1, 2), (4, 7), (5, 6)]:
        cells.append(make_cell({i, j}))
    # X-Edge quartets
    for quartet in [[0, 3, 7, 4], [1, 2, 6, 5]]:
        cells.append(make_cell(set(quartet)))
    # Y-Edge quartets
    for quartet in [[0, 1, 2, 3], [4, 5, 6, 7]]:
        cells.append(make_cell(set(quartet)))
    # Z-Edge quartets
    for quartet in [[3, 2, 6, 7], [0, 1, 5, 4]]:
        cells.append(make_cell(set(quartet)))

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
- **Strengths**: Naturally handles adaptive resolution changes without explicit boundary processing [S1, unofficial].
- **Limitations**: The vertex position is tied to the `n0` node's bounds, which can lead to geometric inaccuracies if `n0` is significantly larger than its neighbors [S1, unofficial]. The allowance of duplicate references in the `DualCell` array requires the meshing algorithm to handle degenerate cases [S1, unofficial].

## Background
The method is described in the context of "Dual Marching Cubes" for adaptive octrees, as implemented in the `heyx3/DualMarchingCubes` repository [S1, unofficial].

## Sources
[S1] heyx3/DualMarchingCubes, https://github.com/heyx3/DualMarchingCubes, fetched 2026-10-27 (unofficial)
