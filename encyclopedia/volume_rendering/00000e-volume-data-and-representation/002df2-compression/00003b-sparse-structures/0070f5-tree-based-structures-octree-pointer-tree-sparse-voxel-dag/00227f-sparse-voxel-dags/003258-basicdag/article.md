# BasicDAG

Also called: BaseDAG

## Overview
BasicDAG is a directed acyclic graph structure for volume geometry that stores node indices in a flat array to enable fast traversal and leaf extraction [S1, unofficial]. It builds on the shared principles of [Sparse Voxel DAGs](2791-sparse-voxel-dags.md) by replacing pointer indirection with direct array indexing for node identity [G].

## How it works
**Inputs and Outputs:**
- Input: A hierarchical volume representation converted into a DAG structure [S1, unofficial].
- Output: A flat array of 32-bit unsigned integers (`uint32`) representing the graph topology [S1, unofficial].

**Data Structures:**
The core data structure is a static array of 32-bit unsigned integers [S1, unofficial].
- `data`: `StaticArray<uint32>` storing node indices sequentially in memory [S1, unofficial].
- Each element in `data` represents a node index or part of a leaf node [S1, unofficial].

**Numbered Steps:**

1.  **Node Retrieval:** To access a node at a specific `level` and `index`, the system directly indexes into the flat array [S1, unofficial].
    - Formula: `node_index = data[index]` [S1, unofficial].

2.  **Child Index Computation:** To find the index of a specific child of a parent node, the system uses a precomputed offset based on the parent's index and the child's mask [S1, unofficial].
    - Formula: `child_index = data[index + Utils::child_offset(childMask, child)]` [S1, unofficial].
    - `childMask`: A bitmask representing the occupancy of the parent node's children [S1, unofficial].
    - `child`: The identifier of the specific child (e.g., 0-7 for an octree) [S1, unofficial].
    - `Utils::child_offset`: A helper function that calculates the displacement in the flat array to reach the child's index entry [S1, unofficial].

3.  **Leaf Extraction:** A leaf node is represented by two consecutive `uint32` values in the array [S1, unofficial].
    - Formula: `leaf = { data[index], data[index + 1] }` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class BasicDAG:
    def __init__(self, data_array):
        self.data = data_array

    def get_node(self, level, index):
        return self.data[index]

    def get_child_index(self, level, index, child_mask, child):
        offset = self._compute_child_offset(child_mask, child)
        return self.data[index + offset]

    def get_leaf(self, index):
        return (self.data[index], self.data[index + 1])

    def _compute_child_offset(self, child_mask, child):
        # The sources do not specify the exact algorithm for child_offset.
        # A standard implementation counts occupied children before the target child.
        # This is marked [G] as a standard step.
        offset = 0
        for c in range(child):
            if child_mask & (1 << c):
                offset += 1
        return offset
```

**Parameters:**
- `uint32`: The data type used for indices and leaf values [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Array Bounds:** Accessing indices outside the bounds of `data` will cause errors, requiring bounds checks when extracting leaves [S1, unofficial].
- **Child Offset Calculation:** The `child_offset` function must correctly handle cases where children are missing based on `child_mask` [S1, unofficial].
- **Leaf Interpretation:** The semantic meaning of the two `uint32` values in a leaf depends on the specific variant (e.g., [BasicDAGUncompressedColors](6741-basicdaguncompressedcolors.md) vs. [BasicDAGColorsBase](6742-basicdagcolorsbase.md)) [G].

## Subtopics

### [BasicDAGUncompressedColors](6741-basicdaguncompressedcolors.md)
Stores uncompressed color data for DAG leaves in a flat array, indexed by leaf count. It decouples color storage from the geometry graph by using the ordinal position of leaves to map directly to color values.

### [BasicDAGColorsBase](6742-basicdagcolorsbase.md)
A base class for DAG color data that decouples leaf count storage from the main geometry array using an enclosed leaves array.

### [Mixture Graph](11065-mixture-graph.md)
Compresses and renders segmentation histograms by factorizing normalized mixture vectors into a DAG of linear interpolations.

## Operating characteristics
- **Time Complexity:** Direct array indexing and simple arithmetic operations are $O(1)$ [G].
- **Memory Complexity:** Memory usage is proportional to the number of nodes in the DAG, with each node represented by a `uint32` index [S1, unofficial]. Leaf nodes require two `uint32` values [S1, unofficial].
- **Strengths:** The flat array layout enables fast traversal and efficient sequential memory access [S1, unofficial].
- **Limitations:** The fixed `uint32` indexing restricts the maximum graph size. Dynamic restructuring of the graph may be more complex than in pointer-based variants due to the lack of indirection [G].

## Background
The specific implementation details of BasicDAG are documented in the unofficial GitHub repository [Phyronnaz/HashDAG](https://github.com/Phyronnaz/HashDAG) [S1, unofficial].

## Sources
[S1] Phyronnaz/HashDAG, https://github.com/Phyronnaz/HashDAG, fetched 2026-10-26 (unofficial)
