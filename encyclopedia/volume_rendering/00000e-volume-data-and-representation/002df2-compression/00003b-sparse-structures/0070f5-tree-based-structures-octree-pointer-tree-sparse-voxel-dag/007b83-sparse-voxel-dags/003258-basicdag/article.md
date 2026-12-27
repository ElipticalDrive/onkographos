# BasicDAG
Also called: BaseDAG
## Overview
BasicDAG is a directed acyclic graph structure for volume geometry that stores node indices in a flat array to enable fast traversal and leaf extraction [S1, unofficial]. It distinguishes itself from sibling methods like [Bottom-up SVO to DAG Reduction](898-bottom-up-svo-to-dag-reduction.md) by its specific implementation of a static, index-based flat array layout for direct node access [S1, unofficial].
## How it works
**Inputs and Outputs:**
The method takes a volumetric dataset and outputs a `StaticArray<uint32>` containing the DAG structure [S1, unofficial].
**Data Structures:**
The core data structure is a flat array named `data` [S1, unofficial]:
- `data`: `StaticArray<uint32>` storing node indices sequentially in memory [S1, unofficial].
**Algorithm Steps:**
1. **Node Retrieval:** To access a node at a specific `level` and `index`, the system directly indexes the flat array [S1, unofficial]:
   $$ \text{node\_idx} = \text{data}[\text{index}] $$
2. **Child Index Computation:** To find the index of a specific child of a node, the system adds a precomputed offset to the parent's index in the array [S1, unofficial]:
   $$ \text{child\_idx} = \text{data}[\text{index} + \text{child\_offset}(\text{childMask}, \text{child})] $$
3. **Leaf Extraction:** A leaf node is extracted by reading two consecutive `uint32` values from the array [S1, unofficial]:
   $$ \text{leaf} = \{ \text{data}[\text{index}], \text{data}[\text{index} + 1] \} $$
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_node(level, index, data):
    """Returns the node index at the given position."""
    return data[index]

def child_offset(child_mask, child):
    """Returns the precomputed element offset for a child based on its mask and ID [G]."""
    # Standard implementation: returns the element offset for the target child.
    # In practice, this is a lookup table or simple arithmetic derived from the DAG layout.
    return (child & 7)

def get_child_index(level, index, child_mask, child, data):
    """Computes the child node index by adding a precomputed offset to the parent index."""
    offset = child_offset(child_mask, child)
    return data[index + offset]

def get_leaf(index, data):
    """Extracts a leaf node by reading two consecutive uint32 values."""
    val1 = data[index]
    val2 = data[index + 1]
    return (val1, val2)
```
**Edge Cases and Pitfalls:**
- **Boundary Checks:** Accessing `data[index + 1]` for leaf extraction requires ensuring the array has sufficient length to prevent out-of-bounds errors [G].
- **Offset Calculation:** The `child_offset` function must correctly map the `childMask` and `child` ID to the correct position in the flat array, which depends on the specific encoding of the DAG structure [G].
## Subtopics

### [BasicDAGUncompressedColors](6741-basicdaguncompressedcolors.md)
A data storage strategy that stores uncompressed color data for DAG leaves in a flat array, indexed by leaf count, decoupling color storage from the geometry graph [G].

### [BasicDAGColorsBase](6742-basicdagcolorsbase.md)
A base class for DAG color data that decouples leaf count storage from the main geometry array using an enclosed leaves array [G].

### [Mixture Graph](11065-mixture-graph.md)
A structure for compressing, rendering, and querying segmentation histograms by factorizing normalized mixture vectors into a DAG of linear interpolations [G].

## Operating characteristics
**Time and Memory Complexity:**
- **Memory:** The structure uses a flat `StaticArray<uint32>` storing node indices sequentially [S1, unofficial]. Not given in the sources.
- **Time:** Node access is $O(1)$ due to direct array indexing [S1, unofficial]. Child computation is also $O(1)$ with precomputed offsets [S1, unofficial].
**Strengths and Limitations:**
- **Strengths:** Fast traversal enabled by the flat array layout [S1, unofficial].
- **Limitations:** Not given in the sources.
**When to Use:**
Not given in the sources.
## Background
BasicDAG originates from the HashDAG project [S1, unofficial]. It builds on the principles of Sparse Voxel DAGs, specifically focusing on a flat array representation for node storage [G].
## Sources
[S1] Phyronnaz/HashDAG, https://github.com/Phyronnaz/HashDAG, fetched 2026-10-26 (unofficial)
