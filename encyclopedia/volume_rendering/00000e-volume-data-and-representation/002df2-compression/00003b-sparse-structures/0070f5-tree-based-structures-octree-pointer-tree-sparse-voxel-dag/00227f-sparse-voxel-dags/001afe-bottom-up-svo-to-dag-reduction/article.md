# Bottom-up SVO to DAG Reduction

Also called: SVO to DAG reduction, SVO to DAG transformation, SVO to Directed Acyclic Graph (DAG) Reduction, Sparse Voxel Octree (SVO) to Directed Acyclic Graph (DAG) Reduction, Sparse Voxel DAG Reduction, Reducing a Sparse Voxel Tree to a DAG, SVO reduction

## Overview
This method reduces the memory footprint of a Sparse Voxel Octree (SVO) by identifying and merging identical subtrees into shared nodes, thereby transforming the tree structure into a Directed Acyclic Graph (DAG) [S1, unofficial][S2]. While an SVO efficiently encodes empty regions of space, it stores redundant copies of identical non-empty geometry; this method solves that by allowing nodes to share pointers to identical subtrees, achieving compression of one to three orders of magnitude in node count [S2]. It sets itself apart from top-down recursive merging by using an iterative bottom-up approach that is computationally efficient and suitable for scenes too large to fit in memory [S1, unofficial][S2].

## How it works
**Inputs and Outputs**
*   **Input:** A Sparse Voxel Octree (SVO) representing a voxel grid. The SVO may be constructed partially or fully [S1, unofficial][S2].
*   **Output:** A minimal Directed Acyclic Graph (DAG) representing the same geometry with shared nodes.

**Data Structures**
*   **SVO Node:** Contains child pointers [S1, unofficial][S2]. In the optimized implementation for the lowest two levels, subtrees of resolution $4^3$ are stored without pointers in a 64-bit integer [S1, unofficial].
*   **DAG Node:**
    *   `childmask`: An 8-bit integer encoding the existence of child pointers (1 if a child exists, 0 otherwise) [S1, unofficial][S2].
    *   `pointers`: An array of pointers to non-empty children, stored consecutively in memory immediately after the mask [S1, unofficial][S2].
    *   **Size:** Between 8 and 36 bytes per node, depending on the number of active children (0 to 8) [S1, unofficial][S2].
*   **Indirection Table:** A mapping table where each entry corresponds to an original node in a level and stores its position (index) in the compacted list of unique nodes [S1, unofficial][S2].

**Algorithm Steps**
The reduction is performed iteratively from the leaves up to the root [S1, unofficial][S2]. Let $L$ be the maximum level of the octree [S1, unofficial][S2].

1.  **Initialization:** If the SVO is too large to fit in memory, construct the top $L-10$ levels top-down (e.g., via triangle/cube intersection tests) [S1, unofficial]. For each leaf node in this top tree, construct a subtree to the maximum depth using a CPU-assisted algorithm (e.g., depth-peeling) [S1, unofficial]. Reduce each subtree to a DAG independently before inserting it into the top tree [S1, unofficial]. This results in a "top-SVO" containing sub-DAGs in its leaves [S2].
2.  **Iterative Reduction:** For each level $l$ from the leaf level up to the level below the root:
    a.  **Sort:** Sort all nodes at level $l$. The sort key is the sequence of child pointers (treated as a 256-bit key for a full octree node) [S1, unofficial][S2]. Nodes with identical child pointers become adjacent [S1, unofficial].
    b.  **Compact:** Iterate through the sorted list to identify unique nodes [S1, unofficial].
        i.  Create a new list of unique nodes.
        ii. For each original node, record its index in the new unique list in the Indirection Table [S1, unofficial][S2].
    c.  **Update Pointers:** For every node at level $l+1$ (the level above), update its child pointers to point to the new unique nodes identified in the Indirection Table [S1, unofficial][S2].
3.  **Termination:** Repeat Step 2 until the root level is processed [S1, unofficial][S2]. The algorithm is guaranteed to find the smallest possible DAG within $L$ iterations [S1, unofficial][S2].
4.  **Finalization:** Strip unused pointers from the final DAG nodes by applying the 8-bit childmask layout [S1, unofficial][S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reduce_svo_to_dag(levels):
    # levels: list of lists, levels[0] = leaves, levels[-1] = root
    # Each node is a dict with 'pointers': list of 8 child references (or None)
    num_levels = len(levels)
    
    for l in range(num_levels - 1):
        current_level = levels[l]
        
        # Sort nodes by their pointer tuple (256-bit key for full octree)
        sorted_nodes = sorted(current_level, key=lambda n: tuple(n['pointers']))
        
        unique_nodes = []
        indirection = {}  # Maps original node id to index in unique_nodes
        
        prev_key = None
        for node in sorted_nodes:
            key = tuple(node['pointers'])
            if key != prev_key:
                unique_nodes.append(node)
                indirection[id(node)] = len(unique_nodes) - 1
                prev_key = key
            else:
                indirection[id(node)] = len(unique_nodes) - 1
                
        # Update pointers in the level above
        if l + 1 < num_levels:
            parent_level = levels[l + 1]
            for parent in parent_level:
                for i in range(8):
                    child = parent['pointers'][i]
                    if child is not None:
                        parent['pointers'][i] = unique_nodes[indirection[id(child)]]
                        
    # Finalize layout: compress pointers and add childmask
    for node in levels[-1]:
        active = [p for p in node['pointers'] if p is not None]
        node['childmask'] = sum(1 << i for i, p in enumerate(node['pointers']) if p is not None)
        node['pointers'] = active
        
    return levels[-1][0]
```

**Parameters**
*   **Resolution:** Demonstrated at $128K^3$ ($131,072^3$) voxel grids [S2].
*   **Top-Down Threshold:** For max level $L > 10$, the top $L-10$ levels are constructed top-down [S1, unofficial].
*   **Low-Level Optimization:** Subtrees of resolution $4^3$ are stored in a 64-bit integer to improve sorting performance [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Memory Constraints:** The complete SVO may be orders of magnitude larger than the final DAG [S2]. The method must support streaming or chunk-based processing (building sub-DAGs) to avoid RAM exhaustion [S1, unofficial][S2].
*   **Attribute Compression:** The method focuses on geometry [S2]. It does not compress material or reflectance properties (color, normal) [S2].
*   **Precision:** Sorting relies on exact pointer equality. Pointer-based identity is assumed [S1, unofficial].

## Subtopics

### [Sparse Voxel Directed Acyclic Graph (SVDAG)](962-sparse-voxel-directed-acyclic-graph-svdag.md)
Explicitly stores pointers to enable merging of identical subtrees, distinguishing it from pointerless variants.

### [Voxel Attribute Decoupling](1761-voxel-attribute-decoupling.md)
Separates voxel attributes from geometric topology to enable independent compression, allowing the DAG reduction to focus solely on geometric redundancy.

## Operating characteristics
*   **Time Complexity:** The reduction is performed in $L$ iterations (where $L$ is the max level) [S1, unofficial][S2]. Each iteration involves sorting nodes at a level [S1, unofficial].
*   **Memory Complexity:** The output DAG is significantly smaller than the input SVO [S2]. In the EPICTTADEL scene ($128K^3$, 19 billion voxels), the DAG requires 945MB of GPU memory, whereas an SVO would require 5.1GB (excluding pointers) [S2]. Node count reduction ranges from $28\times$ to $576\times$ [S2].
*   **Strengths:** Efficiently encodes identical regions of space; no decompression needed for traversal; suitable for extremely high resolutions [S2].
*   **Limitations:** Primarily compresses geometry; not designed for dynamic scenes requiring real-time compression [S1, unofficial].
*   **When to use:** Ray tracing hard/soft shadows, ambient occlusion, and primary rays in high-resolution static scenes [S2].

## Background
The method was introduced by Viktor Kampe, Erik Sintorn, and Ulf Assarsson from Chalmers University of Technology [S1, unofficial][S2]. It builds upon earlier work by Parker et al. [2003] who extended quadtree merging to 3D voxel data, but decouples voxel content from geometry to handle irregular data [S1, unofficial]. It contrasts with top-down recursive merging, which is expensive, by using an efficient bottom-up approach [S1, unofficial].

## Sources
[S1] High Resolution Sparse Voxel DAGs - Chalmers, https://www.cse.chalmers.se/~uffe/HighResolutionSparseVoxelDAGs.pdf, fetched 2026-10-27 (unofficial)
[S2] High resolution sparse voxel DAGs - ResearchGate, https://www.researchgate.net/publication/262367808_High_resolution_sparse_voxel_DAGs, fetched 2026-10-27
