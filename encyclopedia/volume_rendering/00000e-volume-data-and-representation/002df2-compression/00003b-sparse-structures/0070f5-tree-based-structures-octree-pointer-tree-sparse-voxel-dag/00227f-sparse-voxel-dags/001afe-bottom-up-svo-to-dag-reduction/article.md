# Bottom-up SVO to DAG Reduction

Also called: SVO to DAG reduction, SVO to DAG transformation, SVO to Directed Acyclic Graph (DAG) Reduction, Sparse Voxel Octree (SVO) to Directed Acyclic Graph (DAG) Reduction, Sparse Voxel DAG Reduction, Reducing a Sparse Voxel Tree to a DAG, SVO reduction

## Overview
This method reduces the memory footprint of a Sparse Voxel Octree (SVO) by identifying and merging identical subtrees into shared node instances, transforming the tree structure into a Directed Acyclic Graph (DAG) [S1, unofficial][S2]. While an SVO efficiently encodes empty regions of space, it stores redundant copies of identical non-empty geometric structures [S2]. This method solves that inefficiency by allowing multiple parent nodes to point to the same child node, encoding identical regions of space with a single instance [S1, unofficial][S2]. It sets itself apart from top-down recursive merging approaches by using an iterative bottom-up strategy, which is computationally more efficient and guarantees finding the minimal DAG within $L$ iterations, where $L$ is the maximum depth of the octree [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A Sparse Voxel Octree (SVO) representing a 3D voxel grid. The SVO may be too large to fit entirely in memory, so the method supports processing via sub-DAGs or streaming [S1, unofficial][S2].
*   **Output:** A minimal Sparse Voxel DAG where identical subtrees are merged. The output is a graph structure where nodes are shared [S1, unofficial][S2].

**Data Structures:**
*   **Node Layout:** Each node consists of an 8-bit `childmask` followed by pointers to non-empty children [S1, unofficial][S2].
    *   The `childmask` is a bitmask where the $i$-th bit is set if the $i$-th child (in Morton/Z-order) exists [S1, unofficial][S2].
    *   Pointers are stored consecutively in memory immediately after the mask [S1, unofficial][S2].
    *   Only pointers to non-empty children are stored [S1, unofficial][S2].
    *   Memory consumption per node ranges from 8 bytes (leaf or single child) to 36 bytes (8 children), assuming 4-byte pointers and 4-byte alignment for the mask [S1, unofficial][S2].
*   **Leaf Optimization:** For the two lowest levels of the SVO (resolution $4^3$), subtrees are stored without explicit pointers in a 64-bit integer to optimize sorting performance [S1, unofficial][S2].
*   **Indirection Table:** A table mapping each original node's position in a level to its position in the compacted (unique) list [S1, unofficial][S2].

**Algorithm Steps:**
The reduction proceeds iteratively from the leaves up to the root [S1, unofficial][S2].

1.  **Initialize:** If the SVO is too large to fit in memory, construct the top $L-10$ levels top-down (e.g., via triangle/cube intersection tests) [S1, unofficial]. For each leaf node in this top tree, construct the subtree to the maximum depth, reduce it to a DAG, and insert it into the top tree [S1, unofficial]. This results in a "top-SVO" containing partially reduced sub-DAGs [S1, unofficial].
2.  **Iterative Reduction:** For each level $l$ from the leaf level up to the level below the root:
    a.  **Identify Unique Nodes:** Collect all nodes at level $l$ [S1, unofficial][S2].
    b.  **Sort:** Sort the nodes at level $l$ based on their content. The sort key consists of the `childmask` and the sequence of child pointers (treated as a 256-bit key) [S1, unofficial][S2].
        *   *Optimization:* For the lowest levels, use the 64-bit integer representation as the key [S1, unofficial][S2].
    c.  **Compact:** Iterate through the sorted list to identify unique nodes. Two nodes are identical if they have the same `childmask` and the same sequence of child pointers [S1, unofficial][S2].
    d.  **Build Indirection:** Create a compacted list containing only unique nodes. Maintain an indirection table that maps each original node's index to its new index in the compacted list [S1, unofficial][S2].
    e.  **Update Parents:** For each node at level $l-1$, update its child pointers to point to the unique instances identified in the indirection table [S1, unofficial][S2].
3.  **Complete:** Repeat the iterative reduction until the root level is processed. The algorithm is guaranteed to find the smallest possible DAG within $L$ iterations [S1, unofficial][S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reduce_svo_to_dag(levels):
    # levels[0] = leaves, levels[-1] = root
    # Each node has attributes: childmask (int), children (list of node references)
    num_levels = len(levels)
    
    for level_idx in range(num_levels - 1):
        current_level = levels[level_idx]
        
        # Map node object IDs to their original indices for O(1) lookup
        node_to_orig_idx = {id(node): i for i, node in enumerate(current_level)}
        
        # 1. Sort nodes by (childmask, tuple(children))
        indexed_nodes = [(i, node) for i, node in enumerate(current_level)]
        indexed_nodes.sort(key=lambda x: (x[1].childmask, tuple(x[1].children)))
        
        # 2. Compact & build indirection
        unique_nodes = []
        indirection = {}  # original_idx -> new_idx in unique_nodes
        prev_key = None
        new_idx = 0
        
        for orig_idx, node in indexed_nodes:
            key = (node.childmask, tuple(node.children))
            if key != prev_key:
                unique_nodes.append(node)
                indirection[orig_idx] = new_idx
                new_idx += 1
                prev_key = key
            else:
                indirection[orig_idx] = new_idx - 1
        
        # 3. Update parent pointers in the next level
        if level_idx + 1 < num_levels:
            parent_level = levels[level_idx + 1]
            for parent_node in parent_level:
                for i, child_ptr in enumerate(parent_node.children):
                    orig_child_idx = node_to_orig_idx[id(child_ptr)]
                    parent_node.children[i] = unique_nodes[indirection[orig_child_idx]]
        
        # Replace current level with unique nodes for the next iteration
        levels[level_idx] = unique_nodes
        
    return levels
```

**Parameters:**
*   **Max Level ($L$):** The maximum depth of the octree. The algorithm is guaranteed to find the minimal DAG within $L$ iterations [S1, unofficial][S2].
*   **Resolution:** Demonstrated at $128K^3$ (131,072$^3$) voxels [S2].
*   **Sub-DAG Threshold:** For resolutions over $1K^3$, generate sub-DAGs of that size first [S2].

**Edge Cases and Pitfalls:**
*   **Memory Constraints:** The complete SVO may be orders of magnitude larger than the final DAG. The method supports streaming/chunked processing to avoid constructing the whole SVO at once [S2].
*   **Attribute Compression:** The method focuses on geometry (topology). It does not compress material or reflectance properties (color, normal) [S2].
*   **Precision:** Sorting relies on exact equality of child pointers and masks. Indirection tables must be maintained correctly to map parent references to the compacted list without stale pointers [G].

## Subtopics

### [Sparse Voxel Directed Acyclic Graph (SVDAG)](962-sparse-voxel-directed-acyclic-graph-svdag.md)
A variant that explicitly stores pointers to enable merging, distinguishing it from pointerless variants. It builds on this reduction method by storing the resulting DAG structure.

### [Voxel Attribute Decoupling](1761-voxel-attribute-decoupling.md)
A technique that separates voxel attributes from the geometric topology of the SVO/DAG to enable independent compression. It allows subtrees with identical topology to be merged into a DAG even if their attributes differ, or compresses attributes separately.

## Operating characteristics
*   **Time Complexity:** The reduction is performed level-by-level. Sorting dominates the complexity. For a scene with $N$ nodes, the sorting step is $O(N \log N)$ per level. The total time is bounded by $L$ iterations [S1, unofficial][S2].
*   **Memory Complexity:** The output DAG size is significantly smaller than the input SVO. In the EPICTTADEL scene ($128K^3$, 19 billion voxels), the DAG requires 945MB, whereas an SVO would require 5.1GB (excluding pointers) [S2]. The node count is reduced by 1 to 3 orders of magnitude [S2].
*   **Performance:** On an Intel Core i7 3930K, reduction times scale with resolution. For example, reducing the Crysponza scene at $8K^3$ takes 4.5 seconds [S2]. Traversal on an NVIDIA GTX680 for the EPICTTADEL scene achieves 170 MRays/sec for ambient occlusion and 240 MRays/sec for shadows [S2].
*   **Strengths:** Guarantees minimal DAG; handles irregular data; supports out-of-core construction; no decompression needed for traversal [S1, unofficial][S2].
*   **Limitations:** Does not compress attributes; requires significant memory for intermediate sorting if not chunked; static structure not designed for real-time dynamic updates [S1, unofficial][S2].
*   **When to Use:** When memory is constrained and the scene contains significant geometric redundancy (identical structures). Ideal for pre-processing high-resolution voxel data for ray tracing [S2].
*   **When Not to Use:** For dynamic scenes requiring real-time compression; for scenes with unique geometry per node (no redundancy); when attribute compression is required simultaneously with geometry [S1, unofficial][S2].

## Background
The method was introduced by Viktor Kampe, Erik Sintorn, and Ulf Assarsson from Chalmers University of Technology [S1, unofficial][S2]. It builds upon earlier work by Webber and Dillencourt [1989] on merging common subtrees in quadtrees and Parker et al. [2003] on 3D voxel data compression [S1, unofficial]. Unlike Parker et al., this method decouples voxel content from geometry, allowing successful compression of irregular data [S1, unofficial]. The bottom-up approach was chosen over top-down recursive testing for its efficiency [S1, unofficial]. The method is used for ray tracing hard shadows, soft shadows, ambient occlusion, and primary rays in extremely high-resolution DAGs [S2].

## Sources
[S1] High Resolution Sparse Voxel DAGs, https://www.cse.chalmers.se/~uffe/HighResolutionSparseVoxelDAGs.pdf, fetched 2026-10-27 (unofficial)
[S2] High resolution sparse voxel DAGs, https://www.researchgate.net/publication/262367808_High_resolution_sparse_voxel_DAGs, fetched 2026-10-27
