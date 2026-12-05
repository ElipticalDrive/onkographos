# Sparse Voxel Octree Neighbor Construction

Also called: GPU Neighbor Linking, Neighbor Construction

## Overview
This method computes adjacency relationships (neighbors) for nodes in a Sparse Voxel Octree (SVO) on the GPU, enabling efficient traversal and meshing by linking sibling and cousin nodes [S1, unofficial]. It differs from CPU-based approaches by utilizing parallel CUDA kernels and Morton code lookup tables to resolve spatial adjacency, avoiding expensive geometric intersection tests [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** An array of SVO nodes (`d_nodeArray`), the total number of nodes (`nNodes`), the tree depth, and the index of the global top node [S1, unofficial].
*   **Output:** The `neighbors` array within each `SVONode` struct, populated with indices of adjacent nodes in 27 directions (3x3x3 neighborhood excluding self) [S1, unofficial].

**Data Structures**
The node structure contains a 32-bit Morton key, a leaf flag, a 3D origin vector, a width scalar, a parent index, an array of 8 child indices, and an array of 27 neighbor indices [S1, unofficial].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct SVONode {
    uint32_t mortonCode;      // 32-bit Morton key
    bool isLeaf;              // Leaf flag
    Eigen::Vector3f origin;   // 3D position
    float width;              // Node size
    unsigned int parent;      // Index of parent node
    unsigned int childs[8];   // Indices of 8 children
    unsigned int neighbors[27]; // Indices of 27 neighbors
};
```
The algorithm relies on two precomputed lookup tables: `neighbor_LUTparent` and `neighbor_LUTchild` [S1, unofficial]. These tables map the local Morton key (lower 3 bits) and a relative direction index (0–26) to the correct child index within a parent or cousin node [S1, unofficial].

**Parameters**
*   Block size: `blockSize.x = 32`, `blockSize.y = 32` [S1, unofficial].
*   Mask: `LOWER_3BIT_MASK` (value `0x7`) extracts the local Morton key [S1, unofficial].
*   Null value: `UINT32_MAX` indicates no neighbor exists [S1, unofficial].

**Steps**
1.  Initialize the top node's neighbor index 13 with the global top node index using `cudaMemcpyToSymbol(d_topNodeIdx, &idx, sizeof(size_t))` [S1, unofficial].
2.  Launch the `findNeighbors<true>` kernel with a 1×1 grid and 1×1 block to set the root node's neighbor reference [S1, unofficial].
3.  Iterate from `treeDepth - 2` down to `0` to process neighbors for each level, excluding the bottom-most leaf level which is handled implicitly or separately [S1, unofficial].
4.  Calculate grid dimensions for the current level: `gridSize.x = (nNodes + blockSize.x - 1) / blockSize.x` where `blockSize.x = 32` and `blockSize.y = 32` [S1, unofficial].
5.  Launch the `findNeighbors<false>` kernel for the current level nodes [S1, unofficial].
6.  Inside the kernel, compute thread indices: `tid_x = threadIdx.x + blockIdx.x * blockDim.x` and `tid_y = threadIdx.y + blockIdx.y * blockDim.y` [S1, unofficial].
7.  Check bounds: `if (tid_x < nNodes && tid_y < 27)` [S1, unofficial].
8.  Load the current node `t` from `d_nodeArray[preESumTreeNodes + tid_x]` and its parent `p` from `d_nodeArray[t.parent]` [S1, unofficial].
9.  Extract the local Morton key: `key = (t.mortonCode) & LOWER_3BIT_MASK` [S1, unofficial].
10. Look up the parent's neighbor index for the specific relative direction `tid_y` using the lookup table: `p_neighborIdx = p.neighbors[neighbor_LUTparent[key][tid_y]]` [S1, unofficial].
11. If `p_neighborIdx != UINT32_MAX`, load the neighbor node `h` and set the current node's neighbor at `tid_y` to the child index of `h` corresponding to the relative direction: `t.neighbors[tid_y] = h.childs[neighbor_LUTchild[key][tid_y]]` [S1, unofficial].
12. If `p_neighborIdx == UINT32_MAX`, set `t.neighbors[tid_y] = UINT32_MAX` [S1, unofficial].

**Pitfalls**
*   The lookup tables must be correctly aligned with the Morton key ordering; mismatched bit-interleaving will produce incorrect cousin indices [S1, unofficial].
*   The root node and leaf levels require special handling or implicit initialization, as the parent-relative lookup assumes a valid parent exists [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Precomputed lookup tables (conceptual)
# neighbor_LUT_parent[local_key][direction] -> index in parent's neighbor array
# neighbor_LUT_child[local_key][direction] -> index in cousin's child array

def initialize_root(top_node_idx):
    # Set device constant memory for top node index
    device_top_node_idx = top_node_idx
    # Launch kernel with 1x1 grid and block to handle root
    find_neighbors(is_root=True)

def build_neighbors(nNodes, tree_depth, preESumTreeNodes):
    blockSize_x = 32
    blockSize_y = 32
    # Iterate from treeDepth - 2 down to 0
    for level in range(tree_depth - 2, -1, -1):
        gridSize_x = (nNodes + blockSize_x - 1) // blockSize_x
        # Launch kernel for current level
        find_neighbors(is_root=False, nNodes=nNodes, preESumTreeNodes=preESumTreeNodes,
                       gridSize_x=gridSize_x, blockSize_x=blockSize_x, blockSize_y=blockSize_y)

def find_neighbors(is_root, nNodes=0, preESumTreeNodes=0, gridSize_x=1, blockSize_x=32, blockSize_y=32):
    # Simulate parallel thread execution for each node and direction
    for tid_x in range(nNodes):
        for tid_y in range(27):
            if tid_x < nNodes and tid_y < 27:
                t = node_array[preESumTreeNodes + tid_x]
                if is_root:
                    # Root neighbor setup handled implicitly or separately
                    pass
                else:
                    p = node_array[t.parent]
                    key = t.mortonCode & 0x7  # LOWER_3BIT_MASK
                    p_neighbor_idx = p.neighbors[neighbor_LUT_parent[key][tid_y]]
                    if p_neighbor_idx != 0xFFFFFFFF:  # UINT32_MAX
                        h = node_array[p_neighbor_idx]
                        t.neighbors[tid_y] = h.childs[neighbor_LUT_child[key][tid_y]]
                    else:
                        t.neighbors[tid_y] = 0xFFFFFFFF
```

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of nodes, as each node is processed by a single thread in the parallel kernel [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for storing the neighbor arrays, adding 27 `unsigned int` entries per node [S1, unofficial].
*   **Performance:** The method is optimized for GPU execution using CUDA, leveraging parallelism to construct neighbors for all nodes simultaneously [S1, unofficial].
*   **Strengths:** Efficient on GPU; avoids complex geometric calculations; uses simple table lookups [S1, unofficial].
*   **Limitations:** Requires precomputed lookup tables; relies on Morton code properties; specific implementation details for the root node and leaf levels are not fully detailed in the source [S1, unofficial].

## Background
This method is implemented in GPU-based Sparse Voxel Octree architectures designed for real-time volume rendering and meshing [S1, unofficial]. It provides fast neighbor access during ray marching or marching cubes algorithms on the GPU, where random access to adjacent nodes is critical for performance [S1, unofficial].

## Sources
[S1] GitHub - Alan-Leo-Wong/GPU-SVO, https://github.com/Alan-Leo-Wong/GPU-SVO, fetched 2026-10-29 (unofficial)
