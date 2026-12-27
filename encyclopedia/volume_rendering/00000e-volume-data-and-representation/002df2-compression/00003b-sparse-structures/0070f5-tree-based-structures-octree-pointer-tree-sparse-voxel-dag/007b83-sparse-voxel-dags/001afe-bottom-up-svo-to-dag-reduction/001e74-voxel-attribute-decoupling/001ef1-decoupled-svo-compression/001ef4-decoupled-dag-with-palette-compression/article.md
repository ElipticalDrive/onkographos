# Decoupled DAG with Palette Compression

Also called: Decoupled DAG, Geometry and Attribute Compression for Voxel Scenes

## Overview
Decoupled DAG with Palette Compression is a memory-efficient compression scheme for sparse voxel scenes that separates geometric topology from voxel attributes such as colors, normals, or reflectance [S1]. It encodes the scene structure using a Directed Acyclic Graph (DAG) to maximize geometric redundancy, while storing attributes in a dense array that is compressed via a palette-based scheme [S1]. This approach solves the problem of high memory usage in colored voxel scenes, where traditional DAGs fail to merge nodes because attribute differences prevent subtree equality [S1]. It sets itself apart from sibling methods like Moxel DAGs by using a single running sum for index calculation rather than two, reducing storage overhead for scenes with vast numbers of empty leaves [S1].

## How it works
The method operates in three phases: DAG construction, attribute decoupling and storage, and palette-based attribute compression [S1].

### Inputs and Outputs
*   **Input:** A Sparse Voxel Octree (SVO) containing voxel geometry and arbitrary attributes (e.g., RGB colors) [S1].
*   **Output:** A compressed representation consisting of:
    1.  A DAG structure encoding the geometry/topology [S1].
    2.  A compressed attribute array storing quantized attributes [S1].

### Data Structures

**1. DAG Node**
Each node in the DAG represents a voxel space subdivision [S1]. To support attribute retrieval, the node stores:
*   `child_count`: The number of leaf nodes in the subtree rooted at this node. This is used to calculate the Depth-First Search (DFS) index [S2].
*   `children`: Pointers to child nodes. Unlike SVOs, these are not contiguous, requiring explicit storage [S1].
*   *Note:* Leaf nodes do not require child pointers [S1]. Geometry can be implicit via a childmask if only geometry is stored, but for decoupled attributes, the leaf existence is tracked via the `child_count` accumulation [S1, S2].

**2. Attribute Array**
A dense array where each entry corresponds to a leaf voxel in the scene, indexed by its DFS order [S1, S2].
*   Layout: `Attribute[0...N-1]`, where `N` is the total number of leaf voxels.
*   Content: Quantized attributes (e.g., color) [S1].

**3. Palette Compression Structure**
The attribute array is compressed into blocks [S1]. Each block contains:
*   `start_index`: The position in the original uncompressed attribute array where this block begins [S2].
*   `length`: The number of attributes in this contiguous segment [S2].
*   `color`: The representative attribute value (e.g., average color) for the block [S2].
*   *Note:* The sources describe a lossy compression where blocks are merged if the error is below a threshold [S2].

### Algorithm Steps

**Step 1: Construct DAG Topology**
Construct the DAG from the input SVO using a greedy bottom-up approach [S1]:
1.  Start with the leaves at the lowest level of the SVO [S1].
2.  Compare subtrees at the current level.
3.  If two subtrees are identical in geometry, merge them by changing parent pointers to reference a single common subtree [S1].
4.  Move up to the next level and repeat until the root is reached [S1].
5.  *Optimization:* The compression gain is highest at low levels [S1]. For a 17-level SVO, the second-lowest level may have billions of nodes in an SVO, but the DAG has at most 256 nodes (since there are only $2^8$ possible unique combinations of 8 child voxels) [S1].

**Step 2: Decouple Attributes**
1.  Traverse the constructed DAG to determine the DFS index for every leaf node [S2].
2.  For each node, store the `child_count` (number of leaves in its subtree) [S2].
3.  Calculate the DFS index for a leaf by accumulating the `child_count` of all ancestor nodes along the path from the root to the leaf [S2].
4.  Extract the attributes from the original SVO/DAG leaves and store them in the dense `Attribute` array at the calculated DFS indices [S1, S2].

**Step 3: Compress Attribute Array (Palette Compression)**
Apply palette-based compression to the `Attribute` array to exploit spatial coherence [S1]:
1.  Initialize an empty list of blocks.
2.  Iterate through the `Attribute` array to form contiguous segments [S1].
3.  For each segment, calculate the average attribute value (e.g., average color) [S2].
4.  Merge adjacent segments if the difference between an attribute $c$ and the current block's average color `block.color` is within a tolerable error threshold $e_c$ [S2]:
    $$ ||c - \text{block.color}|| \leq e_c $$
5.  Update `block.color` to the new average color of the merged segment [S2].
6.  Store the block metadata (`start_index`, `length`, `color`) [S2].

**Step 4: Render via DAG Traversal**
During raytracing:
1.  Traverse the DAG.
2.  For each leaf node encountered, calculate its DFS index using the accumulated `child_count` from the root path [S2].
3.  Use this index to locate the corresponding block in the compressed attribute array [S2].
4.  Retrieve the attribute value from the block's representative color [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Block:
    def __init__(self, start_index, length, color):
        self.start_index = start_index
        self.length = length
        self.color = color

def construct_dag(svo_levels):
    """
    Constructs a DAG from an SVO by merging identical subtrees bottom-up.
    svo_levels: list of lists, where each inner list contains nodes at a specific level.
    Returns the root of the DAG.
    """
    # Process from leaves up to the root
    for level in reversed(svo_levels):
        canonical_map = {}
        for node in level:
            # Create a signature based on child pointers and leaf status
            sig = tuple(child.pointer_id for child in node.children) + (node.is_leaf,)
            if sig not in canonical_map:
                canonical_map[sig] = node
            else:
                # Merge: update parent pointers to reference the canonical node
                for parent in node.parents:
                    for i, child in enumerate(parent.children):
                        if child.pointer_id == node.pointer_id:
                            parent.children[i] = canonical_map[sig]
    return svo_levels[-1][0]

def calculate_dfs_indices(dag_root):
    """
    Calculates the DFS index for every leaf node in the DAG.
    Returns a list of (leaf_node, dfs_index) pairs.
    """
    leaf_indices = []
    
    def traverse(node, current_index):
        if node.is_leaf:
            leaf_indices.append((node, current_index))
            return current_index + 1
        
        next_index = current_index
        for child in node.children:
            next_index = traverse(child, next_index)
        
        # Store leaf count in node for later retrieval
        node.child_count = next_index - current_index
        return next_index

    traverse(dag_root, 0)
    return leaf_indices

def compress_attributes(leaf_indices, original_attributes, error_threshold=0.05):
    """
    Compresses the dense attribute array using palette compression.
    Returns a list of Block objects.
    """
    blocks = []
    
    # Sort leaf_indices by dfs_index to ensure order
    leaf_indices.sort(key=lambda x: x[1])
    
    # Create dense array
    n = len(leaf_indices)
    dense_attrs = [None] * n
    for leaf, idx in leaf_indices:
        dense_attrs[idx] = leaf.attribute
    
    current_block_start = 0
    current_block_count = 0
    current_block_color = dense_attrs[0]
    
    for i in range(1, n):
        attr = dense_attrs[i]
        
        # Check if attribute fits in current block using Euclidean distance
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(attr, current_block_color)))
        if dist <= error_threshold:
            # Merge into current block
            current_block_count += 1
            # Update average color
            current_block_color = tuple(
                (c * current_block_count + a) / (current_block_count + 1)
                for c, a in zip(current_block_color, attr)
            )
        else:
            # Finalize current block
            blocks.append(Block(
                start_index=current_block_start,
                length=current_block_count + 1,
                color=current_block_color
            ))
            
            # Start new block
            current_block_start = i
            current_block_count = 0
            current_block_color = attr
            
    # Finalize last block
    blocks.append(Block(
        start_index=current_block_start,
        length=current_block_count + 1,
        color=current_block_color
    ))
    
    return blocks

def get_attribute(compressed_blocks, dfs_index):
    """
    Retrieves the attribute for a leaf given its DFS index.
    """
    for block in compressed_blocks:
        if block.start_index <= dfs_index < block.start_index + block.length:
            return block.color
    return None
```

### Parameters
*   **Resolution:** Supports up to 17 hierarchical levels, corresponding to a $128K^3$ voxel resolution ($2.25 \times 10^{12}$ voxels) [S1].
*   **Error Threshold ($e_c$):** The tolerable error for merging color blocks. Set to $0.05$ in implementation [S2].
*   **Memory Usage:** For a $128K^3$ scene with 18.4 billion colored nodes, the compressed representation requires 7.63 GB of GPU memory [S1].

### Edge Cases and Pitfalls
*   **Merging Failure:** Merging subtrees fails to compress sufficiently when attributes are tightly linked to topology because adding voxel data reduces the probability of equal subtrees [S1]. The decoupling scheme solves this by separating geometry and attributes [S1].
*   **Empty Leaves:** In scenes with many empty leaves, Moxel DAGs require storing two running sums (empty leaves and total leaves), leading to large storage requirements as empty leaves grow to quadrillions [S1]. This method uses only one running sum (implied by the DFS index calculation based on leaf counts) [S1].
*   **Precision:** Quantization of attributes is required for effective palette compression. The trade-off between quality and memory is controlled by $e_c$ [S2].

## Subtopics

### [Packed Vertex Attribute Encoding](2334-packed-vertex-attribute-encoding.md)
Packed Vertex Attribute Encoding is a compression scheme for vertex attributes in hardware-accelerated volume splatting that reduces memory usage by packing volume texture coordinates and Gaussian texture coordinates into 32-bit integers per vertex. It sets itself apart from floating-point attribute storage by using discrete bit-fields for metadata, allowing four vertices of a quad to share compact AO data within a single byte. This method is distinct from standard float formats by achieving significant size reduction, e.g., from 40 bytes to 12 bytes per vertex in some implementations.

## Operating characteristics
*   **Time Complexity:** The palette compression algorithm has a time complexity of $O(n)$, where $n$ is the length of the color array [S2]. DAG construction is greedy bottom-up, which is efficient but depends on the hash/comparison cost of subtrees [S1].
*   **Memory Complexity:** The method drastically reduces memory usage compared to uncompressed SVOs or naive colored DAGs [S1]. For a $128K^3$ scene, it uses 7.63 GB for 18.4 billion nodes [S1]. The DAG structure itself has high overhead per node (approx. 136 bits vs 40 bits in SVO) but achieves massive compression at low levels (billions of nodes reduced to at most 256) [S1].
*   **Performance:** Achieves real-time performance on commodity hardware for colored scenes with up to 17 hierarchical levels [S1].
*   **Strengths:**
    *   Handles arbitrary attributes (colors, normals, reflectance) [S1].
    *   Efficient GPU storage and real-time raytracing [S1].
    *   Better than Moxel DAGs for scenes with many empty leaves due to single running sum [S1].
*   **Limitations:**
    *   Decoupling introduces overhead (storing offsets/indices) [S1].
    *   Compression gain is highest at low levels; higher levels have more unique combinations, reducing merging opportunities [S1].
    *   Lossy compression requires tuning $e_c$ [S2].

## Background
The method was introduced by Dolonius et al. [S1] from Delft University of Technology. It addresses the limitations of earlier DAG-based compression methods that were restricted to a single bit of geometry information per voxel [S1]. The work builds on the concept of using DAGs for sparse voxel compression and extends it to arbitrary data via decoupling and palette compression [S1]. It is used in real-time raytracing of large-scale voxel scenes [S1].

## Sources
[S1] Geometry and Attribute Compression for Voxel Scenes, https://timothykol.com/pub/compression.pdf, fetched 2026-10-27
[S2] Aokana: A GPU-Driven Voxel Rendering Framework for Open World Games, https://doi.org/10.1145/3728299, fetched 2026-10-26
