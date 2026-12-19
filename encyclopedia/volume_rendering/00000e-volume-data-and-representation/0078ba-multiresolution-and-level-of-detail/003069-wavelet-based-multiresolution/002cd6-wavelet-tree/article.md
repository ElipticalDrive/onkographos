# Wavelet Tree
Also called: Wavelet Tree LOD, Wavelet-based level-of-detail

## Overview
The Wavelet Tree is an adaptive resolution method that decomposes a 3D volume into a hierarchical multiresolution representation to enable level-of-detail (LOD) selection and rendering [S1, unofficial][S2]. It solves the problem of managing large volumetric datasets by preserving high-frequency details only in regions of interest while using coarser approximations for homogeneous areas [S1, unofficial]. Unlike sibling methods that may rely on fixed octree structures or geometric element mappings, the Wavelet Tree constructs its hierarchy through a bottom-up blockwise 3D wavelet transform on uniform volume blocks [S2].

## How it works
**Inputs:** A 3D volume dataset; a user-specified threshold $\tau$ for coefficient pruning [S2].
**Outputs:** A hierarchical tree structure where leaf nodes store raw volume blocks, internal nodes store low-resolution data blocks and wavelet coefficients, and the root node stores a single block representing the entire volume [S2].

**Data Structures:**
The tree is a complete 8-ary tree (octree-like structure) corresponding to the 3D spatial subdivision [S2].
*   **Leaf Nodes:** Store raw volume blocks of size $n$ voxels [S2].
*   **Internal Nodes:** Store a low-resolution data block of size $n$ voxels (derived from the low-pass subblocks of its children) and a set of wavelet coefficients of size $7n/8$ (the high-frequency detail coefficients from the 3D wavelet transform of the child blocks) [S2].
*   **Root Node:** Stores a single block of size $n$ voxels [S2].

**Algorithm Steps:**
1.  **Block Subdivision:** Subdivide the original 3D volume into a sequence of blocks of the same size, assuming each has $n$ voxels. These raw volume blocks form the leaf nodes of the wavelet tree [S2].
2.  **Leaf Transform:** Perform a 3D wavelet transform on each leaf block. This produces a low-pass filtered subblock of size $n/8$ and wavelet coefficients of size $7n/8$ for each leaf [S2].
3.  **Parent Aggregation:** Group the low-pass filtered subblocks from eight adjacent leaf nodes into a single block of $n$ voxels. This aggregated block becomes the low-resolution data block stored in the parent node [S2].
4.  **Recursive Construction:** Recursively apply the 3D wavelet transform and subblock grouping process in a bottom-up manner until the root is reached [S2]. At the root, a single block of size $n$ represents the entire volume [S2].
5.  **Coefficient Pruning:** For each tree node, set wavelet coefficients to zero if their magnitude is smaller than the user-specified threshold $\tau$. This reduces the storage size of the coefficients [S2].
6.  **Compression:** Compress the thresholded wavelet coefficients using run-length encoding combined with a fixed Huffman encoder [S2].
7.  **Error Metric Calculation:** Calculate a hierarchical error metric for each node to guide rendering traversal. The metric is the mean square error (MSE) between the data in the parent node and the data in its eight immediate child nodes, plus the maximum error value among the child nodes [S2]. This ensures the parent's error is greater than or equal to its children's errors [S2].
8.  **Rendering Traversal:** During rendering, use view-dependent selection algorithms to traverse the wavelet tree. Select appropriate LOD levels to preserve fine details near the viewpoint and silhouette boundaries, while using lower resolutions for distant or uniform regions [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Node:
    def __init__(self, level, raw_data=None, low_res_data=None, wavelet_coeffs=None, error_metric=0.0):
        self.level = level
        self.raw_data = raw_data
        self.low_res_data = low_res_data
        self.wavelet_coeffs = wavelet_coeffs
        self.error_metric = error_metric

def build_wavelet_tree(volume_data, block_size_n, threshold_tau):
    # Step 1: Subdivide volume into leaf blocks
    leaf_nodes = []
    for block in partition_into_blocks(volume_data, block_size_n):
        leaf_nodes.append(Node(level='leaf', raw_data=block))
        
    current_level_nodes = leaf_nodes
    while len(current_level_nodes) > 1:
        next_level_nodes = []
        for i in range(0, len(current_level_nodes), 8):
            children = current_level_nodes[i : i+8]
            if len(children) < 8:
                # [G] Pad with zero-valued blocks to handle boundaries.
                while len(children) < 8:
                    children.append(Node(level='leaf', raw_data=[0.0] * (block_size_n ** 3)))
            
            parent_node = Node(level='internal')
            
            low_pass_subblocks = []
            all_wavelet_coeffs = []
            
            for child in children:
                # Step 2: Perform 3D wavelet transform on child's raw data
                # [G] Standard FWT splits a block of size n into one subblock of size n/8 (low-pass)
                # and 7 subblocks of size n/8 (high-pass/wavelet coefficients).
                lp_sub, wc = apply_3d_wavelet_transform(child.raw_data, block_size_n)
                low_pass_subblocks.append(lp_sub)
                all_wavelet_coeffs.extend(wc)
            
            # Step 3: Group low-pass subblocks into parent's low-res data block
            parent_node.low_res_data = assemble_block(low_pass_subblocks, block_size_n // 2)
            
            # Step 5: Prune coefficients
            parent_node.wavelet_coeffs = [c if abs(c) > threshold_tau else 0.0 for c in all_wavelet_coeffs]
            
            # Step 6: Compress coefficients
            # [G] Apply run-length encoding followed by fixed Huffman coding.
            parent_node.compressed_coeffs = compress_rle_huffman(parent_node.wavelet_coeffs)
            
            # Step 7: Calculate Error Metric
            mse_sum = 0.0
            max_child_error = 0.0
            for child in children:
                mse = compute_mse(parent_node.low_res_data, child.raw_data)
                mse_sum += mse
                if mse > max_child_error:
                    max_child_error = mse
            parent_node.error_metric = (mse_sum / len(children)) + max_child_error
            
            next_level_nodes.append(parent_node)
        current_level_nodes = next_level_nodes
        
    return current_level_nodes[0]

def partition_into_blocks(volume, n):
    # [G] Standard grid partitioning of a 3D array into non-overlapping blocks.
    return [volume[i:i+n, j:j+n, k:k+n] for i in range(0, volume.shape[0], n) 
            for j in range(0, volume.shape[1], n) 
            for k in range(0, volume.shape[2], n)]

def apply_3d_wavelet_transform(block, n):
    # [G] Sources do not specify the exact filter coefficients or downsampling scheme.
    # Standard 3D FWT convolves with low-pass/high-pass filters and downsamples by 2 in each dimension.
    # Returns a low-pass subblock of size n/8 and 7 high-pass subblocks of size n/8.
    return [0.0] * ((n//2)**3), [0.0] * (7 * (n//2)**3)

def assemble_block(subblocks, sub_n):
    # [G] Concatenate 8 subblocks of size sub_n into a block of size n.
    return subblocks[0] # Conceptual assembly

def compress_rle_huffman(coeffs):
    # [G] Run-length encode then Huffman encode.
    return coeffs

def compute_mse(block1, block2):
    return sum((a - b) ** 2 for a, b in zip(block1, block2)) / len(block1)
```

**Parameters:**
*   `block_size_n`: Size of the leaf blocks in voxels. Not given in the sources.
*   `threshold_tau`: User-specified threshold for wavelet coefficients. Coefficients smaller than this are set to zero [S2].

**Edge Cases and Pitfalls:**
*   **Boundary Handling:** The sources do not specify how to handle volume dimensions that are not multiples of the block size or tree depth. [G] Padding with zeros is a standard approach.
*   **Error Metric Monotonicity:** The hierarchical error metric is designed to guarantee that the parent's error is greater than or equal to its children's errors, which is crucial for efficient LOD traversal [S2].

## Subtopics

### [Hierarchical Wavelet Tree Construction](6598-hierarchical-wavelet-tree-construction.md)
A bottom-up blockwise wavelet transform and compression scheme used to construct a multiresolution wavelet tree for 3D volume data. It solves the problem of managing large volumetric datasets by enabling parallel rendering of selected data blocks at various levels of detail.

### [Wavelet Coefficient Trees](7647-wavelet-coefficient-trees.md)
Defines hierarchical parent-child relationships for wavelet coefficients in volumetric subdivision meshes. Unlike standard grid-based wavelet trees that rely on fixed octree structures, this method roots coefficient trees in the geometric elements (cells, faces, edges) of a base tier-0 mesh. It sets itself apart from sibling methods by explicitly mapping coefficient descendants to the dimensional elements of the base mesh.

### [Huffman-shaped Wavelet Matrix](10172-huffman-shaped-wavelet-matrix.md)
A compressed index data structure used to provide random access to a stream of node operations in segmentation volume bricks. It maps symbols from a small alphabet to bit patterns using bit-wise negated Canonical Huffman Codes (CHC), stored in a level-wise concatenated bit vector acting as a wavelet matrix. It enables variable bit-length compression and random access, solving the limitation of the parent CSGV method which uses ANS stream compression and requires serial decoding. It sets itself apart from general wavelet matrices by exploiting the specific RICE-like structure of the CHC to eliminate branching and interval tracking during access queries.

### Wavelet decomposition for multi-scale volume
A method by Westermann using wavelet decomposition to generate a multi-scale representation of the volume [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The construction involves a Fast Wavelet Transform (FWT) at each level. The total construction time is linear with respect to the total number of voxels in the volume [S2].
*   **Memory Complexity:** The tree structure stores low-resolution data blocks and wavelet coefficients at each node. The total storage is proportional to the original volume size, plus overhead for the tree structure. Compression (RLE + Huffman) reduces the storage of wavelet coefficients [S2].
*   **Performance:** The method minimizes memory usage and computation by adaptively skipping redundant samples [S1, unofficial]. It is particularly effective for large datasets [S1, unofficial].
*   **Strengths:** Adaptive resolution allows for high-quality rendering of regions of interest while maintaining performance for homogeneous or distant areas [S1, unofficial]. The hierarchical error metric provides a robust measure for LOD selection [S2].
*   **Limitations:** Requires precomputation of the wavelet tree [S2]. Performance depends on the efficiency of the wavelet transform and compression algorithms. [G]
*   **When to use:** Large volumetric datasets where view-dependent LOD is beneficial [S1, unofficial][S2].
*   **When not to use:** Small datasets where the overhead of tree construction and traversal outweighs the benefits. [G]

## Background
The Wavelet Tree was introduced as a multiresolution data representation that converts a large 3D volume into a hierarchical structure using wavelet transforms for level-of-detail selection and rendering [S2]. The concept of using wavelet decomposition for multi-scale representation of volumes was also explored by Westermann [S3, unofficial]. The method builds on the mathematical framework of Multi-Resolution Analysis (MRA) [G].

## Sources
[S1] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S2] PDF Hierarchical Navigation Interface: Leveraging Multiple Coordinated ..., https://academicweb.nd.edu/~cwang11/papers/iv05-hni.pdf, fetched 2026-10-30
[S3] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
