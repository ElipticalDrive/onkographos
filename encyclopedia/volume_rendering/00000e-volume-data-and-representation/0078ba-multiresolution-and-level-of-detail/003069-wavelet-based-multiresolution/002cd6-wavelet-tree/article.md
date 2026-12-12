# Wavelet Tree
Also called: Wavelet Tree LOD, Wavelet-based level-of-detail

## Overview
The Wavelet Tree is an adaptive resolution method that decomposes a 3D volume into a hierarchical multi-resolution representation using wavelet transforms, preserving high-frequency details only in regions of interest while using coarser approximations for homogeneous areas [S1, unofficial][S2]. It solves the problem of managing large volumetric datasets by enabling view-dependent level-of-detail (LOD) selection, which minimizes memory usage and computation by adaptively skipping redundant samples [S1, unofficial]. Unlike static multiresolution structures, it sets itself apart by coupling the hierarchical wavelet decomposition with a specific error metric that guarantees parent node errors are greater than or equal to their children, facilitating efficient runtime traversal [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A large 3D volume dataset [S2].
*   **Output:** A hierarchical wavelet tree structure where leaf nodes store raw volume blocks, internal nodes store low-resolution data blocks and wavelet coefficients, and the root node stores a single block representing the entire volume [S2].

**Data Structures:**
The tree is a hierarchical structure. Each node contains:
1.  **Low-resolution data block:** A 3D array of voxels [S2]. For leaf nodes, this is the raw input block of size $n$ [S2]. For internal nodes, this is the aggregated low-pass filtered subblock of size $n$ (derived from eight children) [S2].
2.  **Wavelet coefficients:** A 3D array of size $7n/8$ associated with the node, representing the high-frequency details discarded during the aggregation to the parent [S2].
3.  **Error metric:** A scalar value representing the approximation error for the node [S2].

**Parameters:**
*   **Block size ($n$):** The number of voxels in each leaf block. All leaf blocks are assumed to have the same size [S2].
*   **Threshold ($\tau$):** A user-specified threshold for wavelet coefficients. Coefficients with magnitude smaller than $\tau$ are set to zero to reduce storage size [S2].

**Steps:**

1.  **Leaf Initialization:** Subdivide the original 3D volume into a sequence of non-overlapping blocks of the same size, each containing $n$ voxels [S2]. These raw volume blocks form the leaf nodes of the wavelet tree [S2].

2.  **Local Wavelet Transform:** Perform a 3D wavelet transform on each leaf block [S2]. This produces a low-pass filtered subblock of size $n/8$ and wavelet coefficients of size $7n/8$ [S2].

3.  **Parent Aggregation (Bottom-Up):** Group the low-pass filtered subblocks from eight adjacent leaf nodes (forming a $2 \times 2 \times 2$ block in the hierarchy) into a single block of $n$ voxels [S2]. This aggregated block becomes the low-resolution data block stored in the parent node [S2].

4.  **Recursive Decomposition:** Recursively apply steps 2 and 3 in a bottom-up manner [S2]. At each level, the low-pass subblocks of the current level's nodes are grouped to form the data blocks of the next level's parent nodes [S2]. This continues until the root is reached, where a single block of size $n$ represents the entire volume [S2].

5.  **Thresholding and Compression:** For each node in the tree, apply the threshold $\tau$ [S2]. Any wavelet coefficient $c$ where $|c| < \tau$ is set to zero [S2]. The remaining non-zero coefficients are compressed using run-length encoding combined with a fixed Huffman encoder [S2].

6.  **Error Metric Calculation:** For each internal node, calculate the hierarchical error metric to guide LOD selection [S2]. The error $E_{parent}$ is calculated as:
    $$ E_{parent} = \text{MSE}(D_{parent}, D_{children}) + \max(E_{child_1}, \dots, E_{child_8}) $$
    Where:
    *   $D_{parent}$ is the data in the parent node [S2].
    *   $D_{children}$ is the data in its eight immediate child nodes [S2].
    *   $\text{MSE}$ is the Mean Square Error between the parent data and the children's data [S2].
    *   $E_{child_i}$ is the error metric of the $i$-th child node [S2].
    
    This calculation ensures that the error value of a parent node is greater than or equal to those of its eight child nodes [S2].

7.  **Rendering Traversal:** During rendering, use view-dependent selection algorithms to traverse the wavelet tree [S1, unofficial]. Select appropriate LOD levels such that fine details are rendered near the viewpoint and silhouette boundaries, while distant or uniform regions employ lower resolutions (higher levels of the tree) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_wavelet_tree(volume_data, block_size_n, threshold_tau):
    """
    Constructs a Wavelet Tree from a 3D volume.
    Args:
        volume_data: 3D array of voxels.
        block_size_n: Number of voxels per leaf block.
        threshold_tau: Threshold for coefficient zeroing.
    Returns:
        root_node: The root of the constructed Wavelet Tree.
    """
    # Step 1: Subdivide volume into leaf blocks
    leaf_nodes = []
    for i in range(0, volume_data.shape[0], block_size_n):
        for j in range(0, volume_data.shape[1], block_size_n):
            for k in range(0, volume_data.shape[2], block_size_n):
                block = volume_data[i:i+block_size_n, j:j+block_size_n, k:k+block_size_n]
                # Step 2: Local Wavelet Transform on leaf
                low_pass_subblock, coefficients = apply_3d_wavelet_transform(block)
                # Step 5: Thresholding
                coefficients = threshold_coefficients(coefficients, threshold_tau)
                # Step 6: Error metric for leaves is 0
                node = Node(data_block=block, coefficients=coefficients, error_metric=0.0)
                leaf_nodes.append(node)
                
    # Step 4 & 6: Bottom-up recursion
    current_level_nodes = leaf_nodes
    while len(current_level_nodes) > 1:
        next_level_nodes = []
        for i in range(0, len(current_level_nodes), 8):
            children = current_level_nodes[i : i+8]
            if len(children) < 8:
                continue # Boundary handling not specified in sources [G]
                
            low_pass_subblocks = []
            child_coefficients = []
            for child in children:
                # Recursively transform parent data blocks to get next level subblocks
                sub, coeffs = apply_3d_wavelet_transform(child.data_block)
                low_pass_subblocks.append(sub)
                child_coefficients.append(coeffs)
                
            # Step 3: Parent Aggregation
            parent_data_block = group_subblocks(low_pass_subblocks)
            
            # Combine and threshold coefficients from children
            combined_coeffs = [c for sublist in child_coefficients for c in sublist]
            combined_coeffs = threshold_coefficients(combined_coeffs, threshold_tau)
            
            # Step 6: Error Metric Calculation
            mse_val = mean_square_error(parent_data_block, [child.data_block for child in children])
            max_child_error = max(child.error_metric for child in children)
            node_error = mse_val + max_child_error
            
            parent_node = Node(data_block=parent_data_block, coefficients=combined_coeffs, error_metric=node_error)
            next_level_nodes.append(parent_node)
        current_level_nodes = next_level_nodes
        
    return current_level_nodes[0]

def apply_3d_wavelet_transform(block):
    # [G] Standard 3D wavelet transform; returns (low_pass_subblock, detail_coefficients)
    pass

def threshold_coefficients(coefficients, tau):
    return [c if abs(c) >= tau else 0.0 for c in coefficients]

def group_subblocks(subblocks):
    # [G] Groups eight n/8 subblocks into a single n-sized block
    pass

def mean_square_error(parent, children_data):
    # [G] Computes MSE between parent block and aggregated children blocks
    pass

class Node:
    def __init__(self, data_block, coefficients, error_metric):
        self.data_block = data_block
        self.coefficients = coefficients
        self.error_metric = error_metric
```

## Subtopics

### [Hierarchical Wavelet Tree Construction](6598-hierarchical-wavelet-tree-construction.md)
Hierarchical Wavelet Tree Construction is a bottom-up blockwise wavelet transform and compression scheme used to construct a multiresolution wavelet tree for 3D volume data. It solves the problem of managing large volumetric datasets by enabling parallel rendering of selected data blocks at various levels of detail.

### [Wavelet Coefficient Trees](7647-wavelet-coefficient-trees.md)
Wavelet Coefficient Trees define the hierarchical parent-child relationships for wavelet coefficients in volumetric subdivision meshes. Unlike standard grid-based wavelet trees that rely on fixed octree structures, this method roots coefficient trees in the geometric elements (cells, faces, edges) of a base tier-0 mesh. It sets itself apart from sibling methods by explicitly mapping coefficient descendants to the dimensional elements of the base mesh.

### [Huffman-shaped Wavelet Matrix](10172-huffman-shaped-wavelet-matrix.md)
The Huffman-shaped Wavelet Matrix is a compressed index data structure used to provide random access to a stream of node operations in segmentation volume bricks. It maps symbols from a small alphabet to bit patterns using bit-wise negated Canonical Huffman Codes (CHC), stored in a level-wise concatenated bit vector acting as a wavelet matrix. It enables variable bit-length compression and random access, solving the limitation of the parent CSGV method which uses ANS stream compression and requires serial decoding. It sets itself apart from general wavelet matrices by exploiting the specific RICE-like structure of the CHC to eliminate branching and interval tracking during access queries.

### Wavelet decomposition for multi-scale volume
A method by Westermann using wavelet decomposition to generate a multi-scale representation of the volume [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Construction is $O(N)$ where $N$ is the total number of voxels, as each voxel is processed a constant number of times in the hierarchical transform [S2]. Rendering traversal is view-dependent and adaptive, potentially $O(1)$ for uniform regions if the tree is pruned effectively, but worst-case $O(N)$ if full resolution is required [S1, unofficial].
*   **Memory Complexity:** The tree structure stores coefficients for each node [S2]. With thresholding, the memory usage is significantly reduced compared to the raw volume, depending on the threshold $\tau$ and the sparsity of the coefficients [S2].
*   **Measured Performance:** The hierarchical error metric allows for rapid computation and guarantees monotonic error increase up the tree, facilitating efficient trade-offs between image quality and rendering speed [S2].
*   **Strengths:** Effective for large datasets; minimizes memory and computation by adaptively skipping redundant samples; preserves high-frequency details in regions of interest [S1, unofficial].
*   **Limitations:** Requires pre-computation of the tree; view-dependent traversal adds complexity to the renderer; boundary handling for non-power-of-2 volumes is not explicitly detailed in the primary construction method [S2].
*   **When to use:** Large volumetric datasets where view-dependent LOD is beneficial and data has varying frequency content (homogeneous vs. detailed regions) [S1, unofficial].
*   **When not to use:** Real-time applications with strict pre-computation time constraints or data that is uniformly high-frequency [S1, unofficial].

## Background
The Wavelet Tree method builds on wavelet decomposition techniques used to generate multi-scale representations of volumes to address compression and time-coherence issues for interactive rendering [S3, unofficial]. The specific hierarchical error metric and construction algorithm described in the notes are detailed in the work by Wang et al. (2005) on Hierarchical Navigation Interfaces [S2]. It is used in volume rendering systems to manage large steady and time-varying datasets [S2].

## Sources
[S1] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S2] PDF Hierarchical Navigation Interface: Leveraging Multiple Coordinated ..., https://academicweb.nd.edu/~cwang11/papers/iv05-hni.pdf, fetched 2026-10-30
[S3] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
