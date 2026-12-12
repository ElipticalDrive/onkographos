# Compact pointer tree

Also called: Hierarchical Voxel Compression with Wavelet Transform, Terabyte-scale volumetric compression, Terabyte-scale volumetric rendering, Voxel-scale Volumetric Compression and Traversal, Wavelet-compressed sparse volume tree

## Overview
The Compact Pointer Tree is a tree-based data structure and traversal algorithm designed for the interactive visualization of terabyte-scale RGBA volumetric data with voxel-level detail [S1][S2, unofficial]. It solves the problem of rendering massive, heterogeneous scientific volumes on GPUs by combining sparse voxel representation with wavelet-based color compression and compact 8-bit child pointers [S1][S2, unofficial]. Unlike sibling methods that may rely on fixed-resolution grids or implicit traversal without compression, this method enables on-demand reconstruction of voxel values from a compressed hierarchy, allowing interactive frame rates (e.g., 33 ms per frame for 8K resolution) by streaming data efficiently to the GPU [S1][S2, unofficial].

## How it works
### Inputs and Outputs
**Input:** Raw volumetric RGBA data, typically in the range of terabytes (e.g., $19,008 \times 12,672 \times 4,000$ voxels) [S2, unofficial].
**Output:** A compressed tree structure stored on disk or GPU memory, and a traversal state for rendering [S1][S2, unofficial].

### Data Structures
The structure is a tree where internal nodes represent sub-volumes and leaf nodes store voxel data [S1][S2, unofficial].

**Internal Node Layout:**
*   **Base Address:** A 32-bit integer storing the base address for child offsets [S1][S2, unofficial].
*   **Child Offsets:** $N^3$ offsets, where $N$ is the branching factor ($2 \le N \le 6$) [S1][S2, unofficial]. Each offset is an 8-bit value relative to the Base Address [S1][S2, unofficial]. The sources state that children can be null, but do not specify the exact encoding for null offsets [S1][S2, unofficial].
*   **Color Attributes:** Minimum color, Average color, and Maximum color (32-bit or 64-bit types during construction, compressed later) [S1][S2, unofficial].
*   **Sign Bit:** A single bit used to select the reconstruction formula [S1][S2, unofficial].

**Leaf Node Layout:**
*   **Voxel Data:** Arrays of voxel color values [S1][S2, unofficial].
*   **Precision:** Supports storage of values starting from 4-bit channels [S1][S2, unofficial].

### Construction Algorithm
The construction is a two-pass bottom-up process [S1][S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_compact_pointer_tree(input_data, N):
    # First Pass: Node Creation
    node_map = {}  # Hashmap to track created nodes, keyed by (level, index.x, index.y, index.z) [S1][S2, unofficial]
    current_level_nodes = input_data  # Level 0 nodes
    level = 0
    
    while True:
        next_level_nodes = {}
        # Launch jobs equal to dense grid node count for the next level [S1]
        for node_key, node_data in current_level_nodes.items():
            # Compute child masks, min, max, average color attributes
            child_mask, min_val, max_val, avg_val = compute_node_attributes(node_data)
            # Store node data using 32-bit or 64-bit types initially [S1][S2, unofficial]
            next_level_nodes[node_key] = {
                'base_address': 0,  # Resolved during buffer allocation
                'child_offsets': [0] * (N ** 3),
                'min_color': min_val,
                'max_color': max_val,
                'avg_color': avg_val
            }
        node_map.update(next_level_nodes)
        # Repeat recursively until root node is reached [S1][S2, unofficial]
        if len(next_level_nodes) == 1:
            break
        current_level_nodes = next_level_nodes
        level += 1
        
    # Second Pass: Compression
    # Parallelize over nodes at any level [S1][S2, unofficial]
    for node_key, node_data in node_map.items():
        # Compression is local; only requires knowledge of one level above [S1][S2, unofficial]
        parent_node = get_parent_node(node_key, node_map)
        compressed_min, compressed_max, compressed_avg, sign_bit = wavelet_compress(
            node_data['min_color'], node_data['max_color'], node_data['avg_color'], parent_node
        )
        node_data['compressed_min'] = compressed_min
        node_data['compressed_max'] = compressed_max
        node_data['compressed_avg'] = compressed_avg
        node_data['sign_bit'] = sign_bit
        # Preprocessor seeks file handles to determined positions to write compressed data [S1][S2, unofficial]
    return node_map
```

### Traversal and Rendering
1. Implement a hierarchical Digital Differential Analyzer (DDA) to skip empty space [S1][S2, unofficial].
2. Traverse the tree from the root to the bottom once at the beginning of rendering [S1][S2, unofficial].
3. Keep a stack of computed values (node attributes and traversal state) from the initial traversal [S1][S2, unofficial].
4. When accessing other voxel data (e.g., for ray casting): backtrack the structure using the stack to find the node to start descending from, avoiding full root traversal, and scale down and modulate voxel position at each level while descending [S1][S2, unofficial].
5. Store all data except the bottom level directly on GPU memory. Register host memory for the bottom level to allow streaming [S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_and_render(tree_root, ray):
    stack = []
    current_node = tree_root
    
    # Initial full traversal to bottom
    while current_node is not None:
        stack.append(current_node)
        if is_leaf(current_node):
            break
        # Scale down and modulate voxel position at each level while descending [S1][S2, unofficial]
        next_node = get_child(current_node, ray.direction)
        current_node = next_node
        
    # Reconstruct values recursively from root to bottom [S1][S2, unofficial]
    for node in stack:
        node.value = reconstruct(node.compressed_min, node.compressed_max, node.compressed_avg, node.sign_bit)
        
    # Subsequent accesses backtrack to avoid full root traversal [S1][S2, unofficial]
    while ray_has_more_samples():
        backtrack_node = find_start_node(stack, ray.current_position)
        current_node = backtrack_node
        while current_node is not None:
            stack.append(current_node)
            if is_leaf(current_node):
                break
            next_node = get_child(current_node, ray.direction)
            current_node = next_node
        # Reconstruct and render
        for node in stack:
            node.value = reconstruct(node.compressed_min, node.compressed_max, node.compressed_avg, node.sign_bit)
```

### Reconstruction Formula
To reconstruct a voxel value $x_i^r$ from a compressed value $x_i^c$, use one of the following formulas based on a stored sign bit [S1][S2, unofficial]:

$$ x_i^r = (max_{i+1} - ave_{i+1})x_i^c + ave_{i-1} $$

or

$$ x_i^r = (ave_{i+1} - min_{i+1})x_i^c + min_{i-1} $$

Where:
*   $x_i^r$: Reconstructed value at level $i$ [S1][S2, unofficial].
*   $x_i^c$: Compressed value at level $i$ [S1][S2, unofficial].
*   $max_{i+1}, ave_{i+1}, min_{i+1}$: Maximum, average, and minimum color attributes of the parent node (level $i+1$) [S1][S2, unofficial].
*   $ave_{i-1}, min_{i-1}$: Average and minimum color attributes of the adjacent level (level $i-1$) [S1][S2, unofficial].

This reconstruction is executed recursively from the root to the bottom [S1][S2, unofficial].

### Parameters
*   **N (Branching Factor):** The number of children per internal node along each axis. Range: $2 \le N \le 6$ [S1][S2, unofficial].
*   **Compression Precision:** 4-bit channels for leaf voxels [S1][S2, unofficial].
*   **Target PSNR:** 45 dB [S1][S2, unofficial].

### Edge Cases and Pitfalls
*   **Parallelization Challenge:** Children exporting to a linear buffer at each level need to be sequential. This is handled by using a hashmap during the first pass to manage node creation and storage efficiently [S1][S2, unofficial].
*   **Offset Limit:** $N$ cannot exceed 6 because child offsets are compressed to 8 bits [S1][S2, unofficial].
*   **Memory Constraints:** The method is designed to handle data too large for RAM, streaming from disk or host memory [S1][S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Construction is $O(V)$ where $V$ is the number of voxels, with parallelization over nodes [S1][S2, unofficial]. Traversal is $O(L)$ where $L$ is the depth of the tree, with skipping of empty space [S1][S2, unofficial].
*   **Memory Complexity:** Compressed size is significantly smaller than raw data. Example: 0.7 TB compressed from 2.5 TB raw data (3.7 TB decoded) [S1][S2, unofficial].
*   **Measured Performance:** Interactive visualization of 8K resolution at 33 ms per frame [S1][S2, unofficial].
*   **Hardware:** Tested on AMD Radeon PRO W6800 GPU, AMD Ryzen Threadripper PRO 3955WX, 1536 GB RAM, Windows 10, Vulkan 1.2, HIP through Orochi [S1][S2, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Enables voxel-scale details for terabyte-scale volumes; interactive frame rates; efficient GPU streaming [S1][S2, unofficial].
*   **Limitations:** Limited branching factor ($N \le 6$); requires complex construction pipeline; reconstruction is recursive [S1][S2, unofficial].
*   **When to use it:** When rendering terabyte-scale RGBA scientific volumes with voxel-level detail on GPU hardware [S1][S2, unofficial].
*   **When not to use it:** Not given in the sources.

## Background
The Compact Pointer Tree was developed by Takahiro Harada, Yusuke Takeda, Yasuhiro Iba, and others from Morgenrot, Inc., Hokkaido University, and AMD [S1][S2, unofficial]. It was presented at SIGGRAPH 2022 Posters [S1][S2, unofficial]. The method addresses the limitations of previous compression and rendering techniques that relied on heavy approximations and could not provide individual sample-level representation for volumes exceeding gigabytes [S2, unofficial].

## Sources
[S1] Compression and Interactive Visualization of Terabyte Scale Volumetric RGBA Data with Voxel-scale Details, https://doi.org/10.1145/3532719.3543256, fetched 2026-10-29
[S2] PDF Compression and Interactive Visualization of Terabyte Scale ... - GPUOpen, https://gpuopen.com/download/SIG2022_VoxelpoolCompressed.pdf, fetched 2026-10-29 (unofficial)
