# Compact pointer tree

Also called: Hierarchical Voxel Compression with Wavelet Transform, Terabyte-scale volumetric compression, Terabyte-scale volumetric rendering, Voxel-scale Volumetric Compression and Traversal, Wavelet-compressed sparse volume tree

## Overview
The Compact Pointer Tree is a tree-based data structure and traversal algorithm designed for the interactive visualization of terabyte-scale RGBA volumetric data with voxel-level detail [S1][S2, unofficial]. It solves the problem of rendering massive, dense volumes on GPUs by combining sparse hierarchical subdivision with wavelet-based color compression and compact 8-bit relative pointers [S1][S2, unofficial]. Unlike implicit octrees that rely on fixed coordinate encoding, this method uses explicit but compressed offsets to navigate a tree where internal nodes store statistical color bounds (min, avg, max) used to reconstruct leaf values on demand [S1][S2, unofficial]. It sets itself apart from siblings like [OpenVDB](1508-openvdb-vdb.md) by prioritizing extreme compression ratios for scientific data over topological mesh generation, and from [Sparse Voxel DAGs](2791-sparse-voxel-dags.md) by using a strict hierarchical tree with wavelet reconstruction rather than graph sharing [S1][S2, unofficial].

## How it works
### Inputs and Outputs
**Input:** Raw volumetric RGBA data, typically in the range of terabytes (e.g., $19,008 \times 12,672 \times 4,000$ grid) [S2, unofficial].
**Output:** A compressed tree structure stored on GPU memory (except the bottom level) and a traversal state enabling interactive ray casting [S1][S2, unofficial].

### Data Structures
The structure is a tree with a configurable branching factor $N$ (where $2 \le N \le 6$) [S1][S2, unofficial].

**Internal Node Layout:**
Each internal node contains:
1.  **Color Attributes:** Three 32-bit floating-point values representing the minimum, average, and maximum color values of its children/sub-volume [S1][S2, unofficial].
2.  **Base Address:** A 32-bit integer storing the base address for child pointers [S1][S2, unofficial].
3.  **Child Offsets:** An array of $N^3$ entries. Each entry is an 8-bit unsigned integer representing an offset relative to the node's Base Address [S1][S2, unofficial].
    *   If the offset is valid, it points to a child node [S1][S2, unofficial].
    *   If the child is null (empty), the offset indicates nullity [S1][S2, unofficial].
    *   Constraint: $N \le 6$ because the node offset is compressed to 8 bits [S1][S2, unofficial].

**Leaf Node Layout:**
*   Contains arrays of voxel color values [S1][S2, unofficial].
*   Supports storage starting from 4-bit channels [S1][S2, unofficial].
*   The bottom level is exposed via registered host memory, while all upper levels reside in GPU memory [S1][S2, unofficial].

**Sign Bit:**
*   A single bit stored per reconstruction context to select between two wavelet reconstruction formulas [S1][S2, unofficial].

### Construction Algorithm
Construction is a two-pass bottom-up process [S1][S2, unofficial].

**Pass 1: Node Creation (Parallel)**
1.  Initialize a hashmap to track created nodes. Key: `(level, index.x, index.y, index.z)` [S1][S2, unofficial].
2.  Launch threads to process the input data at Level 0 [S1][S2, unofficial].
3.  A single thread processes $N$ images to build a Level 0 node, computing max, min, average, and child masks [S1][S2, unofficial].
4.  Store node data using 32-bit or 64-bit temporary types in the hashmap [S1][S2, unofficial].
5.  Recursively build higher levels:
    *   For each level $L$, launch jobs equal to the number of dense grid nodes at that level [S1].
    *   Threads iterate over children to compute their aggregated min, max, and average attributes [S1][S2, unofficial].
    *   Use the hashmap to merge and store nodes, ensuring sequential export to linear buffers is handled via the hash lookup [S1].
6.  Repeat until the root node is reached [S1][S2, unofficial].

**Pass 2: Compression (Parallel)**
1.  Parallelize over all nodes at any level [S1][S2, unofficial].
2.  For each node, compress its min, max, and average color attributes using a wavelet transform [S1][S2, unofficial].
3.  Compression is local: it requires knowledge of the node's attributes and those of the level above (parent) [S1][S2, unofficial].
4.  The preprocessor seeks file handles to determined positions and recursively calculates the wavelet compressed value [S1][S2, unofficial].
5.  Store the compressed values and the associated sign bit [S1][S2, unofficial].

### Traversal and Rendering
The traversal uses a Hierarchical DDA (Digital Differential Analyzer) to skip empty space [S1][S2, unofficial].

1.  **Initial Traversal:** Traverse the tree from the root to the bottom for the first ray or access. Keep a stack of computed values (node attributes) encountered during this descent [S1][S2, unofficial].
2.  **Subsequent Access:** When accessing other voxel data, backtrack the structure using the stack to find the highest node where the ray is still valid, avoiding a full root traversal [S1][S2, unofficial].
3.  **Reconstruction:** To render a voxel, reconstruct its value from the compressed node data recursively from root to leaf [S1][S2, unofficial].

### Formulas
Reconstruction of a voxel value $x_i^r$ from a compressed value $x_i^c$ uses one of two equations, selected by a stored sign bit [S1][S2, unofficial].

Let:
*   $x_i^r$: Reconstructed value.
*   $x_i^c$: Compressed value.
*   $min_{i-1}, ave_{i-1}$: Color attributes (min, avg) of the parent node (level $i-1$).
*   $max_{i+1}, ave_{i+1}, min_{i+1}$: Color attributes (max, avg, min) of the adjacent level (level $i+1$) [S1][S2, unofficial].

**Equation 1 (Sign Bit = 0):**
$$ x_i^r = (max_{i+1} - ave_{i+1})x_i^c + ave_{i-1} $$

**Equation 2 (Sign Bit = 1):**
$$ x_i^r = (ave_{i+1} - min_{i+1})x_i^c + min_{i-1} $$

The specific equation is selected based on the stored sign bit [S1][S2, unofficial]. This is executed recursively from the root to the bottom [S1][S2, unofficial].

### Parameters
*   **N (Branching Factor):** Integer, $2 \le N \le 6$. Determines the number of children per internal node ($N^3$) [S1][S2, unofficial].
*   **Pointer Size:** 8-bit offset [S1][S2, unofficial].
*   **Base Address Size:** 32-bit [S1][S2, unofficial].
*   **Color Channel Precision:** Down to 4-bit in leaves [S1][S2, unofficial].

### Edge Cases and Pitfalls
*   **Parallelization Challenge:** Children exporting to a linear buffer at each level must be sequential. This is mitigated by using a hashmap during the first pass to manage node creation and storage efficiently [S1].
*   **Memory Management:** The bottom level is stored in host memory (registered with GPU), while upper levels are in GPU memory [S1][S2, unofficial].
*   **Precision:** Wavelet reconstruction introduces approximation error. The method achieves 45 dB PSNR on the test data [S1][S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_color_stats(sub_volume):
    values = [v for channel in sub_volume for v in channel]
    return min(values), max(values), sum(values) / len(values)

def wavelet_compress(value, reference_value):
    diff = value - reference_value
    sign = 1 if diff >= 0 else 0
    return abs(diff), sign

def build_compact_pointer_tree(input_data, N):
    node_hashmap = {}
    current_level = 0

    # Pass 1: Node Creation
    # Level 0: A single thread processes N images to build a Level 0 node
    for level_0_node in input_data.level_0_nodes:
        min_val, max_val, avg_val = compute_color_stats(level_0_node.sub_volume)
        key = (current_level, level_0_node.x, level_0_node.y, level_0_node.z)
        node = Node(current_level, level_0_node.x, level_0_node.y, level_0_node.z)
        node.min_val, node.max_val, node.avg_val = min_val, max_val, avg_val
        node_hashmap[key] = node

    # Build higher levels recursively
    while True:
        next_level = current_level + 1
        jobs = input_data.grid_size // (N ** current_level)
        if jobs == 1 and current_level > 0:
            break

        for job_idx in range(jobs):
            children_keys = []
            for dx in range(N):
                for dy in range(N):
                    for dz in range(N):
                        cx = job_idx * N + dx
                        cy = job_idx * N + dy
                        cz = job_idx * N + dz
                        children_keys.append((current_level, cx, cy, cz))

            child_nodes = [node_hashmap[k] for k in children_keys if k in node_hashmap]
            if child_nodes:
                new_min = min(c.min_val for c in child_nodes)
                new_max = max(c.max_val for c in child_nodes)
                new_avg = sum(c.avg_val for c in child_nodes) / len(child_nodes)
                key = (next_level, job_idx, job_idx, job_idx)
                node = Node(next_level, job_idx, job_idx, job_idx)
                node.min_val, node.max_val, node.avg_val = new_min, new_max, new_avg
                node_hashmap[key] = node
        current_level = next_level

    # Pass 2: Compression
    for key, node in node_hashmap.items():
        level = key[0]
        if level == 0:
            node.compressed_min, node.sign_bit = wavelet_compress(node.min_val, 0.0)
            node.compressed_max, node.sign_bit = wavelet_compress(node.max_val, 0.0)
            node.compressed_avg, node.sign_bit = wavelet_compress(node.avg_val, 0.0)
        else:
            parent_key = (level - 1, key[1] // N, key[2] // N, key[3] // N)
            parent_node = node_hashmap.get(parent_key)
            if parent_node:
                node.compressed_min, node.sign_bit = wavelet_compress(node.min_val, parent_node.min_val)
                node.compressed_max, node.sign_bit = wavelet_compress(node.max_val, parent_node.max_val)
                node.compressed_avg, node.sign_bit = wavelet_compress(node.avg_val, parent_node.avg_val)

    # Finalize: Assign base addresses and 8-bit offsets
    buffer = []
    for key in sorted(node_hashmap.keys()):
        node = node_hashmap[key]
        node.base_address = len(buffer)
        buffer.append(node)
        for i in range(N**3):
            node.child_offsets[i] = 0

    return node_hashmap
```

## Operating characteristics
*   **Compression Ratio:** Achieves a compressed tree size of 0.7 TB from 2.5 TB of raw data (3.7 TB decoded) at 45 dB PSNR [S1][S2, unofficial].
*   **Performance:** Interactively visualizes 8K resolution at 33 ms per frame [S1][S2, unofficial].
*   **Hardware:** Tested on AMD Radeon PRO W6800 GPU, AMD Ryzen Threadripper PRO 3955WX, 1536 GB RAM, Windows 10, Vulkan 1.2, HIP through Orochi [S1][S2, unofficial].
*   **Memory:** All data except the bottom level is stored in GPU memory. The bottom level is registered host memory [S1][S2, unofficial].
*   **Strengths:** Enables voxel-scale detail visualization for terabyte-scale volumes; interactive frame rates; efficient sparsity handling via null nodes [S1][S2, unofficial].
*   **Limitations:** Reconstruction is approximate (wavelet compression); parallelization requires complex hashmap management for sequential buffer export; limited branching factor ($N \le 6$) due to 8-bit offsets [S1][S2, unofficial].

## Background
The Compact Pointer Tree was developed by Takahiro Harada, Yusuke Takeda, and Yasuhiro Iba, presented at SIGGRAPH 2022 Posters [S1][S2, unofficial]. It addresses the limitations of previous methods that relied on heavy approximations and could not provide individual sample-level representation for volumes exceeding gigabytes [S2, unofficial]. The method builds on the principles of sparse voxel trees and hierarchical DDA [S1][S2, unofficial].

## Sources
[S1] Compression and Interactive Visualization of Terabyte Scale Volumetric RGBA Data with Voxel-scale Details, https://doi.org/10.1145/3532719.3543256, fetched 2026-10-29
[S2] PDF Compression and Interactive Visualization of Terabyte Scale ... - GPUOpen, https://gpuopen.com/download/SIG2022_VoxelpoolCompressed.pdf, fetched 2026-10-29 (unofficial)
