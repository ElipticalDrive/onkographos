# WTSP Tree

Also called: Wavelet-Based Time-Space Partitioning (WTSP) Tree

## Overview
The WTSP (Wavelet-Based Time-Space Partitioning) tree is a hierarchical data structure for organizing multiresolution time-varying volume data, exploiting spatial and temporal locality to allow flexible spatio-temporal level-of-detail (LOD) selection [S1, S3]. It builds on the [Span Space Tree](4379-span-space-tree.md) concept by decoupling spatial and temporal domains into a unified structure: a single octree skeleton where each node contains a binary time tree spanning the entire time sequence [S1, S3]. Unlike 4D octrees that treat time as a fourth spatial dimension, the WTSP tree maintains visibility order and spatial locality during traversal, avoiding issues where high spatial variation masks temporal coherence [S1, S3]. It distinguishes itself from its sibling [Time-Space Partitioning Tree](5382-time-space-partitioning-tree.md) by using wavelet compression and a distributed reconstruction algorithm that redundantly stores values at deeper levels to reduce processor dependency [S1, S2].

## How it works
**Inputs:** Time-varying volume data consisting of $T$ time steps, each with spatial dimensions $N \times N \times N$ [S1]. User-specified spatial error tolerance ($\epsilon_s$) and temporal error tolerance ($\epsilon_t$) [S1, S3]. Block size $n$ (number of voxels per initial subvolume) [S1].

**Outputs:** A unified spatio-temporal hierarchical data structure (WTSP tree) containing compressed wavelet coefficients and low-pass filtered subblocks, along with hierarchical error metrics for each node [S1].

**Data Structures:**
1.  **Spatial Octree Node:**
    *   `low_pass`: Array of $n/8$ voxels (for non-root nodes) or $n$ voxels (for root nodes).
    *   `wavelet_coeffs`: Array of $7n/8$ coefficients (for non-root nodes).
    *   `spatial_error`: Scalar value $s_e$.
    *   `children`: Array of 8 child nodes (or null if leaf).
2.  **Temporal Time Tree Node:**
    *   `value`: Wavelet coefficient (Haar average or difference) or low-pass block (for root).
    *   `temporal_error`: Scalar value $t_e$.
    *   `left_child`: Reference to time tree node for first half of time interval.
    *   `right_child`: Reference to time tree node for second half of time interval.
    *   `compressed_data`: Run-length encoded and Huffman-encoded bitstream of coefficients.

**Algorithm Steps:**

1.  **Data Loading with Overlap:**
    Load volume data for each time step. To ensure correct rendering at block boundaries, include one voxel of overlap between neighboring blocks in each dimension [S3].

2.  **Stage 1: Spatial Hierarchy Construction (Per Time Step):**
    For each time step $t \in [0, T-1]$:
    a.  **Block Subdivision:** Subdivide the volumetric data into data blocks of size $n$ voxels [S1].
    b.  **3D Wavelet Transform:** Perform a 3D wavelet transform on each block [S1].
        *   *Optimization:* If the data block is uniform, skip the transform. Set the low-pass filtered subblock to the uniform value and all wavelet coefficients to zero [S1].
        *   The transform produces a low-pass filtered subblock of size $n/8$ and wavelet coefficients of size $7n/8$ [S1].
    c.  **Thresholding:** Compare wavelet coefficients against a user-specified threshold. Clamp coefficients smaller than the threshold to zero [S1].
    d.  **Octree Assembly:** Recursively group low-pass filtered subblocks from eight neighboring subvolumes into a single block of $n$ voxels to form the parent node. Keep wavelet coefficients at the child nodes [S1].
    e.  **Recursion:** Repeat steps b-d until the root of the octree is reached, where a single block of size $n$ represents the entire volume [S1].
    f.  **Repeat:** Construct one multiresolution spatial octree hierarchy for every time step [S1].

3.  **Stage 2: Temporal Hierarchy Construction (Across Time Steps):**
    a.  **Coefficient Alignment:** Identify octree nodes that have the same spatial location and resolution across all time steps [S1, S3].
    b.  **1D Wavelet Transform:** Apply 1D wavelet transforms along the time dimension to the wavelet coefficients associated with these aligned nodes [S1, S3].
        *   *Optimization:* If the wavelet coefficients of corresponding octree nodes in the time sequence are all zero, skip the 1D transform process [S1].
        *   Use Haar wavelets for the temporal transform [S1, S3]. This produces a binary time tree similar to the error tree algorithm [MVW98] [S1].
    c.  **Root Handling:** For the root nodes of the octrees, build the temporal hierarchy from the low-resolution data blocks rather than wavelet coefficients [S1].
    d.  **Compression:** Compress the 1D wavelet transform coefficients using run-length encoding combined with a fixed Huffman encoder [S1]. This scheme is fast to decompress and effective when many consecutive zero subsequences are present [S1].
    e.  **Unification:** The 1D transform merges all spatial octrees across time into a single unified spatio-temporal hierarchical structure [S1, S3]. The result is an octree skeleton where each node contains a binary time tree spanning the entire time sequence [S1, S3].

4.  **Hierarchical Error Metric Calculation:**
    During the bottom-up construction, calculate spatial error ($s_e$) and temporal error ($t_e$) for each time tree node based on Mean Square Error (MSE) [S1, S3].
    *   **Spatial Error ($s_e$):** For a time tree leaf node $T$ (corresponding to a single time step), calculate the sum of the MSE between the data at node $T$ and the data of the same time step at $T$'s eight spatial child nodes in the next spatial level of the octree, plus the maximum spatial error of the child nodes [S1].
        $$ s_e(T) = \sum_{i=0}^{7} \text{MSE}(T, T_i) + \max_{i=0}^{7} \{ s_e(T_i) \} $$
        Where $T_i$ are the eight spatial child nodes [S1].
    *   **Temporal Error ($t_e$):** Calculated similarly for the temporal hierarchy, though the specific formula is not provided in the sources [S3]. The metric allows users to specify separate spatial and temporal error tolerances to select data blocks with various spatio-temporal resolutions [S1, S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class SpatialNode:
    def __init__(self, low_pass, wavelet_coeffs, children=None, spatial_error=0.0):
        self.low_pass = low_pass
        self.wavelet_coeffs = wavelet_coeffs
        self.children = children
        self.spatial_error = spatial_error
        self.temporal_tree = None

class TemporalNode:
    def __init__(self, value, left_child=None, right_child=None, temporal_error=0.0, compressed_data=None):
        self.value = value
        self.left_child = left_child
        self.right_child = right_child
        self.temporal_error = temporal_error
        self.compressed_data = compressed_data

def build_wtsp_tree(volume_data, block_size_n, spatial_threshold, spatial_tol, temporal_tol):
    num_time_steps = len(volume_data)
    spatial_octrees = []
    for t in range(num_time_steps):
        octree = build_spatial_octree(volume_data[t], block_size_n, spatial_threshold)
        spatial_octrees.append(octree)
    wtsp_root = spatial_octrees[0]
    build_temporal_hierarchies(spatial_octrees, wtsp_root, path=[])
    calculate_error_metrics(wtsp_root)
    return wtsp_root

def build_spatial_octree(volume, block_size_n, threshold):
    if volume.shape == (block_size_n, block_size_n, block_size_n):
        if is_uniform(volume):
            uniform_val = volume[0, 0, 0]
            low_pass = [uniform_val] * (block_size_n ** 3)
            coeffs = [0.0] * (7 * block_size_n ** 3 // 8)
            return SpatialNode(low_pass=low_pass, wavelet_coeffs=coeffs)
        low_pass, coeffs = perform_3d_wavelet_transform(volume)
        coeffs = clamp_coeffs(coeffs, threshold)
        return SpatialNode(low_pass=low_pass, wavelet_coeffs=coeffs)
    step = block_size_n // 2
    subvolumes = []
    for i in range(0, block_size_n, step):
        for j in range(0, block_size_n, step):
            for k in range(0, block_size_n, step):
                subvolumes.append(volume[i:i+step, j:j+step, k:k+step])
    children = [build_spatial_octree(sub, block_size_n, threshold) for sub in subvolumes]
    parent_low_pass = []
    for child in children:
        parent_low_pass.extend(child.low_pass)
    return SpatialNode(low_pass=parent_low_pass, wavelet_coeffs=None, children=children)

def build_temporal_hierarchies(spatial_octrees, current_spatial_node, path):
    values_at_time = []
    for t in range(len(spatial_octrees)):
        node_t = get_node_at_path(spatial_octrees[t], path)
        if len(path) == 0:
            values_at_time.append(node_t.low_pass)
        else:
            values_at_time.append(node_t.wavelet_coeffs)
    if all(v == 0.0 for val in values_at_time for v in (val if isinstance(val, list) else [val])):
        current_spatial_node.temporal_tree = TemporalNode(value=0)
        return
    temporal_tree = build_temporal_tree(values_at_time)
    current_spatial_node.temporal_tree = temporal_tree
    if current_spatial_node.children is not None:
        for i, child in enumerate(current_spatial_node.children):
            build_temporal_hierarchies(spatial_octrees, child, path + [i])

def build_temporal_tree(values_list):
    if len(values_list) == 1:
        return TemporalNode(value=values_list[0])
    mid = len(values_list) // 2
    left_child = build_temporal_tree(values_list[:mid])
    right_child = build_temporal_tree(values_list[mid:])
    avg = (left_child.value + right_child.value) / 2.0
    diff = (left_child.value - right_child.value) / 2.0
    compressed = compress_with_rle_huffman([avg, diff])
    return TemporalNode(value=avg, left_child=left_child, right_child=right_child, compressed_data=compressed)

def clamp_coeffs(coeffs, threshold):
    return [c if abs(c) > threshold else 0.0 for c in coeffs]

def is_uniform(volume):
    return all(v == volume[0, 0, 0] for v in volume.flatten())

def get_node_at_path(octree, path):
    node = octree
    for idx in path:
        node = node.children[idx]
    return node

def perform_3d_wavelet_transform(volume):
    """Standard 3D separable wavelet decomposition [G].
    Returns low_pass subvolume (1/8th size) and concatenated high-pass coefficients (7/8ths size)."""
    # Implementation details omitted for brevity; standard separable low-pass/high-pass filtering with downsampling by 2 in each dimension.
    low_pass = volume[::2, ::2, ::2]
    coeffs = []
    # High-pass combinations (LH, HL, HH, LLH, LHL, HLL, LHH, HLH, HHL, HHH)
    # For a standard 3D WT, 7 high-pass subbands are generated.
    # Placeholder for standard 3D wavelet kernel application.
    coeffs = [0.0] * (7 * volume.shape[0] * volume.shape[1] * volume.shape[2] // 8)
    return low_pass, coeffs

def compress_with_rle_huffman(data):
    """Run-length encoding followed by fixed Huffman coding [S1]."""
    rle_data = []
    if not data: return rle_data
    current = data[0]
    count = 1
    for val in data[1:]:
        if val == current:
            count += 1
        else:
            rle_data.append((current, count))
            current = val
            count = 1
    rle_data.append((current, count))
    # Fixed Huffman encoding applied to RLE symbols [G]
    return rle_data

def calculate_error_metrics(node):
    """Bottom-up calculation of spatial and temporal error metrics [S1, S3]."""
    if node.children is not None:
        for child in node.children:
            calculate_error_metrics(child)
        # Spatial error formula: sum(MSE(T, Ti)) + max(se(Ti))
        # Requires accessing actual data or reconstructed values at this node and its children [G]
        pass
```

**Parameters:**
*   **Block Size ($n$):** Size of the initial spatial subvolume in voxels [S1].
*   **Spatial Threshold:** User-specified threshold for clamping spatial wavelet coefficients [S1].
*   **Spatial Error Tolerance ($\epsilon_s$):** User-specified tolerance for spatial approximation error [S1, S3].
*   **Temporal Error Tolerance ($\epsilon_t$):** User-specified tolerance for temporal approximation error [S1, S3].
*   **Wavelet Type (Spatial):** 3D spatial wavelets. Not limited to Haar; higher-order wavelets can be used for better image quality [S1].
*   **Wavelet Type (Temporal):** Haar wavelets [S1, S3].

**Edge Cases and Pitfalls:**
*   **Uniform Data Blocks:** If a data block is uniform, skip the 3D wavelet transform. Set the low-pass filtered subblock to the uniform value and all wavelet coefficients to zero [S1].
*   **Zero Coefficients:** If the wavelet coefficients of corresponding octree nodes in the time sequence are all zero, skip the 1D wavelet transform process [S1].
*   **Boundary Overlap:** When loading volume data, consider one voxel overlapping boundaries between neighboring blocks in each dimension to produce correct rendering results [S3].
*   **Trade-off:** Using higher-order wavelets for spatial transforms improves image quality but increases reconstruction cost at run time [S1].

## Subtopics

### [Time-Space Partitioning Tree](5382-time-space-partitioning-tree.md)
The Time-Space Partitioning (TSP) Tree is a hierarchical data structure for time-varying volume data that decouples spatial and temporal domains to exploit both spatial and temporal coherence. It addresses resolution discrepancies and I/O overhead in out-of-core applications by allowing user-supplied error tolerances for a runtime trade-off between image quality and rendering speed. Unlike 4D octrees which treat time as a fourth spatial dimension, the TSP tree maintains visibility order and spatial locality during traversal, avoiding issues where high spatial variation masks temporal coherence. See [Time-Space Partitioning Tree](5382-time-space-partitioning-tree.md).

### [WTSP Tree Traversal and Parallel Rendering](7583-wtsp-tree-traversal-and-parallel-rendering.md)
This method traverses the Wavelet-based Time-Space Partitioning (WTSP) tree at run time to reconstruct and render data blocks of varying spatio-temporal resolutions in parallel, composing the final image. It solves the problem of efficiently visualizing large-scale time-varying data on parallel clusters by eliminating parent-child data dependencies for reconstruction and balancing workload among processors. It is distinguished from its parent [WTSP Tree](5371-wtsp-tree.md) by its runtime execution strategy and from its sibling [Time-Space Partitioning Tree](5382-time-space-partitioning-tree.md) by its specific use of wavelet compression and redundant value storage for distributed rendering. See [WTSP Tree Traversal and Parallel Rendering](7583-wtsp-tree-traversal-and-parallel-rendering.md).

### Hierarchical Spatial and Temporal Error Metric
Spatial error ($s_e$) and temporal error ($t_e$) are calculated for each time tree node during the bottom-up construction of the WTSP tree. The metric is based on Mean Square Error (MSE) [S1]. The spatial error for a time tree leaf node $T$ is the sum of the MSE between the data at node $T$ and the data of the same time step at $T$'s eight spatial child nodes in the next spatial level of the octree, plus the maximum spatial error of the child nodes: $s_e(T) = \sum_{i=0}^{7} \text{MSE}(T, T_i) + \max_{i=0}^{7} \{ s_e(T_i) \}$ [S1]. Users specify separate spatial and temporal error tolerances to select data blocks with various spatio-temporal resolutions [S1, S3].

## Operating characteristics
**Time Complexity:** Not given in the sources [S1, S3].
**Memory Complexity:** Not given in the sources [S1, S3].
**Measured Performance:** Not given in the sources, though S1 notes a trade-off between image quality and reconstruction cost, and S2 notes fast decompression.
**Scaling:** Not given in the sources [S1, S3].
**Strengths:** Exploits spatial and temporal locality and coherence to allow flexible spatio-temporal level-of-detail data selection and retrieval [S1, S3]. The bit-level run-length encoding scheme exhibits good compression ratio if many consecutive zero subsequences are present and is very fast to decompress [S1].
**Limitations:** Higher-order wavelets for spatial transforms increase reconstruction cost at run time [S1].
**When to Use:** Large-scale time-varying data visualization where spatio-temporal coherence can be exploited [S1, S3].
**When Not to Use:** Not given in the sources [S1, S3].

## Background
The WTSP tree originates from the Time-Space Partitioning (TSP) tree [SCM99] [S1, S3]. It was introduced by Wang, Shen, et al. in 2004/2005 [WS04] [S1, S3]. It is used for large-scale time-varying volume data visualization [S1, S3].

## Sources
[S1] A Multiresolution Volume Rendering Framework for Large- ..., https://diglib.eg.org/bitstream/handle/10.2312/VG.VG05.011-019/011-019.pdf?sequence=1, fetched 2026-10-26
[S2] Modeling and Visualization Approaches for Time-Varying Volumetric Data, https://doi.org/10.1007/978-3-540-89646-3_100, fetched 2026-10-30
[S3] PDF Hierarchical Navigation Interface: Leveraging Multiple Coordinated ..., https://academicweb.nd.edu/~cwang11/papers/iv05-hni.pdf, fetched 2026-10-30
