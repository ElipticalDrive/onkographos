# Compaction of Update Information

Also called: GigaVoxels Selection and Compaction, HistoPyramid reduction, Node list compaction, Selection mask generation

## Overview
Compaction of Update Information is a GPU-based technique to reduce the set of node references sent to the CPU by exploiting coherence between neighboring rays, avoiding expensive sorting and stream reduction [S1][S2, unofficial]. It reduces the bandwidth of node information sent to the CPU by removing duplicate node references using spatial coherence and HistoPyramids [S2, unofficial]. Unlike naive sorting approaches which are computationally expensive and process elements that will ultimately be deleted, this method leverages the fact that neighboring rays traverse similar nodes at similar times [S1]. It is primarily used in ray-guided streaming systems like GigaVoxels to manage the feedback loop where the GPU requests missing data from the CPU [S2, unofficial].

## How it works
The method operates in two main phases: Selection Mask Generation and Reduction/Recovery [S1][S2, unofficial]. It assumes a rendering context where multiple rays traverse a sparse voxel structure (such as an octree or brick map) and collect node indices that need to be retained or subdivided by the CPU [S1].

### Inputs and Outputs
*   **Input:** A set of node-list textures, one for each render target (excluding the color buffer). Each texture stores a list of node indices encountered by the rays assigned to that target [S2, unofficial].
*   **Output:** A single compacted RGBA32 texture containing the unique node indices and their associated ray positions, ready for CPU readback [S1][S2, unofficial].

### Data Structures and Layout
1.  **Node-List Textures:**
    *   Multiple render targets are used (e.g., 7 textures in [S2, unofficial]).
    *   Each texture provides room for four encountered nodes (one per channel: R, G, B, A) [S2, unofficial].
    *   Each node entry is packed into a 32-bit word:
        *   Bits 0–29: Node index (30 bits) [S2, unofficial].
        *   Bit 30: Subdivision tag (1 bit) indicating if the node is terminal or needs subdivision [S2, unofficial].
        *   Bit 31: Unused or reserved [S2, unofficial].
    *   In [S1], lists may contain up to 12 entries per pixel, but the final compacted output is limited to 4 nodes per RGBA32 pixel.

2.  **Selection Mask:**
    *   A texture where each pixel contains a bitmask [S1][S2, unofficial].
    *   The $i$-th bit indicates whether the $i$-th element in the underlying node-list texture should be kept [S1][S2, unofficial].

3.  **Compacted Texture:**
    *   A single RGBA32 texture [S1][S2, unofficial].
    *   Each pixel stores:
        *   Ray pixel position (encoded in the remaining 20 bits of the 32-bit word, assuming 12 node entries per list in the intermediate stage) [S1].
        *   Up to 4 unique node indices (one per channel) [S1][S2, unofficial].

### Algorithm Steps

1.  **Render and Collect:**
    *   During ray traversal, if a required node is missing or terminal, its index is added to the node-list texture corresponding to the current ray's render target [S2, unofficial].
    *   The first render target is reserved for output color; remaining buffers store node information [S2, unofficial].

2.  **Selection Mask Generation (Local Comparison):**
    *   Compare lists following a 2D pattern where entries are only compared on a local scope [S1][S2, unofficial].
    *   For each pixel, compare the center list against surrounding lists (e.g., neighbors in the 2D grid of rays) [S1][S2, unofficial].
    *   An entry in the center list is kept only if it does not appear in the surrounding lists [S1][S2, unofficial].
    *   **Optimization:** To avoid costly full-list comparisons, test the $i$-th list element only against the $(i-1)$-th, $i$-th, and $(i+1)$-th elements of neighboring lists [S1][S2, unofficial].
    *   This approximation is conservative and may induce "false positives" (keeping a node that could have been removed), but it is efficient [S1][S2, unofficial].
    *   Output: A selection mask where the $i$-th bit is 1 if the $i$-th element is kept, 0 otherwise [S1][S2, unofficial].

3.  **Reduction via HistoPyramids:**
    *   Use HistoPyramids [ZTTS06] to reduce the selection mask [S1][S2, unofficial].
    *   HistoPyramids are a special case of prefix-sum scan and binary search, optimized for 2D locality and GPU texture processing units [S1][S2, unofficial].
    *   This step effectively counts the number of kept elements and identifies their positions in the original lists [S1][S2, unofficial].

4.  **Recovery and Packing:**
    *   Recover the actual node indices corresponding to the kept bits [S1][S2, unofficial].
    *   Encode the original ray pixel position in the unused bits of the 32-bit word to allow index recovery on the CPU side [S1].
    *   Pack the recovered indices into the final compacted RGBA32 texture [S1][S2, unofficial].
    *   If the bitmask exceeds the limit of four nodes per RGBA32 pixel, the requests are automatically postponed to the next frame [S1][S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compact_update_information(node_list_textures, H, W):
    """
    Compacts node lists from multiple render targets into a single texture.
    node_list_textures: list of textures, each H x W, storing 4 node entries per pixel.
    H, W: height and width of the textures.
    """
    selection_mask = [[0] * W for _ in range(H)]
    
    # Step 1: Generate Selection Mask
    for y in range(H):
        for x in range(W):
            center_list = node_list_textures[0][y][x]
            mask = 0
            for i in range(len(center_list)):
                node_idx = center_list[i]
                if node_idx is None:
                    continue
                is_unique = True
                neighbors = []
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < W and 0 <= ny < H:
                        neighbors.append(node_list_textures[0][ny][nx])
                for neighbor_list in neighbors:
                    for j in range(max(0, i - 1), min(len(neighbor_list), i + 2)):
                        if neighbor_list[j] == node_idx:
                            is_unique = False
                            break
                    if not is_unique:
                        break
                if is_unique:
                    mask |= (1 << i)
            selection_mask[y][x] = mask

    # Step 2: Reduce using HistoPyramids
    # HistoPyramids perform a prefix-sum scan on the selection mask to determine final positions [G].
    # This is a standard GPU scan operation optimized for 2D locality.
    # reduced_positions = prefix_sum_scan(selection_mask)

    # Step 3: Recover and Pack
    compacted_texture = [[0] * W for _ in range(H)]
    for y in range(H):
        for x in range(W):
            center_list = node_list_textures[0][y][x]
            mask = selection_mask[y][x]
            packed_nodes = []
            for i in range(len(center_list)):
                if (mask >> i) & 1:
                    packed_nodes.append(center_list[i])
            
            r_node = packed_nodes[0] if len(packed_nodes) > 0 else 0
            g_node = packed_nodes[1] if len(packed_nodes) > 1 else 0
            b_node = packed_nodes[2] if len(packed_nodes) > 2 else 0
            a_node = packed_nodes[3] if len(packed_nodes) > 3 else 0
            
            # Encode ray position in remaining 20 bits (assuming 12 entries, 32-bit word)
            ray_pos_encoded = (x & 0x3FF) | ((y & 0x3FF) << 10)
            
            final_value = (r_node & 0xFF) | ((g_node & 0xFF) << 8) | ((b_node & 0xFF) << 16) | ((a_node & 0xFF) << 24)
            final_value |= (ray_pos_encoded << 28)
            
            compacted_texture[y][x] = final_value
            
    return compacted_texture
```

### Parameters
*   **N, M:** Parameters for the data structure in specific examples [S1].
    *   Example 1 (Trabecular bone): $N=2, M=16$ [S1].
    *   Example 2 (Sierpinski): $N=3$ [S1].
    *   Example 4 (Cumulus cloud): $N=2, M=32$ [S1].
*   **Node List Textures:** 7 textures allow for a $7 \times 4 = 28$-node output per ray [S2, unofficial].
*   **Bit Allocation:** 30 bits for node index, 1 bit for subdivision tag [S2, unofficial].

### Edge Cases and Pitfalls
*   **Loss of Pixel Position:** During the rearrangement process, the original pixel position is lost [S1]. This is handled by encoding the pixel position in the remaining 20 bits of the 32-bit word (assuming 12 node entries per list) [S1].
*   **Overflow:** If the bitmask exceeds the limit of four nodes per RGBA32 pixel, requests are automatically postponed to the next frame [S1][S2, unofficial].
*   **False Positives:** The local comparison approximation may keep nodes that are actually duplicates, leading to slightly larger compacted textures than theoretically possible, but this is conservative and safe [S1][S2, unofficial].

## Subtopics

### Histogram Packing
A compression technique applied to images with sparse histograms of intensity levels to improve compression ratios [S3]. It is a preprocessing technique applied to volumetric medical images to modify the data histogram, specifically to address sparse histogram issues that cause bitrate deterioration in entropy estimation heuristics [S3]. It is compliant with JP3D via the Non-Linear Transformation (NLT) defined in JPEG 2000 Annex K, allowing the original histogram to be restored in the decoder pipeline [S3]. Sparse histograms in MRI images make standard entropy estimation ineffective without HP [S3]. HP alone yields an average bitrate improvement of 5.34% across the test set [S3]. For sparse histogram images (MRI1, MRI3), it improves compression ratio by over 20% [S3]. HP alone improves the compression ratio of sparse histogram images by almost 29% on average [S3].

### Node Usage Tracking via Bit Packing
A GPU-side tracking mechanism that packs node IDs into a compact uvec4 array for CPU-GPU synchronization, using bit-shifting to store 3D coordinates and a boolean flag [S4, unofficial]. It increments `nodeUsage` by 1u to avoid 0,0,0 ambiguity with the root node, then packs x,y,z into a single uint via bit shifts: `x<<20 | y<<10 | z` [S4, unofficial]. It stores bits in `NodeUsageList`, incrementing `curComponentIndex` [S4, unofficial]. If `curComponentIndex` reaches `k_NumComponentsPerList` (4), it resets to 0 and increments `curListIndex` [S4, unofficial]. If `curListIndex` reaches `k_NumNodeLists` (3), it wraps to 0 [S4, unofficial]. `k_MaxNodesPerPixel` is 12 (3 lists × 4 components) [S4, unofficial]. `NodeUsageList` is a flat array of 3 uvec4s (12 components total) [S4, unofficial]. Each component holds 30 bits: bits 0-9 for x, 10-19 for y, 20-29 for z [S4, unofficial]. The w component is unused in packing but stored in `nodeUsage` [S4, unofficial]. The w component is explicitly excluded from packing due to corruption issues when OR-ing with bit 30, requiring CPU-side subtraction of 1u to recover original IDs [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** The local comparison step is $O(1)$ per node entry due to the $(i-1, i, i+1)$ optimization, making it significantly faster than global sorting [S1][S2, unofficial]. HistoPyramid reduction is highly optimized for GPU texture units [S1][S2, unofficial].
*   **Memory Complexity:** The compacted texture is fixed size (RGBA32), storing up to 4 nodes per pixel [S1][S2, unofficial].
*   **Measured Performance:**
    *   **Trabecular Bone:** 20-40 Hz with smooth mipmapping; 60 fps without [S1]. Hardware: Core2 E6600, NVIDIA 8800 GTS 512. Resolution: 512x512. Volume: 1024^3 scanned, simulated 8192^3 [S1].
    *   **Sierpinski:** Performance often reaches 90 Hz, usually stays around 60. Max virtual resolution 8.4M^3 limited by float precision to 2^19 zoom [S1].
    *   **Hypertextures:** ~20 FPS for 1024^3 volume due to complex GPU computations (20 octaves Perlin noise, shading) [S1].
    *   **Comparison:** Approximately a 50% speedup compared to [GMAG08] for the trabecular bone example [S1].
*   **Strengths:** Avoids expensive sorting; exploits spatial coherence; reduces CPU parsing costs; lazy evaluation scheme simplifies tree management [S1][S2, unofficial].
*   **Limitations:** Approximate comparison may lead to false positives; limited by RGBA32 texture size (4 nodes per pixel); requires GPU support for HistoPyramids/MRTs [S1][S2, unofficial].
*   **When to Use:** Ray-guided streaming systems with high spatial coherence between rays (e.g., GigaVoxels) [S1][S2, unofficial].
*   **When Not to Use:** Scenes with low spatial coherence or where exact minimal set of nodes is critical and false positives are unacceptable [S1][S2, unofficial].

## Background
The method was introduced in the GigaVoxels paper [S1] and further detailed in the Ray-Guided Streaming paper [S2, unofficial]. It was developed to address the bottleneck of transferring node update information from the GPU to the CPU in real-time voxel rendering systems [S2, unofficial]. The use of HistoPyramids for reduction was adapted from [ZTTS06] [S1][S2, unofficial]. The technique is a key component of the GigaVoxels architecture, enabling interactive rendering of massive voxel datasets [S1][S2, unofficial].

## Sources
[S1] GigaVoxels, https://doi.org/10.1145/1507149.1507152, fetched 2026-10-24
[S2] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
[S3] Employing New Hybrid Adaptive Wavelet-Based Transform and Histogram Packing to Improve JP3D Compression of Volumetric Medical Images, https://doi.org/10.3390/e22121385, fetched 2026-10-26
[S4] apecoraro/VoxVizThesis, https://github.com/apecoraro/VoxVizThesis, fetched 2026-10-27 (unofficial)
