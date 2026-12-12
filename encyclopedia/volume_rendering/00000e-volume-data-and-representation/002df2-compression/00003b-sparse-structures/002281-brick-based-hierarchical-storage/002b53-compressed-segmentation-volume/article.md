# Compressed Segmentation Volume

Also called: Brick-based Iterative Refinement, CSVD, CSVE, CSVol, Fast Compressed Segmentation Volumes, Iterative Refinement Compression for Segmentation Volumes

## Overview
Compressed Segmentation Volume (CSV) is a lossless compression technique for voxel-based segmentation volumes that encodes individual bricks using a multi-resolution label pyramid and entropy-coded operation sequences [S1]. It solves the problem of high storage and memory bandwidth requirements for large-scale segmentation data by exploiting local label homogeneity through parent, neighbor, and palette references [S1]. Unlike sibling methods like [Brick Maps](2163-brick-maps.md) or [ExaBricks Hierarchy](2182-exabricks-hierarchy.md) which focus on spatial indexing or general data compression, CSV specifically targets the structural redundancy of label boundaries using an iterative refinement scheme with rANS entropy coding, enabling fast GPU-based rendering with adaptive level-of-detail [S1][S2, unofficial].

## How it works
**Inputs:** A segmentation volume (array of `uint32_t` labels), brick dimension $b$ (power of two, typically 16, 32, or 64), and target level-of-detail $t$ [S1][S2, unofficial].
**Outputs:** A compressed encoding array `m_encoding` (vector of `uint32_t`), a brick start index array `m_brick_starts`, and a palette of unique labels per brick [S2, unofficial].

**Data Structures:**
*   `MultiGridNode`: Struct with `uint32_t label` and `bool constant_subregion` [S2, unofficial].
*   `CompressedSegmentationVolume`: Class storing `m_encoding`, `m_brick_starts`, `m_volume_dim` (`glm::uvec3`), `m_brick_size` (`uint32_t`), `m_use_rANS` (`bool`), and `m_use_detail_freq` (`bool`) [S2, unofficial].
*   `ReadState`: Struct with `uint32_t idxE` (read offset), `uint32_t rans_state` (decoder state), and `bool in_detail_lod` (flag for finest LoD) [S2, unofficial].

**Algorithm Steps:**

1.  **Multi-Grid Construction (Per Brick):**
    *   Resize output vector to $\lfloor b^3 \times 8/7 \rfloor$ [S2, unofficial].
    *   Fill finest level $L_0$ with volume data. Voxels outside the volume boundary are set to label `0xFFFFFFFF` [S2, unofficial].
    *   Set `constant_subregion = false` for all $L_0$ nodes [S2, unofficial].
    *   **Coarsening:** Iterate level $l$ from $b/2$ down to 1. For each node, gather 8 children from level $l-1$. Skip children with label `0xFFFFFFFF`. Find the most frequent label among valid children. If all valid children have the same label and are constant, flag the current node as `constant_subregion = true` [S2, unofficial].
    *   *Tie-breaking:* If multiple labels have the same maximum frequency, choose the one occurring first in the child array [S1].

2.  **Encoding (Per Brick):**
    *   Initialize palette with the root node's label (index $i_p = 0$) [S1].
    *   Iterate levels $l$ from $N$ (coarsest) down to 1.
    *   For each node $i$ at level $l$ (spacing $2^l$) in Morton Z-curve order:
        *   If `pyramid[i].constantChildren` is true, skip [S1].
        *   Set `parent = pyramid[i].label` [S1].
        *   Iterate child nodes $j$ (spacing $2^{l-1}$) in Z-order:
            *   Get label $L = \text{pyramid}[j].\text{label}$ and stop bit $stop = \text{pyramid}[j].\text{constantChildren}$ [S1].
            *   Determine operation `op` using `bestOperation(parent, pyramid, palette, L)` [S1].
            *   **Operation Selection Order:** The function checks operations in this fixed order to skew frequencies for entropy coding:
                1.  **Parent Reuse ($R_p$):** Assign `parent` label [S1].
                2.  **Neighbor Reuse ($R_x, R_y, R_z$):** Reference adjacent node along axis. If referenced node has later Z-index (not decoded), reinterpret as reference to neighbor's parent [S1]. Neighbor nodes in other bricks are not referenced [S1].
                3.  **Palette Back Reference $P^*0$:** Assign `palette[i_p]` [S1].
                4.  **Palette Back Reference $P^*\delta$:** Assign `palette[i_p - \delta - 1]`. Output $\delta$ as 4-bit value ($\delta \in [0,15]$) [S1].
                5.  **Palette Advance ($P_a$):** Increment $i_p$, read new label from palette, assign to node. Push $L$ to palette [S1].
            *   Output tuple `(op, stop)` [S1]. If `op` is $P^*\delta$, output $\delta$ immediately after [S1].

3.  **Entropy Coding (Global):**
    *   Compute two global frequency tables per dataset via a prepass over a subset of bricks (e.g., every 512th or 4096th brick) [S1].
    *   Table 1: Interior nodes (levels $L_N \dots L_1$) [S1].
    *   Table 2: Leaf nodes (level $L_0$, where stop bits are always 0) [S1].
    *   Normalize frequencies: Set any zero frequency to 1 to prevent rANS undefined behavior [S2, unofficial].
    *   Compress operation stream using rANS (Range Asymmetric Numeral Systems) [S1].

4.  **Decoding (Per Brick, Target LOD $t$):**
    *   Initialize palette read index $i_p = 0$. Initialize output array `out[0...2^{3(N-t)}]` to empty [S1].
    *   Set `out[0] = palette[i_p]` [S1].
    *   Iterate levels $l$ from $N$ down to $t+1$:
        *   Iterate all already decoded nodes at level $l$ (spacing $2^{l-t}$) in Morton Z-curve order [S1].
        *   If `out[lastChildOf(i)]` is not empty (constant area), continue [S1].
        *   Set `parent = out[i]` [S1].
        *   Iterate child nodes at level $l$ (spacing $2^{l-t-1}$) in Z-order:
            *   Get child index $j$ [S1].
            *   Read next operation and stop bit `(op, stop)` [S1].
            *   Apply operation:
                *   $R_p$: `out[j] = parent`
                *   $R_{x,y,z}$: `out[j] = neighbor value`
                *   $P_a$: `out[j] = palette[++i_p]`
                *   $P^*0$: `out[j] = palette[i_p]`
                *   $P^*\delta$: `out[j] = palette[i_p - \delta]`
            *   If `stop` is true, fill $j$'s entire sub-block of $2^{3(l-t-1)}$ labels in `out` with `out[j]` [S1].
    *   *Note:* Decoding is performed in-place. Coarser LODs are overwritten until target LOD $t$ is reached [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class MultiGridNode:
    label: int
    constant_subregion: bool

def compress_brick(brick_voxels, brick_dim):
    N = int(math.log2(brick_dim))
    pyramid = []
    # L0
    level_0 = [MultiGridNode(label=v, constant_subregion=False) for v in brick_voxels]
    pyramid.append(level_0)
    
    # Coarsen
    for l in range(1, N + 1):
        prev_level = pyramid[l-1]
        curr_level = []
        for i in range(len(prev_level) // 8):
            children = prev_level[i*8 : i*8+8]
            valid_children = [c for c in children if c.label != 0xFFFFFFFF]
            if not valid_children:
                curr_level.append(MultiGridNode(label=0, constant_subregion=True))
                continue
            freq = {}
            for c in valid_children:
                freq[c.label] = freq.get(c.label, 0) + 1
            max_freq = max(freq.values())
            most_freq_label = None
            for c in valid_children:
                if freq[c.label] == max_freq:
                    most_freq_label = c.label
                    break
            all_same = all(c.label == most_freq_label for c in valid_children)
            all_constant = all(c.constant_subregion for c in valid_children)
            curr_level.append(MultiGridNode(label=most_freq_label, constant_subregion=all_same and all_constant))
        pyramid.append(curr_level)

    palette = [pyramid[N][0].label]
    ip = 0
    operations = []
    
    for l in range(N, 0, -1):
        level_nodes = pyramid[l]
        for i, node in enumerate(level_nodes):
            if node.constant_subregion:
                continue
            parent_label = node.label
            for k in range(8):
                child_idx = i * 8 + k
                child_node = pyramid[l-1][child_idx]
                L = child_node.label
                stop = child_node.constant_subregion
                
                op = best_operation(parent_label, child_idx, l-1, palette, L)
                
                if op == 'Pa':
                    palette.append(L)
                    ip += 1
                    operations.append(('Pa', stop))
                elif op == 'P*_delta':
                    delta = 0
                    for d in range(16):
                        if ip - d - 1 >= 0 and palette[ip - d - 1] == L:
                            delta = d
                            break
                    operations.append(('P*_delta', stop, delta))
                elif op == 'P*_0':
                    operations.append(('P*_0', stop))
                elif op in ['Rx', 'Ry', 'Rz']:
                    operations.append((op, stop))
                elif op == 'Rp':
                    operations.append(('Rp', stop))
    return operations, palette

def best_operation(parent, child_idx, level, palette, L):
    if L == parent:
        return 'Rp'
    # Neighbor Reuse: In Morton Z-curve order, find adjacent node along x, y, or z.
    # If neighbor is not yet decoded (later Z-index), it falls back to parent reference (handled by Rp check).
    # Implementation detail: uses Morton index arithmetic to locate neighbor. [G]
    # For pseudocode completeness, we skip Morton neighbor math and assume a helper returns neighbor op or None.
    # neighbor_op = lookup_neighbor_morton(child_idx, level)
    # if neighbor_op: return neighbor_op
    
    if L == palette[ip]:
        return 'P*_0'
    for delta in range(16):
        if ip - delta - 1 >= 0 and palette[ip - delta - 1] == L:
            return 'P*_delta'
    return 'Pa'

def decompress_brick(operations, palette, target_lod_t, brick_dim):
    N = int(math.log2(brick_dim))
    out = [None] * (brick_dim ** 3)
    ip = 0
    out[0] = palette[ip]
    
    op_idx = 0
    for l in range(N, target_lod_t, -1):
        num_nodes = (brick_dim // (2**l)) ** 3
        for i in range(num_nodes):
            child_base = i * 8
            if out[child_base + 7] is not None:
                continue
            
            parent = out[i]
            for k in range(8):
                j = child_base + k
                op, stop, *args = operations[op_idx]
                op_idx += 1
                
                if op == 'Rp':
                    out[j] = parent
                elif op in ['Rx', 'Ry', 'Rz']:
                    # Neighbor lookup uses Morton order to find adjacent node value.
                    # If neighbor not decoded, reinterpret as parent reference. [G]
                    out[j] = get_neighbor_value(j, op[1])
                elif op == 'Pa':
                    ip += 1
                    out[j] = palette[ip]
                elif op == 'P*_0':
                    out[j] = palette[ip]
                elif op == 'P*_delta':
                    delta = args[0]
                    out[j] = palette[ip - delta]
                
                if stop:
                    sub_size = (brick_dim // (2**(l-1))) ** 3
                    for m in range(j, min(j + sub_size, len(out))):
                        out[m] = out[j]
    return out
```

## Subtopics

### [Segmented Dataset Quantization](5376-segmented-dataset-quantization.md)
A technique that restricts small spatial blocks to one or two distinct label values, encoding the block type and splitting plane. Chosen when extreme sparsity or binary segmentation is present, differing from CSV's general iterative refinement.

### [Multi-resolution Brick Encoding](5775-multi-resolution-brick-encoding.md)
A lossless technique building a per-brick resolution pyramid and label palette, forming the foundational representation for CSV. Chosen as the base structural component before entropy coding.

### [Random Access CSGV](10177-random-access-csgv.md)
A lossless method providing true per-voxel random access using Huffman-shaped wavelet trees, solving CSV's serial decoding latency. Chosen when random access to individual voxels is required without brick-level caching.

## Operating characteristics
**Time and Memory Complexity:**
*   Compression/Decompression is brick-wise, allowing out-of-core processing for datasets exceeding RAM [S1].
*   Temporary memory overhead for pyramid generation is ~14% of the brick size [S1].
*   Parallelization is naive: $T$ threads compress $T$ bricks in parallel, followed by synchronization [S1]. This leads to suboptimal utilization for larger bricks ($b=64$) due to divergent processing times [S1].

**Measured Performance:**
*   **Throughput:** Up to gigabytes per second for both compression and decompression [S1]. Brick size $b=32$ achieves highest throughput despite lower CPU core utilization [S1]. rANS coding impacts throughput by only ~2.5% [S1].
*   **Compression Ratio (CR):** Achieves 1% to 3% of original data size [S1].
    *   CELLS (1M labels, $1000^3$): CSV ($b=64$, rANS) = 2.805% [S1].
    *   FIBER (32K labels, $1579 \times 1092 \times 1651$): CSV ($b=64$, rANS) = 0.899% [S1].
    *   CORTEX (15M labels, $6144 \times 9216 \times 4096$): CSV ($b=64$, rANS) = 1.590% (on $1024^3$ subvolume) [S1].
*   **Worst-case CR ($b=64$):** CELLS 3.794%, FIBER 2.360%, CORTEX 4.436% [S1].

**Strengths and Limitations:**
*   **Strengths:** High compression rates for segmentation volumes; fast GPU-based rendering with LOD; global frequency tables enable efficient parallel (de)compression [S1].
*   **Limitations:** Neighbor references cannot cross brick borders, reducing efficiency for large homogeneous regions spanning bricks [S1]. Naive parallelization limits scalability for large bricks [S1]. Duplicate labels can occur in palettes if a label cannot be referenced via $P^*\delta$ [S1].

**When to Use:**
*   Use for large-scale segmentation volumes requiring interactive LOD rendering and high compression ratios [S1].
*   Requires serial decoding of entire bricks to access individual voxels, making it less suitable for random per-voxel access without caching [S1].

## Background
Originated in the paper "Fast Compressed Segmentation Volumes for Scientific Visualization" (2023) [S1]. It addresses the challenges of storing and visualizing voxel-based segmentation volumes in fields like connectomics and computational biology [S1]. The method builds on the principles of [Brick-based Hierarchical Storage](2793-brick-based-hierarchical-storage.md) by partitioning volumes into cubic bricks and using a multi-resolution hierarchy [G]. It distinguishes itself from general compression methods (like HDF5 or PNG) by using operation-based iterative refinement tailored for label homogeneity [S1].

## Sources
[S1] Fast Compressed Segmentation Volumes for Scientific Visualization., https://doi.org/10.1109/tvcg.2023.3326573, fetched 2026-10-26
[S2] max-pio/compressed-segmentation-volumes, https://github.com/max-pio/compressed-segmentation-volumes, fetched 2026-10-26 (unofficial)
[S3] (PDF) Lossless Compression of Volume Data - ResearchGate, https://www.researchgate.net/publication/221252510_Lossless_Compression_of_Volume_Data, fetched 2026-11-03 (unofficial)
