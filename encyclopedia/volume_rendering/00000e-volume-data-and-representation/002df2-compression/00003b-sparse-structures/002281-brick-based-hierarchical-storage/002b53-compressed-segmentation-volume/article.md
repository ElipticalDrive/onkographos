# Compressed Segmentation Volume

Also called: Brick-based Iterative Refinement, CSVD, CSVE, CSVol, Fast Compressed Segmentation Volumes, Iterative Refinement Compression for Segmentation Volumes

## Overview
Compressed Segmentation Volume (CSV) is a lossless compression technique for voxel-based segmentation volumes that encodes individual bricks using a multi-resolution label pyramid and entropy-coded operation sequences [S1]. It solves the problem of high storage and memory bandwidth requirements for large-scale segmentation data by exploiting local label homogeneity through parent, neighbor, and palette references [S1]. Unlike sibling methods like [Brick Maps](2163-brick-maps.md) or [ExaBricks Hierarchy](2182-exabricks-hierarchy.md) which focus on general sparse data structures, CSV is specialized for `uint32_t` label volumes, achieving compression ratios of 1–3% of the original size while supporting GPU-based on-the-fly decompression and adaptive level-of-detail (LOD) rendering [S1].

## How it works
**Inputs and Outputs:**
- Input: A segmentation volume (array of `uint32_t` labels) and a brick size $b$ (power of two, typically 16, 32, or 64) [S1][S2, unofficial].
- Output: A compressed encoding array `m_encoding` (sequence of `uint32_t`), a brick start index array `m_brick_starts`, and per-brick palettes of labels [S1][S2, unofficial].

**Data Structures:**
- `MultiGridNode`: Contains `uint32_t label` and `bool constant_subregion` [S2, unofficial].
- `CompressedSegmentationVolume` class stores:
  - `m_encoding`: `std::vector<uint32_t>` containing compressed entries for all LODs of all bricks [S2, unofficial].
  - `m_brick_starts`: `std::vector<uint32_t>` storing the start index of each brick in `m_encoding` [S2, unofficial].
  - `m_volume_dim`: `glm::uvec3` volume dimensions [S2, unofficial].
  - `m_brick_size`: `uint32_t` side length of a brick [S2, unofficial].
  - `m_use_rANS`: Boolean flag for rANS encoding [S2, unofficial].
  - `m_use_detail_freq`: Boolean flag for separate frequency table for finest LOD [S2, unofficial].
- `ReadState`: Contains `uint32_t idxE` (read offset), `uint32_t rans_state` (rANS decoder state), and `bool in_detail_lod` (finest LOD flag) [S2, unofficial].
- Neighbor array: `static constexpr const glm::ivec3 neighbor[][3]` with 8 outer indices, each containing 3 inner vectors representing neighbor directions in $[-1, 1]^3$ [S2, unofficial].

**Multi-Resolution Pyramid Construction:**
For each brick, a resolution pyramid is built explicitly [S1]. Level $L_l$ stores $(b/2^l)^3$ labels. Each voxel in $L_l$ overlaps $2^3$ voxels in $L_{l-1}$ [S1]. The label of a voxel in $L_l$ is the most frequent label among its 8 children in $L_{l-1}$ [S1]. If there is an ambiguity, the label occurring first in the child array is chosen [S1]. Nodes outside the volume boundary are flagged with label `0xFFFFFFFF` and skipped during frequency calculation [S2, unofficial]. The pyramid requires approximately 14% additional temporary memory per brick [S1]. A node is marked `constant_subregion = true` if all its valid children have the same label and are constant [S2, unofficial]. The number of LOD levels per brick is $\text{log}_2(\text{brick\_size}) + 1$ [S2, unofficial].

**Encoding Operations:**
The encoding assigns labels to nodes in a Morton Z-curve order, starting from the coarsest level $L_N$ down to $L_0$ [S1]. For each node, an operation is selected from the following fixed priority order to minimize entropy coding overhead [S1]:
1. **Parent Reuse ($R_p$):** Assign the label of the coarser parent node. The parent's label is known due to processing order. The parent's label is chosen as the most frequent label among its children [S1].
2. **Neighbor Reuse ($R_x, R_y, R_z$):** Reference a node adjacent to the current node along axis $x, y,$ or $z$. The direction points outside the current $2^3$ block of sibling nodes. If the referenced node has a later Z-index (not yet decoded), it is reinterpreted as a reference to the neighbor's parent (whose label is known). Neighbor nodes in other bricks are not referenced [S1].
3. **Palette Back Reference $P^*0$:** Index the last used palette entry $i_p$ and assign it to the current node [S1].
4. **Palette Back Reference $P^*\delta$:** Reference the palette entry at index $i_p - \delta - 1$, where $\delta \in [0, 15]$ is stored as a 4-bit value [S1].
5. **Palette Advance ($P_a$):** Increase palette index $i_p$, read the label at the new index from the palette, and assign it to the current node [S1].

Each operation is accompanied by a **stop bit**. If the stop bit is set, the entire sub-block of $2^{3(l-t-1)}$ labels for the current node's descendants is filled with the assigned label, and no further operations are stored for that subtree [S1].

**Entropy Coding:**
The sequence of operations (each occupying at least 4 bits: 7 operations + stop bit; $P^*\delta$ requires an additional 4-bit $\delta$) is compressed using range Asymmetric Numeral Systems (rANS) [S1]. Two global frequency tables are computed per dataset during a prepass over a subset of bricks (e.g., every 512th or 4096th brick): one for interior nodes (levels $L_N \dots L_1$) and one for leaf nodes (level $L_0$, where stop bits are always 0) [S1]. Zero frequencies are normalized to 1 to prevent undefined rANS behavior [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def encode_brick(brick_voxels, brick_size):
    N = int(math.log2(brick_size))
    # 1. Build Multi-Resolution Pyramid (L0 finest -> LN coarsest)
    pyramid = []
    current_level = [(v, False) for v in brick_voxels]
    pyramid.append(current_level)
    
    for l in range(1, N + 1):
        next_level = []
        for i in range(len(current_level) // 8):
            children = current_level[i*8 : i*8+8]
            valid_children = [c for c in children if c[0] != 0xFFFFFFFF]
            if not valid_children:
                next_level.append((0xFFFFFFFF, True))
            else:
                freq = {}
                for label, _ in valid_children:
                    freq[label] = freq.get(label, 0) + 1
                # Break ties by first occurrence in the original child array [S1]
                most_freq_label = max(valid_children, key=lambda x: (freq[x[0]], -valid_children.index(x)))
                is_constant = all(c[0] == most_freq_label[0] for c in valid_children)
                next_level.append((most_freq_label[0], is_constant))
        pyramid.append(next_level)
        current_level = next_level

    # 2. Initialize Palette and Output
    palette = [pyramid[N][0][0]]
    ip = 0
    operations = []

    # 3. Encode Levels from Coarsest (LN) to Finest (L1)
    for l in range(N, 0, -1):
        level_nodes = pyramid[l]
        child_level = pyramid[l-1]
        for i in range(len(level_nodes)):
            if level_nodes[i][1]:  # constant_subregion is true
                continue
            parent_label = level_nodes[i][0]
            
            for j in range(8):
                child_label, child_constant = child_level[i*8 + j]
                op = best_operation(parent_label, child_label, palette, ip)
                
                delta = 0
                if op == 'Pa':
                    palette.append(child_label)
                    ip += 1
                elif op == 'P*delta':
                    # P*δ references palette[ip - δ - 1] [S1]
                    delta = ip - 1 - get_delta_index(child_label, palette, ip)
                
                operations.append((op, child_constant, delta if op == 'P*delta' else None))
                
    return palette, operations

def best_operation(parent_label, child_label, palette, ip):
    # Fixed priority order: Rp, Rx, Ry, Rz, P*0, P*delta, Pa [S1]
    if child_label == parent_label:
        return 'Rp'
    # Neighbor lookup uses Morton Z-curve order. 
    # If neighbor index > current index (not yet decoded), fallback to parent label [S1].
    # Omitted for brevity; follows standard Morton neighbor lookup [S2, unofficial].
    if child_label == palette[ip]:
        return 'P*0'
    for delta in range(1, 16):
        idx = ip - delta - 1  # Matches P*δ formula [S1]
        if idx >= 0 and palette[idx] == child_label:
            return 'P*delta'
    return 'Pa'

def get_delta_index(target_label, palette, ip):
    for delta in range(1, 16):
        if palette[ip - delta - 1] == target_label:
            return delta
    return 0

def decode_brick(operations, palette, brick_size, target_lod):
    N = int(math.log2(brick_size))
    t = target_lod
    out_size = (brick_size >> t) ** 3
    out = [None] * out_size
    ip = 0
    out[0] = palette[0]
    
    op_iter = iter(operations)
    
    for l in range(N, t, -1):
        spacing = 1 << (l - t)
        num_nodes = (brick_size >> l) ** 3
        for i in range(num_nodes):
            idx = i * spacing
            # Optimization: skip if all children already decoded [S2, unofficial]
            if out[idx + 7 * spacing] is not None:
                continue
            parent = out[idx]
            child_spacing = 1 << (l - 1 - t)
            
            for j in range(8):
                child_idx = idx + j * child_spacing
                op, stop, delta = next(op_iter)
                
                if op == 'Rp':
                    out[child_idx] = parent
                elif op == 'Pa':
                    ip += 1
                    out[child_idx] = palette[ip]
                elif op == 'P*0':
                    out[child_idx] = palette[ip]
                elif op == 'P*delta':
                    out[child_idx] = palette[ip - delta - 1]  # Matches P*δ formula [S1]
                elif op.startswith('R'):
                    # Neighbor lookup uses Morton Z-curve order. 
                    # If neighbor index > current index (not yet decoded), fallback to parent label [S1].
                    out[child_idx] = parent  # Simplified fallback for self-contained example
                    
                if stop:
                    fill_subblock(child_idx, l - t - 1, out[child_idx], out)
    return out

def fill_subblock(start_idx, depth, value, out):
    count = 1 << (3 * depth)
    for k in range(count):
        out[start_idx + k] = value
```

**Parameters:**
- `brick_size` ($b$): Power of two, typically 16, 32, or 64. Larger bricks yield better compression but less optimal CPU parallelization [S1]. Default example value: 32 [S2, unofficial].
- `use_rANS`: Boolean, default `true`. Enables rANS entropy coding [S2, unofficial].
- `use_detail_freq`: Boolean, default `true`. Uses separate frequency table for finest LOD [S2, unofficial].
- `frequency_pass_subsampling`: Integer, default 8u. Reduces runtime for frequency table computation by processing only every $n^3$-th block [S2, unofficial].
- `NUM_THREADS`: Integer, default 8. Defines CPU threads for OpenMP parallelization [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Neighbor Reuse Ambiguity:** If a neighbor reference points to a node with a later Z-index (not yet decoded), it is reinterpreted as a reference to the neighbor's parent [S1].
- **Zero Frequency:** If subsampling misses certain operations, frequencies are clamped to 1 to prevent rANS division by zero [S2, unofficial].
- **Volume Boundary:** Voxels outside the volume are flagged `0xFFFFFFFF` and skipped during pyramid coarsening [S2, unofficial].
- **Duplicate Labels:** Palettes may contain duplicates if a label cannot be referenced via $P^*\delta$ [S1].
- **Parallelization:** Naive parallelization (T threads for T bricks) leads to suboptimal utilization for larger bricks due to divergent processing times [S1].

## Subtopics

### [Segmented Dataset Quantization](5376-segmented-dataset-quantization.md)
A compression technique for volumetric segmentation data that reduces storage by restricting small spatial blocks to contain only one or two distinct label values. It solves the problem of high memory bandwidth and storage requirements for large-scale segmented volumes by encoding the block type and the geometric splitting plane that separates the two components, distinguishing it from sibling methods like Compressed Segmentation Volume, Multi-resolution Brick Encoding, and Random Access CSGV which employ different hierarchical or brick-based strategies.

### [Multi-resolution Brick Encoding](5775-multi-resolution-brick-encoding.md)
A lossless compression technique for segmentation volumes that exploits homogeneous label neighborhoods to compactly encode label data and boundaries. It builds a per-brick resolution pyramid to generate a sequence of operations and a label palette, forming the foundational representation for Compressed Segmentation Volume (CSV) compression. Unlike flat storage, it separates the label values from the structural assignment logic, enabling efficient entropy coding.

### [Random Access CSGV](10177-random-access-csgv.md)
A lossless method for segmentation volumes that provides true per-voxel random access without brick-level caching. It solves the memory overhead and latency issues inherent in standard Compressed Segmentation Volume (CSGV) decoding, which requires serial decoding of entire bricks to access individual voxels. Unlike CSGV, which uses serial Asymmetric Numerical Systems (ANS) encoding, CSGV-R leverages Huffman-shaped wavelet trees to allow direct access to any node's operation and label lookup in constant time relative to the alphabet size, enabling rendering in the compression domain with optional voxel caching.

## Operating characteristics
- **Compression Ratio:** Achieves 1% to 3% of the original data set size [S1][S3, unofficial]. Measured as $\frac{(\text{m\_encoding.size()} + \text{m\_brick\_starts.size()}) \times \text{sizeof(uint32\_t)}}{\text{m\_volume\_dim.x} \times \text{m\_volume\_dim.y} \times \text{m\_volume\_dim.z} \times \text{sizeof(uint32\_t)}} \times 100\%$ [S2, unofficial].
- **Throughput:** High throughput of up to gigabytes per second for both compression and decompression [S1][S3, unofficial]. Compression speeds of 1.5 to 3 GB/s are observed, with $b=32$ consistently achieving the highest throughput despite lower CPU core utilization [S1].
- **Memory Overhead:** Temporary memory overhead for pyramid generation is approximately 14% of the brick size [S1]. In-place decoding overwrites coarser LODs until the target LOD is reached, increasing memory consumption but not strictly required for correctness [S3, unofficial].
- **Scaling:** Supports out-of-core processing for datasets that do not fit into RAM by processing individual bricks [S1].
- **Strengths:** Lossless, high compression rates, fast decompression, GPU-friendly, supports adaptive LOD.
- **Limitations:** Specialized for segmentation volumes (`uint32_t` labels). Neighbor references cannot cross brick borders. Naive parallelization can be inefficient for large bricks.

## Background
Compressed Segmentation Volume was introduced in "Fast Compressed Segmentation Volumes for Scientific Visualization" (2023) [S1]. It addresses the challenges of storing and visualizing large-scale segmentation volumes from fields like connectomics, materials science, and computational biology [S1]. The method builds on the principles of brick-based hierarchical storage, using a multi-resolution pyramid and entropy coding to achieve efficient compression and rendering performance [S1].

## Sources
[S1] Fast Compressed Segmentation Volumes for Scientific Visualization., https://doi.org/10.1109/tvcg.2023.3326573, fetched 2026-10-26
[S2] max-pio/compressed-segmentation-volumes, https://github.com/max-pio/compressed-segmentation-volumes, fetched 2026-10-26 (unofficial)
[S3] (PDF) Lossless Compression of Volume Data - ResearchGate, https://www.researchgate.net/publication/221252510_Lossless_Compression_of_Volume_Data, fetched 2026-11-03 (unofficial)
