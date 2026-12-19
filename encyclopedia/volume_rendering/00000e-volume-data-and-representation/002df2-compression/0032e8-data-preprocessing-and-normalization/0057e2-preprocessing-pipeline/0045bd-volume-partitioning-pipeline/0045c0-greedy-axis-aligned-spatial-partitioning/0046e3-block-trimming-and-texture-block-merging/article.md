# Block Trimming and Texture Block Merging

Also called: Block Trimming, Block Trimming and Classification, Empty voxel trimming, Four-level volume-loading pipeline with empty voxel trimming, Volume Partitioning Pipeline with Block Trimming

## Overview
Block Trimming and Texture Block Merging is a preprocessing pipeline that reduces texture memory I/O and resampling overhead for large volume datasets by discarding empty space and packing remaining data into hardware-friendly chunks [S2]. It differs from sibling partitioning methods like [Median-Cut](13179-median-cut.md) or [Division Heuristics Refinements](18019-division-heuristics-refinements.md) by explicitly optimizing for texture cache residency through irregular block merging, rather than solely minimizing spatial partition volume [S2].

## How it works
**Inputs:** A set of axis-aligned volume blocks (partitions) produced by [Greedy Axis-Aligned Spatial Partitioning](11589-greedy-axis-aligned-spatial-partitioning.md), a classification threshold, and texture cache parameters [S2].
**Outputs:** A set of merged texture chunks resident in texture memory, with block nodes containing bounding box metadata and texture coordinates [S2].

### Data Structures
*   **Volume Block:** Represents a partition from the parent method. Contains raw voxel data or pointers to compressed storage [S2].
*   **Block Node:** Metadata stored for each texture block/chunk. Fields: `world_pos` (preserved during rotation/merge), `tex_coords` (updated during rotation/merge), `thickness` (original thickness $d_s$ along trimming axis), `trimming_axis` (X, Y, or Z), and `chunk_ptr` (pointer to merged texture chunk in memory, shared if merged) [S2].
*   **Texture Chunk:** A contiguous block in texture memory. Dimensions vary based on merge operations [S2].

### Parameters
*   $d$: Base dimension of the original volume block (e.g., $2^d$) [S2].
*   $u, v$: Cluster dimensions. Computed such that a cluster of $u \times v$ blocks fits in the texture cache [S2].
*   Classification threshold: Used to distinguish "object voxels" from empty voxels [S2].

### Steps

1.  **Classification and Block Typing:**
    For each volume block, determine the bounding box of non-empty "object voxels" using min-max arrays [S2]. Calculate the bounding box volume $V_{bb}$ and compare to the block volume $V_{block}$:
    *   If $V_{bb} = 0$: Mark as **White Block** (all empty) [S2].
    *   If $V_{bb} = V_{block}$: Mark as **Black Block** (no trimming possible) [S2].
    *   Otherwise: Mark as **Grey Block** [S2].

2.  **Block Trimming:**
    *   **White Blocks:** Discard. Store empty parts in the volume buffer (or discard if not needed for reconstruction) [S2].
    *   **Black Blocks:** Move entire block to texture buffer as a texture block of size $2^d \times 2^d \times 2^d$ [S2].
    *   **Grey Blocks:**
        1.  Identify the trimming axis $s$ as the axis with the shortest interval length among the bounding box extents [S2].
        2.  Let $[L_s, R_s]$ be the lower and upper bounds of object voxels along axis $s$ [S2].
        3.  Trim the block along axis $s$. The resulting texture block size is $2^d \times 2^d \times d_s$, where $d_s = R_s - L_s + 1$ [S2].
        4.  Empty voxels outside the bounding box on the four faces *perpendicular* to the trimming axis are retained in the texture block but marked to be skipped during resampling [S2].
        5.  Store bounding box info and `trimming_axis` in the Block Node [S2].

3.  **Clustering:**
    Group texture blocks into clusters of size $u \times v$ containing adjacent blocks with the same index along the Z-axis [S2]. If necessary, add White Blocks to the last clusters to fill them [S2]. Record initial `tex_coords` in Block Nodes [S2].

4.  **Texture Block Merging:**
    Merge texture blocks into larger chunks to optimize texture cache I/O. This involves two phases:

    **Phase 4a: Merging Within Cluster**
    1.  **Rotation:** If a block's `trimming_axis` is not Z, rotate and reorganize the block in the texture buffer so the trimming axis becomes Z. Update `tex_coords` to maintain correct mapping, while keeping `world_pos` fixed [S2].
    2.  **Horizontal Merge:**
        *   Select two blocks with the smallest difference in thickness (length along Z) [S2].
        *   Merge into a chunk of size $2^{d+1} \times 2^d \times d_m$, where $d_m = \max(d_{block1}, d_{block2})$ [S2].
        *   Fill the extended part of the thinner block with empty voxels [S2].
        *   Save original thickness in Block Node [S2].
    3.  **Vertical Merge:**
        *   If $d_{block1} + d_{block2} \leq d$: Pile blocks to form a chunk of size $2^d \times 2^d \times (d_{block1} + d_{block2})$ [S2].
        *   If one block is already horizontally merged ($2^{d+1} \times 2^d \times d_m$): Exclude its extended part, pile the other block [S2].
        *   Resulting size is $2^{d+1} \times 2^d \times d_{new}$, where $d_{new} = \max(d_m, d_{block1} + d_{block2})$ [S2].
        *   Fill extended parts with empty voxels if necessary [S2].
    4.  Repeat merges until no pairs can be merged [S2]. Horizontal merge pairs are selected in ascending order of thickness difference [S2].

    **Phase 4b: Merging Between Clusters**
    1.  Traverse clusters along Z, then Y, then X axes (order determined by view direction) [S2].
    2.  For each row of clusters along Z (same X, Y indices), execute horizontal and vertical merges on unmerged texture blocks from adjacent clusters along Z [S2].
    3.  **Storage:** Store the merged chunk only once in texture memory [S2].
    4.  Reference it via pointers in the Block Nodes of both clusters [S2]. This ensures the chunk remains resident for rendering clusters with different traversing orders [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def block_trimming_and_merging(volume_blocks, classification_threshold, base_dim, cache_size):
    """
    volume_blocks: List of dicts with 'voxels', 'world_pos', 'width', 'height', 'depth'.
    classification_threshold: Scalar.
    base_dim: Base dimension d (e.g., 16 for 2^d).
    cache_size: Texture cache size in bytes.
    """
    texture_blocks = []
    
    # Step 1 & 2: Classification and Trimming
    for block in volume_blocks:
        object_voxels = [v for v in block['voxels'] if v['value'] >= classification_threshold]
        if not object_voxels:
            continue  # White Block
            
        min_x = min(v['x'] for v in object_voxels)
        max_x = max(v['x'] for v in object_voxels)
        min_y = min(v['y'] for v in object_voxels)
        max_y = max(v['y'] for v in object_voxels)
        min_z = min(v['z'] for v in object_voxels)
        max_z = max(v['z'] for v in object_voxels)
        
        bb_vol = (max_x - min_x + 1) * (max_y - min_y + 1) * (max_z - min_z + 1)
        blk_vol = block['width'] * block['height'] * block['depth']
        
        if bb_vol == blk_vol:
            # Black Block
            texture_blocks.append({
                'data': block['voxels'], 'w': block['width'], 'h': block['height'], 'd': block['depth'],
                'trim_axis': 'Z', 'world_pos': block['world_pos'], 'thickness': block['depth'],
                'tex_coords': (0, 0, 0), 'chunk_ptr': None
            })
        else:
            # Grey Block
            len_x, len_y, len_z = max_x - min_x + 1, max_y - min_y + 1, max_z - min_z + 1
            trim_axis = min(['X', 'Y', 'Z'], key=lambda a: {'X': len_x, 'Y': len_y, 'Z': len_z}[a])
            
            # Extract trimmed data (retains empty voxels on faces perp to trim_axis)
            trimmed_data = [v for v in block['voxels'] if min_x <= v['x'] <= max_x and min_y <= v['y'] <= max_y and min_z <= v['z'] <= max_z]
            
            if trim_axis == 'X': nw, nh, nd = len_x, block['height'], block['depth']
            elif trim_axis == 'Y': nw, nh, nd = block['width'], len_y, block['depth']
            else: nw, nh, nd = block['width'], block['height'], len_z
                
            texture_blocks.append({
                'data': trimmed_data, 'w': nw, 'h': nh, 'd': nd,
                'trim_axis': trim_axis, 'world_pos': block['world_pos'],
                'thickness': len_z if trim_axis == 'Z' else (len_y if trim_axis == 'Y' else len_x),
                'tex_coords': (0, 0, 0), 'chunk_ptr': None
            })

    # Step 3: Clustering
    # u and v are computed from block size to fit cache [G]
    clusters = group_into_clusters(texture_blocks, cache_size, base_dim)
    merged_chunks = []
    
    # Phase 4a: Within Cluster
    for cluster in clusters:
        # Rotation: ensure trimming axis is Z
        for b in cluster:
            if b['trim_axis'] != 'Z':
                rotate_block_to_z(b)
                
        # Merge until stable
        while True:
            merged_any = False
            # Horizontal Merge: Smallest thickness difference
            pairs = get_pairs_by_smallest_thickness_diff(cluster)
            for b1, b2 in pairs:
                if b1['chunk_ptr'] or b2['chunk_ptr']: continue
                chunk = horizontal_merge(b1, b2, base_dim)
                b1['chunk_ptr'] = chunk; b2['chunk_ptr'] = chunk
                merged_any = True
                
            # Vertical Merge
            pairs = get_pairs_by_smallest_thickness_diff(cluster)
            for b1, b2 in pairs:
                if b1['chunk_ptr'] or b2['chunk_ptr']: continue
                chunk = vertical_merge(b1, b2, base_dim)
                b1['chunk_ptr'] = chunk; b2['chunk_ptr'] = chunk
                merged_any = True
                
            if not merged_any: break

    # Phase 4b: Between Clusters
    for axis in ['Z', 'Y', 'X']:
        for c1, c2 in get_adjacent_clusters(clusters, axis):
            for b1 in c1:
                if b1['chunk_ptr']: continue
                for b2 in c2:
                    if b2['chunk_ptr']: continue
                    chunk = cross_cluster_merge(b1, b2, base_dim)
                    if chunk:
                        b1['chunk_ptr'] = chunk; b2['chunk_ptr'] = chunk
                        merged_chunks.append(chunk)
                        break
    return merged_chunks

def rotate_block_to_z(b):
    if b['trim_axis'] == 'X': b['w'], b['d'] = b['d'], b['w']
    elif b['trim_axis'] == 'Y': b['h'], b['d'] = b['d'], b['h']
    b['trim_axis'] = 'Z'; b['thickness'] = b['d']

def horizontal_merge(b1, b2, base_dim):
    d_m = max(b1['d'], b2['d'])
    # Horizontal merge doubles the width dimension to 2^(d+1)
    return {'data': b1['data'] + b2['data'], 'w': 2 * b1['w'], 'h': b1['h'], 'd': d_m, 'chunk_ptr': None}

def vertical_merge(b1, b2, base_dim):
    if b1['d'] + b2['d'] <= base_dim:
        return {'data': b1['data'] + b2['data'], 'w': b1['w'], 'h': b1['h'], 'd': b1['d'] + b2['d'], 'chunk_ptr': None}
    else:
        d_new = max(b1['d'], b2['d'], b1['d'] + b2['d'])
        base_w = 2 * b1['w'] if b1['w'] > b1['d'] else b1['w'] # Handles extended part exclusion logic [G]
        return {'data': b1['data'] + b2['data'], 'w': base_w, 'h': b1['h'], 'd': d_new, 'chunk_ptr': None}

def get_pairs_by_smallest_thickness_diff(blocks):
    pairs = [(blocks[i], blocks[j]) for i in range(len(blocks)) for j in range(i+1, len(blocks)) if not blocks[i]['chunk_ptr'] and not blocks[j]['chunk_ptr']]
    pairs.sort(key=lambda p: abs(p[0]['thickness'] - p[1]['thickness']))
    return pairs

def get_adjacent_clusters(clusters, axis):
    return [(clusters[i], clusters[i+1]) for i in range(len(clusters)-1)]

def cross_cluster_merge(b1, b2, base_dim):
    if b1['d'] + b2['d'] <= base_dim: return vertical_merge(b1, b2, base_dim)
    return horizontal_merge(b1, b2, base_dim)

def group_into_clusters(blocks, cache_size, base_dim):
    # Groups blocks into u*v clusters along Z based on cache size
    u, v = 2, 2 # Placeholder for cache-based calculation [G]
    clusters = []
    for i in range(0, len(blocks), u*v):
        clusters.append(blocks[i:i+u*v])
    return clusters
```

### Edge Cases and Pitfalls
*   **Memory Swapping:** If the volume data exceeds main memory (e.g., HEAD III dataset), preprocessing time increases due to swapping [S2].
*   **Resampling Skips:** Empty voxels retained on the four faces perpendicular to the trimming axis must be explicitly skipped during resampling to avoid unnecessary computation [S2].
*   **Texture Coordinates:** When rotating or moving blocks during merging, `tex_coords` must be updated to maintain correct texture mapping, while `world_pos` remains fixed [S2].
*   **Merge Order:** Different orderings of merge operations lead to different results [S2].

## Operating characteristics
*   **Time Complexity:** Preprocessing time is proportional to the number of blocks and the cost of merging [S2].
*   **Memory Complexity:** Reduces texture memory usage by discarding empty voxels and packing remaining data into dense chunks [S2].
*   **Performance:** Boosts rendering speed of large volume data with texture mapping hardware by approximately a factor of 2 [S2].
*   **Strengths:** Effective reduction of texture I/O and resampling operations; handles large datasets via on-the-fly reconstruction [S2].
*   **Limitations:** Preprocessing time can be significant for very large datasets; requires careful tuning of merge order for optimal hardware performance [S2].
*   **When to Use:** Rendering large volume datasets with texture mapping hardware where memory bandwidth is a bottleneck [S2].
*   **When Not to Use:** When preprocessing time is prohibitive and real-time classification updates are not required, or when the dataset is small enough to fit in texture memory without optimization [S2].

## Background
The method was proposed as part of a four-level volume-loading pipeline to efficiently render large volume data using texture mapping hardware [S2]. It was tested on the Head I, Frog, and Foot datasets [S2]. The approach addresses the limitations of conventional texture mapping methods by introducing a preprocessing stage that optimizes data layout for texture cache residency [S2].

## Sources
[S1] A Hybrid CPU-GPU Approach for Memory-Efficient Volume Rendering of Medical Image Data, https://doi.org/10.24132/csrn.2026-d53, fetched 2026-10-26
[S2] Efficiently Rendering Large Volume Data Using Texture ..., https://www.microsoft.com/en-us/research/wp-content/uploads/2016/12/FINAL.pdf, fetched 2026-10-27
