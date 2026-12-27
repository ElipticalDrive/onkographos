# Segmented Depth Sort (Tier Cascade)

Also called: Four-tier block radix sort cascade, Tier Cascade

## Overview
Segmented Depth Sort partitions a set of splats into contiguous segments defined by an offset array and sorts each segment independently based on a depth key [S1, unofficial]. It solves the problem of ordering per-macro-tile gaussian lists produced by binning, where the segment index implicitly encodes spatial location [S1, unofficial]. Unlike global composite-key sorts that simultaneously group by tile and order by depth, this method operates on 32-bit depth keys alone, halving radix sort memory traffic and reducing the number of radix passes [S1, unofficial]. It is implemented as a four-tier block radix sort cascade followed by a persistent merge phase for overflow segments, executed as fully asynchronous kernel launches on a single CUDA stream [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- A list of splats grouped by macro-tile, logically partitioned into $M$ segments where $M$ is the number of macro-tiles [S1, unofficial].
- An offset array of size $M+1$ defining the start and end indices for each macro-tile segment in the global splat buffer [S1, unofficial].
- The sort key is the 32-bit IEEE 754 float bit pattern of the depth value, reinterpreted as an unsigned integer to preserve ordering [S1, unofficial].

**Outputs:**
- A globally sorted list of splats, where splats within each macro-tile segment are ordered by increasing depth [S1, unofficial].

### Data Structures
**Segment Offsets:**
- Array of size $M+1$ storing start/end indices, produced by a two-level prefix sum over per-macro-tile gaussian counts [S1, unofficial].

**Overflow Descriptors:**
- Emitted by Tier 3 (T3) for segments exceeding 8,192 items, containing metadata to split the segment into 8,192-item blocks and locate them in device memory [S1, unofficial].

**Merge Tree Metadata:**
- Device-side binary merge tree where leaf nodes represent sorted 8,192-item runs and internal nodes represent merge partitions with doubling run size [S1, unofficial].

**FIFO Work Queue:**
- Device-side queue storing pending merge partitions, managed via atomic counters for CTA claiming and enqueueing [S1, unofficial].

### Algorithm Steps
1. **Macro-tile Binning:** Perform conservative per-row ellipse-contour scan at macro-tile granularity to determine visibility [S1, unofficial]. Compute per-macro-tile gaussian counts and execute a two-level prefix sum over the histogram to produce global write offsets and segment boundaries [S1, unofficial].
2. **Fill Pass:** Replay per-batch intersection using visibility bitmasks and emit $(depth, gaussian-id)$ records into the global buffer at precomputed offsets [S1, unofficial]. Depth is stored as raw IEEE 754 float bits, exploiting the property that positive floats sort correctly under unsigned integer comparison [S1, unofficial]. Output size is $8 \times M$ bytes per macro-tile pair (4-byte depth key + 4-byte gaussian-id) [S1, unofficial].
3. **Tier Cascade Sort:** Launch four tiers (T0–T3) asynchronously, each using four 8-bit radix passes [S1, unofficial]. Launch one CUDA Thread Block (CTA) per segment, where each CTA checks if its segment size falls within the tier's capacity range and sorts or early-returns [S1, unofficial]. Tier Configuration: T0 (CTA 64, Cap ≤ 1,024), T1 (CTA 128, Cap 1,025–2,048), T2 (CTA 256, Cap 2,049–4,096), T3 (CTA 512, Cap 4,097–8,192, emits overflow descriptors) [S1, unofficial]. Use Programmatic Dependent Launch (PDL, SM ≥ 9.0) to overlap adjacent tiers, avoiding full kernel-completion barriers between independent size classes [S1, unofficial].
4. **Overflow Path:** Segments exceeding 8,192 items are split into 8,192-item blocks by the T3 epilog, which emits overflow descriptors to device memory [S1, unofficial]. A persistent block-sort kernel claims and sorts these blocks via an atomic work counter [S1, unofficial].
5. **Merge Phase:** Sorted blocks are merged via a binary merge tree constructed device-side, where leaf nodes merge pairs of adjacent 8,192-item runs and internal nodes double run size [S1, unofficial]. A persistent merge kernel processes this tree through a device-side FIFO work queue, with CTAs claiming merge partitions via atomic operations and enqueueing parent node partitions when children finish [S1, unofficial]. Each merge partition uses CTA-level partitioning via warp-cooperative binary search to determine balanced sub-problems, merged sequentially in shared memory [S1, unofficial].
6. **Asynchronous Coordination:** Inter-kernel coordination (overflow descriptors, merge-tree metadata, FIFO queue state) is communicated entirely through device-side atomic counters and memory fences [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
RADIX_WIDTH = 8
NUM_RADIX_PASSES = 4  # 32 bits / 8 bits
MAX_TIER_CAPACITY = 8192
BLOCK_SIZE = 8192

# Data Structures
# segment_offsets: Array of size M+1, defining start/end indices for each macro-tile segment
# splat_buffer: Array of (depth_u32, gaussian_id) pairs, size N
# overflow_descriptors: List of (segment_start, segment_end) for overflow segments
# merge_tree: Device-side structure representing the binary merge tree of sorted blocks
# fifo_queue: Device-side queue storing pending merge partitions

def segmented_depth_sort(segment_offsets, splat_buffer):
    M = len(segment_offsets) - 1
    overflow_descriptors = []

    # 1. Tier Cascade Launch
    # Launch T0, T1, T2, T3 asynchronously. Each tier launches M CTAs (one per segment).
    launch_tier(segment_offsets, splat_buffer, capacity_min=0, capacity_max=1024, cta_size=64)
    launch_tier(segment_offsets, splat_buffer, capacity_min=1025, capacity_max=2048, cta_size=128)
    launch_tier(segment_offsets, splat_buffer, capacity_min=2049, capacity_max=4096, cta_size=256)
    overflow_descriptors = launch_tier(segment_offsets, splat_buffer, capacity_min=4097, capacity_max=8192, cta_size=512, emit_overflow=True)

    # 2. Overflow Handling
    if len(overflow_descriptors) > 0:
        # T3 Epilog already emitted descriptors.
        # Launch Persistent Block-Sort for overflow blocks
        launch_persistent_block_sort(overflow_descriptors, splat_buffer, block_size=BLOCK_SIZE)

        # Construct Merge Tree for overflow blocks
        merge_tree = construct_merge_tree(overflow_descriptors, splat_buffer)

        # Launch Persistent Merge Kernel
        launch_persistent_merge_kernel(merge_tree, splat_buffer)

    # Wait for all asynchronous kernels to complete before rasterization consumes results
    synchronize_all_tiers_and_overflow()

def launch_tier(segment_offsets, splat_buffer, capacity_min, capacity_max, cta_size, emit_overflow=False):
    M = len(segment_offsets) - 1
    descriptors = []
    # Launch M CTAs, one per segment. Use PDL if available to overlap with adjacent tiers.
    for i in range(M):
        start = segment_offsets[i]
        end = segment_offsets[i+1]
        segment_size = end - start

        if capacity_min <= segment_size <= capacity_max:
            # Sort this segment using block radix ranking
            # 4 passes of 8-bit radix sort on depth keys
            radix_sort_in_place(splat_buffer[start:end], radix_width=8, passes=4)
        elif segment_size > MAX_TIER_CAPACITY:
            # This segment is too large for T3. Emit overflow descriptor.
            descriptors.append((start, end))

    if emit_overflow:
        return descriptors
    return None

def radix_sort_in_place(data, radix_width, passes):
    # Standard LSD radix sort implementation for unsigned 32-bit integers
    for p in range(passes):
        offset = p * radix_width
        mask = (1 << radix_width) - 1
        counts = [0] * (1 << radix_width)
        for val in data:
            key = (val >> offset) & mask
            counts[key] += 1
        # Compute exclusive prefix sum for positions
        positions = [0] * (1 << radix_width)
        current = 0
        for i in range(len(counts)):
            positions[i] = current
            current += counts[i]
        # Scatter to temporary buffer
        temp = [0] * len(data)
        for val in data:
            key = (val >> offset) & mask
            pos = positions[key]
            temp[pos] = val
            positions[key] += 1
        data[:] = temp

def launch_persistent_block_sort(overflow_descriptors, splat_buffer, block_size):
    # Persistent kernel claims blocks from overflow_descriptors via atomic counter
    work_counter = 0
    while True:
        # Atomic claim simulation
        if work_counter >= len(overflow_descriptors):
            break
        current_idx = work_counter
        work_counter += 1
        start, end = overflow_descriptors[current_idx]
        # Split segment into blocks of size BLOCK_SIZE
        offset = start
        while offset < end:
            end_block = min(offset + block_size, end)
            radix_sort_in_place(splat_buffer[offset:end_block], radix_width=8, passes=4)
            offset = end_block

def construct_merge_tree(overflow_descriptors, splat_buffer):
    # Leaf nodes are the sorted blocks from overflow_descriptors
    # Build binary tree where internal nodes merge pairs of adjacent runs
    leaves = []
    for start, end in overflow_descriptors:
        leaves.append((start, end))
    tree = []
    while len(leaves) > 1:
        next_level = []
        for i in range(0, len(leaves), 2):
            if i + 1 < len(leaves):
                left = leaves[i]
                right = leaves[i+1]
                merge_start = left[0]
                merge_end = right[1]
                next_level.append((merge_start, merge_end))
                tree.append((merge_start, merge_end, left, right))
            else:
                next_level.append(leaves[i])
        leaves = next_level
    return tree

def launch_persistent_merge_kernel(merge_tree, splat_buffer):
    # Persistent kernel processes merge tree via FIFO queue
    fifo_queue = list(merge_tree)
    while len(fifo_queue) > 0:
        partition = fifo_queue.pop(0)
        # Use GPU Merge-Path Algorithm
        # Warp-cooperative binary search to determine balanced sub-problems
        # Merge sequentially in shared memory
        merge_path_merge(splat_buffer, partition)
        # Enqueue parent node partition when children finish
        # In a real GPU kernel, this would use atomics to enqueue the parent
        # Here we simulate the queue progression
        if partition in merge_tree:
            parent = find_parent(partition, merge_tree)
            if parent:
                fifo_queue.append(parent)

def merge_path_merge(buffer, partition):
    # GPU Merge-Path Algorithm: CTA-level partitioning via warp-cooperative binary search
    # to determine balanced sub-problems, merged sequentially in shared memory.
    # Simulated merge of two sorted runs
    left_start, left_end = partition[2]
    right_start, right_end = partition[3]
    left_run = buffer[left_start:left_end]
    right_run = buffer[right_start:right_end]
    merged = []
    i, j = 0, 0
    while i < len(left_run) and j < len(right_run):
        if left_run[i] <= right_run[j]:
            merged.append(left_run[i])
            i += 1
        else:
            merged.append(right_run[j])
            j += 1
    merged.extend(left_run[i:])
    merged.extend(right_run[j:])
    # Write back to buffer (simulated)
    # buffer[partition[0]:partition[1]] = merged

def synchronize_all_tiers_and_overflow():
    # Simulates CUDA stream synchronization
    pass

def find_parent(partition, merge_tree):
    for node in merge_tree:
        if node[2] == partition or node[3] == partition:
            return node
    return None
```

### Parameters
- **Radix Width ($w$):** The bit width used per radix pass. Determines the number of passes required for the sort. Typically 8 bits [S1, unofficial].
- **CTA Sizes:** T0: 64 threads, T1: 128 threads, T2: 256 threads, T3: 512 threads [S1, unofficial].
- **Batch Size:** Gaussians are processed in fixed-size partitioning batches of $B$ gaussians ($B=8,192$ in implementation) [S1, unofficial].

### Edge Cases and Pitfalls
- **Precision:** Depth is stored as raw IEEE 754 float bits. This relies on the property that positive floats sort correctly under unsigned integer comparison [S1, unofficial].
- **Overflow:** Segments exceeding 8,192 items require the overflow path. Failure to handle overflow correctly results in unsorted data [S1, unofficial].
- **Synchronization:** The pipeline is fully asynchronous. Host-device synchronization is only required before rasterization consumes the sorted results [S1, unofficial].
- **Hardware Requirements:** Programmatic Dependent Launch (PDL) requires SM ≥ 9.0. Without PDL, full kernel-completion barriers are needed between tiers, increasing latency [S1, unofficial].

## Operating characteristics
- **Time Complexity:** The sort is resolution-stable. At 4K resolution, the cascade sort remains below 0.08 ms across all benchmark scenes, compared to 2.5–4.2 ms for a global radix sort over the same content [S1, unofficial].
- **Memory Complexity:** Memory traffic per pass is halved compared to global composite-key sorts because the key width is reduced from 64 bits to 32 bits [S1, unofficial].
- **Strengths:** Significant performance improvement over global sorts, especially at high resolutions [S1, unofficial]. Asynchronous execution hides latency [S1, unofficial]. Efficient handling of variable segment sizes via tiered approach [S1, unofficial].
- **Limitations:** Requires SM ≥ 9.0 for optimal performance (PDL) [S1, unofficial]. Complex implementation due to multiple tiers and overflow handling [S1, unofficial].
- **When to Use:** Use when macro-tile binning has already grouped splats by tile, and high-performance sorting is required for real-time rendering [S1, unofficial].
- **When Not to Use:** Use global sort if splats are not pre-binned by tile or if hardware does not support PDL and latency is critical [S1, unofficial].

## Background
Segmented Depth Sort is part of the HiGS (Hierarchical Rendering Architecture for Real-Time 3D Gaussian Splatting) system [S1, unofficial]. It was introduced to address the performance bottlenecks of global sorting methods used in standard 3D Gaussian Splatting (3DGS) and gsplat [S1, unofficial]. The method leverages the hierarchical structure of macro-tiles to reduce the problem size and key width, enabling faster sorting [S1, unofficial].

## Sources
[S1] HiGS: A Hierarchical Rendering Architecture for Real-Time 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2606.00352, fetched 2026-10-29 (unofficial)
