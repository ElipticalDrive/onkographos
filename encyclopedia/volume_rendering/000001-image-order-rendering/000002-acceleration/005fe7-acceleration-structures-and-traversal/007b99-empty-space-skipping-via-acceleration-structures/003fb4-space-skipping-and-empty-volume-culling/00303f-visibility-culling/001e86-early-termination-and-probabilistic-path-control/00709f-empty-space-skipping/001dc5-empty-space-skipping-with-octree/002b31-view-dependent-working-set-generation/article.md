# View-Dependent Working Set Generation

Also called: Incremental refinement procedure

## Overview
This method constructs a view-dependent working set of non-empty octree nodes for out-of-core volume rendering, hiding I/O latency through asynchronous data loading [S1]. It differs from static culling methods by dynamically refining a sorted set of visible nodes based on screen-space projection and transfer-function opacity, ensuring only necessary data resides in GPU memory [S1].

## How it works
**Inputs:** Octree root node, current camera view parameters, isovalue (for isosurface rendering) or transfer function (for volume rendering), GPU cache capacity, CPU cache capacity [S1].
**Outputs:** A set of leaf nodes representing the current view-dependent working set, loaded into GPU texture caches [S1].

**Data Structures:**
1. **Working Set:** A sorted list of octree nodes, initialized with the root [S1].
2. **CPU Cache:** A pool of blocks in system memory, managed via LRU policy, acting as a level-2 cache to avoid disk I/O for recently used blocks [S1].
3. **GPU Texture Cache:** A preallocated 3D texture pool managed as a block pool [S1].
    - **Value Texture:** 16-bit single channel [S1].
    - **Gradient Texture:** RGBA8 format; RGB stores normalized gradients, A stores gradient norm [S1].
    - Updated incrementally by copying block data into the texture [S1].

**Algorithm Steps:**

1. **Initialization:** Initialize the working set $W$ with the octree root [S1].
2. **Sorting:** Sort $W$ by decreasing projected screen-space size of the voxels represented by the nodes [S1]. Visibility information can be incorporated to exclude occluded zones [S1].
3. **Refinement Loop:** While termination conditions are not met:
    a. Select the highest-priority node $n$ from $W$ (top of sorted list) [S1].
    b. **Check Availability:** Determine if data for $n$'s children is available in the CPU cache [S1]. If not immediately available, skip refinement for this node; asynchronous loading hides latency [S1].
    c. **Empty Node Determination:** Check if $n$ is empty [S1]. Empty nodes are terminal [S1].
        - *Isosurface Rendering:* $n$ is non-empty if the isovalue $I$ satisfies $\min(n) \le I \le \max(n)$, where $\min(n)$ and $\max(n)$ are the cell's minimum and maximum values [S1].
        - *Volume Rendering:* Use summed-area tables (SAT) of transfer function opacity [S1]. The node is non-empty if the difference between SAT entries for the maximum and minimum block values is non-zero [S1].
    d. **Frustum Check:** If $n$ is outside the view frustum, mark as terminal [S1].
    e. **Subdivision:** If $n$ is non-empty and inside the frustum: remove $n$ from $W$, add its children to $W$, and load child data into CPU/GPU caches if not present [S1].
4. **Termination:** Stop when: 1. All nodes in $W$ are adequately refined [S1]. 2. No data is currently available in-core to perform refinement [S1]. 3. No more space is available in the GPU cache for further subdivision [S1].
5. **Cache Management:** Maintain LRU policy for both CPU and GPU caches to evict least recently used blocks [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_working_set(root, camera, isovalue, sat_table, gpu_cache_free_blocks, cpu_cache_blocks):
    # Working set initialized with octree root [S1]
    W = [root]

    while not is_terminated(W, gpu_cache_free_blocks, cpu_cache_blocks):
        # Sort by decreasing projected screen-space size of voxels [S1]
        W.sort(key=lambda n: n.projected_screen_area, reverse=True)

        refined_any = False
        for node in list(W):
            # Frustum check: outside nodes are terminal [S1]
            if not camera.frustum_contains(node.bounding_box):
                continue

            # Check availability: skip if children data not immediately available [S1]
            # [G] Cache availability check; sources do not specify exact implementation
            if node not in cpu_cache_blocks or not cpu_cache_blocks[node].children_loaded:
                continue

            # Empty node determination: empty nodes are terminal [S1]
            is_empty = False
            if isovalue is not None:
                # Isosurface: non-empty if isovalue in [min, max] [S1]
                if not (node.min_val <= isovalue <= node.max_val):
                    is_empty = True
            else:
                # Volume rendering: use SAT of transfer function opacity [S1]
                opacity_diff = sat_table.lookup(node.max_val) - sat_table.lookup(node.min_val)
                if opacity_diff == 0:
                    is_empty = True

            if is_empty:
                continue

            # Subdivision: remove node, add children, load into caches [S1]
            W.remove(node)
            for child in node.children:
                # [G] Cache loading; sources do not specify exact implementation
                cpu_cache_blocks[child] = BlockData()
                gpu_cache_free_blocks -= 1
                W.append(child)
            refined_any = True

        # If no refinement happened due to cache misses, wait for async data [S1]
        # [G] Async load check; sources do not specify exact implementation
        if not refined_any and not any(b.pending_async for b in cpu_cache_blocks.values()):
            break

    return W

def is_terminated(W, gpu_cache_free_blocks, cpu_cache_blocks):
    # 1. All nodes adequately refined [S1]
    if all(node.is_leaf() for node in W):
        return True
    # 2. No data available in-core to perform refinement [S1]
    if not any(node in cpu_cache_blocks and cpu_cache_blocks[node].children_loaded for node in W if not node.is_leaf()):
        if not any(b.pending_async for b in cpu_cache_blocks.values()):
            return True
    # 3. No more space in GPU cache [S1]
    if gpu_cache_free_blocks <= 0:
        return True
    return False
```

## Subtopics

### [Out-of-Core View-Dependent Refinement](23153-out-of-core-view-dependent-refinement.md)
Uses memory mapping to page in active nodes from a static on-disk octree, decoupling refinement and rendering to hide I/O latency.

## Operating characteristics
*   **Latency Hiding:** Relies on asynchronous data access requests performed by a separate thread to hide out-of-core disk I/O latency [S1].
*   **Cache Efficiency:** Uses LRU policy for both CPU (system memory) and GPU (texture) caches [S1]. The CPU cache acts as a level-2 cache, reducing disk accesses for recently used blocks [S1].
*   **Update Frequency:** Due to temporal and spatial coherence, the number of updated nodes per frame is generally small, allowing efficient incremental updates via texture sub-image calls [S1].
*   **Limitations:** Performance depends on the effectiveness of the sorting heuristic (screen-space size) and the accuracy of the empty-node determination [S1]. If visibility culling is not integrated, occluded zones may be unnecessarily refined [S1].

## Background
This method was introduced in the context of interactive out-of-core volume rendering frameworks, specifically designed to reduce GPU stalls by exploiting renderer feedback to avoid loading occluded zones [S1]. It builds upon earlier work on empty-space skipping and summed-area tables for opacity estimation [S1].

## Sources
[S1] A single-pass GPU ray casting framework for interactive out-of-core ..., https://www.crs4.it/vic/data/papers/cgi2008-movr.pdf, fetched 2026-10-29
