# GPU-Steered LRU Cache Management

Also called: Combining Rendering and Visibility, GPU-Steered Data Loading, Unified Management of Brick and Node Pool

## Overview
This method unifies the rendering and visibility update phases by having the GPU steer data loading for both the brick pool and the node pool using an LRU (Least Recently Used) scheme [S1][S2, unofficial]. It solves the problem of CPU overhead and latency associated with separate visibility passes and occlusion queries by exploiting spatial and temporal coherence to determine which nodes and bricks are needed [S1][S2, unofficial]. Unlike sibling methods that may rely on CPU-driven tree traversal or separate occlusion queries, this approach allows the GPU to output supplementary usage information during ray termination, effectively treating volume data as a rendering primitive [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Current frame ray traversal data, host memory structures mirroring the GPU pools, and previous frame GPU feedback [S1][S2, unofficial][G].
*   **Output:** Rendered color, supplementary node/brick usage data written to MRTs, and updated CPU-side LRU timestamps triggering data loading [S1][S2, unofficial][G].

**Data Structures:**
1.  **Node/Brick Pool Elements:** Each element (node or brick) maintains a timestamp in host memory [S2, unofficial].
2.  **MRTs (Multiple Render Targets):** Three MRTs are used to store node usage information, allowing 12 nodes per pixel ($3 \times 4$) [S2, unofficial].
3.  **Mirrored Data Structure:** A CPU-side copy of the pool state, including timestamps, used to manage the LRU cache [S1].

**Steps:**
1.  **Ray Traversal and Feedback Collection:** During ray traversal, the GPU records the trajectory of nodes visited [S1][S2, unofficial]. Upon ray termination, each ray outputs supplementary information about data usage or update needs, including which nodes were helpful in previous frames and which data is missing [S1][S2, unofficial].
2.  **MRT Writing:** The GPU writes the identifiers of visited nodes to the three MRTs [S2, unofficial]. Due to framebuffer limits, each pixel stores up to 12 nodes [S2, unofficial].
3.  **CPU Feedback Processing:** The CPU reads the MRTs to determine which nodes were used [S1]. It updates the timestamps of the corresponding pool elements (nodes and bricks) in its mirrored data structure [S1].
4.  **LRU Update and Decision:** The CPU applies the LRU policy: timestamps are reset upon usage, new elements replace the oldest (lowest timestamp) elements, and nodes are subdivided or fused accordingly [S1][S2, unofficial].
5.  **Data Loading:** The CPU triggers the loading of needed data and stores bricks in the pool using timestamps maintained in host memory [S2, unofficial].
6.  **GPU Update:** The CPU transfers necessary modifications (new bricks, updated node structures) to the GPU via texture-update calls [S1].

**Parameters:**
*   **MRT Count:** 3 MRTs [S2, unofficial].
*   **Nodes per Pixel:** 12 nodes ($3 \times 4$) [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# GPU Kernel: Ray Traversal and Feedback
def gpu_ray_traversal_and_feedback(ray, tree_root):
    visited_nodes = []
    current_node = tree_root
    while current_node is not None:
        visited_nodes.append(current_node.id)
        # Advance along ray in N^3-tree
        next_node = current_node.get_child_along_ray(ray)
        current_node = next_node

    # Compute color for the ray
    color = ray_march(current_node, ray)

    # Output color and supplementary usage info
    # Limited by MRT capacity (12 nodes per pixel)
    output_nodes = visited_nodes[:12]
    return color, output_nodes

# CPU Side: Cache Management
def cpu_cache_management(mrt_data, pool_state, frame_counter):
    # mrt_data: 3D array of node IDs from MRTs
    # pool_state: dict mapping node_id -> NodeObject
    # NodeObject has fields: timestamp, detail_level, usage_count, brick_loaded, brick_path

    # 1. Update timestamps for visited nodes based on GPU feedback
    for pixel_nodes in mrt_data:
        for node_id in pixel_nodes:
            if node_id is not None and node_id in pool_state:
                pool_state[node_id].timestamp = frame_counter

    # 2. Apply LRU policy to determine actions
    # Find oldest nodes to potentially evict or coarsen
    oldest_nodes = sorted(pool_state.values(), key=lambda n: n.timestamp) # eviction_limit not given [G]

    # Find nodes that need refinement (high usage, low detail)
    refine_candidates = [n for n in pool_state.values() if n.detail_level < MAX_LEVEL and n.usage_count > THRESHOLD] # thresholds not given [G]

    # 3. Trigger data loading for missing bricks
    for node in refine_candidates:
        if not node.brick_loaded:
            # Load brick data from disk or streaming source
            brick_data = load_brick_from_disk(node.brick_path) # load_brick_from_disk [G]
            node.brick_loaded = True
            node.brick_data = brick_data

    # 4. Transfer updates to GPU
    for node in pool_state.values():
        if node.brick_loaded:
            # Upload brick data to GPU via texture-update calls
            gpu_texture.upload(node.brick_data) # update_gpu_textures [G]
```

**Edge Cases and Pitfalls:**
*   **Transparency:** Rays traverse many nodes, but framebuffer output is limited. The 12-node limit per pixel may require prioritization or aggregation strategies [S1].
*   **Precision:** Timestamps must be precise enough to distinguish recent from old usage across frames [S1].
*   **Boundary Conditions:** Frustum containment must be handled within the unified kernel to avoid missing nodes [S1].

## Subtopics

### [Spatial Coherence Ray Grouping](5416-spatial-coherence-ray-grouping.md)
A GPU-steered data loading technique that reduces CPU-GPU communication overhead by grouping neighboring rays into packages to exploit spatial coherence in voxel traversal. It sets itself apart from standard single-ray traversal by batching rays to leverage register-level SIMD execution and from beam tracing by maintaining explicit ray representations throughout the process. It is chosen when minimizing CPU-GPU synchronization is critical, and it unifies frustum containment, visibility, and LOD selection within the rendering kernel, offloading workload from the CPU.

## Operating characteristics
*   **Time Complexity:** Reduced CPU overhead due to unified rendering and visibility update [S1][S2, unofficial].
*   **Memory Complexity:** Requires additional MRTs (3 MRTs) for node feedback [S2, unofficial].
*   **Performance:** Effective for complex scenes where occlusion queries are costly. Exploits spatial and temporal coherence to minimize data transfer [S1][S2, unofficial].
*   **Strengths:** Unified management of brick and node pools; reduced CPU-GPU synchronization; efficient handling of LOD [S1][S2, unofficial].
*   **Limitations:** Limited framebuffer bandwidth for node feedback; potential need for prioritization in transparent scenes [S1].

## Background
Developed to address the inefficiencies of CPU-driven visibility updates and occlusion queries in voxel rendering [S1][S2, unofficial]. It builds on the concept of treating volume data as a rendering primitive [S2, unofficial].

## Sources
[S1] GigaVoxels, https://doi.org/10.1145/1507149.1507152, fetched 2026-10-24
[S2] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
