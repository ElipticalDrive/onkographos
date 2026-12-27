# Rendered Feedback Information

Also called: Feedback-based LRU Cache Management, Lazy Evaluation Scheme for Node Lists

## Overview
Rendered Feedback Information is a lazy evaluation scheme for managing the GPU-to-CPU feedback of traversed octree nodes in volume rendering [S1]. It solves the problem of keeping necessary volume data in the CPU cache pool by collecting node indices only when they are actively accessed or require subdivision, relying on an LRU mechanism to evict unused data automatically [S1]. It differs from active tree maintenance methods by eliminating the need to explicitly send collapse or removal information; if a node is no longer traversed, it simply stops appearing in the feedback list, allowing the cache to replace it naturally [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Traversal state of the octree, current level-of-detail (LOD) requirements, and camera position [S1].
*   **Output:** A set of node indices and subdivision tags written to render targets (node-list textures), which the CPU reads to manage its cache pool [S1].

**Data Structures:**
1.  **Node Index:** 30 bits [S1].
2.  **Subdivision Tag:** 1 bit. Indicates if the node needs further subdivision because the required LOD is missing or if it is a terminal node [S1].
3.  **Node-List Textures:** Three Multi-Render Targets (MRTs) are used as the optimal choice [S1].
    *   The first MRT stores the output color [S1].
    *   Remaining MRTs store node information [S1].
    *   Each texture provides space for 4 encountered nodes (one per RGBA channel) plus the subdivision tag [S1].
    *   Each channel stores one node index (30 bits) and its subdivision tag (1 bit) [S1].

**Parameters:**
*   **MRT Count:** Three MRTs [S1].
*   **Capacity per Pixel:** $3 \times 4 = 12$ nodes per pixel per frame [S1].
*   **Spatial Grouping:** Rays are grouped in $2 \times 2$ packages [S1].
*   **Temporal FIFO:** A First-In-First-Out buffer for node indices [S1].

**Steps:**
1.  **Traversal and Collection:** During ray traversal, stop at the node corresponding to the needed LOD [S1]. If the required data is present, traverse the mipmapped brick [S1]. If the LOD is missing or the node is terminal, add the node index to the node-list [S1]. If the node needs further subdivision, add it to the node-list with the subdivision tag set to 1 [S1]. Limit subdivisions to one request per ray to potentially change opacity and allow early ray termination in the next frame [S1].
2.  **Spatial Coherence Exploitation:** Group rays into $2 \times 2$ packages [S1]. Each ray in the package stores a different set of traversed nodes [S1]. For example, the upper-left ray stores the first 12 nodes, the upper-right the second 12, etc. This totals 48 node indices per package [S1].
3.  **Temporal Coherence Exploitation:** Push rendered nodes into a FIFO buffer [S1]. In the first frame, stop pushing after 48 elements [S1]. In the second frame, stop pushing after 96 elements [S1]. Shift the 48-element window over a small set of frames [S1]. This increases the number of retrievable nodes and ensures information output in each frame, even in regions with fewer nodes, without penalization [S1].
4.  **Lazy Evaluation:** Do not send collapse information [S1]. If rendering no longer descends into a node, its index is not put into the list [S1]. The LRU mechanism on the CPU side replaces the data automatically when the timestamp is not reset [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def collect_feedback(rays, octree, frame_number):
    """
    Collects node feedback for a 2x2 ray package.
    rays: list of 4 Ray objects.
    octree: object providing has_data(node, lod), get_child(node, dir), is_terminal(node).
    frame_number: integer starting at 1.
    Returns: list of 12 packed 32-bit values for the 3 MRTs (4 channels each).
    """
    package_nodes = []
    
    for i, ray in enumerate(rays):
        ray_nodes = []
        node = octree.root
        subdivision_requested = False
        
        while node is not None and len(ray_nodes) < 12:
            if octree.has_data(node, ray.lod):
                # Data present: store index with tag 0
                ray_nodes.append((node.index, 0))
                # traverse_brick(node, ray) # [G] standard volume rendering step
                node = octree.get_child(node, ray.direction)
            else:
                # LOD missing or terminal: store index with tag 1
                ray_nodes.append((node.index, 1))
                if subdivision_requested:
                    break  # Limit to one subdivision request per ray
                subdivision_requested = True
                node = octree.get_child(node, ray.direction)
                
        package_nodes.extend(ray_nodes)
        
    # Temporal FIFO management
    fifo_limit = 48 if frame_number == 1 else 96
    fifo = package_nodes[-fifo_limit:] if len(package_nodes) > fifo_limit else package_nodes
    # Note: The 48-element window shift over frames is managed by the renderer's 
    # frame loop appending new frames to the FIFO and evicting oldest entries.
    
    # MRT packing: 3 MRTs * 4 channels = 12 slots per pixel
    # Pack 30-bit index + 1-bit tag into 32-bit integer
    mrt_data = [0] * 12
    for i in range(min(12, len(fifo))):
        idx, tag = fifo[i]
        mrt_data[i] = (idx << 1) | tag
        
    return mrt_data
```

**Edge Cases and Pitfalls:**
*   **Insufficient Capacity:** Using only 3 MRTs provides 12 nodes per pixel, which may be insufficient for complex scenes [S1]. The spatial and temporal coherence strategies are required to mitigate this [S1].
*   **GPU Limitations:** Arbitrarily sized node-lists cannot be efficiently output due to GPU limitations (e.g., only eight RGBA32 render targets are typically possible) [S1].
*   **Precision:** The 30-bit node index must be carefully packed into the 32-bit render target channels along with the 1-bit subdivision tag [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of rays and the depth of the octree traversal, but reduced by early termination and caching [S1].
*   **Memory Complexity:** Depends on the number of MRTs and the FIFO size [S1]. With 3 MRTs and a FIFO of 48-96 elements, the memory footprint is small and fixed per frame [S1].
*   **Performance:** The lazy evaluation scheme simplifies previous solutions that needed to maintain the tree actively, reducing CPU-GPU synchronization overhead [S1].
*   **Strengths:** Eliminates the need for explicit collapse information, reducing feedback data size and complexity [S1]. Exploits both spatial and temporal coherence to increase effective cache capacity [S1].
*   **Limitations:** Requires careful management of the FIFO and MRT packing [S1]. May miss nodes in very complex scenes if coherence assumptions break down [S1].

## Background
Rendered Feedback Information is part of the GigaVoxels framework, introduced by Lapouge et al. in 2009 [S1]. It was developed to address the challenges of rendering large-scale voxel data by efficiently managing the transfer of node information between the GPU and CPU [S1]. The method leverages the inherent coherence in volume rendering to minimize the amount of data that needs to be explicitly managed by the CPU cache replacement policy [S1].

## Sources
[S1] GigaVoxels, https://doi.org/10.1145/1507149.1507152, fetched 2026-10-24
