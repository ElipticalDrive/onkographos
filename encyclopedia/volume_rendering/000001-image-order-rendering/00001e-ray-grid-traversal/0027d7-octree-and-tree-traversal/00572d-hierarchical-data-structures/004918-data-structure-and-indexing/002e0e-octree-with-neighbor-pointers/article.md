# Octree with Neighbor Pointers

Also called: Neighbour Pointers (Ropes), Octree Construction with X-Neighbor Pointers, Octree with neighbors structure, Rope Trees, Ropes, Spatial index with neighbor information

## Overview
The Octree with Neighbor Pointers is a spatial indexing structure for sparse voxel octrees that augments the hierarchical tree with direct links to adjacent nodes, known as "ropes" [S2][S3, unofficial][S5]. It solves the performance bottleneck of traditional octree traversal, which requires expensive backtracking to the parent node to find the next intersected node after exiting a leaf or empty subtree [S1, unofficial][S3, unofficial]. By providing direct access to neighboring nodes, it enables $O(\log_x(n))$ traversal complexity without explicit parent pointers or stacks [S1, unofficial]. It differs from siblings like the Point Octree by explicitly storing neighbor topology to accelerate ray marching [S1, unofficial][S3, unofficial].

## How it works
**Inputs:** A view-dependent sparse voxel octree (typically branch-on-need) and a ray defined by origin $\bar{o}$ and direction $\bar{d}$ [S5].
**Outputs:** A sequence of leaf nodes (or bricks) intersected by the ray, processed in order from near to far [S3, unofficial].

**Data Structures:**
Each node in the octree stores:
1. **Children Pointers:** Pointers to its 8 children (if an inner node) [S2, S5].
2. **Neighbor Pointers (Ropes):** An array of 6 pointers, one for each face of the cube ($\pm x, \pm y, \pm z$) [S1, unofficial][S3, unofficial].
3. **Data Pointer:** A pointer to the voxel data/brick if the node is a leaf [S2, S5].

**Rope Semantics:**
* If a leaf node's face is adjacent to exactly one other leaf node, the rope points to that neighbor [S3, unofficial][S5].
* If a leaf node's face is adjacent to multiple leaf nodes (due to varying resolution), the rope points to the **smallest common ancestor** of those neighbors [S3, unofficial][S5].
* If there is no neighbor (e.g., at the boundary of the dataset), the rope points to the **root** (index 0) [S3, unofficial].
* The structure cannot be subjected to Directed Acyclic Graph (DAG) transformations because neighbor pointers would become invalid or ambiguous [S3, unofficial].

**Construction:**
1. Build the base octree (e.g., from a point cloud or mesh) [S4, S5].
2. Establish x-neighbor pointers for all adjacent nodes at the top level $n$ [S4].
3. Propagate pointers from level $i$ to level $i-1$: link adjacent nodes at level $i-1$ that have different parents [S4].
4. For GPU implementations, this structure is often encoded into a 3D texture (Spatial Index Texture) on-the-fly per frame [S5].

**Traversal Algorithm:**
The traversal avoids backtracking by following ropes upon exiting a node [S3, unofficial].

1. **Initialization:**
   * Compute intersection of ray with the bounding box of the root: $(t_{min}, t_{max}) \leftarrow \text{INTERSECT}(\bar{o}, \bar{d}, \bar{S})$ [S3, unofficial].
   * If $t_{min} > t_{max}$, return $\bar{0}$ [S3, unofficial].
   * Set $t \leftarrow \text{MAX}(t_{min}, 0)$ to handle rays starting inside the volume [S3, unofficial].
   * Find the nearest node intersected by the ray at $t$: $(n, \bar{x}, l) \leftarrow \text{FIND}(\bar{o} + \bar{d} \cdot t)$, where $\bar{x}$ is the node center and $l$ is the half-extent [S3, unofficial].
   * Compute intersection of ray with node $n$: $(u_{min}, u_{max}) \leftarrow \text{INTERSECT}(\bar{o}, \bar{d}, \bar{x}, \bar{x} + l)$ [S3, unofficial].
   * Set $t \leftarrow u_{max}$ [S3, unofficial].
   * Calculate emission for the first node segment: $\bar{c} \leftarrow \text{EMISSION}(n) \cdot (u_{max} - \text{MAX}(u_{min}, 0))$ [S3, unofficial].

2. **Loop:** While $n \neq 0$ (root sentinel):
   * Update ray position: $\bar{v} \leftarrow \bar{o} + \bar{d} \cdot t$ [S3, unofficial].
   * Find the child of $n$ containing $\bar{v}$: $(n, \bar{x}, l) \leftarrow \text{FIND\_CHILD}(n, \bar{v})$ [S3, unofficial].
   * Compute intersection with the new node: $(u_{min}, u_{max}) \leftarrow \text{INTERSECT}(\bar{o}, \bar{d}, \bar{x}, \bar{x} + l)$ [S3, unofficial].
   * Update color: $\bar{c} \leftarrow \text{EMISSION}(n) \cdot (u_{max} - u_{min})$ [S3, unofficial].
   * Update $t \leftarrow u_{max}$ [S3, unofficial].
   * Determine the exit face $f$ of the ray through node $n$ [S3, unofficial].
   * **Follow Rope:** $n \leftarrow \text{ROPE}(n, f)$, where $\text{ROPE}(n, f)$ returns the neighbor pointer stored in node $n$ for face $f$ [S3, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_octree_rope(ray_o, ray_d, root_bbox, root_node):
    # 1. Initialization
    t_min, t_max = intersect_ray_box(ray_o, ray_d, root_bbox)
    if t_min > t_max:
        return 0
    t = max(t_min, 0)
    
    # Find nearest node intersected
    n, x, l = find_node_at(ray_o + ray_d * t)
    
    # Compute intersection with node
    u_min, u_max = intersect_ray_box(ray_o, ray_d, x, x + l)
    t = u_max
    
    # Calculate emission for the first node segment (handles ray starting inside volume)
    c = emission(n) * (u_max - max(u_min, 0))
    
    # 2. Loop
    while n != 0:  # 0 is the root sentinel
        v = ray_o + ray_d * t
        n, x, l = find_child(n, v)
        u_min, u_max = intersect_ray_box(ray_o, ray_d, x, x + l)
        c = emission(n) * (u_max - u_min)
        t = u_max
        f = exit_face(ray_o, ray_d, x, x + l)
        n = get_rope(n, f)  # Source calls this CHILD(n, f), but it retrieves the neighbor pointer
```

**GPU Texture Encoding (Optional Implementation Detail):**
* Encoded in an 8-bit RGBA 3D texture [S5].
* Each node occupies 8 consecutive texels in the x-direction [S5].
* **Alpha Channel (A):**
  * $A=1.0$: Inner node.
  * $A=0.5$: Leaf/Data node.
  * $A=0.0$: Empty node.
* **RGB Channel:**
  * Inner nodes: RGB points to the first of 8 children [S5].
  * Leaf nodes: RGB points to leaf info (data pointer + 6 neighbor pointers) [S5].
  * Neighbor pointers use the Alpha value to encode the octree level of the neighbor [S5].

## Subtopics

### Tree Graph Gp and Neighbor Graph G3
A variant that optimizes memory by storing only 3 explicit neighbor pointers instead of 6, relying on index arithmetic for the others [S6, unofficial]. It is chosen when memory bandwidth is constrained but fast neighbor lookup is still required [S6, unofficial]. See [CanvoX](11339-canvox.md) for implementation details.

## Operating characteristics
* **Memory:** Increases memory requirement by approximately 6x compared to a standard octree due to the storage of 6 neighbor pointers per leaf [S1, unofficial].
* **Time Complexity:** Traversal complexity drops to $O(\log_x(n))$ [S1, unofficial]. It enables direct jumps to object-space neighbors without backtracking or parent pointers [S1, unofficial].
* **Strengths:** Eliminates the need for explicit stacks or recursion on the GPU, which are difficult to implement due to variable stack sizes and memory limits [S1, unofficial]. Accelerates ray traversal significantly by avoiding up/down tree traversals [S3, unofficial].
* **Limitations:** Cannot use DAG transformations (compression) [S3, unofficial]. Construction requires pre-processing or on-the-fly generation per frame [S5].

## Background
* **Origin:** Introduced by Popov (2007) and Gobetti (2008) [S1, unofficial]. The technique is based on rope trees by Havran et al. [HBZ98], with Gobbetti et al. [GMG08] adapting it for sparse voxel octrees [S2].
* **History:** Rope trees were originally developed for ray tracing [S2][S3, unofficial]. Gobbetti et al. [GMG08] extended the concept to sparse voxel octrees for volume rendering [S2].
* **Usage:** Used in GPU-based volume rendering frameworks to accelerate traversal of large-scale volumetric datasets [S2, S5].

## Sources
[S1] Rendering Large Volumetric, https://forceflow.be/wp-content/uploads/2012/02/vr_overview.pdf, fetched 2026-10-24 (unofficial)
[S2] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S3] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
[S4] PDF Fast Parallel Surface and Solid Voxelization on GPUs, https://www.michael-schwarz.com/research/publ/files/vox-siga10.pdf, fetched 2026-10-27
[S5] PDF A single-pass GPU ray casting framework for interactive out-of-core ..., https://www.crs4.it/vic/data/papers/cgi2008-movr.pdf, fetched 2026-10-29
[S6] CanvoX: High-resolution VR Painting in Large Volumetric Canvas, https://archive.org/details/arxiv-1704.02724, fetched 2026-10-29 (unofficial)
