# View-Dependent Working Set Generation

Also called: Adaptive octree refinement, Incremental refinement procedure, Out-of-core octree cut generation

## Overview
View-Dependent Working Set Generation is an incremental refinement procedure that constructs a view-dependent working set (the "cut") from a sorted set of visible non-empty octree nodes initialized with the root [S1]. It solves the problem of rendering large datasets that exceed available memory by selecting nodes based on their projected screen size and transfer function opacity, ensuring fine resolution near the camera and coarse resolution farther away [S2]. Unlike static LOD schemes, it performs a breadth-first traversal to maintain the cut from frame to frame, hiding I/O latency through asynchronous data loading [S1, S2].

## How it works
**Inputs:**
*   Root node of the out-of-core octree [S1, S2].
*   Camera parameters (position, projection matrix, view frustum planes) [S2].
*   GPU memory budget (maximum number of bricks/voxels $n_{\text{max}}$) [S2].
*   Transfer function (for opacity estimation) [S1, S2].
*   Asynchronous data loader (to fetch node data from disk/system memory) [S1].

**Outputs:**
*   A set of leaf nodes (the "cut") representing the current view-dependent working set [S1, S2].
*   Updated GPU texture cache containing the data for these nodes [S1].

**Data Structures:**
*   **Cut:** A list or queue of octree nodes currently in the working set [S2].
*   **CPU Cache:** A system memory pool acting as a level-2 cache, managed with LRU policy, storing recently accessed node data to avoid disk I/O [S1].
*   **GPU Texture Cache:** A preallocated 3D texture pool managed as a block pool [S1].
    *   *Value Texture:* 16-bit single channel [S1].
    *   *Gradient Texture:* RGBA8 format (RGB: normalized gradients, A: gradient norm) [S1].
*   **Summed-Area Table (SAT):** Precomputed table used to estimate block opacity based on min/max values and transfer function [S1, S2].

**Steps:**

1.  **Initialization:** Initialize the `cut` with the octree root node [S1, S2].
2.  **Breadth-First Traversal & Sorting:** Perform a breadth-first traversal of the octree starting from the root to identify candidate nodes [S2]. Sort the nodes in the `cut` by decreasing projected screen-space size of their bounding spheres [S2].
3.  **Node Evaluation (for each node in sorted order):**
    *   **Frustum Culling:** Check if the node's bounding sphere intersects the view frustum (defined by six planes) [S2]. Bricks outside the frustum are excluded from the tree-cut [S2].
    *   **Empty/Transparent Check:** Determine if the node contains relevant data [S1, S2]. For isosurface rendering, a node is non-empty if the isovalue lies within $[min, max]$ of the cell values [S1]. For volume rendering, use the SAT of the transfer function opacity: calculate the difference of table entries for the minimum and maximum block values [S1]. If the result indicates negligible opacity, the node is transparent/empty [S1, S2].
    *   **Projected Size Calculation:** Compute the projected size of the node's bounding sphere on the image plane [S2]. Let $O$ be the center of the bounding sphere, $R$ its radius [S2]. Let $P$ be the camera position. Let $\alpha = \angle OPA = \angle BPO$, where $A$ and $B$ are points on the sphere tangent to the view rays from $P$ [S2]. The projected size is the distance $|A'B'|$ on the image plane [S2].
    *   **Refinement Decision:** If the node is too coarse (projected size > threshold, e.g., voxel projects to > 1 pixel) AND is non-empty AND inside frustum: request children data asynchronously [S1, S2]. If data is immediately available in CPU/GPU cache, replace the node with its non-empty children in the `cut` [S1, S2]. If the node is too fine (projected size < threshold, e.g., too far from camera): collapse the node by replacing it with its parent (a low-pass filtered version) [S2].
    *   **Terminal Conditions:** A node becomes terminal if it is empty/transparent, outside the frustum, adequately refined (projected size $\approx$ 1 pixel), no more space is available in the GPU cache, or data is not currently available in-core [S1, S2].
4.  **GPU Cache Update:** Incrementally update the GPU texture cache using standard sub-image copy calls to move data for the refined nodes [S1]. Due to temporal/spatial coherence, only a small number of nodes are updated per frame [S1].
5.  **Termination:** Stop when all nodes in the `cut` are adequately refined, no more GPU space is available, or no data is available for further refinement [S1, S2]. Refinement continues only if data is immediately available, as asynchronous access hides latency [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_working_set(root, camera, gpu_budget, transfer_function, loader):
    cut = [root]
    while True:
        cut.sort(key=lambda n: compute_projected_size(n, camera), reverse=True)
        next_cut = []
        total_voxels = 0
        for node in cut:
            # 1. Frustum Culling
            if not intersects_frustum(node.bounding_sphere, camera.frustum_planes):
                continue
            # 2. Empty/Transparent Check using SAT
            min_val, max_val = node.get_min_max_values()
            opacity = transfer_function.sat_difference(min_val, max_val)
            if opacity < 1e-6:  # [G] negligible opacity threshold
                continue
            # 3. Projected Size Calculation
            proj_size = compute_projected_size(node, camera)
            # 4. Refinement/Collapse Decision
            if proj_size > 1.0:  # [G] threshold: voxel projects to > 1 pixel
                children = node.get_children()
                valid_children = [c for c in children 
                                  if transfer_function.sat_difference(c.get_min_max_values()) >= 1e-6
                                  and intersects_frustum(c.bounding_sphere, camera.frustum_planes)]
                # Refine only if data is immediately available
                if loader.is_available(valid_children):
                    next_cut.extend(valid_children)
                    total_voxels += sum(c.voxel_count for c in valid_children)
                    continue
            elif proj_size < 0.5:  # [G] threshold: too far from camera
                if node.parent is not None:
                    next_cut.append(node.parent)
                    total_voxels += node.parent.voxel_count
                    continue
            next_cut.append(node)
            total_voxels += node.voxel_count
        cut = next_cut
        # Termination: budget exceeded or no more data available
        if not cut or total_voxels > gpu_budget:
            break
        if not loader.has_pending_data():
            break
    # Update GPU cache incrementally
    update_gpu_cache(cut, loader)
    return cut

def compute_projected_size(node, camera):
    O, R = node.bounding_sphere.center, node.bounding_sphere.radius
    P = camera.position
    dist = math.sqrt(sum((O[i]-P[i])**2 for i in range(3)))
    sin_alpha = R / dist
    alpha = math.asin(min(1.0, sin_alpha))
    return 2.0 * camera.focal_length * math.tan(alpha)

def intersects_frustum(sphere, planes):
    for plane in planes:
        if dot(plane.normal, sphere.center) - plane.d < -sphere.radius:
            return False
    return True

def update_gpu_cache(cut, loader):
    for node in cut:
        loader.upload_block(node.data, node.texture_offset)
```

## Subtopics

### [Out-of-Core View-Dependent Refinement](23153-out-of-core-view-dependent-refinement.md)
Uses memory-mapped file access to page in active nodes, decoupling refinement and rendering to hide I/O latency more effectively than explicit caching.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of nodes in the cut, plus the cost of sorting and asynchronous I/O [S1, S2].
*   **Memory Complexity:** Bounded by the GPU budget $n_{\text{max}}$ plus the CPU cache size [S1, S2]. The CPU cache acts as a level-2 cache, reducing disk I/O [S1].
*   **Performance:** Effective for interactive rendering of large datasets. Asynchronous loading hides disk latency. The shallow octree (due to large brick granularity) allows fast cut updates [S2].
*   **Strengths:** View-dependent resolution, handles out-of-core data, integrates transfer function opacity [S1, S2].
*   **Limitations:** Requires asynchronous I/O infrastructure. Performance depends on data locality and coherence [S1]. Precision issues may arise in projected size calculation if not using bounding sphere proxy [S2].

## Background
Originating from out-of-core volume rendering frameworks, this method addresses the limitation of fixed-resolution rendering for datasets larger than GPU memory [S1, S2]. It builds on earlier work in adaptive octree traversal [S1, S2]. The use of summed-area tables for opacity estimation and bounding spheres for projected size calculation are key innovations for accurate view-dependent selection [S1, S2].

## Sources
[S1] A single-pass GPU ray casting framework for interactive out-of-core ..., https://www.crs4.it/vic/data/papers/cgi2008-movr.pdf, fetched 2026-10-29
[S2] Octree Rasterization: Accelerating High-Quality Out-of-Core GPU Volume ..., https://sci-hub.box/storage/zero/3086/f2caa0659edaac57f75d9572dc95e2ac/baoquanliu2013.pdf, fetched 2026-10-31
