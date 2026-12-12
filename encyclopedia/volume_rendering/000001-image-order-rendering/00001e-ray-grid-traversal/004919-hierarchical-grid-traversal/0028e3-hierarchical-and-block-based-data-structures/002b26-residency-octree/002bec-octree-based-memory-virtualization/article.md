# Octree-based memory virtualization

Also called: Crassin et al. Octree-based memory virtualization, Interactive Visualization via Memory Mapping

## Overview
Octree-based memory virtualization is an out-of-core rendering technique for multi-channel volume datasets that uses operating system memory mapping to load octree nodes and bricks on demand [S1, unofficial][S2, unofficial]. It stores culling metadata and channel information in octree nodes, and supports a homogeneous optimization where nodes store average brick values instead of cache pointers when all voxels match within a threshold [S1, unofficial]. Breadth-first tree storage enables progressive loading and fast recursive refinements [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Multi-channel volume dataset stored on disk; octree structure where nodes and bricks store information for up to $n$ channels [S1, unofficial].
*   **Output:** Rendered image with channels mixed via alpha blending [S1, unofficial].

**Data Structures:**
*   **Octree Nodes:** Store culling metadata and pointers to bricks [S1, unofficial][S2, unofficial]. For multi-channel data, a node is marked homogeneous only if its corresponding bricks in *all* channels are homogeneous [S1, unofficial].
*   **Bricks:** Store voxel data for up to $n$ channels [S1, unofficial].
*   **Homogeneous Optimization:** If a brick is homogeneous (all voxels contain the same value up to a user-defined threshold), the node stores the average value of the brick instead of a pointer to the brick’s location in the brick cache [S1, unofficial].

**Parameters:**
*   **$n$ (Number of Channels):** Implementation-defined and cannot be changed at run-time [S1, unofficial]. In practice, limited to 4 because GPU texture formats are limited to four components [S1, unofficial].

**Algorithm Steps:**
1.  **Memory Mapping:** Map the binary data files containing the octree and bricks to virtual memory using the OS-provided `mmap` function [S2, unofficial]. This avoids loading the entire structure into physical memory, ensuring efficient use of physical memory by only loading parts actually rendered during tree traversals [S2, unofficial].
2.  **Tree Traversal:** Traverse the octree [S2, unofficial]. Since the trees are stored breadth-first, this progressive loading enables fast recursive refinements [S2, unofficial].
3.  **Culling:** For each child of the current node, perform culling tests. Ignore children that do not pass [S2, unofficial].
4.  **Homogeneity Check:** Determine if the current node's bricks are homogeneous across all $n$ channels [S1, unofficial].
5.  **Data Access:**
    *   If homogeneous: Retrieve the stored average value [S1, unofficial].
    *   If not homogeneous: Access the brick via its pointer in the brick cache [S1, unofficial].
6.  **Rendering:** Render the leaf nodes (e.g., as splats or rays) using the loaded data [S2, unofficial].
7.  **Adaptive Refinement:** If the current frame rate is too low, smoothly increase the minimum regular splat size ($\delta_r$) and minimum boundary splat size ($\delta_b$) to reduce rendering load [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume_octree(root_node, n_channels, data_files):
    # Map files to virtual memory using OS mmap [S2, unofficial]
    virtual_memory = None  # OS mmap call [G]
    delta_r = 1.0  # Minimum regular splat size in pixels [S2, unofficial]
    delta_b = 1.0  # Minimum boundary splat size in pixels [S2, unofficial]
    current_frame_rate = 60.0  # Measured frame rate [G]
    threshold = 30.0  # Target frame rate threshold [G]
    traverse_tree(root_node, virtual_memory, n_channels, delta_r, delta_b, current_frame_rate, threshold)

def traverse_tree(node, virtual_memory, n_channels, delta_r, delta_b, current_frame_rate, threshold):
    # Adaptive refinement check [S2, unofficial]
    if current_frame_rate < threshold:
        delta_r = delta_r * 1.1  # Smoothly increase splat size [G]
        delta_b = delta_b * 1.1  # Smoothly increase splat size [G]

    for child in node.children:
        # Perform culling tests against view frustum and other criteria [S2, unofficial]
        # Implementation-specific culling logic [G]
        if True:  # Culling passes [G]
            if child.is_leaf:
                render_leaf(child, virtual_memory, n_channels, delta_r, delta_b)
            else:
                traverse_tree(child, virtual_memory, n_channels, delta_r, delta_b, current_frame_rate, threshold)

def render_leaf(leaf, virtual_memory, n_channels, delta_r, delta_b):
    # Check homogeneity for all n channels [S1, unofficial]
    is_homogeneous = True
    average_values = []
    for c in range(n_channels):
        brick = leaf.bricks[c]
        # Check if all voxels in brick match within threshold [S1, unofficial]
        # Implementation-specific homogeneity check [G]
        if True:  # Brick is homogeneous [G]
            average_values.append(brick.average_value)
        else:
            is_homogeneous = False
            break

    if is_homogeneous:
        data = average_values
    else:
        # Access brick data via mapped memory pointer [S1, unofficial]
        data = leaf.brick_pointers[c]  # Implementation-specific access [G]

    # Render leaf node (e.g., splatting or ray marching) [S2, unofficial]
    # Implementation-specific rendering logic [G]
```

## Subtopics

### [Octree-based out-of-core volume rendering](5171-octree-based-out-of-core-volume-rendering.md)
Extends this method to support multiple visible channels by storing pointers and culling metadata in each node. Enforces whole subtree residency, leading to higher memory footprint and worse performance for multiple channels compared to the Residency Octree. Choose when explicit octree traversal and full path residency are acceptable for the target hardware.

### [Virtual Memory Volume Rendering](16077-virtual-memory-volume-rendering.md)
Uses a virtual memory scheme with arbitrary packing and no pre-computed 3D hierarchy, avoiding the need to hold the entire path from leaf to root in GPU memory required by this method. Choose when petascale data streams require decoupled hierarchy construction and sample access time.

## Operating characteristics
*   **Memory Efficiency:** High efficiency for physical memory usage because only parts of the data structure actually rendered during tree traversals are loaded into physical memory [S2, unofficial].
*   **Performance:** Fast recursive refinements are enabled by the breadth-first storage of the trees [S2, unofficial].
*   **Limitations:** The number of channels is limited to 4 due to GPU texture format constraints [S1, unofficial].
*   **Adaptivity:** Supports adaptive refinement by adjusting splat sizes based on frame rate [S2, unofficial].

## Background
The method was introduced by Crassin et al. [CNLE09] as a scheme for out-of-core rendering [S1, unofficial]. It has been implemented in the Voreen volume rendering framework [DLJL22] [S1, unofficial]. Brix et al. [BPH14] extended this approach to multi-channel data sets [S1, unofficial].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] PDF TetSplat: Real-time Rendering and Volume Clipping of Large ... - Museth, https://ken.museth.org/Publications_files/Museth-Lombeyda_VIS04.pdf, fetched 2026-10-28 (unofficial)
