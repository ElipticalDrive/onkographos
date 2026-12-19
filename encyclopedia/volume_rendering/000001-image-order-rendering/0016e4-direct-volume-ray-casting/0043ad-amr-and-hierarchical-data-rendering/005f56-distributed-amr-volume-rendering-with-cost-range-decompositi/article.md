# Distributed AMR Volume Rendering with Cost-Range Decomposition

Also called: Cost-range Decomposition, Distributed Texture-Based Slicing, Kreylos et al. (2002) method, Remote Interactive AMR Rendering Framework, Remote Interactive Rendering Framework, Slicing-Based AMR Rendering, Texture-Based AMR Volume Rendering

## Overview
Distributed AMR Volume Rendering with Cost-Range Decomposition is a framework for remote, interactive volume rendering of Adaptive Mesh Refinement (AMR) data [S1, S4, unofficial]. It solves the problem of efficiently distributing heterogeneous, view-dependent AMR hierarchies across multiple processing nodes to achieve perfect load balancing [S2, unofficial]. It distinguishes itself from sibling methods like [Domain Block Decomposition](11062-amr-and-hierarchical-data-rendering.md) by prioritizing computational load balance over memory efficiency, using a view-dependent cost interval splitting strategy rather than static spatial partitioning [S2, unofficial].

## How it works
### Inputs and Outputs
*   **Input:** An AMR dataset (typically Berger-Colella format) and a current camera viewpoint [S1, S3, S4, unofficial].
*   **Output:** A composite image rendered across $n$ distributed nodes [S2, unofficial].

### Data Structures
1.  **Homogenized k-d Tree:**
    *   The AMR hierarchy is partitioned into blocks of constant resolution [S1, S4, unofficial].
    *   Each node in the k-d tree stores a `cost` field [S2, unofficial].
    *   **Leaf Node:** Represents a grid patch of constant resolution. `cost` is the estimated rendering cost of that patch [S2, unofficial].
    *   **Interior Node:** `cost` is the sum of the `cost` fields of its two children [S2, unofficial].
    *   Leaves are represented as intervals with width equal to their `cost` [S2, unofficial].
    *   These intervals are stacked in back-to-front rendering order [S2, unofficial].

### Steps
1.  **Resample Data:** Resample the AMR data to a node-centered format [S3, unofficial].
2.  **Homogenize Hierarchy:** Partition the AMR hierarchy into blocks of constant resolution using a k-d tree [S1, S4, unofficial].
3.  **Estimate Cost:** Calculate the estimated rendering cost for each leaf [S2, unofficial]. The cost of rendering a grid patch is roughly proportional to the number of cells it contains and to the projected size of each cell, ignoring perspective foreshortening [S2, unofficial]. Formula: $Cost \propto N_{cells} \times S_{projected}$, where $N_{cells}$ is the number of cells and $S_{projected}$ is the projected size [S2, unofficial].
4.  **Decompose Cost Range:** Determine the back-to-front rendering order of the k-d tree leaves based on the current viewpoint [S2, unofficial]. Split the total cost interval into $n$ equal-sized sub-intervals, where $n$ is the number of rendering nodes [S2, unofficial]. Assign a leaf to node $i$ if at least half of its cost interval lies within sub-interval $i$ [S2, unofficial].
5.  **Distribute Data:** Distribute the resulting blocks of constant resolution among the processors according to the assignment [S1, S4, unofficial]. This may result in data duplication if grid patches from the same original grid are assigned to multiple nodes [S2, unofficial].
6.  **Render:** Each node renders its assigned blocks using either texture-based hardware-accelerated slicing [S1, S3, S4, unofficial] or software-based cell-projection rendering [S1, S4, unofficial]. If using texture-based rendering, adapt slice spacing and correct opacity to handle varying resolution levels [S3, unofficial]. During rendering, all decisions about traversing or skipping parts of the k-d tree are made during back-to-front traversal without requiring additional communication between nodes [S2, unofficial].
7.  **Composite:** Composite partial images in order of increasing node index [S2, unofficial]. Because of the cost-range assignment, no grid patch rendered by node $i$ can be occluded by any grid patch rendered by node $i-1$, and no grid patch rendered by node $i$ can occlude any grid patch rendered by node $i+1$ [S2, unofficial]. Use a binary tree compositing algorithm requiring $\lceil \log_2 n \rceil$ compositing rounds for $n$ nodes [S2, unofficial]. In each round, a node either sends its image to another node, receives an image and composites it into its own image, or is idle [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class KDNode:
    def __init__(self, is_leaf=False, cost=0.0, left=None, right=None, data=None):
        self.is_leaf = is_leaf
        self.cost = cost
        self.left = left
        self.right = right
        self.data = data  # grid patch metadata

def build_homogenization_kdtree(amr_data):
    # Partition AMR hierarchy into blocks of constant resolution using a k-d tree [S1, S4, unofficial]
    # Returns root KDNode with leaves representing grid patches
    pass

def compute_costs(root, viewpoint):
    # Cost is proportional to number of cells and projected size, ignoring perspective foreshortening [S2, unofficial]
    # Formula: Cost = N_cells * S_projected
    def visit(node):
        if node.is_leaf:
            node.cost = node.data.num_cells * node.data.projected_size_orthographic
        else:
            visit(node.left)
            visit(node.right)
            node.cost = node.left.cost + node.right.cost
    visit(root)
    return root

def is_further(node, viewpoint):
    # Compare distance of node's bounding box center to viewpoint [G]
    return node.data.center.distance_to(viewpoint) > 0.0

def traverse_and_assign(node, current_cumulative_cost, node_id, interval_start, interval_end, leaves_to_render):
    # Back-to-front traversal without communication [S2, unofficial]
    if node.is_leaf:
        leaf_start = current_cumulative_cost
        leaf_end = current_cumulative_cost + node.cost
        # Assign if at least half of the leaf's cost interval lies within the node's sub-interval
        overlap_start = max(leaf_start, interval_start)
        overlap_end = min(leaf_end, interval_end)
        if overlap_end - overlap_start >= node.cost / 2.0:
            leaves_to_render.append(node)
        return leaf_end
    else:
        # Visit further child first for back-to-front order
        if is_further(node.right, viewpoint):
            current_cumulative_cost = traverse_and_assign(node.right, current_cumulative_cost, node_id, interval_start, interval_end, leaves_to_render)
            current_cumulative_cost = traverse_and_assign(node.left, current_cumulative_cost, node_id, interval_start, interval_end, leaves_to_render)
        else:
            current_cumulative_cost = traverse_and_assign(node.left, current_cumulative_cost, node_id, interval_start, interval_end, leaves_to_render)
            current_cumulative_cost = traverse_and_assign(node.right, current_cumulative_cost, node_id, interval_start, interval_end, leaves_to_render)
        return current_cumulative_cost

def distributed_amr_rendering(AMR_data, viewpoint, num_nodes):
    # Step 1: Resample to node-centered format [S3, unofficial]
    node_centered_data = resample_to_node_centered(AMR_data)

    # Step 2 & 3: Homogenize hierarchy and estimate costs
    kdtree = build_homogenization_kdtree(node_centered_data)
    kdtree = compute_costs(kdtree, viewpoint)
    total_cost = kdtree.cost

    partial_images = {}
    interval_size = total_cost / num_nodes

    # Step 4 & 5 & 6: Each node independently traverses, assigns, and renders [S2, unofficial]
    for node_id in range(num_nodes):
        interval_start = node_id * interval_size
        interval_end = (node_id + 1) * interval_size
        leaves_to_render = []
        traverse_and_assign(kdtree, 0.0, node_id, interval_start, interval_end, leaves_to_render)

        # Render assigned leaves using texture-based slicing or cell-projection [S1, S3, S4, unofficial]
        # Adapt slice spacing and correct opacity for varying resolutions [S3, unofficial]
        image = create_zero_alpha_image(viewport_width, viewport_height)
        for leaf in leaves_to_render:
            slice_data = leaf.generate_slice(viewpoint)
            image = alpha_blend_over(slice_data, image)
        partial_images[node_id] = image

    # Step 7: Composite partial images in order of increasing node index [S2, unofficial]
    # Binary tree compositing requires ceil(log2(num_nodes)) rounds
    current_images = list(partial_images.values())
    while len(current_images) > 1:
        next_round = []
        for i in range(0, len(current_images), 2):
            if i + 1 < len(current_images):
                # Composite: earlier node (further back) receives later node (closer)
                combined = alpha_blend_over(current_images[i+1], current_images[i])
                next_round.append(combined)
            else:
                next_round.append(current_images[i])
        current_images = next_round
    return current_images[0]

def resample_to_node_centered(AMR_data):
    # Resample AMR data to node-centered format [S3, unofficial]
    return AMR_data.to_node_centered()

def create_zero_alpha_image(width, height):
    # Initialize an RGBA buffer with zero opacity [G]
    return [[(0.0, 0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]

def alpha_blend_over(src, dst):
    # Standard over compositing: dst = src * alpha + dst * (1 - alpha) [G]
    result = []
    for y in range(len(dst)):
        row = []
        for x in range(len(dst[y])):
            s = src[y][x]
            d = dst[y][x]
            a = s[3]
            r = s[0]*a + d[0]*(1.0-a)
            g = s[1]*a + d[1]*(1.0-a)
            b = s[2]*a + d[2]*(1.0-a)
            row.append((r, g, b, 1.0))
        result.append(row)
    return result
```

### Parameters and Edge Cases
*   **Number of Nodes ($n$):** Determines the granularity of cost intervals [S2, unofficial].
*   **Cost Estimation Accuracy:** Perfect load balancing depends on accurate cost estimates [S2, unofficial].
*   **Viewpoint Changes:** Changing viewpoints alters the back-to-front order, causing grid patches to change assignment [S2, unofficial].
*   **Memory Efficiency:** Poor memory efficiency is a known pitfall [S2, unofficial]. Grid patches from the same grid may be assigned to multiple nodes, forcing each to load all associated data [S2, unofficial]. After several viewpoint changes, the entire dataset might be replicated at every node [S2, unofficial].

## Subtopics

### [Heuristic Partitioning for Texture-Based Volume Rendering](17571-heuristic-partitioning-for-texture-based-volume-rendering.md)
This method partitions Berger-Colella AMR data into homogeneous resolution regions to enable texture-based, hardware-accelerated volume rendering. It distinguishes itself from k-d tree-based or cost-range decomposition approaches by using a heuristic based on refining grid placement assumptions to minimize the total number of constant-resolution blocks. This reduction in block count is specifically beneficial for single-machine rendering scenarios where overhead from managing numerous small textures is detrimental.

## Operating characteristics
*   **Load Balancing:** Achieves perfect load balancing during rendering if cost estimates are accurate [S2, unofficial].
*   **Memory Efficiency:** Poor. Data duplication is common, especially with viewpoint changes [S2, unofficial].
*   **Compositing Time:** Comparable to Domain Block Decomposition [S2, unofficial].
*   **Communication:** Minimal during rendering (decisions made locally during traversal). Compositing requires $\lceil \log_2 n \rceil$ rounds of communication [S2, unofficial].
*   **Strengths:** Excellent load balancing, simple compositing logic due to ordered assignment [S2, unofficial].
*   **Limitations:** High memory usage due to data replication, sensitive to viewpoint changes [S2, unofficial].
*   **When to Use:** When load balancing is critical and memory bandwidth/storage is not a bottleneck [S2, unofficial].
*   **When Not to Use:** When memory efficiency is paramount or when viewpoint changes are frequent and data replication is costly [S2, unofficial].

## Background
The method was introduced by Kreylos et al. in 2002 as part of a framework for remote, interactive rendering of AMR data [S1, S4, unofficial]. It builds on earlier work by Weber et al. (2003a, 2003b) who compared various AMR partitioning strategies [S1, S4, unofficial]. The framework consists of a lightweight viewer and a renderer running on remote machines [S1, S4, unofficial]. It has been used in applications such as Virtual Director and CAVE for rendering astrophysical data sets like 'The First Star of the Universe' [S3, unofficial].

## Sources
[S1] Visualization Tools for Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc894061/, fetched 2026-10-26 (unofficial)
[S2] Remote Interactive Direct Volume Rendering of AMR Data, https://www.osti.gov/servlets/purl/799586, fetched 2026-10-26 (unofficial)
[S3] Visualization Tools for Adaptive Mesh Refinement Data, https://www.vacet.org/publications/AMRVisJune2007.pdf, fetched 2026-10-27 (unofficial)
[S4] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
