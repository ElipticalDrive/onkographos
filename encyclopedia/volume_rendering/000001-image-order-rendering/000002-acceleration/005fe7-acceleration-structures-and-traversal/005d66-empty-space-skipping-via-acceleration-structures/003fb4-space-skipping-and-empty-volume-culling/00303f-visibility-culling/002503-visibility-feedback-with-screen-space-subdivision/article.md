# Visibility Feedback with Screen Space Subdivision

Also called: Occlusion Culling Feedback, Visibility Feedback for Occlusion Culling, Visibility-based Node Refinement

## Overview
Visibility Feedback with Screen Space Subdivision is a technique for optimizing out-of-core volume rendering by using visibility information gathered during the current frame to prevent the loading and refinement of occluded data in subsequent frames [S1]. It solves the inefficiency of standard early ray termination, which only discovers occluded areas at rasterization time after the data has already been loaded into the GPU working set [S1]. Unlike [Early Termination and Probabilistic Path Control](1791-early-termination-and-probabilistic-path-control.md) which stops computation mid-ray, this method prevents the computation and memory allocation for occluded nodes entirely by feeding back visibility status to the loader [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An octree data structure representing the volume, where nodes have 3D bounding boxes and projected 2D screen-space bounding rectangles [S1]. A budget of visibility queries per frame [S1].
*   **Output:** A refined list of visible nodes for the next frame's loading cycle, and a partitioned screen tile list for interleaved rendering and querying [S1].

**Data Structures:**
*   **Octree Node:** Contains a 3D bounding box, a visibility flag (boolean), and a projected 2D screen-space bounding rectangle (min_x, min_y, max_x, max_y) [S1].
*   **Visibility Query List:** A list of non-empty leaf nodes selected for occlusion testing [S1].
*   **Screen Tile List:** A list of 2D rectangles partitioning the viewport, generated via binary space subdivision [S1].

**Parameters:**
*   **Visibility Threshold ($T_{vis}$):** The number of visible pixels below which a node is marked as not visible. Typical value: 4 pixels [S1].
*   **Visibility Incorporation Delay ($D_{vis}$):** The number of frames between querying a node and using its visibility status for refinement. $D_{vis} = N + 1$, where $N$ is the number of screen partitions. Typical value: 2 to 4 frames [S1].

**Algorithm Steps:**

1.  **Depth Buffer Population:** During the volume rendering pass, the fragment shader writes the depth of the last visited sample into the depth buffer [S1].
2.  **Screen Space Subdivision:**
    a. Collect the 2D screen-space bounding rectangles of all non-empty leaf nodes in the current working set [S1].
    b. Recursively partition the screen into tiles using a 2D binary space subdivision to separate the nodes into subsets [S1].
    c. At each subdivision step, place a split plane along one of the axes at the position that separates the set of rectangles into two equally sized subsets [S1].
    d. Select one of the two resulting tiles as the "queried subset" and continue subdividing only that tile until its size falls below a threshold or the query budget is met [S1].
    e. Alternate the selection of the queried halfspace at each frame to ensure all nodes are covered over a minimum number of frames ($N$) [S1].
    f. Generate a final list of tiles partitioning the viewport and a list of blocks whose projection is entirely contained within one of the tiles [S1].
3.  **Interleaved Rendering and Querying:**
    a. Issue rendering commands for each tile in the partitioned list [S1].
    b. Immediately after issuing the rendering command for the first tile, issue occlusion queries for the bounding boxes of the non-empty leaf nodes contained in the "queried subset" of that tile [S1].
    c. This interleaving exploits the delay in occlusion query results, allowing the GPU to process queries while rasterizing other tiles [S1].
4.  **Visibility Propagation:**
    a. After the frame completes, retrieve the occlusion query results [S1].
    b. For each queried leaf node, if the number of visible pixels is less than $T_{vis}$, mark the node as **Not Visible**; otherwise, mark it as **Visible** [S1].
    c. Propagate visibility up the octree: An inner node is marked **Visible** if at least one of its children is marked **Visible** [S1].
5.  **Refinement for Next Frame:**
    a. Initialize the refinement set for the next frame with the octree root [S1].
    b. During the refinement cycle, only refine nodes that were marked as **Visible** in the previous frame (accounting for the delay $D_{vis}$) [S1].
    c. Do not load or refine nodes marked as **Not Visible** [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def visibility_feedback_frame(octree_nodes, query_budget, viewport_w, viewport_h, vis_threshold=4):
    # Step 1: Gather projected bounding boxes of non-empty leaves
    leaf_rects = []
    for node in octree_nodes:
        if node.is_leaf() and not node.is_empty():
            leaf_rects.append((node.id, node.projected_rect))

    # Step 2: Screen Space Subdivision
    # Recursively partition screen to separate queried nodes
    tiles, queried_nodes = partition_screen(leaf_rects, query_budget, viewport_w, viewport_h)

    # Step 3: Interleaved Rendering and Querying
    render_commands = []
    for tile in tiles:
        render_commands.append(("render_tile", tile))
        if tile in queried_nodes:
            for node_id in queried_nodes[tile]:
                render_commands.append(("occlusion_query", node_id, octree_nodes[node_id].bounding_box))

    # Step 4: Visibility Propagation (executed after frame completion)
    next_visibility = {}
    # Retrieve results from the GPU pipeline after rasterization completes
    query_results = fetch_occlusion_results(render_commands)

    for node_id, rect in leaf_rects:
        visible_pixels = query_results.get(node_id, 0)
        next_visibility[node_id] = visible_pixels >= vis_threshold

    # Propagate up the tree
    for node in octree_nodes:
        if node.is_leaf():
            continue
        children_visible = any(next_visibility.get(child.id, False) for child in node.children)
        next_visibility[node.id] = children_visible

    return next_visibility, render_commands

def partition_screen(rects, budget, w, h):
    # Base case: budget exhausted or no rectangles left
    if not rects or budget <= 0:
        return [], {}
    
    # Split list into two equally sized subsets
    mid = len(rects) // 2
    subset_a = rects[:mid]
    subset_b = rects[mid:]
    
    # Place split plane along x-axis separating the two subsets
    split_x = (max(r.min_x for r in subset_a) + min(r.max_x for r in subset_b)) / 2
    tile_a = (0, 0, split_x, h)
    tile_b = (split_x, 0, w, h)
    
    # Select one tile as the queried subset
    queried_subset = subset_a
    
    # Recurse on the queried subset until budget is met or threshold reached
    if budget > len(queried_subset):
        sub_tiles, sub_queries = partition_screen(queried_subset, budget - len(queried_subset), w, h)
        return [tile_a] + sub_tiles, {tile_a: queried_subset} | sub_queries
    else:
        return [tile_a], {tile_a: queried_subset}

def fetch_occlusion_results(render_commands):
    # Standard GPU query retrieval mechanism
    results = {}
    for cmd in render_commands:
        if cmd[0] == "occlusion_query":
            node_id = cmd[1]
            # Hardware returns the number of visible pixels for the bounding box
            results[node_id] = cmd[2].visible_pixel_count
    return results
```

**Edge Cases and Pitfalls:**
*   **Pipeline Delay:** Occlusion query results are not available immediately due to the delay between issuing the query and processing by rasterizers [S1]. A straightforward implementation issuing queries for all rendered nodes is inefficient [S1]. The screen space subdivision interleaving mitigates this [S1].
*   **Visibility Threshold:** Setting $T_{vis}$ too low may cause premature culling of visible structures; setting it too high reduces the effectiveness of culling [S1].
*   **Latency:** The visibility information is incorporated with a delay of $N+1$ frames [S1].

## Operating characteristics
*   **Time Complexity:** The subdivision step adds overhead proportional to the number of non-empty leaves, but this is minimal as bounding boxes are already projected [S1]. The main cost is the occlusion queries, which are interleaved with rendering to hide latency [S1].
*   **Memory Complexity:** Reduces the GPU working set size significantly. In semitransparent cases, the working set is reduced by about 50% [S1]. In opaque cases, it is reduced by about 60% [S1]. Minimum texture memory occupation is about 475 octree bricks [S1].
*   **Performance:** On a 1024x1024 window, the average slowdown compared to 640x480 is a factor of 3, corresponding to the pixel increase [S1]. Isosurface rendering achieves 20 Hz average (40 Hz peak), while direct volume rendering achieves 12-30 Hz average (16 Hz peak) [S1].
*   **Strengths:** Prevents loading of occluded data, optimizing GPU memory and bandwidth [S1]. Effective for out-of-core rendering where data transfer is a bottleneck [S1].
*   **Limitations:** Requires a delay of 2-4 frames for visibility feedback to take effect [S1]. Less effective for highly semitransparent volumes where early ray termination is less efficient [S1].

## Background
This method was introduced in the context of interactive out-of-core volume rendering on GPUs [S1]. It addresses the limitations of standard early ray termination by incorporating visibility feedback into the data loading process [S1]. The technique was developed to optimize GPU memory resources and bandwidth by avoiding the refinement and data loading of occluded zones [S1].

## Sources
[S1] A single-pass GPU ray casting framework for interactive out-of-core ..., https://www.crs4.it/vic/data/papers/cgi2008-movr.pdf, fetched 2026-10-29
