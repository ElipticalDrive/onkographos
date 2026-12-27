# Active Cut Management

Also called: Active Cut Management with Merge/Split Queues, Adaptive voxelization via cut adaptation, View-dependent hierarchical LOD for volume rendering

## Overview
Active Cut Management is a view-dependent level-of-detail technique for volume rendering that dynamically maintains a set of octree nodes, called the "active cut," which covers the model space exactly once [S1]. It solves the problem of balancing visual fidelity against frame time and memory bandwidth constraints by performing merge and split operations on the hierarchy each frame [S1]. Unlike static multiresolution methods, it adapts the resolution distribution in real-time based on screen-space error metrics, ensuring texels approximate a single pixel size where possible [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A hierarchical data structure (e.g., octree) representing the volume; current camera parameters; frame time budget; texture memory limits; transfer function [S1].
*   **Output:** A set of leaf nodes (the active cut) to be rendered; updated texture memory state [S1].

**Data Structures:**
1.  **Octree Nodes:** Each node contains status flags indicating cut membership and leaf/non-leaf status [S1].
2.  **Priority Queues:** Two queues are constructed each frame: `Merge Queue` (parents of all nodes on the active cut, sorted by error) and `Split Queue` (nodes on the active cut, sorted by error) [S1].
3.  **Texture Cache:** Maintained in main memory and texture memory using a Least Recently Used (LRU) policy [S1].

**Error Metric:**
The priority for merge/split operations is determined by the maximum screen-space size of a node’s texels in pixel units [S1].
$$ E_{\text{node}} = \max(\text{screen\_space\_size\_of\_texels}) $$
Ideally, $E_{\text{node}} \approx 1$ pixel [S1].

**Algorithm Steps:**
1.  **Initialize Queues:** Construct the `Merge Queue` and `Split Queue` based on the current active cut and error metrics [S1].
2.  **Frame Time Budgeting:** Determine the maximum number of merges and splits allowed in the current frame, bounded by fill rate limits (number of nodes rendered) and bandwidth limits (disk to RAM, RAM to texture memory) [S1].
3.  **Process Splits:** Select the highest priority node from the `Split Queue` [S1]. If texture memory or frame rate limits are reached, a split is only performed if it is preceded by a merge that reduces overall error ($E_{\text{merge}} < E_{\text{split}}$) [S1]. If a split operation spans multiple frames (due to data loading from RAM/disk), monitor for higher-priority candidates; if another node has a higher error, stall the current split and begin splitting the new candidate immediately [S1].
4.  **Process Merges:** Select the highest priority node from the `Merge Queue` [S1].
5.  **Cull/Render:** Traverse the updated active cut hierarchically [S1]. Cull nodes outside the viewing frustum or with zero opacity according to the transfer function [S1]. Render the remaining nodes [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def active_cut_management(active_cut, frame_budget, texture_memory_limit, target_frame_rate):
    # 1. Construct priority queues based on current active cut [S1]
    merge_queue = []
    split_queue = []
    for node in active_cut:
        if node.is_leaf and node.parent is not None:
            merge_queue.append((node.parent.error, node.parent))
        else:
            split_queue.append((node.error, node))
    merge_queue.sort(key=lambda x: x[0], reverse=True)
    split_queue.sort(key=lambda x: x[0], reverse=True)

    # 2. Determine operation limits bounded by frame time budget, fill rate, and bandwidth [S1]
    # [Comment: Sources do not specify exact bandwidth-to-operation mapping formulas.]
    max_merges = 0
    max_splits = 0

    merges_performed = 0
    splits_performed = 0
    current_split_node = None

    # 3. Process splits and forced merges [S1]
    while splits_performed < max_splits and (split_queue or merge_queue):
        if current_split_node is None:
            if not split_queue:
                break
            candidate = split_queue.pop(0)[1]
        else:
            candidate = current_split_node

        # Check texture memory and frame rate limits [S1]
        # [Comment: Sources do not specify exact memory/rate calculation formulas.]
        exceeds_limits = False
        if exceeds_limits:
            if merge_queue:
                merge_err, merge_node = merge_queue[0]
                # Allowed only if merge followed by split reduces overall error [S1]
                if merge_err < candidate.error:
                    # [Comment: Sources do not specify exact merge implementation details.]
                    merges_performed += 1
                    active_cut = [n for n in active_cut if n != merge_node.parent] + [merge_node]
                    # Rebuild queues after merge [S1]
                    merge_queue = []
                    split_queue = []
                    for n in active_cut:
                        if n.is_leaf and n.parent: merge_queue.append((n.parent.error, n.parent))
                        else: split_queue.append((n.error, n))
                    merge_queue.sort(key=lambda x: x[0], reverse=True)
                    split_queue.sort(key=lambda x: x[0], reverse=True)
                    continue
                else:
                    break
            else:
                break

        # Check for higher priority split (multi-frame stall) [S1]
        if current_split_node is not None and split_queue and split_queue[0][0] > candidate.error:
            current_split_node = None
            continue

        # [Comment: Sources do not specify exact split implementation details.]
        splits_performed += 1
        current_split_node = None

    # 4. Process remaining merges [S1]
    while merges_performed < max_merges and merge_queue:
        merge_err, merge_node = merge_queue[0]
        if split_queue and split_queue[0][0] > merge_err:
            break
        # [Comment: Sources do not specify exact merge implementation details.]
        merges_performed += 1
        active_cut = [n for n in active_cut if n != merge_node.parent] + [merge_node]

    # 5. Cull and Render [S1]
    # [Comment: Sources describe hierarchical traversal, frustum culling, and transfer function opacity culling but do not provide code.]
    return active_cut
```

**Parameters:**
*   **Frame Time Budget:** The total time allowed for rendering and cut adaptation [S1]. It limits the number of nodes rendered and the number of merges/splits [S1].
*   **Texture Memory Limit:** The maximum size of texture memory available [S1]. Splits increase texture memory usage and frame time, restricting the number of splits performed per frame or forcing merges [S1].
*   **Target Frame Rate:** Used to calculate the frame time budget [S1].

**Edge Cases and Pitfalls:**
*   **Cache Misses:** Texture cache misses increase the cost of splits/merges [S1]. The LRU policy in main and texture memory affects performance [S1].
*   **Multi-frame Splits:** A split may not complete in a single frame [S1]. The system must handle stalling and re-prioritization if a better candidate appears [S1].
*   **Degenerate Input:** If the error metric cannot be calculated (e.g., empty volume), the cut remains static or defaults to root [G].

## Subtopics

### [Multi-Resolution Mesh Adaptation via Graph Cut](8960-multi-resolution-mesh-adaptation-via-graph-cut.md)
Maintains a consistent, multi-resolution tetrahedral mesh using a graph cut through a DAG of hierarchical segments. It guarantees crack-free topology and enables efficient out-of-core processing, differing from Active Cut Management's octree-based texel adaptation.

## Operating characteristics
*   **Time Complexity:** The number of operations is bounded by the frame time budget and memory bandwidth [S1].
*   **Memory Complexity:** Proportional to the number of nodes in the active cut and the texture memory required for their data [S1].
*   **Performance:** Tested on the Oxygen Post model (513,375 tetrahedra) [S1]. Performance is influenced by fill rate, bandwidth (disk/RAM/texture), and cache hit rates [S1].
*   **Strengths:** View-dependent refinement ensures high quality near the viewpoint; adapts to dynamic scenes; manages memory bandwidth explicitly [S1].
*   **Limitations:** Requires frequent data loading (RAM/disk) for splits; complex priority management; sensitive to cache misses [S1].
*   **When to Use:** Interactive visualization of large unstructured grids where view-dependent detail is critical and hardware bandwidth is a bottleneck [S1].
*   **When Not to Use:** Static scenes with no need for dynamic LOD; hardware with very limited texture memory or no disk-to-RAM bandwidth optimization [G].

## Background
Active Cut Management was introduced by Leven et al. in the context of interactive visualization of unstructured grids using hierarchical 3D structures [S1]. It builds on the concept of the "active cut" from view-dependent continuous level of detail for polygonal models, such as those by Xia and Varshney (1996), Duchaineau et al. (1997), Hoppe (1997), and Luebke and Erikson (1997) [S1]. The method was designed to handle the specific challenges of volume rendering, including texture memory constraints and the need for real-time adaptation [S1].

## Sources
[S1] Interactive Visualization of Unstructured Grids Using Hierarchical 3D Structures, https://web.eecs.umich.edu/~jjcorso/pubs/leven02unstructgrid.pdf, fetched 2026-10-27
