# SVO Pathfinder with Lazy Theta* and LOS Recovery

Also called: Lazy Theta* Pathfinding on SVO

## Overview
This method computes a collision-free path between two points in a 3D environment represented by a Sparse Voxel Octree (SVO) by treating the tree as a graph of free leaf nodes [S1, unofficial]. It employs Lazy Theta* logic where line-of-sight (LOS) checks are performed optimistically during neighbor expansion, with a recovery step if LOS fails [S1, unofficial].

## How it works
**Inputs:** Start position, End position, AgentRadius, SVO structure [S1, unofficial].
**Outputs:** Sequence of nodes forming the path, or failure if no path exists [S1, unofficial].

**Data Structures:**
*   **Collision Test Cache:** Stores result per node. 0 = no test performed, -1 = collision detected, +1 = no collision [S1, unofficial].
*   **Cost Array:** Stores the accumulated cost $g(n)$ for each node $n$ [S1, unofficial].
*   **Parent Array:** Stores the parent node ID for each node $n$ to reconstruct the path [S1, unofficial].
*   **Open List:** Priority queue of nodes to be evaluated, ordered by $f(n) = g(n) + h(n)$ [G].
*   **Closed List:** Boolean flag array indicating if a node has been fully expanded [G].
*   **Neighbor Collection:** A list of passable leaf nodes collected via DFS from the root, filtered by traversability [S1, unofficial].

**Parameters:**
*   **AgentRadius:** The radius of the agent. Used to clamp start/end positions and determine collision thresholds [S1, unofficial].
*   **MaxDepth:** The maximum depth of the SVO. Typical values tested: 6 and 8 [S1, unofficial].

**Steps:**

1.  **Initialization and Validation:**
    *   Clamp the Start and End positions by the AgentRadius [S1, unofficial].
    *   Access the node array to find the leaf nodes corresponding to Start and End positions [S1, unofficial].
    *   Check the Collision Test Cache for these nodes [S1, unofficial].
    *   If either node has a cache value of `-1` (collision), pathfinding is impossible [S1, unofficial].
    *   If Start node ID equals End node ID, return the path containing only the Start node [S1, unofficial].
    *   Initialize `Cost`, `Parent`, `Open`, and `Closed` structures [S1, unofficial].

2.  **Neighbor Collection:**
    *   Identify the target axis (0 or 1) based on the relative position of End to Start [S1, unofficial].
    *   Iterate indices 0 to 7 to determine neighbor directions relative to the target axis [S1, unofficial].
    *   Traverse the SVO using Depth-First Search (DFS) to collect all leaf nodes [S1, unofficial].
    *   Filter the collected leaves: keep only nodes with a cache value of `+1` (passable) [S1, unofficial].
    *   Store these in a contiguous array (e.g., using an InlineAllocator that switches to heap if needed) [S1, unofficial].

3.  **Pathfinding Loop (Lazy Theta*):**
    *   Add Start node to `Open` with $g(Start) = 0$ [G].
    *   Extract node $n$ with the lowest $f(n)$ from `Open` [G].
    *   If $n$ is the End node, reconstruct and return the path using `Parent` array [G].
    *   Mark $n$ as closed [G].
    *   For each neighbor $m$ of $n$ (from the pre-collected passable leaves):
        *   If $m$ is closed, skip [G].
        *   Calculate tentative $g$-cost: $g_{tent} = g(n) + cost(n, m)$ [G].
        *   **LOS Check:** Attempt to connect $m$ directly to $parent(n)$ (or Start if $n$ is Start) [S1, unofficial].
        *   Perform a collision test between $parent(n)$ and $m$ [S1, unofficial].
        *   If LOS is clear:
            *   Set $parent(m) = parent(n)$ [G].
            *   Set $g(m) = g(parent(n)) + cost(parent(n), m)$ [G].
            *   Update $m$ in `Open` if necessary [G].
        *   If LOS fails (recovery step):
            *   Set $parent(m) = n$ [G].
            *   Set $g(m) = g_{tent}$ [G].
            *   Update $m$ in `Open` if necessary [G].

4.  **LOS Method:**
    *   Perform a simple collision test (ray-cast or voxel traversal) between two points [S1, unofficial].
    *   Cache the result in the Collision Test Cache (`+1` or `-1`) to avoid re-testing [S1, unofficial].
    *   Note: Ray-marching via SVO is an alternative but was found to have negligible performance gain over simple collision testing in the source implementation [S1, unofficial].

**Pitfalls:**
*   **Agent Radius vs Node Size:** Comparing only the octree node size against AgentRadius is insufficient [S1, unofficial]. For example, an alley with node sizes 200, 400, 200 might appear passable if only the 400 node is checked against a radius of 700, but the agent cannot physically pass through the gap [S1, unofficial]. Explicit collision testing is required when AgentRadius is larger than the node size [S1, unofficial].
*   **AxisBit Direction:** When determining neighbors, if the current node faces the positive direction, the neighboring node is adjacent in the negative direction [S1, unofficial]. AxisBit points to 1 when Side is negative [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq
import math

def clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))

def find_node_at_pos(node_array, pos):
    for node in node_array:
        if node.contains_point(pos):
            return node
    return None

def collect_passable_leaves_dfs(root_node):
    leaves = []
    stack = [root_node]
    while stack:
        node = stack.pop()
        if node.is_leaf():
            if get_collision_cache(node) == 1:
                leaves.append(node)
        else:
            stack.extend(node.children)
    return leaves

def get_8_neighbors(current_idx, passable_leaves):
    neighbors = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            # Placeholder for exact SVO spatial index calculation based on target axis
            # Source iterates 0 to 7 based on target axis (0 or 1)
            neighbor_idx = current_idx + (dx + 1) * 3 + (dy + 1)
            if 0 <= neighbor_idx < len(passable_leaves):
                neighbors.append(neighbor_idx)
    return neighbors

def check_los(svo, start_node, end_node, agent_radius):
    # Check cache first
    cache_val = get_collision_cache(svo, start_node)
    if cache_val != 0:
        return cache_val == 1
    # Perform collision test
    if svo.ray_collides(start_node, end_node):
        set_collision_cache(svo, start_node, -1)
        return False
    else:
        set_collision_cache(svo, start_node, 1)
        return True

def heuristic(a, b):
    return math.sqrt((a.x - b.x)**2 + (a.y - b.y)**2 + (a.z - b.z)**2)

def reconstruct_path(parent, passable_leaves, end_idx):
    path = []
    curr = end_idx
    while curr != -1:
        path.append(passable_leaves[curr])
        curr = parent[curr]
    return path[::-1]

def find_path(svo_node_array, start_pos, end_pos, agent_radius):
    # 1. Initialization and Validation
    start_node = find_node_at_pos(svo_node_array, clamp(start_pos, 0, svo_node_array.max_bound))
    end_node = find_node_at_pos(svo_node_array, clamp(end_pos, 0, svo_node_array.max_bound))
    
    if get_collision_cache(svo_node_array, start_node) == -1 or get_collision_cache(svo_node_array, end_node) == -1:
        return None
    
    if start_node == end_node:
        return [start_node]
    
    # 2. Neighbor Collection
    target_axis = 0 if abs(end_pos.x - start_pos.x) >= abs(end_pos.y - start_pos.y) else 1
    passable_leaves = collect_passable_leaves_dfs(svo_node_array[0])
    
    num_nodes = len(passable_leaves)
    cost = [float('inf')] * num_nodes
    parent = [-1] * num_nodes
    closed = [False] * num_nodes
    open_list = []
    
    start_idx = passable_leaves.index(start_node)
    cost[start_idx] = 0
    heapq.heappush(open_list, (heuristic(start_node, end_node), start_idx))
    
    # 3. Pathfinding Loop (Lazy Theta*)
    while open_list:
        _, current_idx = heapq.heappop(open_list)
        current = passable_leaves[current_idx]
        
        if current == end_node:
            return reconstruct_path(parent, passable_leaves, current_idx)
        
        closed[current_idx] = True
        
        for neighbor_idx in get_8_neighbors(current_idx, passable_leaves):
            if closed[neighbor_idx]:
                continue
            
            g_tentative = cost[current_idx] + 1.0
            
            potential_parent_idx = parent[current_idx] if parent[current_idx] != -1 else start_idx
            potential_parent = passable_leaves[potential_parent_idx]
            
            if check_los(svo_node_array, potential_parent, passable_leaves[neighbor_idx], agent_radius):
                new_parent_idx = potential_parent_idx
                new_g = cost[potential_parent_idx] + 1.0
            else:
                new_parent_idx = current_idx
                new_g = g_tentative
            
            if new_g < cost[neighbor_idx]:
                cost[neighbor_idx] = new_g
                parent[neighbor_idx] = new_parent_idx
                heapq.heappush(open_list, (new_g + heuristic(passable_leaves[neighbor_idx], end_node), neighbor_idx))
    
    return None
```

## Subtopics

### A* Pathfinding on Sparse Voxel Octree
Finds a collision-free path by treating the SVO as a graph where nodes are free voxels, using standard A* with neighbor traversal and squared Euclidean or Manhattan distance heuristics [S2, unofficial]. It differs from Lazy Theta* by always linking to the immediate parent, resulting in potentially longer, more jagged paths but simpler logic [G]. Choose this when path smoothness is not critical or when LOS checks are too expensive [G]. It uses `find_node(point)` to locate start/end nodes and `tree.successors(*n)` to map neighbors with cost 1 [S2, unofficial]. Heuristics include `n.distance_squared(&end, &svo.tree)` or `n.manhattan_distance(&end, tree)` [S2, unofficial]. Goal test is `*n == end` [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of leaf nodes and the branching factor. At MaxDepth 6, `BuildSVO` took 700 microseconds and `FindPath` took 300 microseconds. At MaxDepth 8, `BuildSVO` took 14 milliseconds and `FindPath` took 4 milliseconds [S1, unofficial].
*   **Memory Complexity:** Linear with respect to the number of leaf nodes in the SVO, storing cost, parent, and closed flags for each passable leaf [S1, unofficial].
*   **Performance:** Parallelization of `BuildSVO` using `ParallelFor` reduced build time from 1.9ms to 0.7ms at MaxDepth 6, but increased code complexity [S1, unofficial].
*   **Strengths:** Produces smoother paths than standard A* on grids; efficient LOS caching reduces redundant checks; handles large agent radii correctly via explicit collision testing [S1, unofficial].
*   **Limitations:** LOS checks can be costly if not cached; parallelization adds complexity; performance degrades with deeper octrees (e.g., 14ms build at depth 8) [S1, unofficial].
*   **When to use:** When smooth paths are desired in a voxel-based environment and the SVO is already built [S1, unofficial].
*   **When not to use:** When memory is extremely constrained (due to storing full path data) or when LOS checks are prohibitively expensive for the specific hardware [G].

## Background
This method originates from a tutorial series on implementing a simple SVO pathfinder for 3D pathfinding in Unreal Engine 5 [S1, unofficial]. It combines the Sparse Voxel Octree structure with Lazy Theta* pathfinding logic, adapted for 3D voxel environments. The implementation uses Unreal Insights for profiling and parallel workers for SVO building [S1, unofficial].

## Sources
[S1] UE5 Tutorial | Simple SVO Pathfinder for 3D Pathfinding, https://www.youtube.com/watch?v=QmDbX_gZSLA, fetched 2026-10-27 (unofficial)
[S2] mkmarek/svo-rs, https://github.com/mkmarek/svo-rs, fetched 2026-10-26 (unofficial)
