# Handle Size Measurement via Nonseparating Cuts

Also called: Reeb loop and cross loop measurement

## Overview
This method measures the geometric size of topological handles in a scalar field by computing two specific nonseparating loops: the Reeb loop and the cross loop [S1]. It solves the problem of quantifying handle prominence to guide topology simplification, ensuring that geometric changes to the volume are minimized [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field $F(x)$, its isosurface mesh $M$ at level set $F(x)=c$, and a Reeb cycle $C_R$ in the Reeb graph $R$ corresponding to a handle [S1].
*   **Output:** A handle size metric (scalar value) and the geometric definitions of the Reeb loop and cross loop [S1].

**Data Structures:**
*   **Isosurface Mesh $M$:** A weighted graph of vertices and edges representing the level set, with geometric coordinates for edge lengths [G].
*   **Reeb Cycle $C_R$:** A sequence of contours on $M$ that form a cycle in $R$ corresponding to the handle [S1].
*   **Shortest-Path State:** Distance maps and predecessor pointers initialized for Dijkstra's algorithm on the mesh graph [G].

**Steps:**

1.  **Select a Contour:** Choose one contour from the Reeb cycle $C_R$ to serve as a nonseparating cut [S1]. This contour is a nonseparating curve on the isosurface [S1].
2.  **Cut the Surface:** Cut the isosurface along the selected contour, topologically transforming the handle region into a cylinder open at both ends with two boundary sides [S1].
3.  **Compute Reeb Loop Path:** Compute the shortest path on the isosurface mesh from one side of the cut to the other [S1].
4.  **Restrict Search:** Strictly restrict the shortest path search to the region of the isolated handle associated with the Reeb cycle [S1]. This guarantees the resulting loop matches the specific Reeb cycle [S1].
5.  **Form Reeb Loop:** The Reeb loop $L_{Reeb}$ is formed by this shortest path closing along the contour [S1]. This loop is locally nearly minimal because it closes by traversing along the contour [S1].
6.  **Identify Loop Sides:** Identify the two sides of the resulting Reeb loop $L_{Reeb}$ on the isosurface [S1].
7.  **Compute Cross Loop Path:** Starting from one side of $L_{Reeb}$, compute shortest paths to points on the other side of $L_{Reeb}$ [S1].
8.  **Form Cross Loop:** Among all shortest paths that form cycles when combined with $L_{Reeb}$, select the one with the minimum length as the cross loop $L_{Cross}$ [S1].
9.  **Calculate Handle Size:** Calculate the length of the Reeb loop, $|L_{Reeb}|$, and the cross loop, $|L_{Cross}|$ [S1]. The length corresponds to the extent of the cut along the surface necessary for loop closure [S1].
10. **Apply Metric:** The handle size $H$ is defined as:
    $$ H = \min(|L_{Reeb}|, |L_{Cross}|) $$
    An alternative metric is the area of the spanning minimal surface bounded by the loop, though length is typically tighter [S1].
11. **User Control (Optional):**
    *   **Ratio Preservation:** Preserve handles where the ratio $|L_{Reeb}| / |L_{Cross}|$ is large to avoid removing long, skinny handles [S1].
    *   **Material Orientation:** Determine the orientation of any contour in the Reeb graph cycle to check if the ribbon cycle encloses a void ($F(x) \ge 0$) or encloses material ($F(x) < 0$) [S1]. This allows users to specify material addition or subtraction only by changing nodes with $F(x) < 0$ or $F(x) \ge 0$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq

def compute_handle_size(mesh_adj, reeb_contour, handle_mask, edge_weights):
    # 1. Cut along reeb_contour to create two boundary sides
    side1 = list(reeb_contour)
    side2 = [v + 1000 for v in reeb_contour]
    # 2. Shortest path from side1 to side2, restricted to handle region
    path_reeb = dijkstra(mesh_adj, side1, side2, handle_mask, edge_weights)
    length_reeb = sum(edge_weights[e] for e in path_reeb)
    # 3. Reeb loop closes along the contour
    reeb_loop = path_reeb + reeb_contour

    # 4. Partition mesh by reeb_loop to get two sides
    side_a, side_b = bfs_partition(mesh_adj, reeb_loop)
    # 5. Shortest paths from side_a to side_b
    path_cross = dijkstra(mesh_adj, side_a, side_b, handle_mask, edge_weights)
    length_cross = sum(edge_weights[e] for e in path_cross)
    # 6. Cross loop forms cycle with reeb_loop
    cross_loop = path_cross + reeb_loop

    # 7. Handle size
    handle_size = min(length_reeb, length_cross)
    return handle_size, reeb_loop, cross_loop

def dijkstra(adj, sources, targets, mask, weights):
    dist = {v: float('inf') for v in adj}
    prev = {v: None for v in adj}
    pq = [(0, v) for v in sources]
    for v in sources: dist[v] = 0
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]: continue
        if u in targets:
            path = []
            curr = u
            while curr is not None:
                path.append(curr)
                curr = prev[curr]
            return path[::-1]
        for v, w in adj[u]:
            if mask[v] and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                prev[v] = u
                heapq.heappush(pq, (dist[v], v))
    return []

def bfs_partition(adj, loop):
    """Standard graph partition: BFS from loop vertices to separate mesh into two sets [G]."""
    visited = set(loop)
    queue = list(loop)
    side_a = []
    side_b = []
    while queue:
        u = queue.pop(0)
        for v, _ in adj[u]:
            if v not in visited:
                visited.add(v)
                queue.append(v)
                if len(side_a) <= len(side_b): side_a.append(v)
                else: side_b.append(v)
    return side_a, side_b
```

## Operating characteristics
*   **Time Complexity:** Dominated by the shortest path computations (Dijkstra's algorithm) on the isosurface mesh [G]. For a mesh with $V$ vertices and $E$ edges, each shortest path computation is $O(E + V \log V)$ using a binary heap [G]. Two such computations are performed per handle [S1].
*   **Memory Complexity:** $O(V + E)$ to store the mesh and distance maps [G].
*   **Strengths:** Provides a tight geometric measure of handle size [S1]. The use of shortest paths ensures the loops are locally minimal [S1]. The method allows for user control over topology simplification based on geometric properties (length vs. area) and material orientation [S1].
*   **Limitations:** Computationally expensive for large meshes due to multiple shortest path computations [G]. The quality of the measure depends on the resolution of the isosurface mesh [G]. The method assumes the Reeb graph is already computed [S1].
*   **When to use:** When simplifying isosurfaces while preserving significant topological features (handles) and minimizing geometric distortion [S1]. Particularly useful when distinguishing between "long skinny" handles and "short fat" handles is important [S1].
*   **When not to use:** For real-time applications where performance is critical and approximate topology simplification is acceptable [G]. If the scalar field is noisy, the Reeb graph may contain spurious cycles, leading to incorrect handle measurements [G].

## Background
The method was introduced by [S1] in the context of removing excess topology from isosurfaces. It builds on the concept of Reeb graphs for non-simply connected domains. The key insight is that a handle can be characterized by two nonseparating loops: one that follows the cycle of the handle (Reeb loop) and one that crosses it (cross loop) [S1]. The minimum of their lengths serves as a robust measure of the handle's "size" or "thickness" [S1]. This approach allows for more informed decisions about which handles to remove during topology simplification, compared to methods that rely solely on topological persistence or arbitrary geometric thresholds [S1].

## Sources
[S1] Removing excess topology from isosurfaces, https://doi.org/10.1145/990002.990007, fetched 2026-11-03
