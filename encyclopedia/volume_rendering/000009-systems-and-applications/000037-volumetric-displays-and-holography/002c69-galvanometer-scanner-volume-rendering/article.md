# Galvanometer Scanner Volume Rendering

Also called: DSS color volumetric display rendering, Drawing of multicolor volumetric graphics, LC Color Filter Volume Rendering, LC filter synchronized voxel generation, Miyazaki Galvano Scanner System, Multicolor Volumetric Graphics, Point Cloud Scanner Volume Rendering, Temporal color-synchronized volumetric rendering

## Overview
Galvanometer Scanner Volume Rendering is a method for generating volumetric images with arbitrary per-voxel colors by temporally synchronizing the spatial generation of voxels with the switching of a Liquid Crystal (LC) color filter [S1, S2]. It solves the problem of multicolor volumetric display by treating the rendering as a path-planning problem where the scanner trajectory and color filter state are coordinated [S2]. It sets itself apart from monochromatic scanning methods by integrating an LC color filter into the optical path for temporal color synchronization [S1, S2].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D point cloud $V$ representing the volumetric image, consisting of $M$ voxels. Each voxel $v_i$ is defined by its spatial position $(x_i, y_i, z_i)$ and RGB color values $(r_i, g_i, b_i)$ [S1, S2].
*   **Output:** A sequence of application orders for the beam scanner (providing $x, y$ coordinates) and the LC color filter (providing $r, g, b$ values), synchronized with the varifocal lens $z$ positions [S2].

**Data Structures**
*   **Point Cloud:** $V = \{v_1, v_2, \dots, v_M\}$, where $v_i = (x_i, y_i, z_i, r_i, g_i, b_i)$ [S1, S2].
*   **Layer:** A subset of $V$ containing voxels with the same quantized $z$ value. A layer is represented as $P = \{p_1, p_2, \dots, p_N\}$, where each $p_j = (x_j, y_j, r_j, g_j, b_j)$ [S2].

**Parameters**
*   **LC Color Filter Refresh Rate:** 60 Hz [S1].
*   **Laser Repetition Frequency:** 1 kHz [S1].
*   **Color Extraction Interval:** Different colors are extracted every 17 pulses given the above rates [S1].
*   **Quantization:** The number of $z$-layers is a user-defined parameter, typically quantizing the continuous $z$ axis into discrete slices [S2].

**Steps**
1.  **Quantization:** Quantize the $z$ values of the input point cloud $V$ to a desired number of layers. The $z$ axis must match the optical axis direction of the display system [S2].
2.  **Layer Separation:** For each quantized $z$-layer, extract the set of vertices $P = \{p_1, p_2, \dots, p_N\}$ [S2].
3.  **Path Optimization:** Calculate the optimal scanning order for the vertices in each layer $P$ to minimize the total route length [S2]. The objective function to minimize is:
    $$ \sum_{j=1}^{N-1} d(p_j, p_{j+1}) + d(p_N, p_1) $$
    where $d(p_j, p_{j+1})$ is the Euclidean distance between the 2D coordinates $(x_j, y_j)$ and $(x_{j+1}, y_{j+1})$ of the vertices [S2]. The Christofides algorithm is applied to all layers to solve this Traveling Salesman Problem (TSP) [S1, S2].
4.  **Synchronization Generation:** Generate the application orders for the hardware [S2]. The shortest scanning order obtained for each $z$ is provided to the display system, yielding:
    *   $(x, y)$ values for the galvanometer scanner [S2].
    *   $z$ values for the varifocal lens [S2].
    *   $(r, g, b)$ values for the LC color filter [S2].
5.  **Execution:** The system draws the volumetric graphics by scanning the beam according to the calculated order while switching the LC filter in temporal synchronization with the laser pulses [S1, S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq
import math

def galvanometer_scanner_render(point_cloud, num_layers, laser_freq_hz, filter_refresh_hz):
    """
    Renders a volumetric image using galvanometer scanners and an LC color filter.
    
    Args:
        point_cloud: List of voxels, each voxel is (x, y, z, r, g, b).
        num_layers: Integer, number of quantized z-layers.
        laser_freq_hz: Integer, laser repetition frequency (e.g., 1000).
        filter_refresh_hz: Integer, LC filter refresh rate (e.g., 60).
        
    Returns:
        scan_orders: List of lists, where scan_orders[z_idx] is the ordered list of 
                     (x, y, r, g, b) for each layer.
    """
    # Step 1: Quantize z-values
    z_min = min(v[2] for v in point_cloud)
    z_max = max(v[2] for v in point_cloud)
    z_step = (z_max - z_min) / num_layers if num_layers > 0 else 1.0

    layers = [[] for _ in range(num_layers)]
    for voxel in point_cloud:
        x, y, z, r, g, b = voxel
        z_idx = int((z - z_min) / z_step)
        if z_idx >= num_layers:
            z_idx = num_layers - 1
        if z_idx < 0:
            z_idx = 0
        layers[z_idx].append((x, y, r, g, b))

    scan_orders = []

    # Step 2 & 3: Optimize scanning order for each layer
    for layer_points in layers:
        if not layer_points:
            scan_orders.append([])
            continue

        n = len(layer_points)
        # Calculate distance matrix
        dist = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                dx = layer_points[i][0] - layer_points[j][0]
                dy = layer_points[i][1] - layer_points[j][1]
                d_ij = math.sqrt(dx*dx + dy*dy)
                dist[i][j] = d_ij
                dist[j][i] = d_ij

        # Apply Christofides algorithm
        cycle = christofides_tsp(n, dist)

        # Map indices back to voxel data
        ordered_layer = [layer_points[idx] for idx in cycle]
        scan_orders.append(ordered_layer)

    return scan_orders

def christofides_tsp(n, dist):
    # 1. Minimum Spanning Tree (Prim's algorithm)
    mst_edges = []
    visited = [False] * n
    visited[0] = True
    heap = [(dist[0][j], 0, j) for j in range(1, n)]
    heapq.heapify(heap)
    while heap:
        d, u, v = heapq.heappop(heap)
        if visited[v]:
            continue
        visited[v] = True
        mst_edges.append((u, v))
        for k in range(n):
            if not visited[k]:
                heapq.heappush(heap, (dist[v][k], v, k))

    # 2. Find odd-degree vertices
    degree = [0] * n
    for u, v in mst_edges:
        degree[u] += 1
        degree[v] += 1
    odd_vertices = [i for i in range(n) if degree[i] % 2 == 1]

    # 3. Minimum weight perfect matching on odd vertices
    memo = {}
    def min_matching(verts):
        if not verts:
            return 0, []
        key = tuple(sorted(verts))
        if key in memo:
            return memo[key]
        v1 = verts[0]
        best_cost = float('inf')
        best_match = []
        for i in range(1, len(verts)):
            v2 = verts[i]
            cost = dist[v1][v2]
            rem = verts[1:i] + verts[i+1:]
            sub_cost, sub_match = min_matching(rem)
            total = cost + sub_cost
            if total < best_cost:
                best_cost = total
                best_match = [(v1, v2)] + sub_match
        memo[key] = (best_cost, best_match)
        return best_cost, best_match

    matching_edges = min_matching(odd_vertices)[1]

    # 4. Combine edges and find Eulerian tour
    adj = {i: [] for i in range(n)}
    for u, v in mst_edges + matching_edges:
        adj[u].append(v)
        adj[v].append(u)

    # Hierholzer's algorithm for Eulerian tour
    stack = [0]
    path = []
    while stack:
        v = stack[-1]
        if adj[v]:
            u = adj[v].pop()
            adj[u].remove(v)
            stack.append(u)
        else:
            path.append(stack.pop())
    path.reverse()

    # 5. Shortcut to Hamiltonian cycle
    visited_cycle = set()
    cycle = []
    for v in path:
        if v not in visited_cycle:
            visited_cycle.add(v)
            cycle.append(v)
    return cycle
```

**Edge Cases and Pitfalls**
*   **Color Switching Speed:** Color expression is limited by the LC filter's switching speed relative to the laser repetition rate [S1]. With a 60 Hz filter and 1 kHz laser, only one color can be extracted every 17 pulses [S1].
*   **Mitigation:** Use faster color extraction devices (non-LC) or develop scanning methods that generate voxels per color [S1].
*   **Optical Axis Alignment:** The $z$ axis of the point cloud must match the optical axis direction of the display system for correct quantization and varifocal lens control [S2].

## Subtopics

### [Volumetric Display Scanning Route Optimization](5353-volumetric-display-scanning-route-optimization.md)
This method determines an optimal scanning order for vertices within each quantized layer of a 3D point cloud to minimize the beam scanner's travel distance. It solves the Traveling Salesman Problem (TSP) independently for every $z$-layer to reduce total route length, which is critical for maximizing frame rates in galvanometer-based displays. Unlike simple heuristics or exact solvers, it uses the Christofides algorithm to guarantee a worst-case approximation bound for the TSP heuristic. Choose this when maximizing scan efficiency and frame rate is prioritized over implementation simplicity.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2].
*   **Memory Complexity:** Not given in the sources [S1, S2].
*   **Performance:** The system demonstrated rendering of complex models (Armadillo, Stanford Bunny, Knight) [S1]. The frame rate is constrained by the laser repetition frequency (1 kHz) and the filter refresh rate (60 Hz) [S1].
*   **Strengths:** Enables voxel-by-voxel coloring in a volumetric display using a drawing space (e.g., fluorescent glass) [S1][S3, unofficial]. Reduces pulse energy required for voxel generation compared to non-DSS methods [S1].
*   **Limitations:** Color depth and switching speed are limited by the LC filter hardware [S1]. The method generates application orders for the galvanometer scanner, varifocal lens, and LC color filter to coordinate their operation [S2].
*   **When to use:** When high-quality, arbitrary-color volumetric graphics are required in a physical drawing space (like fluorescent glass) and the hardware supports galvanometer scanning with a color filter [S1][S3, unofficial].
*   **When not to use:** When real-time color switching faster than the LC filter allows is required, or when a non-physical (holographic) display is preferred [S1].

## Background
The method originates from the work of Miyazaki et al. in 2005, who applied a 3D scanning optical system using three galvano scanners to draw volumetric images into fluorescent glass, demonstrating that a beam can excite fluorescent voxels [S3, unofficial]. The specific rendering technique for multicolor graphics using an LC color filter was further developed and demonstrated in a 2021 study by Wakunami et al. [S1, S2]. The system is based on the Drawing Space Separation (DSS) principle [S1][S3, unofficial].

## Sources
[S1] Colour volumetric display based on holographic-laser-excited graphics using drawing space separation., https://doi.org/10.1038/s41598-021-02107-3, fetched 2026-10-26
[S2] Colour volumetric display based on holographic-laser-excited graphics using drawing space separation, https://www.youtube.com/watch?v=W-CbMq23NKk, fetched 2026-10-28
[S3] ボリュメトリックディスプレイ, https://www.jstage.jst.go.jp/article/jvrsj/29/3/29_27/_pdf/-char/ja, fetched 2026-10-30 (unofficial)
