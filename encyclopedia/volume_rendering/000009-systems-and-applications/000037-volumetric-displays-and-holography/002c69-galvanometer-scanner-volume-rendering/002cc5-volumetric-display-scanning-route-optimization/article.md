# Volumetric Display Scanning Route Optimization

Also called: Christofides Algorithm for Volumetric Display Scanning, TSP-based Scanning Order Optimization

## Overview
This method generates volumetric graphics with multicolored voxels by determining an optimal scanning order for vertices within each quantized layer of a 3D point cloud, minimizing the travel distance of the beam scanner [S1]. It solves the Traveling Salesman Problem (TSP) for every z-layer independently to reduce the total route length [S1]. Unlike methods that rely on simple heuristics or exact solvers, this approach uses the Christofides algorithm to provide a worst-case analysis guarantee for the TSP heuristic [S1].

## How it works
**Inputs:**
1. A 3D point cloud dataset $\mathbf{V}$ representing the volumetric scene [S1].
2. The number of quantization layers $L_z$ along the optical axis (z-axis), determined by z-axis quantization (e.g., 30 layers) [S1].

**Outputs:**
1. A sequence of scanning commands for each layer, containing $(x, y)$ coordinates for the galvanometer scanners, $z$ coordinate for the varifocal lens, and $(r, g, b)$ color values for the LC color filter [S1].

**Data Structures:**
For each quantized layer $k$, define the set of vertices $P_k = \{p_1, p_2, \ldots , p_N\}$, where $N$ is the number of vertices in that layer [S1]. Each vertex $p_j$ is defined by a 2D position $(x_j, y_j)$ in the plane perpendicular to the optical axis and RGB values $(r_j, g_j, b_j)$ [S1].

**Algorithm Steps:**
1. **Layer Quantization:** Slice the 3D point cloud $\mathbf{V}$ into $L_z$ layers along the z-axis, where z matches the optical axis direction of the display system [S1].
2. **Route Optimization (Per Layer):** For each layer $k$ with vertex set $P_k$:
    a. Construct a complete graph where nodes are the vertices in $P_k$ [G].
    b. Calculate the edge weight between any two vertices $p_i$ and $p_j$ as the Euclidean distance $d(p_i, p_j) = \sqrt{(x_i-x_j)^2 + (y_i-y_j)^2}$ [S1].
    c. Apply the Christofides algorithm to find a Hamiltonian cycle that minimizes the total route length $L$ [S1].
    d. The objective function to minimize is:
        $$ L = \sum ^{N-1}_{j=1} d(p_j, p_{j+1})+d(p_N, p_1) $$
        where $p_j$ is the $j$-th vertex in the resulting scanning order [S1].
    e. Store the resulting ordered list of vertices for layer $k$ [G].
3. **Hardware Synchronization:** Generate the final command stream by iterating through the layers $k=1$ to $L_z$:
    a. Set the varifocal lens to the $z$-position corresponding to layer $k$ [S1].
    b. For each vertex $p_j$ in the optimized order of layer $k$:
        i. Send $(x_j, y_j)$ to the galvanometer scanners [S1].
        ii. Send $(r_j, g_j, b_j)$ to the LC color filter [S1].
        iii. Trigger the laser pulse to render the voxel [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import heapq
from itertools import combinations

def euclidean_distance(p1, p2):
    """Calculate 2D Euclidean distance between two vertices."""
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def christofides_tsp(vertices):
    """
    Solves the TSP for a set of 2D vertices using the Christofides algorithm.
    Returns a list of vertices representing the optimal scanning order.
    Standard implementation [G].
    """
    n = len(vertices)
    if n <= 1:
        return vertices[:]
    
    # 1. Build Minimum Spanning Tree (MST) using Prim's algorithm
    adj = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            dist = euclidean_distance(vertices[i], vertices[j])
            adj[i].append((dist, j))
            adj[j].append((dist, i))
    
    mst_edges = []
    visited = {0}
    heap = []
    for d, v in adj[0]:
        heap.append((d, 0, v))
    heapq.heapify(heap)
    
    while len(visited) < n and heap:
        d, u, v = heapq.heappop(heap)
        if v in visited:
            continue
        visited.add(v)
        mst_edges.append((u, v))
        for d2, v2 in adj[v]:
            if v2 not in visited:
                heapq.heappush(heap, (d2, v, v2))
                
    # 2. Find odd-degree vertices in MST
    degree = {i: 0 for i in range(n)}
    for u, v in mst_edges:
        degree[u] += 1
        degree[v] += 1
    odd_vertices = [i for i in range(n) if degree[i] % 2 == 1]
    
    # 3. Minimum weight perfect matching on odd vertices
    def min_weight_matching(nodes):
        if len(nodes) == 0:
            return []
        if len(nodes) == 2:
            return [(nodes[0], nodes[1])]
        best_match = None
        best_dist = float('inf')
        for i in range(1, len(nodes)):
            u, v = nodes[0], nodes[i]
            dist = euclidean_distance(vertices[u], vertices[v])
            remaining = nodes[1:i] + nodes[i+1:]
            sub_match = min_weight_matching(remaining)
            if sub_match is not None:
                total_dist = dist + sum(euclidean_distance(vertices[a], vertices[b]) for a, b in sub_match)
                if total_dist < best_dist:
                    best_dist = total_dist
                    best_match = [(u, v)] + sub_match
        return best_match

    matching_edges = min_weight_matching(odd_vertices)
    
    # 4. Combine MST and matching edges to form Eulerian graph
    euler_adj = {i: [] for i in range(n)}
    for u, v in mst_edges:
        euler_adj[u].append(v)
        euler_adj[v].append(u)
    for u, v in matching_edges:
        euler_adj[u].append(v)
        euler_adj[v].append(u)
        
    # 5. Find Eulerian tour (Hierholzer's algorithm)
    stack = [0]
    path = []
    while stack:
        v = stack[-1]
        if euler_adj[v]:
            u = euler_adj[v].pop()
            stack.append(u)
        else:
            path.append(stack.pop())
    path.reverse()
    
    # 6. Shortcut to Hamiltonian cycle
    visited_set = set()
    hamiltonian = []
    for node in path:
        if node not in visited_set:
            visited_set.add(node)
            hamiltonian.append(vertices[node])
    return hamiltonian

def generate_scanning_route(point_cloud, num_layers):
    """
    Generates the scanning route for a volumetric display.
    """
    layer_buckets = [[] for _ in range(num_layers)]
    z_min = min(v.z for v in point_cloud)
    z_max = max(v.z for v in point_cloud)
    z_range = z_max - z_min
    
    for vertex in point_cloud:
        if z_range == 0:
            layer_idx = 0
        else:
            layer_idx = int(((vertex.z - z_min) / z_range) * num_layers)
            layer_idx = max(0, min(num_layers - 1, layer_idx))
        layer_buckets[layer_idx].append(vertex)
        
    layers_route = []
    for layer_vertices in layer_buckets:
        if not layer_vertices:
            layers_route.append([])
            continue
        optimized_order = christofides_tsp(layer_vertices)
        layers_route.append(optimized_order)
    return layers_route

def control_hardware(layers_route, num_layers, z_positions):
    """
    Sends commands to the display hardware.
    z_positions: list of z-coordinates for each layer [G].
    """
    for k in range(num_layers):
        # Set varifocal lens to z-position for layer k [G]
        set_varifocal_lens_z(z_positions[k])
        ordered_vertices = layers_route[k]
        for vertex in ordered_vertices:
            # Control galvanometers [G]
            set_galvanometer_x_y(vertex.x, vertex.y)
            # Control LC color filter [G]
            set_lc_color(vertex.r, vertex.g, vertex.b)
            # Trigger laser [G]
            trigger_laser()

def set_varifocal_lens_z(z_val):
    pass # Hardware interface [G]
def set_galvanometer_x_y(x, y):
    pass # Hardware interface [G]
def set_lc_color(r, g, b):
    pass # Hardware interface [G]
def trigger_laser():
    pass # Hardware interface [G]
```

**Edge Cases and Pitfalls:**
*   **Empty Layers:** If a quantized layer contains no vertices, the scanning order is empty, and no voxels are rendered for that z-slice [G].
*   **Single Vertex Layers:** If a layer contains only one vertex, the route length is zero, and the vertex is visited and returned [G].
*   **Hardware Latency:** The method assumes the hardware can switch $(x,y,z,r,g,b)$ values instantaneously between vertices [G].

## Subtopics

### Sequential 2D Cross-Sectional Stacking
A volumetric construction method that reduces the z-scanning burden by sequentially stacking two-dimensional cross-sectional graphics to form a 3D volume [S2]. It renders a 2D cross-section at a specific z-plane, advances the focal plane along the z-axis, and repeats until the full volumetric frame is completed within the refresh cycle [S2]. This approach is chosen when the axial scanning speed is significantly slower than the x-y scanning speed (e.g., axial speed is >10x slower than x-y speed of ~100 µs per voxel) [S2]. It limits the practical area for real-time rendering due to the refresh cycle duration and slow axial scanning [S2].

## Operating characteristics
*   **Time Complexity:** The complexity is dominated by the TSP solution for each layer, typically $O(N^3)$ for the Christofides matching step, where $N$ is the number of vertices per layer [G].
*   **Memory Complexity:** $O(N)$ to store the vertex data and the resulting path for each layer, where $N$ is the total number of voxels [G].
*   **Performance:** The method minimizes the travel distance, which directly impacts the frame rate [S1]. However, the overall rendering scalability is limited by the refresh cycle duration and the slower axial scanning speed [S2].
*   **Strengths:** Provides a worst-case performance guarantee for the TSP heuristic, ensuring a bounded deviation from the optimal solution [S1]. Reduces the operational burden associated with z-scanning by optimizing the intra-layer path [S2].
*   **Limitations:** The axial scanning speed remains a bottleneck, constraining the practical area for real-time rendering [S2].
*   **When to Use:** Suitable for volumetric displays using galvanometer scanners and varifocal lenses where minimizing beam travel time is critical for frame rate [S1].

## Background
Developed for colour volumetric displays using galvanometer scanners, varifocal lenses, and LC color filters [S1]. It applies the Christofides algorithm (1976) to the TSP [S1]. The specific application to volumetric displays was detailed in a 2021 study [S1]. The approach addresses the need for efficient scanning routes to render multicolored voxels in real-time [S1].

## Sources
[S1] Colour volumetric display based on holographic-laser-excited graphics using drawing space separation., https://doi.org/10.1038/s41598-021-02107-3, fetched 2026-10-26
[S2] Dual-Path Holographic Laser-Excited Volumetric Display, https://doi.org/10.1145/3816042, fetched 2026-10-27
