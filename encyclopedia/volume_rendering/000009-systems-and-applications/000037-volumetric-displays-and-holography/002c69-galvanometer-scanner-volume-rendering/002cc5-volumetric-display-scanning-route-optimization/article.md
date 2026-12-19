# Volumetric Display Scanning Route Optimization

Also called: Christofides Algorithm for Volumetric Display Scanning, TSP-based Scanning Order Optimization

## Overview
This method generates volumetric graphics with multicolored voxels by determining an optimal scanning order for vertices within each quantized layer of a 3D point cloud, minimizing the travel distance of the beam scanner [S1]. It solves the Traveling Salesman Problem (TSP) for every z-layer independently to reduce the total route length, which is critical for maximizing the frame rate of galvanometer-based volumetric displays [S1]. Unlike methods that rely on simple heuristics or exact solvers, this approach uses the Christofides algorithm to provide a worst-case analysis guarantee for the TSP heuristic [S1].

## How it works
**Inputs:**
1. A 3D point cloud dataset $\mathbf{V}$ representing the volumetric scene [S1].
2. The number of quantization layers $L_{z}$ along the optical axis (z-axis), determined by z-axis quantization (e.g., 30 layers) [S1].

**Outputs:**
1. A sequence of scanning commands for each layer, containing $(x, y)$ coordinates for the galvanometer scanners, $z$ coordinate for the varifocal lens, and $(r, g, b)$ color values for the LC color filter [S1].

**Data Structures:**
For each quantized layer $k$, define the set of vertices $P_k = \{p_1, p_2, \ldots , p_N\}$, where $N$ is the number of vertices in that layer [S1]. Each vertex $p_j$ is defined by a 2D position $(x_j, y_j)$ in the plane perpendicular to the optical axis and RGB values $(r_j, g_j, b_j)$ [S1].

**Algorithm Steps:**
1. **Layer Quantization:** Slice the 3D point cloud $\mathbf{V}$ into $L_{z}$ layers along the z-axis, where z matches the optical axis direction of the display system [S1].
2. **Route Optimization (Per Layer):** For each layer $k$ with vertex set $P_k$:
    a. Construct a complete graph where nodes are the vertices in $P_k$ [G].
    b. Calculate the edge weight between any two vertices $p_i$ and $p_j$ as the Euclidean distance $d(p_i, p_j) = \sqrt{(x_i-x_j)^2 + (y_i-y_j)^2}$ [S1].
    c. Apply the Christofides algorithm to find a Hamiltonian cycle that minimizes the total route length $L$ [S1].
    d. The objective function to minimize is:
        $$ L = \sum ^{N-1}_{j=1} d(p_j, p_{j+1})+d(p_N, p_1) $$
        where $p_j$ is the $j$-th vertex in the resulting scanning order [S1].
    e. Store the resulting ordered list of vertices for layer $k$ [G].
3. **Hardware Synchronization:** Generate the final command stream by iterating through the layers $k=1$ to $L_{z}$:
    a. Set the varifocal lens to the $z$-position corresponding to layer $k$ [S1].
    b. For each vertex $p_j$ in the optimized order of layer $k$:
        i. Send $(x_j, y_j)$ to the galvanometer scanners [S1].
        ii. Send $(r_j, g_j, b_j)$ to the LC color filter [S1].
        iii. Trigger the laser pulse to render the voxel [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def euclidean_distance(p1, p2):
    """Calculate 2D Euclidean distance between two vertices."""
    return math.sqrt((p1.x - p2.x)**2 + (p2.y - p1.y)**2)

def christofides_tsp(vertices):
    """
    Solves the TSP for a set of 2D vertices using the Christofides algorithm.
    Returns a list of vertices representing the optimal scanning order.
    Implementation of the standard Christofides heuristic [G].
    """
    # Christofides algorithm implementation required [G]
    pass

def generate_scanning_route(point_cloud, num_layers):
    """
    Generates the scanning route for a volumetric display.
    
    Args:
        point_cloud: List of vertices, each with x, y, z, r, g, b.
        num_layers: Integer, the number of z-axis quantization layers.
        
    Returns:
        layers_route: List of lists. layers_route[k] is the ordered list
                      of vertices for layer k.
    """
    # Step 1: Quantize layers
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
    
    # Step 2: Optimize route for each layer
    for layer_vertices in layer_buckets:
        if not layer_vertices:
            layers_route.append([])
            continue
            
        optimized_order = christofides_tsp(layer_vertices)
        layers_route.append(optimized_order)
        
    return layers_route

def control_hardware(layers_route, num_layers):
    """
    Sends commands to the display hardware.
    """
    for k in range(num_layers):
        # Set varifocal lens to z-position for layer k [G]
        set_varifocal_lens_z(k)
        
        ordered_vertices = layers_route[k]
        for vertex in ordered_vertices:
            # Control galvanometers [G]
            set_galvanometer_x_y(vertex.x, vertex.y)
            # Control LC color filter [G]
            set_lc_color(vertex.r, vertex.g, vertex.b)
            # Trigger laser [G]
            trigger_laser()

def set_varifocal_lens_z(layer_index):
    """Sets the varifocal lens to the z-position corresponding to the layer index [G]."""
    pass

def set_galvanometer_x_y(x, y):
    """Sets the galvanometer scanner coordinates [G]."""
    pass

def set_lc_color(r, g, b):
    """Sets the Liquid Crystal color filter values [G]."""
    pass

def trigger_laser():
    """Triggers the laser pulse to render the voxel [G]."""
    pass
```

**Edge Cases and Pitfalls:**
*   **Empty Layers:** If a quantized layer contains no vertices, the scanning order is empty, and no voxels are rendered for that z-slice [S1].
*   **Single Vertex Layers:** If a layer contains only one vertex, the route length is zero, and the vertex is visited and returned [G].
*   **Hardware Latency:** The method assumes the hardware can switch $(x,y,z,r,g,b)$ values instantaneously between vertices [G].

## Subtopics

### Sequential 2D Cross-Sectional Stacking
A volumetric construction method that reduces the z-scanning burden by sequentially stacking two-dimensional cross-sectional graphics to form a 3D volume [S2]. It renders a 2D cross-section at a specific z-plane, advances the focal plane along the z-axis, and repeats until the full volumetric frame is completed within the refresh cycle [S2]. This approach is chosen when the axial scanning speed is significantly slower than the x-y scanning speed (e.g., axial speed is >10x slower than x-y speed of ~100 µs per voxel) [S2]. It limits the practical area for real-time rendering due to the refresh cycle duration and slow axial scanning [S2].

## Operating characteristics
*   **Time Complexity:** The complexity is dominated by the TSP solution for each layer. The total time is proportional to the sum of the TSP computation time for all layers [G].
*   **Memory Complexity:** $O(N)$ to store the vertex data and the resulting path for each layer, where $N$ is the total number of voxels [G].
*   **Performance:** The method minimizes the travel distance, which directly impacts the frame rate. However, the overall rendering scalability is limited by the refresh cycle duration and the slower axial scanning speed [S2].
*   **Strengths:** Provides a worst-case performance guarantee for the TSP heuristic, ensuring a bounded deviation from the optimal solution [S1]. Reduces the operational burden associated with z-scanning by optimizing the intra-layer path [S2].
*   **Limitations:** The axial scanning speed remains a bottleneck, constraining the practical area for real-time rendering [S2].
*   **When to Use:** Suitable for volumetric displays using galvanometer scanners and varifocal lenses where minimizing beam travel time is critical for frame rate [S1].

## Background
This method was introduced in the context of color volumetric displays based on holographic-laser-excited graphics [S1]. It builds on the work of Christofides (1976) for the Traveling Salesman Problem [S1]. The specific application to volumetric displays with galvanometer scanners, varifocal lenses, and LC color filters was detailed in a 2021 study published in *Scientific Reports* [S1]. The approach addresses the need for efficient scanning routes to render multicolored voxels in real-time [S1].

## Sources
[S1] Colour volumetric display based on holographic-laser-excited graphics using drawing space separation., https://doi.org/10.1038/s41598-021-02107-3, fetched 2026-10-26
[S2] Dual-Path Holographic Laser-Excited Volumetric Display, https://doi.org/10.1145/3816042, fetched 2026-10-27
