# Voronoi Diagram Traversal with Local Adjacency
Also called: Voronoi Traversal via Local Adjacency
## Overview
This method accelerates ray traversal in 3D Voronoi tessellations by replacing global bounding volume hierarchy (BVH) intersection queries with local cell adjacency lookups [S1, unofficial]. It solves the performance bottleneck of repeated global searches by leveraging the spatial coherence of neighboring cells, significantly reducing the number of cells visited per ray and improving memory coherence across neighboring rays on the GPU [S1, unofficial].
## How it works
**Inputs:**
- A set of Voronoi sites $S = \{s_1, \dots, s_N\}$ with coordinates and physical properties (e.g., density, opacity) [S1, unofficial].
- A set of rays defined by origin $o$ and direction $d$ [G].
- A fixed threshold $\tau$ for appearance evaluation culling [S1, unofficial].

**Data Structures:**
1. **Site List:** Array of site coordinates and physical properties [S1, unofficial].
2. **Adjacency Map:** Sparse structure mapping each cell index $i$ to neighbor indices $\mathcal{N}(i)$, replacing the BVH [S1, unofficial].
3. **Morton Order Array:** Cell indices sorted by 3D Morton (Z-order) code to improve spatial locality [S1, unofficial].
4. **Ray Tile Buffer:** Buffer storing rays grouped into compact screen-space tiles [S1, unofficial].

**Steps:**
1. **Preprocessing (Offline):** Compute the Voronoi diagram to determine the adjacency graph where two cells are neighbors if they share a facet. Store the adjacency list for each cell. Compute the 3D Morton code for each site's centroid and sort cell indices by these codes [S1, unofficial].
2. **Ray Scheduling (Per Frame):** Group rays into compact screen-space tiles to maximize GPU warp coherence [S1, unofficial].
3. **Traversal (Per Ray):**
   - **Initialization:** Use the parent method [Point location in Voronoi grid](22962-point-location-in-voronoi-grid.md) to find the initial cell $c_{start}$ containing the ray origin $o$ [G].
   - **Loop:** While the ray is within the domain and has not terminated:
     - Let current cell be $c$.
     - **Culling:** Calculate the maximum possible contribution of cell $c$ to the ray. If this value falls below $\tau$, skip appearance evaluation and advance to the next cell using adjacency [S1, unofficial].
     - **Appearance Evaluation:** If not skipped, compute the radiative transfer contribution of cell $c$ along the ray segment inside it [G].
     - **Exit Point:** Compute the exit point $p_{exit}$ of the ray from cell $c$ [G].
     - **Next Cell:** Identify the neighbor cell $c_{next}$ that shares the facet containing $p_{exit}$ by checking $\mathcal{N}(c)$ [S1, unofficial].
     - Update current cell $c \leftarrow c_{next}$ [G].

**Parameters:**
- $\tau$: Threshold for skipping appearance evaluation. Not given in the sources.

**Edge Cases:**
- **Degenerate Cells:** If a cell has no neighbors (isolated), traversal stops [G].
- **Precision Errors:** Floating-point inaccuracies at facet boundaries may cause the ray to miss the correct neighbor. Robust geometric predicates or epsilon offsets are required [G].
- **Empty Space:** If the ray exits the domain of sites, traversal terminates [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def traverse_voronoi_ray(ray_origin, ray_direction, max_distance, sites, adjacency, morton_indices, threshold):
    # 1. Initial point location (calls parent method)
    current_idx = point_location(ray_origin, sites) # [G]
    if current_idx is None:
        return []
    
    t_min = 0.0
    t_max = max_distance
    result = []
    
    while t_min < t_max and current_idx is not None:
        site = sites[current_idx]
        
        # 2. Culling: skip appearance if max possible contribution < threshold
        path_len = t_max - t_min
        max_contrib = site.opacity * site.density * path_len # [G]
        if max_contrib < threshold:
            t_exit = compute_exit_point(ray_origin, ray_direction, t_min, sites[current_idx])
            if t_exit > t_max: t_exit = t_max
            t_min = t_exit
            current_idx = find_next_cell(ray_origin, ray_direction, t_min, current_idx, adjacency, sites)
            continue
        
        # 3. Appearance evaluation
        t_exit = compute_exit_point(ray_origin, ray_direction, t_min, sites[current_idx])
        if t_exit > t_max: t_exit = t_max
        contrib = evaluate_radiative_transfer(site, ray_origin, ray_direction, t_min, t_exit) # [G]
        result.append(contrib)
        
        # 4. Advance
        t_min = t_exit
        current_idx = find_next_cell(ray_origin, ray_direction, t_min, current_idx, adjacency, sites)
        
    return result

def compute_exit_point(origin, direction, t_min, cell):
    min_t = float('inf')
    for facet in cell.facets:
        t = ray_facet_intersection(origin, direction, facet) # [G]
        if t > t_min and t < min_t:
            min_t = t
    return min_t if min_t != float('inf') else t_min + 1.0

def find_next_cell(origin, direction, t_at_exit, current_idx, adjacency, all_sites):
    exit_point = origin + direction * t_at_exit
    for n_idx in adjacency[current_idx]:
        if is_on_shared_facet(exit_point, current_idx, n_idx, all_sites): # [G]
            return n_idx
    return None
```
## Subtopics

### [Voronoi Grid Radiative Transfer](23840-voronoi-grid-radiative-transfer.md)
A Monte Carlo method for astrophysical radiative transfer using Voronoi tessellations. It is uncoupled from the input model's internal code, requiring only site coordinates and physical properties. Choose this when simulating photon transport in non-uniform density fields like SPH particles.

### [Voronoi Ray Tracing](23949-voronoi-ray-tracing.md)
A differentiable ray-based rendering method for novel view synthesis that co-designs scene representation, optimization, and GPU execution to achieve real-time throughput by reducing traversal length, per-cell work, and memory traffic. It replaces global BVH intersections with local adjacency traversal through a fixed-budget Voronoi partition, using compact octahedral appearance textures and surface-concentrated opacity to enable early termination. Choose this for differentiable novel view synthesis with fixed-budget point initialization.

## Operating characteristics
- **Time Complexity:** Traversal is proportional to the number of cells visited per ray. Local adjacency reduces the cost of finding the next cell from $O(\log N)$ (BVH) to $O(1)$ (adjacency lookup), but requires precomputing the adjacency graph [S1, unofficial].
- **Memory Complexity:** Requires storing the adjacency graph, which can be large for complex Voronoi diagrams. Morton ordering improves cache coherence [S1, unofficial].
- **Performance:** Improves GPU throughput by enhancing memory coherence across neighboring rays and reducing traversal overhead [S1, unofficial].
- **Strengths:** Faster traversal than global BVH for dense Voronoi grids; better cache locality due to Morton ordering and tile scheduling [S1, unofficial].
- **Limitations:** Requires precomputed adjacency; culling threshold $\tau$ must be tuned; precision issues at cell boundaries [G].
- **When to use:** When rendering large-scale Voronoi tessellations (e.g., astrophysical simulations) where traversal cost dominates [G].
- **When not to use:** For sparse or dynamic Voronoi diagrams where adjacency computation is too costly [G].
## Background
This method was introduced in the context of differentiable Voronoi ray tracing, building on the Radiant Foam renderer [S1, unofficial]. It addresses the limitations of global BVH intersection queries for Voronoi diagrams, which are inefficient due to the irregular shape of cells [S1, unofficial]. The approach was demonstrated to support interactive rendering on mobile devices and advanced camera effects like fisheye projection and motion blur [S1, unofficial].
## Sources
[S1] Differentiable Voronoi Ray Tracing Beyond Rasterization Speeds, https://arxiv.org/abs/2608.17682, fetched 2026-10-27 (unofficial)
