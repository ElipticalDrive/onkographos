# Hermite Data Computation via Bisection

Also called: Bisection-based Hermite Data Computation, Edge Crossing Detection with Bisection

## Overview
This method computes Hermite data (intersection points and surface normals) for all edges of an adaptive octree that cross an implicit isosurface [S1, unofficial]. It serves as the geometric foundation for dual contouring by providing precise vertex locations and normals required to solve Quadratic Error Functions (QEFs) [S1, unofficial]. Unlike standard marching cubes which only yields vertex positions, this approach refines linear interpolation guesses using bisection to achieve high-accuracy intersection detection, which is critical for preserving sharp features and curved surfaces in adaptive grids [S1, unofficial].

## How it works
The algorithm iterates over all leaf cells of the octree, identifies edges with sign changes in the scalar field, and refines the intersection location using bisection [S1, unofficial]. It then computes normals either from available gradients or via finite differences [S1, unofficial].

**Inputs:**
- `octree`: An adaptive octree structure containing leaf cells with corner values and bounds [S1, unofficial].
- `iso_value`: The scalar isovalue defining the surface [S1, unofficial].
- `func`: An implicit function evaluator capable of batch evaluation of scalar values and gradients [S1, unofficial].

**Outputs:**
- A collection of `HermitePoint` structures, each containing the 3D position, normal vector, and parameter $t$ along the edge [S1, unofficial].

**Data Structures:**
- `EdgeCrossing`: A temporary struct used during collection [S1, unofficial].
  - `p0`: `[f64; 3]` - Start point of the edge [S1, unofficial].
  - `p1`: `[f64; 3]` - End point of the edge [S1, unofficial].
  - `v0`: `f64` - Signed function value at `p0` ($f(p_0) - \text{iso\_value}$) [S1, unofficial].
  - `v1`: `f64` - Signed function value at `p1` ($f(p_1) - \text{iso\_value}$) [S1, unofficial].
  - `leaf_idx`: `usize` - Index of the leaf cell containing the edge [S1, unofficial].
  - `edge`: `u8` - Index of the edge (0–11) within the cell [S1, unofficial].
  - `comp_id`: `u8` - Component ID for multi-component cells (derived from connected component analysis) [S1, unofficial].
- `HermitePoint`: The final output structure [S1, unofficial].
  - `pos`: `[f64; 3]` - Refined intersection point [S1, unofficial].
  - `normal`: `[f64; 3]` - Normalized gradient at the intersection [S1, unofficial].
  - `t`: `f64` - Barycentric parameter along the edge $[0, 1]$ [S1, unofficial].

**Parameters:**
- `bisection_iters`: Number of bisection iterations. Typical value: 10 [S1, unofficial]. The source notes that 8 iterations provide $\sim 1/256$ cell accuracy [S1, unofficial].
- `cell_size_at_max`: Physical size of a cell at maximum depth, calculated as $\frac{\text{bounds.size}}{2^{\text{max\_depth}}}$ [S1, unofficial]. Used for finite difference step size [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    - Calculate `cell_size_at_max` using the octree bounds and maximum depth [S1, unofficial].
    - Initialize lists for `lo_t`, `hi_t`, and `lo_val` for all crossings [S1, unofficial].

2.  **Sign Change Detection:**
    - Iterate over all leaf cells in the octree [S1, unofficial].
    - For each leaf, iterate over its 12 edges [S1, unofficial].
    - For each edge, retrieve the signed corner values $v_0$ and $v_1$ [S1, unofficial].
    - If $(v_0 < 0.0) \neq (v_1 < 0.0)$, a sign change exists [S1, unofficial].
    - Create an `EdgeCrossing` record with endpoints `p0`, `p1`, values `v0`, `v1`, and metadata (`leaf_idx`, `edge`, `comp_id`) [S1, unofficial].
    - Store all crossings in a flat list `all_edges` [S1, unofficial].

3.  **Bisection Refinement:**
    - For each crossing $i$, initialize interval $[lo_i, hi_i] = [0.0, 1.0]$ and $lo\_val_i = v_0$ [S1, unofficial].
    - Compute initial linear interpolation guess:
      $$ t = \frac{-v_0}{v_1 - v_0} $$
      If $|v_1 - v_0| < 10^{-15}$, set $t = 0.5$ [S1, unofficial].
    - Clamp $t$ to $[0.0, 1.0]$ [S1, unofficial].
    - Perform `bisection_iters` iterations:
      - Compute midpoint parameter: $t_{mid} = \frac{lo_i + hi_i}{2}$ [S1, unofficial].
      - Compute 3D position: $\mathbf{pos} = \mathbf{p}_0 + t_{mid} (\mathbf{p}_1 - \mathbf{p}_0)$ [S1, unofficial].
      - Batch evaluate the implicit function at all midpoints to get scalar values [S1, unofficial].
      - Compute signed mid-value: $mid\_val = f(\mathbf{pos}) - \text{iso\_value}$ [S1, unofficial].
      - Update interval:
        - If $\text{sign}(mid\_val) == \text{sign}(lo\_val_i)$, set $lo_i = t_{mid}$ and $lo\_val_i = mid\_val$ [S1, unofficial].
        - Else, set $hi_i = t_{mid}$ [S1, unofficial].

4.  **Final Intersection Computation:**
    - For each crossing, compute final $t = \frac{lo_i + hi_i}{2}$ [S1, unofficial].
    - Compute final position $\mathbf{pos} = \mathbf{p}_0 + t (\mathbf{p}_1 - \mathbf{p}_0)$ [S1, unofficial].

5.  **Normal Computation:**
    - Attempt to retrieve gradients from the batch evaluation performed in the last bisection step or a dedicated evaluation at final positions [S1, unofficial].
    - If gradients $\mathbf{g}$ are available:
      - If $\|\mathbf{g}\| > 10^{-12}$, compute $\mathbf{n} = \frac{\mathbf{g}}{\|\mathbf{g}\|}$ [S1, unofficial].
      - Else, default $\mathbf{n} = [0.0, 0.0, 1.0]$ [S1, unofficial].
    - If gradients are not available, estimate them using finite differences:
      - Step size $h = \text{cell\_size\_at\_max} \times 0.01$ [S1, unofficial].
      - Compute central differences or forward differences based on the implicit function evaluator's capabilities [S1, unofficial].
      - Normalize the estimated gradient using the logic above [S1, unofficial].

6.  **Storage:**
    - Store the resulting `HermitePoint` (pos, normal, t) in the octree's `hermite_data` structure, associated with the leaf index and edge index [S1, unofficial].

**Pitfalls:**
- Division by zero in linear interpolation: Handled by defaulting $t$ to $0.5$ when $|v_1 - v_0| < 10^{-15}$ [S1, unofficial].
- Zero-length gradient: Handled by defaulting the normal to $[0.0, 0.0, 1.0]$ when magnitude $< 10^{-12}$ [S1, unofficial].
- The method relies on identifying sign changes across edges of leaf cells; if no sign change exists on an edge, no Hermite data is computed for that edge [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_hermite_data(octree, iso_value, func, bisection_iters=10):
    """
    Computes Hermite data for all sign-changing edges in an adaptive octree.
    """
    max_depth = octree.max_depth
    bounds_size = octree.bounds.size
    cell_size_at_max = bounds_size / (1 << max_depth)
    
    all_edges = []
    
    # Standard cube edge-to-corner mapping (0-11)
    EDGE_CORNERS = [
        (0, 1), (1, 3), (3, 2), (2, 0),
        (4, 5), (5, 7), (7, 6), (6, 4),
        (0, 4), (1, 5), (3, 7), (2, 6)
    ]
    
    for leaf_idx, leaf in enumerate(octree.leaves):
        for edge_idx in range(12):
            c0, c1 = EDGE_CORNERS[edge_idx]
            v0 = leaf.corner_values[c0] - iso_value
            v1 = leaf.corner_values[c1] - iso_value
            
            if (v0 < 0.0) != (v1 < 0.0):
                p0 = leaf.bounds.corner(c0)
                p1 = leaf.bounds.corner(c1)
                # Sources do not specify the component ID calculation; default to 0 [G]
                comp_id = 0
                all_edges.append({
                    'p0': p0, 'p1': p1, 'v0': v0, 'v1': v1,
                    'leaf_idx': leaf_idx, 'edge': edge_idx, 'comp_id': comp_id
                })
                
    num_crossings = len(all_edges)
    if num_crossings == 0:
        return []

    lo_t = [0.0] * num_crossings
    hi_t = [1.0] * num_crossings
    lo_val = [edge['v0'] for edge in all_edges]
    
    # Initial linear interpolation guess
    for i in range(num_crossings):
        denom = all_edges[i]['v1'] - all_edges[i]['v0']
        if abs(denom) < 1e-15:
            t_init = 0.5
        else:
            t_init = -all_edges[i]['v0'] / denom
        t_init = max(0.0, min(1.0, t_init))
        
    for _ in range(bisection_iters):
        if num_crossings == 0:
            break
            
        mid_points = []
        for i in range(num_crossings):
            t = (lo_t[i] + hi_t[i]) * 0.5
            pos = [
                all_edges[i]['p0'][0] + t * (all_edges[i]['p1'][0] - all_edges[i]['p0'][0]),
                all_edges[i]['p0'][1] + t * (all_edges[i]['p1'][1] - all_edges[i]['p0'][1]),
                all_edges[i]['p0'][2] + t * (all_edges[i]['p1'][2] - all_edges[i]['p0'][2])
            ]
            mid_points.append(pos)
            
        result = func.evaluate_batch(mid_points)
        
        for i in range(num_crossings):
            mid_val = result.values[i] - iso_value
            mid_t = (lo_t[i] + hi_t[i]) * 0.5
            if (mid_val < 0.0) == (lo_val[i] < 0.0):
                lo_t[i] = mid_t
                lo_val[i] = mid_val
            else:
                hi_t[i] = mid_t

    hermite_points = []
    final_points = []
    for i in range(num_crossings):
        t = (lo_t[i] + hi_t[i]) * 0.5
        pos = [
            all_edges[i]['p0'][0] + t * (all_edges[i]['p1'][0] - all_edges[i]['p0'][0]),
            all_edges[i]['p0'][1] + t * (all_edges[i]['p1'][1] - all_edges[i]['p0'][1]),
            all_edges[i]['p0'][2] + t * (all_edges[i]['p1'][2] - all_edges[i]['p0'][2])
        ]
        final_points.append(pos)
        
    result = func.evaluate_batch(final_points)
    
    for i in range(num_crossings):
        t = (lo_t[i] + hi_t[i]) * 0.5
        pos = final_points[i]
        
        if result.gradients is not None:
            g = result.gradients[i]
            norm = math.sqrt(g[0]**2 + g[1]**2 + g[2]**2)
            if norm > 1e-12:
                normal = [g[0]/norm, g[1]/norm, g[2]/norm]
            else:
                normal = [0.0, 0.0, 1.0]
        else:
            h = cell_size_at_max * 0.01
            g = [0.0, 0.0, 0.0]
            for dim in range(3):
                pos_plus = pos.copy()
                pos_plus[dim] += h
                pos_minus = pos.copy()
                pos_minus[dim] -= h
                g[dim] = (func.evaluate_batch([pos_plus]).values[0] - func.evaluate_batch([pos_minus]).values[0]) / (2.0 * h)
            norm = math.sqrt(g[0]**2 + g[1]**2 + g[2]**2)
            if norm > 1e-12:
                normal = [g[0]/norm, g[1]/norm, g[2]/norm]
            else:
                normal = [0.0, 0.0, 1.0]
                
        hermite_points.append({
            'pos': pos, 'normal': normal, 't': t,
            'leaf_idx': all_edges[i]['leaf_idx'],
            'edge': all_edges[i]['edge'],
            'comp_id': all_edges[i]['comp_id']
        })
        
    return hermite_points
```

## Subtopics

### [Edge Completeness Enforcement](825-edge-completeness-enforcement.md)
Ensures all edges with sign changes have complete 4-cell neighborhoods at the same depth to eliminate geometric gaps at depth boundaries.

### [Octree-based Isosurface Search with Taylor Expansion](20181-octree-based-isosurface-search-with-taylor-expansion.md)
Uses higher-order Taylor series expansions instead of linear interpolation for high-accuracy intersection detection via optimization.

## Operating characteristics
- **Time Complexity:** $O(N \cdot I)$, where $N$ is the number of sign-changing edges and $I$ is the number of bisection iterations. Each iteration requires a batch evaluation of the implicit function [G].
- **Memory Complexity:** $O(N)$ to store the edge crossings and Hermite data [G].
- **Performance:** 10 bisection iterations provide $\sim 1/1024$ cell accuracy [S1, unofficial]. 8 iterations provide $\sim 1/256$ accuracy [S1, unofficial].
- **Strengths:** High accuracy for curved and sharp features; works well with adaptive octrees; provides normals required for dual contouring QEFs [S1, unofficial].
- **Limitations:** Requires batch evaluation capability for efficiency; finite difference fallback is computationally expensive; relies on sign changes, so it misses features that do not cross cell edges [S1, unofficial].

## Background
This method is part of the isomesh library's dual contouring implementation [S1, unofficial]. It addresses the need for precise Hermite data in adaptive octree-based surface extraction, where linear interpolation is insufficient for capturing sharp features and curved surfaces accurately [S1, unofficial]. The bisection refinement is a standard numerical technique applied here to improve the precision of edge crossings identified by sign changes [G].

## Sources
[S1] narnia-ai-mason/isomesh, https://github.com/narnia-ai-mason/isomesh, fetched 2026-10-27 (unofficial)
