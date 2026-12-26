# Hermite Data Computation via Bisection

Also called: Bisection-based Hermite Data Computation, Edge Crossing Detection with Bisection

## Overview
This method computes Hermite data (intersection points and surface normals) for an implicit function within an adaptive octree by detecting sign changes on leaf cell edges and refining the intersection locations using bisection [S1, unofficial]. It sets itself apart from linear interpolation methods by providing higher precision for curved sharp edges (cylinders, chamfers) where linear interpolation introduces visible jaggedness, and from Taylor expansion methods by relying on robust bracketing rather than local polynomial approximation [S1, unofficial]. It is primarily used to generate the vertex positions and normals required for Dual Contouring [S1, unofficial].

## How it works
**Inputs:**
- `octree`: An adaptive octree structure containing leaf cells. Each leaf cell stores `bounds` (AABB) and `corner_values` (array of 8 scalar field values) [S1, unofficial].
- `func`: An implicit function evaluator $f(\mathbf{x})$ that returns scalar values and optionally gradients at 3D points [S1, unofficial].
- `bisection_iters`: Number of bisection iterations. The implementation hardcodes 8 iterations, which provides ~1/256 cell accuracy [S1, unofficial].

**Outputs:**
- A list of `HermitePoint` structures, each containing `pos` ($[f64; 3]$), `normal` ($[f64; 3]$), `t` ($[f64]$), and metadata linking the point to its `leaf_idx`, `edge` index, and `comp_id` [S1, unofficial].

**Data Structures:**
1. `SignChangeEdge`: Temporary struct for collection and bisection.
   - `p0`: Start corner of the edge $[f64; 3]$ [S1, unofficial].
   - `p1`: End corner of the edge $[f64; 3]$ [S1, unofficial].
   - `v0`: Signed scalar value at `p0` ($f(\mathbf{p}_0) - iso\_value$) $[f64]$ [S1, unofficial].
   - `leaf_idx`: Index of the leaf cell $[usize]$ [S1, unofficial].
   - `edge`: Edge index $[0..11]$ $[u8]$ [S1, unofficial].
   - `comp_id`: Connected component ID within the cell $[u8]$ [S1, unofficial].

2. `HermitePoint`: Final output structure.
   - `pos`: Intersection position $[f64; 3]$ [S1, unofficial].
   - `normal`: Surface normal $[f64; 3]$ [S1, unofficial].
   - `t`: Barycentric parameter $[f64]$ [S1, unofficial].

**Formulas:**
- Midpoint parameter: $t_i = (lo\_t[i] + hi\_t[i]) \times 0.5$ [S1, unofficial].
- 3D position: $\mathbf{pos}_i = \mathbf{p}_0 + t_i (\mathbf{p}_1 - \mathbf{p}_0)$ [S1, unofficial].
- Signed function value: $mid\_val_i = result.values[i]$ (already stored as signed distances relative to iso_value) [S1, unofficial].
- Normal normalization: $\mathbf{n}_i = \mathbf{g}_i / \|\mathbf{g}_i\|$ (if $\|\mathbf{g}_i\| > 10^{-12}$) [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** Calculate `cell_size_at_max` = `octree.bounds.size` / $(2^{max\_depth})$ [S1, unofficial]. Identify all leaf cells [S1, unofficial]. For each leaf, compute connected components of the isosurface within the cell using a corner mask (bitmask of corners where $f(\mathbf{x}) > iso\_value$) to determine `comp_id` for edges [S1, unofficial].
2. **Edge Crossing Collection:** Iterate over all leaf cells [S1, unofficial]. For each leaf, iterate over its 12 edges [S1, unofficial]. For edges with sign changes, identify corner indices `c0` and `c1` [S1, unofficial]. Compute signed values: $v_0 = leaf.corner\_values[c0] - iso\_value$ and $v_1 = leaf.corner\_values[c1] - iso\_value$ [S1, unofficial]. If $(v_0 < 0.0) \neq (v_1 < 0.0)$, a sign change exists [S1, unofficial]. Create a `SignChangeEdge` struct with `p0`, `p1`, `v0`, `leaf_idx`, `edge`, and `comp_id` [S1, unofficial]. Collect all such edges into a global list `all_edges` [S1, unofficial].
3. **Bisection Refinement:** Initialize arrays for bisection state for all `num_crossings` edges: `lo_t` = $[0.0, \dots, 0.0]$, `hi_t` = $[1.0, \dots, 1.0]$, `lo_val` = $[v_0, \dots, v_0]$ [S1, unofficial]. Compute an initial guess for $t$ using linear interpolation: $t = -v_0 / (v_1 - v_0)$; if $|v_1 - v_0| < 10^{-15}$, use $t = 0.5$; clamp $t$ to $[0.0, 1.0]$ [S1, unofficial]. Perform 8 bisection iterations [S1, unofficial]:
   - If `num_crossings` == 0, break.
   - Compute midpoints: $t_i = (lo\_t[i] + hi\_t[i]) \times 0.5$, $\mathbf{pos}_i = \text{lerp3}(all\_edges[i].p0, all\_edges[i].p1, t_i)$ [S1, unofficial].
   - Batch evaluate $f(\mathbf{pos}_i)$ for all $i$ [S1, unofficial].
   - Compute $mid\_val_i = result.values[i]$ (already signed) [S1, unofficial].
   - Update intervals: If $(mid\_val_i < 0.0) == (lo\_val[i] < 0.0)$, set $lo\_t[i] = t_i$ and $lo\_val[i] = mid\_val_i$; otherwise, set $hi\_t[i] = t_i$ and $hi\_val[i] = mid\_val_i$ [S1, unofficial].
   - After iterations, compute final $t_i = (lo\_t[i] + hi\_t[i]) \times 0.5$ [S1, unofficial].
   - Compute final positions: $\mathbf{pos}_i = \text{lerp3}(all\_edges[i].p0, all\_edges[i].p1, t_i)$ [S1, unofficial].
4. **Normal Computation:** If gradients are available from the batch evaluation in step 3, normalize each gradient $\mathbf{g}_i$: if $\|\mathbf{g}_i\| > 10^{-12}$, $\mathbf{n}_i = \mathbf{g}_i / \|\mathbf{g}_i\|$; else $\mathbf{n}_i = [0.0, 0.0, 1.0]$ [S1, unofficial]. If gradients are not available, estimate gradients using finite differences with step size $h = cell\_size\_at\_max \times 0.01$ [S1, unofficial]. Normalize estimated gradients using the same logic [S1, unofficial].
5. **Output Generation:** Create `HermitePoint` for each crossing with `pos` = $\mathbf{pos}_i$, `normal` = $\mathbf{n}_i$, `t` = $t_i$ [S1, unofficial]. Store these in the octree's `hermite_data` structure, associated with `leaf_idx`, `edge`, and `comp_id` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_hermite_data(octree, func):
    iso_value = octree.iso_value
    max_depth = octree.max_depth
    cell_size_at_max = octree.bounds.size / (1 << max_depth)
    leaves = octree.get_leaves()

    # Step 0: Precompute components for each leaf
    leaf_components = []
    for leaf in leaves:
        corner_mask = 0
        for i in range(8):
            if leaf.corner_values[i] > iso_value:
                corner_mask |= (1 << i)
        # BFS for connected components on the 8 corners
        components = []
        visited = [False] * 8
        for start in range(8):
            if (corner_mask >> start) & 1 == 0 or visited[start]:
                continue
            comp = []
            queue = [start]
            visited[start] = True
            while queue:
                cur = queue.pop(0)
                comp.append(cur)
                for nb in range(8):
                    if (corner_mask >> nb) & 1 and not visited[nb] and are_adjacent(cur, nb):
                        visited[nb] = True
                        queue.append(nb)
            components.append(comp)
        leaf_components.append(components)

    # Step 1: Collect sign-change edges
    all_edges = []
    for idx, leaf in enumerate(leaves):
        components = leaf_components[idx]
        for edge in range(12):
            c0, c1 = EDGE_CORNERS[edge]
            v0 = leaf.corner_values[c0] - iso_value
            v1 = leaf.corner_values[c1] - iso_value

            if (v0 < 0.0) != (v1 < 0.0):
                p0 = leaf.bounds.corner(c0)
                p1 = leaf.bounds.corner(c1)
                comp_id = get_edge_component(components, corner_mask, edge)
                all_edges.append({
                    'p0': p0, 'p1': p1, 'v0': v0, 'v1': v1,
                    'leaf_idx': idx, 'edge': edge, 'comp_id': comp_id
                })

    num_crossings = len(all_edges)
    if num_crossings == 0:
        return []

    # Step 2: Bisection initialization
    lo_t = [0.0] * num_crossings
    hi_t = [1.0] * num_crossings
    lo_val = [e['v0'] for e in all_edges]
    hi_val = [e['v1'] for e in all_edges]

    # Initial linear interpolation guess (for fallback/estimation)
    for i in range(num_crossings):
        denom = all_edges[i]['v1'] - all_edges[i]['v0']
        if abs(denom) < 1e-15:
            t_init = 0.5
        else:
            t_init = -all_edges[i]['v0'] / denom
        t_init = max(0.0, min(1.0, t_init))
        # Bisection bounds remain [0,1], t_init is noted per spec

    # Perform 8 bisection iterations
    for _ in range(8):
        if num_crossings == 0:
            break

        mid_points = []
        for i in range(num_crossings):
            t = (lo_t[i] + hi_t[i]) * 0.5
            mid_points.append(lerp3(all_edges[i]['p0'], all_edges[i]['p1'], t))

        results = func.batch_evaluate(mid_points)

        for i in range(num_crossings):
            mid_val = results.values[i]  # Already signed distances relative to iso_value
            mid_t = (lo_t[i] + hi_t[i]) * 0.5

            if (mid_val < 0.0) == (lo_val[i] < 0.0):
                lo_t[i] = mid_t
                lo_val[i] = mid_val
            else:
                hi_t[i] = mid_t
                hi_val[i] = mid_val

    # Step 3: Final positions and normals
    crossing_points = []
    for i in range(num_crossings):
        t = (lo_t[i] + hi_t[i]) * 0.5
        crossing_points.append(lerp3(all_edges[i]['p0'], all_edges[i]['p1'], t))

    normals = []
    if crossing_points:
        results = func.batch_evaluate(crossing_points)
        if results.gradients:
            for g in results.gradients:
                norm = length(g)
                if norm > 1e-12:
                    normals.append(g / norm)
                else:
                    normals.append([0.0, 0.0, 1.0])
        else:
            fd_grads = func.estimate_gradients_fd(crossing_points, cell_size_at_max * 0.01)
            for g in fd_grads:
                norm = length(g)
                if norm > 1e-12:
                    normals.append(g / norm)
                else:
                    normals.append([0.0, 0.0, 1.0])
    else:
        normals = []

    # Step 4: Construct output
    hermite_data = []
    for i in range(num_crossings):
        t = (lo_t[i] + hi_t[i]) * 0.5
        hermite_data.append({
            'pos': crossing_points[i],
            'normal': normals[i],
            't': t,
            'leaf_idx': all_edges[i]['leaf_idx'],
            'edge': all_edges[i]['edge'],
            'comp_id': all_edges[i]['comp_id']
        })

    return hermite_data

def lerp3(p0, p1, t):
    return [p0[j] + t * (p1[j] - p0[j]) for j in range(3)]

def length(v):
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def are_adjacent(a, b):
    return bin(a ^ b).count('1') == 1

EDGE_CORNERS = [
    (0, 1), (1, 3), (3, 2), (2, 0),
    (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (3, 7), (2, 6)
]

def get_edge_component(components, mask, edge):
    c0, c1 = EDGE_CORNERS[edge]
    for cid, comp in enumerate(components):
        if c0 in comp and c1 in comp:
            return cid
    return 0
```

**Edge Cases and Pitfalls:**
- **Division by Zero in Linear Interpolation:** If $|v_1 - v_0| < 10^{-15}$, linear interpolation is unstable [S1, unofficial]. Handled by defaulting $t$ to 0.5 [S1, unofficial].
- **Zero-Length Gradient:** If the gradient magnitude is $< 10^{-12}$, normalization fails [S1, unofficial]. Default to $[0.0, 0.0, 1.0]$ [S1, unofficial].
- **No Sign Change:** If no sign change exists on an edge, no Hermite data is computed for that edge [S1, unofficial].
- **Precision:** 8 bisection iterations provide approximately $1/256$ cell accuracy [S1, unofficial].

## Subtopics

### [Edge Completeness Enforcement](825-edge-completeness-enforcement.md)
Edge Completeness Enforcement is a post-processing step in adaptive octree surface extraction that ensures all edges with sign changes possess complete 4-cell neighborhoods at the same depth, thereby eliminating geometric gaps at depth boundaries. It sets itself apart from standard extraction by enforcing topological consistency across level boundaries. Choose it when extracting surfaces from highly adaptive octrees where depth mismatches would otherwise cause holes.

### [Octree-based Isosurface Search with Taylor Expansion](20181-octree-based-isosurface-search-with-taylor-expansion.md)
This method computes isosurface intersection points within an adaptive octree structure by evaluating the scalar field $u(\mathbf{r})$ using higher-order Taylor series expansions rather than linear interpolation, allowing for high-accuracy intersection detection via optimization. It sets itself apart from standard linear isovalue search methods by replacing linear edge interpolation with local Taylor expansions, enabling the use of gradient-based or bisectional optimization to find intersections with high precision. Choose it when the implicit function is smooth and high-order derivatives are available, as it converges faster on complex curvature than linear bracketing.

## Operating characteristics
- **Time Complexity:** $O(E \cdot I)$, where $E$ is the number of sign-change edges and $I$ is the number of bisection iterations [G].
- **Memory Complexity:** $O(E)$ to store the edge crossings and Hermite data [G].
- **Performance:** 8 iterations are sufficient for high-quality surfaces [S1, unofficial].
- **Strengths:** Robust convergence due to bracketing [S1, unofficial]. Higher accuracy than linear interpolation for curved sharp edges (cylinders, chamfers) [S1, unofficial].
- **Limitations:** Requires connected component analysis per leaf cell to handle multi-component surfaces correctly [S1, unofficial].
- **When to Use:** When high precision is required for curved sharp edges where linear interpolation introduces jaggedness [S1, unofficial].
- **When Not to Use:** When performance is critical and linear accuracy is sufficient [G].

## Background
This method is part of the Dual Contouring pipeline for adaptive octrees [S1, unofficial]. The use of bisection for edge crossing refinement is a standard technique in implicit surface rendering to improve upon linear interpolation artifacts [S1, unofficial].

## Sources
[S1] narnia-ai-mason/isomesh, https://github.com/narnia-ai-mason/isomesh, fetched 2026-10-27 (unofficial)
