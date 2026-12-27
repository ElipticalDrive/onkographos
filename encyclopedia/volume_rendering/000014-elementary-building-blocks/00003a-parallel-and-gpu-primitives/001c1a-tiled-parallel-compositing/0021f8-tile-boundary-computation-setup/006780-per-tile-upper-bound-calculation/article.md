# Per-Tile Upper Bound Calculation


## Overview
This method computes a per-tile upper bound on the chord length through a primitive for opacity culling in tiled parallel compositing [S1, unofficial]. It analytically derives bounds from slab intersections rather than relying on coarse rasterization or neural classification [G].

## How it works
**Inputs:**
- Tile $t$ defined by its half-open pixel space rectangle $\Omega_t = [x_{\min}, x_{\max}) \times [y_{\min}, y_{\max})$ [S1, unofficial].
- Primitive geometry parameters $c_0, c_1, c_2$ defining the primitive's orientation and shape [S1, unofficial].
- Primitive density/scaling factor $\sigma$ [S1, unofficial].

**Outputs:**
- Upper bound on chord length for the primitive within tile $t$ [S1, unofficial].

**Data Structures:**
- No persistent data structures; computation is performed per-tile per-primitive [S1, unofficial].

**Steps:**
1. Fix tile $t$ and define its pixel space rectangle $\Omega_t = [x_{\min}, x_{\max}) \times [y_{\min}, y_{\max})$ [S1, unofficial].
2. Index four slab pairs by $i \in \{0, 1, 2, 3\}$ with normals $n_i = \epsilon_{i,0}c_0 + \epsilon_{i,1}c_1 + \epsilon_{i,2}c_2$, where $\epsilon_{i,0} = +1$ is fixed and $\epsilon_{i,1}, \epsilon_{i,2} \in \{+1, -1\}$ [S1, unofficial].
3. For each slab pair with $n_{i,z} \neq 0$, solve $|n_i \cdot (\Delta x, \Delta y, \tau)| \le 1$ for $\tau$ to obtain bounds $s_{i,lo}(x,y)$ and $s_{i,hi}(x,y)$ [S1, unofficial].
4. Compute $m_i(x,y)$ and $h_i$ from the bounds $s_{i,lo}$ and $s_{i,hi}$ [S1, unofficial].
5. The cases $i=j$ reduce to $g_{ii} = 2h_i$, which is independent of the pixel and tile, providing a global primitive-level bound on the chord length [S1, unofficial]. Multiplying this bound by $\sigma$ gives the primitive-level bound used by the opacity test [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_per_tile_upper_bound(tile_x_min, tile_x_max, tile_y_min, tile_y_max, c0, c1, c2, sigma):
    # Step 1: Define tile pixel space rectangle Omega_t = [x_min, x_max) x [y_min, y_max) [S1, unofficial]
    # Step 2: Index four slab pairs i in {0, 1, 2, 3} with normals n_i = epsilon_{i,0}c_0 + epsilon_{i,1}c_1 + epsilon_{i,2}c_2
    # where epsilon_{i,0} = +1 and epsilon_{i,1}, epsilon_{i,2} in {+1, -1} [S1, unofficial]
    epsilons = [(1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]
    min_g_ii = float('inf')
    
    for i in range(4):
        eps = epsilons[i]
        n_i = (eps[0]*c0[0] + eps[1]*c1[0] + eps[2]*c2[0],
               eps[0]*c0[1] + eps[1]*c1[1] + eps[2]*c2[1],
               eps[0]*c0[2] + eps[1]*c1[2] + eps[2]*c2[2])
        
        # Step 3: For slab pairs with n_{i,z} != 0, solve |n_i . (dx, dy, tau)| <= 1 for tau
        # to obtain bounds s_{i,lo}(x,y) and s_{i,hi}(x,y) [S1, unofficial]
        if abs(n_i[2]) < 1e-9:
            continue
            
        # Step 4: Compute m_i(x,y) and h_i from s_{i,lo} and s_{i,hi} [S1, unofficial]
        # The source excerpt does not provide the explicit formulas for m_i and h_i.
        # h_i would be computed here from the slab bounds.
        h_i = 0.0 # Exact formula not provided in source [S1, unofficial]
        
        # Step 5: Cases i=j reduce to g_{ii} = 2*h_i, independent of pixel and tile [S1, unofficial]
        g_ii = 2.0 * h_i
        if g_ii < min_g_ii:
            min_g_ii = g_ii
            
    # Multiplying the global primitive-level bound by sigma gives the bound for opacity testing [S1, unofficial]
    return sigma * min_g_ii
```

**Edge Cases:**
- $n_{i,z} = 0$: The inequality cannot be solved for $\tau$ directly; these slab pairs are excluded from the iteration per the method's assumption [S1, unofficial].
- Precision: Conservative bounds should be applied to mitigate floating-point errors during $\tau$ resolution [G].

## Subtopics

### [SNUGBOX Tile Culling](24734-snugbox-tile-culling.md)
SNUGBOX Tile Culling is a tile culling algorithm that determines which tiles a 2D Gaussian ellipse intersects by computing the bounding box of the ellipse at a specific opacity threshold, then iterating through slices to find tile intersections. It solves the problem of efficiently identifying the set of tiles that require processing for a given splat, avoiding unnecessary computation for tiles outside the ellipse's influence. It differs from sibling methods by computing a bounding box of the ellipse at a specific opacity threshold and then iterating through slices to find exact tile intersections, rather than using a simple axis-aligned bounding box of the covariance matrix or pixel-level sampling.

## Operating characteristics
- Time complexity: $O(1)$ per primitive per tile, as it evaluates a fixed set of four slab pairs [G].
- Memory complexity: $O(1)$ auxiliary memory.
- Strengths: Provides an analytical bound for opacity culling without per-pixel branching [G].
- Limitations: Requires handling degenerate cases where $n_{i,z} \approx 0$ [S1, unofficial]. Exact formulas for intermediate metrics $m_i$ and $h_i$ are not provided in the source excerpt [S1, unofficial].

## Background
This method originates from the XPR renderer, an extensible cross-platform point-based differentiable renderer [S1, unofficial]. It is used to optimize opacity culling in tiled parallel compositing by providing a per-tile upper bound on chord length [S1, unofficial].

## Sources
[S1] XPR: An Extensible Cross-Platform Point-Based Differentiable Renderer, https://doi.org/10.48550/arxiv.2606.11529, fetched 2026-10-26 (unofficial)
