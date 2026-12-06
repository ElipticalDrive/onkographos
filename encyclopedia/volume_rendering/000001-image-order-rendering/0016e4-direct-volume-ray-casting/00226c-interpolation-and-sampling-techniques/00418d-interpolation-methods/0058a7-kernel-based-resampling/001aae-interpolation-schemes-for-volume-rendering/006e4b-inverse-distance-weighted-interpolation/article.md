# Inverse Distance Weighted Interpolation

Also called: IDW, Inverse Distance Weighting, Inverse Distance Interpolation, IDW Interpolation, Shepard's method

## Overview
Inverse Distance Weighted (IDW) interpolation estimates the value of a scalar field at a query point $\mathbf{p}$ as a weighted average of known sample values, where the influence of each sample decreases as its Euclidean distance from $\mathbf{p}$ increases [S1][S4, unofficial]. Unlike [Trilinear Interpolation](1531-trilinear-interpolation.md), which is restricted to regular grids and guarantees $C^0$ continuity along interior faces, IDW operates on scattered or irregular points and does not inherently guarantee continuity across cell boundaries [S1]. It is applied to scattered or irregular point sets where grid-aligned interpolation is not feasible [S4, unofficial].

## How it works
**Inputs:**
- A set of $N$ known samples, where each sample $i$ consists of a 3D position $\mathbf{p}_i = (x_i, y_i, z_i)$ and a scalar value $V_i$ [S1][S4, unofficial].
- A query position $\mathbf{p} = (x, y, z)$ along the ray [G].
- Parameters:
  - $k$: The number of nearest neighbors to consider. Typical values: 3 [S3, unofficial] or up to 16 [S4, unofficial].
  - $power$: The exponent for the distance decay. Typical value: 2 [S4, unofficial].
  - $searchRadius$: Optional maximum distance to consider samples. If no neighbors are found within this radius, a sentinel value is returned [S4, unofficial].
  - $\epsilon$: A small constant (e.g., $10^{-8}$) added to distances to prevent division by zero [S3, unofficial], though some implementations use an exact-hit short-circuit instead [S4, unofficial].

**Data Structures:**
- **Sample Point**: A structure containing `x`, `y`, `z` (floats) and `value` (float) [S2, S4, unofficial].
- **Spatial Index**: A KD-Tree or uniform hash grid to efficiently query the $k$ nearest neighbors [S2, S4, unofficial].

**Steps:**
1. **Query Neighbors**: Find the $k$ nearest sample points $\{\mathbf{p}_1, \dots, \mathbf{p}_k\}$ to the query point $\mathbf{p}$ using a spatial index such as a KD-Tree [S2, unofficial] or a uniform hash grid [S4, unofficial].
2. **Check Exact Hit**: If any neighbor $\mathbf{p}_i$ coincides exactly with $\mathbf{p}$ (distance $d_i = 0$), return $V_i$ immediately [S4, unofficial].
3. **Compute Distances**: Calculate the Euclidean distance $d_i$ from $\mathbf{p}$ to each neighbor $\mathbf{p}_i$:
   $$ d_i = \sqrt{(x - x_i)^2 + (y - y_i)^2 + (z - z_i)^2} $$
4. **Compute Weights**: Calculate the weight $w_i$ for each neighbor:
   $$ w_i = \frac{1}{d_i^{power}} $$
   If using a fixed neighbor count $k$ as in [S3, unofficial], weights are normalized:
   $$ w_i = \frac{1/d_i}{\sum_{j=1}^k 1/d_j} $$
   [S3, unofficial]
5. **Interpolate**: Compute the interpolated value $V(\mathbf{p})$:
   $$ V(\mathbf{p}) = \frac{\sum_{i=1}^k w_i V_i}{\sum_{i=1}^k w_i} $$
   [S4, unofficial]
   If using the specific cell-vertex formulation from [S1] for a point inside a hexahedral cell with vertices $j=0..7$:
   $$ w_i = \frac{\prod_{k=0, k \neq i}^7 [d_k(P)]^2}{\sum_{j=0, j \neq i}^7 \prod_{l=0, l \neq j}^7 [d_l(P)]^2} $$
   [S1]
6. **Handle Empty Case**: If no neighbors are found (or $searchRadius$ is exceeded), return a nodata sentinel value (e.g., $-10^{29}$) [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inverse_distance_weighted_interpolation(query_point, samples, k=3, power=2, epsilon=1e-8):
    """
    Interpolate value at query_point using k nearest neighbors from samples.
    samples: list of (x, y, z, value)
    """
    # 1. Compute distances to all samples and find k nearest
    dists = []
    for (sx, sy, sz, sv) in samples:
        d = ((query_point[0] - sx)**2 + (query_point[1] - sy)**2 + (query_point[2] - sz)**2)**0.5
        dists.append((d, sv))
    dists.sort(key=lambda x: x[0])
    neighbors = dists[:k]

    if not neighbors:
        return -1e29  # Sentinel for no data [S4, unofficial]

    # 2. Check for exact hit (distance ~ 0)
    for dist, val in neighbors:
        if dist < epsilon:
            return val

    # 3. Compute weights and interpolated value
    numerator = 0.0
    denominator = 0.0

    for dist, val in neighbors:
        weight = 1.0 / (dist ** power + epsilon)
        numerator += weight * val
        denominator += weight

    if denominator == 0.0:
        return numerator / 1.0  # Fallback per [S2, unofficial]

    return numerator / denominator
```

**Edge Cases and Pitfalls:**
- **Division by Zero**: If the query point coincides with a sample, $d_i=0$. An exact-hit short-circuit is required [S4, unofficial].
- **Continuity**: IDW does not guarantee $C^0$ continuity along interior faces of a grid if only the vertices of the containing cell are used [S1]. To minimize this, one can include vertices from all adjacent cells sharing a face [S1].
- **Vector Data**: This method is strictly for scalar values (density, heat). It does not support vectorial or multi-dimensional corner values directly [S5, unofficial].
- **Sparsity**: Local methods may ignore contributions from distant cells, leading to sparse sampling artifacts if the neighborhood is too small [S1].

## Subtopics

### [Linear Sampling Method](20918-linear-sampling-method.md)
An accelerated technique for tetrahedral cells that decomposes 3D IDW into cheaper 2D and 1D operations, avoiding repeated distance calculations.

## Operating characteristics
- **Time Complexity**: $O(N)$ to build a uniform hash grid [S4, unofficial] or $O(N \log N)$ for a KD-Tree [S2, unofficial]; $O(1)$ or $O(\log N)$ per query depending on the index [S2, S4, unofficial]. Without an index, it is $O(N)$ per query [G].
- **Memory Complexity**: $O(N)$ to store the samples and the spatial index [S2, S4, unofficial].
- **Performance**: Suitable for static datasets where the index can be precomputed [S4, unofficial]. For dynamic data, rebuilding the index is costly [G].
- **Strengths**: Works on unstructured/scattered data; simple to implement; intuitive distance-based weighting [S1][S4, unofficial].
- **Limitations**: No guaranteed $C^0$ continuity along interior faces [S1]; performance depends heavily on spatial index construction and neighbor search [S2, S4, unofficial].
- **When to Use**: Unstructured point clouds, scattered assay data, or when grid alignment is not possible [S4, S5, unofficial].
- **When Not to Use**: Regular volumetric grids where $C^0$ continuity and hardware-accelerated trilinear interpolation are required [S1][S5, unofficial].

## Background
IDW was introduced in the context of direct volume rendering of curvilinear volumes by [S1] (1990s), citing earlier work [BS84, BL84, Fra82] on distance-weighted interpolation schemes. It is widely used in geostatistics (Shepard's method) and has been adapted for volume rendering of scattered data such as drill-hole assays [S4, unofficial]. The method is noted for its simplicity but also for its lack of continuity guarantees compared to grid-based methods [S1].

## Sources
[S1] Direct volume rendering of curvilinear volumes, https://doi.org/10.1145/99308.99318, fetched 2026-10-28
[S2] jarusified/WebGL-Volume-rendering, https://github.com/jarusified/WebGL-Volume-rendering, fetched 2026-10-27 (unofficial)
[S3] Amazingren/Gaussian-JEPA, https://github.com/Amazingren/Gaussian-JEPA, fetched 2026-10-27 (unofficial)
[S4] feat: 3D IDW interpolation volume and voxel visualisation, https://github.com/darkmine-oss/baselode/pull/50, fetched 2026-10-27 (unofficial)
[S5] ;Г, ,1:. 'i f ,3 Ψ |'̂*i, ̂ t ѴУ t ̂ -.̂ 'j f'\ ' ‘'̂ '· îM. Vl ■I ·' !■' Í; 1 ! é .1 li ifi; .· ̂'■ '’(■H ' ■'“' ’"ΐ ΐ'-ΐ ...., https://repository.bilkent.edu.tr/server/api/core/bitstreams/a7dc03c6-3640-4028-b1b3-d6296aa2d23c/content, fetched 2026-10-30 (unofficial)
