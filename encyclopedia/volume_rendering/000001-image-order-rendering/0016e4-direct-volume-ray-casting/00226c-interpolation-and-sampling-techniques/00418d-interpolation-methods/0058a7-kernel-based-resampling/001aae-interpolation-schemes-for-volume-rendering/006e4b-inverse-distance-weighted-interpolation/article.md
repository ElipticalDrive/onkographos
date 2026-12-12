# Inverse Distance Weighted Interpolation

Also called: IDW, Inverse Distance Weighting, Inverse Distance Interpolation, IDW Interpolation, Shepard's method

## Overview
Inverse Distance Weighted (IDW) interpolation estimates the value of a continuous scalar field at a query point $\mathbf{p}$ by computing a weighted average of known sample values, where the influence of each sample decreases as its distance from $\mathbf{p}$ increases [S1][S4, unofficial]. Unlike grid-based reconstruction schemes, IDW operates on scattered data and does not require a regular voxel topology, making it suitable for irregular sampling, point-cloud volumes, or unstructured meshes [S1][S4, unofficial]. It differs from sibling methods like [Trilinear Interpolation](1531-trilinear-interpolation.md) by relying on explicit Euclidean distance metrics rather than assuming linear variation within grid cells [S1].

## How it works
**Inputs:**
- A set of $N$ known sample points $\mathcal{S} = \{(\mathbf{p}_i, v_i)\}_{i=1}^N$, where $\mathbf{p}_i = (x_i, y_i, z_i)$ are spatial coordinates and $v_i$ are scalar values (e.g., density, temperature) [S1][S4, unofficial].
- A query point $\mathbf{p} = (x, y, z)$ at which the value $V(\mathbf{p})$ is to be estimated [S1].
- Parameters:
  - $k$: Number of nearest neighbors to consider. Typical value: 10–16 [S2, S4, unofficial].
  - $power$: The exponent for distance weighting. Typical value: 2 [S4, unofficial].
  - $\epsilon$: Small constant to prevent division by zero during weight calculation. Typical value: $10^{-8}$ [S3, unofficial].
  - $R_{search}$: Maximum search radius. If no neighbors are found within $R_{search}$, return a nodata sentinel (e.g., $-10^{29}$) [S4, unofficial].

**Data Structures:**
- **Spatial Index:** A KD-Tree or hash grid built from $\mathcal{S}$ to efficiently query the $k$ nearest neighbors [S2, S4, unofficial].
- **Point Structure:** Each sample stores coordinates $(x, y, z)$ and a scalar value $v$ [S2, unofficial].

**Algorithm Steps:**
1. **Query Neighbors:** Use the spatial index to find the $k$ points in $\mathcal{S}$ closest to $\mathbf{p}$ [S2, S4, unofficial].
2. **Check Exact Hit:** If any neighbor $\mathbf{p}_j$ coincides exactly with $\mathbf{p}$ (distance $d_j = 0$), return $v_j$ immediately [S4, unofficial][S1].
3. **Compute Distances:** For each neighbor $i$, calculate the Euclidean distance $d_i = \|\mathbf{p} - \mathbf{p}_i\|$ [S2, S4, unofficial].
4. **Compute Weights:** Calculate the weight $w_i$ for each neighbor using the inverse distance formula:
   $$ w_i = \frac{1}{d_i^{power}} $$
   [S4, unofficial].
5. **Normalize Weights:** Compute the sum of weights $W = \sum_{i=1}^k w_i$ and normalize:
   $$ \hat{w}_i = \frac{w_i}{W} $$
   [S1][S4, unofficial].
6. **Interpolate:** Compute the final value:
   $$ V(\mathbf{p}) = \sum_{i=1}^k \hat{w}_i v_i $$
   [S1][S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inverse_distance_weighted_interpolation(query_point, samples, k=10, power=2, epsilon=1e-8, search_radius=None):
    """
    Interpolate value at query_point using IDW from samples.
    
    Args:
        query_point: tuple (x, y, z)
        samples: list of tuples ((x, y, z), value)
        k: number of nearest neighbors
        power: IDW exponent
        epsilon: small constant for numerical stability
        search_radius: optional max distance; if None, use all k neighbors
        
    Returns:
        interpolated value or sentinel if no neighbors found
    """
    # Step 1: Compute distances and filter by search radius
    candidates = []
    for (x, y, z), val in samples:
        dx = query_point[0] - x
        dy = query_point[1] - y
        dz = query_point[2] - z
        dist = (dx*dx + dy*dy + dz*dz) ** 0.5
        if search_radius is None or dist <= search_radius:
            candidates.append((dist, val))

    # Step 2: Sort by distance and select k nearest neighbors
    candidates.sort(key=lambda item: item[0])
    neighbors = candidates[:k]

    if not neighbors:
        return -1e29  # Sentinel value for nodata [S4, unofficial]

    # Step 3: Check for exact hit
    for dist, val in neighbors:
        if dist == 0.0:
            return val  # Exact hit short-circuit [S4, unofficial][S1]

    # Step 4 & 5: Compute weights, accumulate numerator and denominator
    numerator = 0.0
    denominator = 0.0
    for dist, val in neighbors:
        weight = 1.0 / (dist ** power + epsilon)
        numerator += weight * val
        denominator += weight

    # Step 6: Normalize and return interpolated value
    if denominator == 0.0:
        return numerator / 1.0  # Fallback [S2, unofficial]
    return numerator / denominator
```

**Edge Cases and Pitfalls:**
- **Exact Coincidence:** If the query point coincides with a sample point, $d_i=0$ causes division by zero. The implementation must short-circuit and return the sample's value directly [S4, unofficial][S1].
- **Empty Neighbor Set:** If no samples are found within the search radius, the method must return a specific nodata sentinel (e.g., $-10^{29}$) to allow the renderer to skip these voxels [S4, unofficial].
- **Continuity:** IDW does not guarantee $C^0$ continuity along interior faces of the grid if only the vertices of the containing cell are used. This can be minimized by using all vertices of all cells that contain the point on an interior face [S1].
- **Scalar Only:** The scheme only handles scalar values (density, heat). Vectorial or multi-dimensional corner values are not supported by this specific interpolation scheme [S5, unofficial].

## Subtopics

### [Linear Sampling Method](20918-linear-sampling-method.md)
An accelerated interpolation technique for estimating scalar values within tetrahedral cells during direct volume ray casting. It exploits the linearity of scalar change in any direction within a tetrahedron to avoid expensive repeated 3D inverse distance interpolations by decomposing the 3D estimation into cheaper 2D and 1D operations. Choose this when working with tetrahedral meshes and performance is critical.

## Operating characteristics
- **Time Complexity:** $O(N \log N)$ for building the spatial index (KD-Tree) and $O(k \log N)$ or $O(k)$ per query point depending on the index implementation, where $N$ is the number of samples and $k$ is the number of neighbors [S2, S4, unofficial].
- **Memory Complexity:** $O(N)$ to store the sample points and the spatial index [S2, S4, unofficial].
- **Measured Performance:** For a $64^3$ voxel grid ($\approx 1$ MB), IDW interpolation is feasible for static datasets [S4, unofficial].
- **Strengths:** Works with irregularly spaced data; no grid structure required; simple to implement [S1][S4, unofficial].
- **Limitations:** Computationally expensive for large $N$ and $k$; does not guarantee continuity; sensitive to the choice of $k$ and $power$ [S1][S5, unofficial].
- **When to Use:** When data is scattered or irregularly sampled; when a simple, robust interpolation is needed [S1][S4, unofficial].
- **When Not to Use:** When high performance is required for large regular grids (use [Trilinear Interpolation](1531-trilinear-interpolation.md) instead); when $C^0$ continuity is critical without additional smoothing [S1].

## Background
Inverse Distance Weighted interpolation was introduced as a spatial interpolation method for estimating values at unknown points based on known scattered data points [S1][S4, unofficial]. It was notably discussed in the context of direct volume rendering of curvilinear volumes by Bose and Liu [S1]. The method is also known as Shepard's method, named after David Shepard who popularized it in 1968 [S1][S4, unofficial]. It has been used in various fields including computational fluid dynamics, geological modeling, and computer graphics for volume visualization [S1][S4, S5, unofficial].

## Sources
[S1] Direct volume rendering of curvilinear volumes, https://doi.org/10.1145/99308.99318, fetched 2026-10-28
[S2] jarusified/WebGL-Volume-rendering, https://github.com/jarusified/WebGL-Volume-rendering, fetched 2026-10-27 (unofficial)
[S3] Amazingren/Gaussian-JEPA, https://github.com/Amazingren/Gaussian-JEPA, fetched 2026-10-27 (unofficial)
[S4] feat: 3D IDW interpolation volume and voxel visualisation, https://github.com/darkmine-oss/baselode/pull/50, fetched 2026-10-27 (unofficial)
[S5] ;Г, ,1:. 'i f ,3 Ψ |'̂*i, ̂ t ѴУ t ̂ -.̂ 'j f'\ ' ‘'̂ '· îM. Vl ■I ·' !■' Í; 1 ! é .1 li ifi; .· ̂'■ '’(■H ' ■'“' ’"ΐ ΐ'-ΐ ...., https://repository.bilkent.edu.tr/server/api/core/bitstreams/a7dc03c6-3640-4028-b1b3-d6296aa2d23c/content, fetched 2026-10-30 (unofficial)
