# Hierarchical Voronoi Diagrams

Also called: Adaptive Voronoi clustering, Voronoi-based clustering

## Overview
Hierarchical Voronoi Diagrams is an adaptive clustering technique for generating multiresolution representations of scattered data by constructing a hierarchy of Voronoi diagrams from nested subsets of the original point set [S1, unofficial]. It solves the problem of creating multiresolution representations for scattered data without requiring a pre-existing connectivity structure [S1, unofficial]. It sets itself apart from grid-based multiresolution methods by operating directly on scattered points, and from static clustering by building a hierarchy where refinement is driven by approximation residuals rather than fixed spatial subdivisions [S1, unofficial].

## How it works
**Inputs:** A set of scattered data points $P = \{\mathbf{p}_1, \dots, \mathbf{p}_n\}$ in $\mathbb{R}^k$, associated scalar values $f_i = f(\mathbf{p}_i)$, a target global error bound $\epsilon_{\text{target}}$, and a maximum number of points $N_{\text{max}}$ [S1, unofficial].
**Outputs:** A hierarchy of Voronoi diagrams $V^0, V^1, \dots, V^J$, where each level $j$ defines a partition of the domain into tiles $\tau^j_k$ and an associated piecewise interpolant $\tilde{f}^j_k$ [S1, unofficial].

**Data Structures:**
*   **Point Set:** List of points $\mathbf{p}_i$ with coordinates and function values $f_i$ [S1, unofficial].
*   **Voronoi Diagram:** Maintained incrementally [S1, unofficial]. Each tile $\tau_i$ is associated with a center $\mathbf{p}_i$ [S1, unofficial]. Adjacency information (neighbors of each tile) is required for efficient updates [G].
*   **Residuals:** Array $\epsilon^j_k$ storing the local approximation error for each tile at level $j$. To avoid square roots, the squared residuals $(\epsilon^j_k)^2$ are stored [S1, unofficial].
*   **Global Error:** Scalar $\epsilon^j$ representing the global approximation error at level $j$ [S1, unofficial].

**Definitions:**
*   **Voronoi Tile:** The tile $\tau_i$ is the subset of $\mathbb{R}^k$ containing all points closer to $\mathbf{p}_i$ than to any other $\mathbf{p}_j$ ($j \neq i$) with respect to the Euclidean norm [S1, unofficial].
*   **Sibson's Interpolant:** For a point $\mathbf{p}$ inside tile $\tau_i$, the interpolated value is:
    $$ \tilde{f}_i(\mathbf{p}) = \frac{\sum_{m \in \text{neighbors}(i)} a_m f_m}{\sum_{m \in \text{neighbors}(i)} a_m} $$
    where $a_m$ is the area (or volume) cut away from the Voronoi tile $\tau_m$ when $\mathbf{p}$ is temporarily inserted into the diagram [S1, unofficial]. The interpolant is $C^1$-continuous except at the data points $\mathbf{p}_i$ [S1, unofficial].
*   **Local Residual:** The error for tile $\tau^j_k$ at level $j$ is computed using the $L^p$ norm (typically $p=2$):
    $$ \epsilon^j_k = \left( \frac{1}{n_k^j} \sum_{\mathbf{p}_i \in \tau^j_k} \|\tilde{f}_k^j(\mathbf{p}_i) - f_i\|^p \right)^{\frac{1}{p}} $$
    where $n_k^j$ is the number of data points in tile $\tau^j_k$ [S1, unofficial].
*   **Global Error:** The global approximation error at level $j$ is:
    $$ \epsilon^j = \left( \frac{1}{n} \sum_{k=1}^{n_j} n_k^j (\epsilon^j_k)^p \right)^{\frac{1}{p}} = \left( \frac{1}{n} \sum_{k=1}^{n_j} \sum_{\mathbf{p}_i \in \tau^j_k} \|\tilde{f}_k^j(\mathbf{p}_i) - f_i\|^p \right)^{\frac{1}{p}} $$
    where $n$ is the total number of original data points and $n_j$ is the number of tiles at level $j$ [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization ($L_0$):** Construct the Voronoi diagram for the minimal point set defining the convex hull of all points $P$. The tiles of this initial diagram define the cluster regions $\tau^0_k$ of level $L_0$ [S1, unofficial].
2.  **Initial Residuals:** Compute all initial residuals $\epsilon^0_k$ using Sibson's interpolant and the error norm with $p=2$. Store $(\epsilon^0_k)^2$ to avoid square root computations [S1, unofficial].
3.  **Refinement Loop:**
    a.  Identify the tile $\tau^j_m$ with the maximal residual $\epsilon^j_m$ among all tiles at level $j$ [S1, unofficial].
    b.  Among all data points $\mathbf{p}_i \in \tau^j_m$, identify the point $\mathbf{p}_{\text{max}}$ with the maximal local error: $\max_{\mathbf{p}_i \in \tau^j_m} \|\tilde{f}_m^j(\mathbf{p}_i) - f_i\|$ [S1, unofficial].
    c.  Insert $\mathbf{p}_{\text{max}}$ into the Voronoi diagram. This splits tile $\tau^j_m$ into new tiles, one of which has $\mathbf{p}_{\text{max}}$ as its center. Let the new tile containing $\mathbf{p}_{\text{max}}$ be $\tau^{j+1}_{\text{max}}$ [S1, unofficial].
    d.  **Update:** Recompute the residual $\epsilon^{j+1}_{\text{max}}$ for the new tile $\tau^{j+1}_{\text{max}}$. Update the residuals for all tiles adjacent to $\tau^{j+1}_{\text{max}}$ because their Sibson's interpolant weights (areas $a_i$) have changed. All other clusters remain unchanged: $\tau^{j+1}_i = \tau^j_i$, $\tilde{f}^{j+1}_i = \tilde{f}^j_i$, and $\epsilon^{j+1}_i = \epsilon^j_i$ for non-adjacent tiles [S1, unofficial].
    e.  **Termination Check:** Compute the global approximation error $\epsilon^j$ using the formula above. Terminate if $\epsilon^j \le \epsilon_{\text{target}}$ or if the number of inserted points reaches $N_{\text{max}}$. Otherwise, increment $j$ and repeat from step 3a [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hierarchical_voronoi_clustering(points, values, epsilon_target, n_max):
    """
    points: list of vectors in R^k
    values: list of scalar function values f_i
    epsilon_target: global error bound
    n_max: maximum number of points in the hierarchy
    """
    n = len(points)
    
    # Step 1: Initialization (L0)
    hull_indices = convex_hull_indices(points)  # Standard convex hull algorithm [G]
    centers = [points[i] for i in hull_indices]
    center_values = [values[i] for i in hull_indices]
    
    voronoi = VoronoiDiagram(centers)  # Standard incremental Voronoi construction [G]
    
    # Assign points to initial tiles
    tile_points = [[] for _ in range(len(centers))]
    for i, p in enumerate(points):
        tile_idx = voronoi.find_tile_containing_point(p)
        tile_points[tile_idx].append(i)
        
    # Step 2: Compute initial residuals (p=2)
    residuals_sq = [0.0] * len(centers)
    for k in range(len(centers)):
        if not tile_points[k]: continue
        errors_sq = []
        for idx in tile_points[k]:
            p, f = points[idx], values[idx]
            f_interp = compute_sibson_interpolant(p, voronoi, centers, center_values)
            errors_sq.append((f_interp - f)**2)
        residuals_sq[k] = sum(errors_sq) / len(errors_sq)
        
    n_inserted = len(centers)
    
    while n_inserted < n_max:
        # Step 3a: Find tile with max residual
        max_residual_sq, max_tile_idx = -1.0, -1
        for k, res_sq in enumerate(residuals_sq):
            if res_sq > max_residual_sq:
                max_residual_sq, max_tile_idx = res_sq, k
        if max_residual_sq == 0.0: break
            
        # Step 3b: Find point in max_tile with max local error
        tile_points_list = tile_points[max_tile_idx]
        max_local_error_sq, p_max_idx = -1.0, -1
        for idx in tile_points_list:
            p, f = points[idx], values[idx]
            f_interp = compute_sibson_interpolant(p, voronoi, centers, center_values)
            err_sq = (f_interp - f)**2
            if err_sq > max_local_error_sq:
                max_local_error_sq, p_max_idx = err_sq, idx
        if p_max_idx == -1: break
            
        p_max = points[p_max_idx]
        
        # Step 3c: Insert p_max into Voronoi diagram
        voronoi.insert_point(p_max)
        centers.append(p_max)
        center_values.append(values[p_max_idx])
        
        # Reassign points to new tiles in the affected region
        affected_tiles = voronoi.get_affected_tiles(p_max)
        for t_idx in affected_tiles: tile_points[t_idx] = []
        for i, p in enumerate(points):
            t_idx = voronoi.find_tile_containing_point(p)
            if t_idx in affected_tiles: tile_points[t_idx].append(i)
                
        # Step 3d: Update residuals for affected tiles
        for t_idx in affected_tiles:
            tile_pts = tile_points[t_idx]
            if not tile_pts:
                residuals_sq[t_idx] = 0.0
                continue
            errors_sq = []
            for idx in tile_pts:
                p, f = points[idx], values[idx]
                f_interp = compute_sibson_interpolant(p, voronoi, centers, center_values)
                errors_sq.append((f_interp - f)**2)
            residuals_sq[t_idx] = sum(errors_sq) / len(errors_sq)
            
        # Step 3e: Compute global error and check termination
        global_error_sq = sum(len(tile_points[k]) * residuals_sq[k] for k in range(len(residuals_sq)))
        global_error = (global_error_sq / n)**0.5
        if global_error <= epsilon_target: break
            
        n_inserted += 1
        
    return voronoi, residuals_sq, global_error

def compute_sibson_interpolant(p, voronoi, centers, center_values):
    containing_tile_idx = voronoi.find_tile_containing_point(p)
    neighbors = voronoi.get_adjacent_tiles(containing_tile_idx) + [containing_tile_idx]
    total_area, weighted_sum = 0.0, 0.0
    for neighbor_idx in neighbors:
        a_i = compute_cut_area(voronoi.tiles[neighbor_idx], centers[neighbor_idx], p, voronoi.domain_boundary)
        total_area += a_i
        weighted_sum += a_i * center_values[neighbor_idx]
    return weighted_sum / total_area if total_area > 0.0 else center_values[containing_tile_idx]

def compute_cut_area(tile, center_point, new_point, domain_boundary):
    bisector = perpendicular_bisector(center_point, new_point)  # Standard geometric primitive [G]
    clipped_polygon = clip_polygon_by_plane(tile.polygon, bisector, side=new_point)  # Standard clipping [G]
    return polygon_area(clipped_polygon)  # Standard area calculation [G]
```

**Parameters:**
*   $p$: Norm exponent for error calculation. Typical value is $p=2$ [S1, unofficial].
*   $\epsilon_{\text{target}}$: Global error bound. Not given in the sources.
*   $N_{\text{max}}$: Maximum number of points. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Infinite Areas in Sibson's Interpolant:** To avoid infinite areas/volumes $a_i$ in Sibson's interpolant, the Voronoi diagram must be clipped against the boundary of a compact domain $D$. A natural choice for $D$ is the convex hull of the given points $p_i$ [S1, unofficial].
*   **Degenerate Input:** If points are collinear or coplanar in higher dimensions, the Voronoi diagram may be degenerate. The algorithm assumes general position or handles degeneracies via the convex hull initialization [G].
*   **Precision:** Storing squared residuals avoids square root computations [S1, unofficial].

## Subtopics

### [Adaptive Clustering](4979-adaptive-clustering.md)
[Adaptive Clustering](4979-adaptive-clustering.md) is a technique for generating a data-dependent hierarchy that represents the inherent topological and geometric structures of scattered point data by recursively partitioning samples into smaller groups based on spatial adjacency or correlation of associated function values. It solves the problem of creating multiresolution representations for non-grid data without requiring a pre-existing connectivity structure, allowing coarse approximations to be computed faster than fine ones. It sets itself apart from grid-based multiresolution methods by operating directly on scattered points, and from static clustering by building a "top-down" hierarchy where refinement is driven by approximation residuals rather than fixed spatial subdivisions.

### Voronoi-guided Particle Insertion
Voronoi-guided particle insertion is a variant used for surface extraction and adaptive progressive refinement [S2, unofficial]. It performs particle insertion in high-curvature voxel units identified at each level of a voxel pyramid to enrich geometric details [S2, unofficial]. It sets itself apart from the standard hierarchical Voronoi approach by operating on a voxel pyramid and using a 2D local Voronoi diagram on a tangent plane to guide insertion, rather than a global 3D Voronoi diagram [S2, unofficial]. It is chosen when adaptive refinement of isosurfaces is required [S2, unofficial].

**Definition:** Particle insertion is performed in high-curvature voxel units identified at each level of the voxel pyramid to achieve adaptive progressive refinement and enrich geometric details [S2, unofficial].

**Steps:**
1.  **Construct 2D Local Voronoi Diagram:** Based on the stabilized particle distribution, construct a local orthogonal basis according to the gradient vector at the target voxel center. Establish a tangent plane [S2, unofficial].
2.  **Project Particles:** Project activated particles within the local neighborhood onto the tangent plane. Construct a 2D Voronoi diagram using the projected points [S2, unofficial].
3.  **Calculate Areas:** Calculate the area of each Voronoi cell to quantify the local influence range of each particle [S2, unofficial].
4.  **Identify Largest Uncovered Region:** Compare the ranges to identify the largest uncovered region in the current particle distribution [S2, unofficial].
5.  **Map and Insert:** Map the centroid of the identified region back to 3D space and project it onto the isosurface. Use the projected point as the insertion position for a new particle [S2, unofficial].
6.  **Fallback:** If the number of local particles is insufficient or Voronoi construction fails, use the original random offset scheme instead [S2, unofficial].

**Formula:**
A correction term $\omega$ is applied to the Euclidean distance in Voronoi construction to account for curvature and normal alignment:
$$ \omega = (1 + \alpha \cdot \kappa(p)|\cos \theta|) $$
The corrected projection distance is $d_\omega(p) = \omega \cdot d(p)$, where $\alpha$ is the correction weight, $\kappa(p)$ is the curvature, and $\theta$ is the angle between the normal and the projection tangent plane [S2, unofficial].

## Operating characteristics
**Time Complexity:** The algorithm is incremental. Each refinement step involves inserting a point into the Voronoi diagram, which takes $O(\log n)$ time on average for Delaunay/Voronoi updates, and updating adjacent tiles. The number of refinement steps depends on the error bound and data complexity. Global error computation is $O(N)$ where $N$ is the number of data points [G].
**Memory Complexity:** $O(N)$ to store the points, Voronoi diagram, and residuals [G].
**Measured Performance:**
*   For dataset f1 with 100 Voronoi tiles, Error (p=1) is 6.0% and Error (p=2) is 7.4%. With 1000 tiles, Error (p=1) is 1.0% and Error (p=2) is 1.2% [S1, unofficial].
*   For Crater Lake terrain data set (159272 original samples), with 1000 Voronoi tiles, Error (p=$\infty$) is 10.8% and Error (p=2) is 0.80% [S1, unofficial].
**Strengths:** Provides a smooth, $C^1$-continuous interpolation (Sibson's) and adapts resolution to data complexity. Efficient for scattered data without grid structure [S1, unofficial].
**Limitations:** Requires convex hull computation for initialization. Clipping Voronoi diagram to domain boundary is necessary for Sibson's interpolant [S1, unofficial].
**When to Use:** When dealing with scattered data that lacks a regular grid structure and requires adaptive multiresolution representation [S1, unofficial].
**When Not to Use:** When data is already on a regular grid (use grid-based methods) or when real-time performance is critical and the overhead of Voronoi updates is too high [G].

## Background
Hierarchical Voronoi Diagrams were proposed as an adaptive clustering approach for multiresolution representation of scattered data [S1, unofficial]. The method uses a hierarchy of Voronoi diagrams constructed from nested subsets of the original set of points. It is based on the duality between Voronoi diagrams and Delaunay triangulations [S1, unofficial]. The approach was applied to analytical functions, Hubble images, and terrain modeling [S1, unofficial].

## Sources
[S1] Multiresolution modeling for scientific visualization, https://escholarship.org/uc/item/5317385v, fetched 2026-10-26 (unofficial)
[S2] Surface Extraction for Industrial CT Based On Adaptive Particle System, https://doi.org/10.21203/rs.3.rs-9502773/v1, fetched 2026-10-26 (unofficial)
