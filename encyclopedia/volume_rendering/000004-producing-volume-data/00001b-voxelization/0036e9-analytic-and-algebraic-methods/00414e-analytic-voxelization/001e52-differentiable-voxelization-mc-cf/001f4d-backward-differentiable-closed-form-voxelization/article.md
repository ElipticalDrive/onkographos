# Backward Differentiable Closed-form Voxelization

Also called: Backward-Mode Derivatives for Voxelization

## Overview
Computes the adjoint (gradient) of the occupancy grid with respect to mesh vertex positions, given an occupancy adjoint [S1]. It propagates adjoints backwards through the voxelization process using closed-form integration [S2, unofficial]. Unlike forward-mode derivatives which compute the tangent of occupancy from vertex tangents, this method computes vertex gradients from occupancy gradients, enabling efficient backpropagation in differentiable rendering pipelines [S1]. It builds on [Differentiable Voxelization (MC/CF)](1742-differentiable-voxelization-mc-cf.md) by providing the specific backward pass implementation for the Convolution Filter (CF) method [S1].

## How it works
**Inputs:**
*   Mesh vertices $V \in \mathbb{R}^{n \times d}$, where $n$ is the number of vertices and $d$ is the dimension (2 or 3) [S1].
*   Simplices $S$ (edges in 2D, triangles in 3D) defining the mesh connectivity [S1].
*   Grid resolution $\mathbf{r} = (r_1, \dots, r_d)$ [S1].
*   Occupancy adjoint $\bar{O} \in \mathbb{R}^{r_1 \times \dots \times r_d}$, containing the gradient of the loss with respect to the occupancy grid [S1].

**Outputs:**
*   Vertex adjoint $\bar{V} \in \mathbb{R}^{n \times d}$, containing the gradient of the loss with respect to the vertex positions [S1].

**Data Structures:**
*   The algorithm processes each simplex $\sigma \in S$ independently [S1].
*   For each simplex, it maintains a polytope $\mathbf{P}$ represented in barycentric coordinates relative to the simplex vertices [S1].
*   $\mathbf{V}_\sigma \in \mathbb{R}^{d \times d}$ is the vertex matrix of the simplex, where rows are the vertex coordinates $(\mathbf{v}_0, \dots, \mathbf{v}_{d-1})^\top$ [S1].

**Parameters:**
*   Voxel size $\mathbf{h} = (2/r_1, \dots, 2/r_d)$ [S1]. The grid spans $[-1, 1]^d$ [S1].
*   Voxel volume $m = \prod_{\ell=1}^d h_\ell$ [S1].
*   Threshold $t_{hi}^\ell = -1 + (i_\ell + 1) \cdot h_\ell$ for voxel index $i_\ell$ in dimension $\ell$ [S1].

**Algorithm Steps:**

1.  **Initialization:** Compute voxel size $\mathbf{h}$ and volume $m$. Initialize the vertex adjoint accumulator $\bar{V}$ to zeros [S1].
2.  **Validation:** Validate input arguments (dimensions, shapes) [S2, unofficial].
3.  **Simplex Processing:** For each simplex $\sigma \in S$:
    a.  Extract vertices $\mathbf{v}_0, \dots, \mathbf{v}_{d-1}$ and compute the unit outward normal $\hat{\mathbf{n}} = \text{unit\_normal}(\sigma)$ [S1].
    b.  Compute the bounding box $(b_{\min}^1, \dots, b_{\max}^d)$ of the simplex projected onto the grid axes using $\text{BOUNDINGBOX}(V, h)$ [S1].
    c.  Initialize the current polytope $\mathbf{P}^{(0)} \leftarrow \sigma$ in barycentric coordinates (i.e., the simplex itself) and set $\mathbf{V}_\sigma \leftarrow (\mathbf{v}_0, \dots, \mathbf{v}_{d-1})^\top$ [S1].
    d.  **Clipping Loop:** Iterate over dimensions $\ell$ from $1$ to $d$:
        i.  Iterate over voxel indices $i_\ell$ from $b_{\min}^\ell$ to $b_{\max}^\ell$ [S1].
        ii. Compute the threshold $t_{hi}^\ell = -1 + (i_\ell + 1) \cdot h_\ell$ [S1].
        iii. Split the current polytope $\mathbf{P}^{(\ell-1)}$ by the plane defined by $t_{hi}^\ell$ in dimension $\ell$. This is done using $\text{SPLITPOLYTOPE}(\mathbf{P}^{(\ell-1)}, \mathbf{V}_\sigma, t_{hi}^\ell, \ell, d)$, which returns the part below or equal to the threshold ($\mathbf{P}^{(\ell)}$) and the part above ($\mathbf{P}_{\text{above}}^{(\ell)}$) [S1].
        iv. Update $\mathbf{P}^{(\ell-1)} \leftarrow \mathbf{P}_{\text{above}}^{(\ell)}$ for the next iteration [S1].
    e.  **Adjoint Distribution:** If $\ell = d$ (last dimension):
        i.  Set the voxel index $\mathbf{i} = (i_1, \dots, i_d)$ [S1].
        ii. Compute the adjoint weight $\mathbf{w} = \bar{O}[\mathbf{i}] / m$ [S1].
        iii. Compute the Cartesian coordinates of the clipped polytope vertices: $\mathbf{V}^{(d)} = \mathbf{P}^{(d)} \mathbf{V}_\sigma$ [S1].
        iv. Distribute the adjoint to the simplex vertices using barycentric coordinates via $\text{INTEGRATEBARYCENTRIC}(\mathbf{P}^{(d)}, \mathbf{V}^{(d)})$, which returns barycentric weights $(\bar{b}_0, \dots, \bar{b}_{d-1})$ proportional to the surface area contribution of each vertex in the clipped polytope [S1].
        v.  Accumulate the gradient to the vertex adjoints in the normal direction: for $j = 0$ to $d-1$, $\bar{\mathbf{v}}_j \leftarrow \bar{\mathbf{v}}_j + \mathbf{w} \cdot \bar{b}_j \cdot \hat{\mathbf{n}}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def backward_differentiable_closed_form_voxelization(V, S, r, d_occupancy):
    """
    V: Vertex positions, shape (n, d)
    S: List of simplices, each simplex is a list of vertex indices
    r: Grid resolution, tuple of length d
    d_occupancy: Adjoint of occupancy grid, shape r
    Returns:
    d_vertices: Adjoint of vertices, shape (n, d)
    """
    d = len(V[0])
    h = tuple(2.0 / ri for ri in r)
    m = 1.0
    for hi in h:
        m *= hi
    
    d_vertices = [[0.0]*d for _ in range(len(V))]
    
    for simplex_indices in S:
        v = [V[i] for i in simplex_indices]
        v0, v1 = v[0], v[1]
        v2 = v[2] if d == 3 else None
        
        # Compute unit outward normal
        if d == 2:
            e1 = [v1[0]-v0[0], v1[1]-v0[1]]
            normal = [-e1[1], e1[0]]
        else:
            e1 = [v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2]]
            e2 = [v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2]]
            normal = [e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0]]
        
        normal_len = math.sqrt(sum(c*c for c in normal))
        if normal_len < 1e-12:
            continue
        n_hat = [c/normal_len for c in normal]
        
        # Compute bounding box
        b_min, b_max = compute_bounding_box(v, h)
        
        # Initialize polytope in barycentric coordinates (identity matrix for simplex)
        P = [[1.0 if i==j else 0.0 for j in range(d)] for i in range(d)]
        V_sigma = v
        
        current_idx = [0]*d
        
        for l in range(1, d + 1):
            for i_l in range(b_min[l-1], b_max[l-1] + 1):
                current_idx[l-1] = i_l
                t_hi = -1.0 + (i_l + 1) * h[l-1]
                
                P_below, P_above = split_polytope(P, V_sigma, t_hi, l-1, d)
                P = P_above
                
                if l == d:
                    w = d_occupancy[tuple(current_idx)] / m
                    
                    V_d = [[sum(P_below[k][j]*V_sigma[j][m] for j in range(d)) for m in range(d)] for k in range(len(P_below))]
                    
                    b_bar = integrate_barycentric(P_below, V_d, d)
                    
                    for j in range(d):
                        for k in range(d):
                            d_vertices[simplex_indices[j]][k] += w * b_bar[j] * n_hat[k]
                            
    return d_vertices

def compute_bounding_box(vertices, h):
    d = len(vertices[0])
    b_min = [0]*d
    b_max = [0]*d
    for dim in range(d):
        coords = [v[dim] for v in vertices]
        min_c, max_c = min(coords), max(coords)
        # Grid spans [-1, 1], voxel size h[dim]
        b_min[dim] = math.floor((min_c + 1.0) / h[dim])
        b_max[dim] = math.floor((max_c + 1.0) / h[dim])
    return b_min, b_max

def split_polytope(P, V_sigma, t_hi, dim, d):
    """Splits a barycentric polytope by a Cartesian plane dot(V, e_dim) <= t_hi."""
    # Compute Cartesian values for each vertex along the split dimension
    cart_vals = [sum(P[k][j]*V_sigma[j][dim] for j in range(d)) for k in range(len(P))]
    below = []
    above = []
    n = len(P)
    if n < 3:
        return below, above
        
    for i in range(n):
        curr = P[i]
        next_v = P[(i+1)%n]
        curr_val = cart_vals[i]
        next_val = cart_vals[(i+1)%n]
        
        curr_in = curr_val <= t_hi
        next_in = next_val <= t_hi
        
        if curr_in and next_in:
            below.append(next_v)
        elif curr_in and not next_in:
            t = (t_hi - curr_val) / (next_val - curr_val)
            inter = [curr[j] + t*(next_v[j]-curr[j]) for j in range(d)]
            below.append(inter)
        elif not curr_in and next_in:
            t = (t_hi - curr_val) / (next_val - curr_val)
            inter = [curr[j] + t*(next_v[j]-curr[j]) for j in range(d)]
            below.append(inter)
            above.append(inter)
        else:
            above.append(next_v)
    return below, above

def integrate_barycentric(P, V_cart, d):
    """Computes barycentric weights proportional to area contribution [G]."""
    k = len(P)
    if k == 0:
        return [0.0]*d
    
    # Compute polygon area in Cartesian space
    area = 0.0
    for i in range(k):
        p1 = V_cart[i]
        p2 = V_cart[(i+1)%k]
        if d == 2:
            area += p1[0]*p2[1] - p1[1]*p2[0]
        else:
            # Project to 2D plane for area calculation (standard for barycentric integration)
            # Use cross product magnitude of adjacent edges projected to XY
            area += p1[0]*p2[1] - p1[1]*p2[0]
    area = abs(area) / 2.0
    
    # Distribute area proportionally to barycentric coordinates
    b_bar = [0.0]*d
    for v in P:
        for j in range(d):
            b_bar[j] += v[j]
    for j in range(d):
        b_bar[j] = area * b_bar[j] / k
    return b_bar
```

**Edge Cases and Pitfalls:**
*   **Degenerate Simplices:** If the normal length is near zero (e.g., collinear vertices in 2D, coplanar vertices in 3D), the simplex is skipped [S2, unofficial].
*   **Precision:** Floating-point precision issues may arise during polygon splitting, especially for thin triangles or voxels. The threshold comparison `t_hi` should be handled carefully [S2, unofficial].
*   **Boundary Conditions:** The grid spans $[-1, 1]^d$ [S1]. Voxels outside this range are not processed [S1].

## Subtopics

### [Differentiable Voxelization via Smoothed Winding Numbers](2325-differentiable-voxelization-via-smoothed-winding-numbers.md)
Uses smoothed winding numbers for differentiability, offering a different approach to handling boundaries.

### [Differentiable Voxelization from Radiative Gaussians](2380-differentiable-voxelization-from-radiative-gaussians.md)
Voxelizes radiative Gaussians, suitable for Gaussian splatting.

### [Silhouette Fitting](16939-silhouette-fitting.md)
Fits a mesh to 2D silhouettes, not a general voxelization method.

### [2D Polygon Edge to Sparse Boundary Conversion](22873-d2-polygon-edge-to-sparse-boundary-conversion.md)
Converts 2D polygon edges to a sparse boundary representation.

### [Forward-Mode Derivatives for Voxelization](23040-forward-mode-derivatives-for-voxelization.md)
Computes occupancy tangents from vertex tangents, the dual of this method.

## Operating characteristics
*   **Time Complexity:** Proportional to the number of simplices times the number of voxels they intersect [G]. The clipping operation is linear in the number of vertices of the clipped polytope [G].
*   **Memory Complexity:** Proportional to the grid size for the occupancy adjoint and temporary storage for polytope vertices during clipping [G].
*   **Strengths:** Provides exact gradients for the CF voxelization method, enabling efficient optimization of mesh vertices in differentiable rendering [S1].
*   **Limitations:** Computationally expensive for high-resolution grids or complex meshes due to the per-voxel clipping.
*   **When to Use:** When differentiable mesh optimization is required and the CF voxelization method is used for the forward pass [S1].
*   **When Not to Use:** For real-time applications where performance is critical, or when the forward pass uses a different voxelization method (e.g., MC) [G].

## Background
The method is described in "Differentiable Voxelization of Surface Representations" [S1]. It is part of a broader effort to make surface representations differentiable for use in optimization and rendering [S1]. The implementation details are also available in the associated GitHub repository [S2, unofficial].

## Sources
[S1] Differentiable Voxelization of Surface Representations, https://doi.org/10.1145/3799902.3811203, fetched 2026-10-27
[S2] Differentiable Voxelization of Surface Representations, https://github.com/mworchel/differentiable-voxelization, fetched 2026-10-29 (unofficial)
