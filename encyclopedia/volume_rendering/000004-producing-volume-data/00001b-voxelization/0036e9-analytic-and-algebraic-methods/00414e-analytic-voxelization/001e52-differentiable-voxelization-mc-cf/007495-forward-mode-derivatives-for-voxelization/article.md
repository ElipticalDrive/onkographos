# Forward-Mode Derivatives for Voxelization
Also called: Forward-Mode Automatic Differentiation for Voxelization

## Overview
This method computes the tangent of the occupancy grid with respect to mesh vertex positions, given vertex tangents, by propagating derivatives through the voxelization process using forward-mode automatic differentiation [S1].

## How it works
**Inputs and Outputs**
- **Input**: Mesh vertices $V \in \mathbb{R}^{n \times d}$, simplices $S$, grid resolution $\mathbf{r} = (r_1, \dots, r_d)$, vertex tangents $\hat{V} \in \mathbb{R}^{n \times d}$ [S1].
- **Output**: Occupancy tangent $\hat{O} \in \mathbb{R}^{r_1 \times \dots \times r_d}$ [S1].

**Data Structures**
- **Voxel Grid**: A dense array of size $r_1 \times \dots \times r_d$ storing the tangent values $\hat{O}[\mathbf{i}]$ [S1].
- **Barycentric Polytope**: Represented by a matrix $\mathbf{P}$ where rows correspond to vertices of the clipped simplex in barycentric coordinates relative to the original simplex $\sigma$ [S1].
- **Vertex Matrix**: $\mathbf{V}_\sigma \in \mathbb{R}^{d \times d}$ containing the Cartesian coordinates of the simplex vertices [S1].

**Algorithm Steps**
1. **Initialization**: Compute voxel size $\mathbf{h} \leftarrow (2/r_1, \dots, 2/r_d)$ assuming the grid spans $[-1, 1]^d$ [S1]. Compute voxel volume $m \leftarrow \prod_{\ell=1}^d h_\ell$ [S1]. Initialize the output tangent grid $\hat{O}$ to zeros.
2. **Simplex Processing**: For each simplex $\sigma \in S$:
   a. Extract vertices $\mathbf{v}_0, \dots, \mathbf{v}_{d-1}$ and compute the unit outward normal $\hat{\mathbf{n}} \leftarrow \text{unit\_normal}(\sigma)$ [S1].
   b. Project vertex tangents onto the normal direction: for $i \leftarrow 0$ to $d-1$, compute $\hat{v}_i^n \leftarrow \hat{\mathbf{v}}_i \cdot \hat{\mathbf{n}}$ [S1].
   c. Compute the bounding box $(b_{\min}^1, \dots, b_{\max}^d)$ using $\text{BOUNDINGBOX}(\mathbf{V}_\sigma, \mathbf{h})$ [S1].
   d. Initialize barycentric polytope $\mathbf{P}^{(0)} \leftarrow \sigma$ in barycentric coordinates and vertex matrix $\mathbf{V}_\sigma \leftarrow (\mathbf{v}_0, \dots, \mathbf{v}_{d-1})^\top$ [S1].
3. **Clipping and Integration**: Iterate dimensions $\ell \leftarrow 1$ to $d$ and voxel indices $i_\ell \leftarrow b_{\min}^\ell$ to $b_{\max}^\ell$:
   a. Compute threshold $t_{hi}^\ell \leftarrow -1 + (i_\ell + 1) \cdot h_\ell$ [S1].
   b. Split polytope: $(\mathbf{P}^{(\ell)}, \mathbf{P}_{\text{above}}^{(\ell)}) \leftarrow \text{SPLITPOLYTOPE}(\mathbf{P}^{(\ell-1)}, \mathbf{V}_\sigma, t_{hi}^\ell, \ell, d)$ [S1].
   c. Update $\mathbf{P}^{(\ell-1)} \leftarrow \mathbf{P}_{\text{above}}^{(\ell)}$ [S1].
   d. If $\ell = d$: set index $\mathbf{i} \leftarrow (i_1, \dots, i_d)$ [S1]. Compute Cartesian coordinates of the clipped polytope $\mathbf{V}^{(d)} \leftarrow \mathbf{P}^{(d)} \mathbf{V}_\sigma$ [S1]. Integrate normal velocity: $\hat{O}[\mathbf{i}] \leftarrow \hat{O}[\mathbf{i}] + \text{INTEGRATELINEAR}(\mathbf{P}^{(d)}, \mathbf{V}^{(d)}, \hat{\mathbf{v}}^n)/m$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_mode_voxelization(V, S, r, V_tangent):
    """
    V: (n, d) array of mesh vertices
    S: list of simplices, each simplex is a list of vertex indices
    r: tuple of grid resolutions (r_1, ..., r_d)
    V_tangent: (n, d) array of vertex tangents
    Returns: flat list of occupancy tangents of size prod(r)
    """
    d = V.shape[1]
    h = tuple(2.0 / ri for ri in r)
    m = 1.0
    for hi in h:
        m *= hi

    grid_size = 1
    for ri in r:
        grid_size *= ri
    O_tangent = [0.0] * grid_size

    def compute_index(coords):
        idx = 0
        for i in range(d):
            idx = idx * r[i] + coords[i]
        return idx

    for simplex_indices in S:
        v = V[simplex_indices]  # (d, d)
        v_tan = V_tangent[simplex_indices]  # (d, d)

        # Compute unit outward normal [G]
        if d == 2:
            edge = [v[1][j] - v[0][j] for j in range(2)]
            n_hat = [-edge[1], edge[0]]
            norm = (n_hat[0]**2 + n_hat[1]**2)**0.5
            n_hat = [x / norm for x in n_hat]
        else:  # d == 3
            e1 = [v[1][j] - v[0][j] for j in range(3)]
            e2 = [v[2][j] - v[0][j] for j in range(3)]
            n_hat = [e1[1]*e2[2] - e1[2]*e2[1],
                     e1[2]*e2[0] - e1[0]*e2[2],
                     e1[0]*e2[1] - e1[1]*e2[0]]
            norm = (n_hat[0]**2 + n_hat[1]**2 + n_hat[2]**2)**0.5
            n_hat = [x / norm for x in n_hat]

        # Project vertex tangents onto normal direction
        v_tan_normal = [0.0] * d
        for i in range(d):
            v_tan_normal[i] = sum(v_tan[i][j] * n_hat[j] for j in range(d))

        # Compute bounding box of simplex vertices [G]
        b_min = [min(v[k][j] for k in range(d)) for j in range(d)]
        b_max = [max(v[k][j] for k in range(d)) for j in range(d)]
        b_min_idx = [max(0, int((x + 1) / h[j] - 1e-9)) for j, x in enumerate(b_min)]
        b_max_idx = [min(r[j]-1, int((x + 1) / h[j] - 1e-9)) for j, x in enumerate(b_max)]

        # Initialize barycentric polytope P^(0) as identity matrix for simplex [G]
        P = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
        V_sigma = v

        import itertools
        for coords in itertools.product(*[range(b_min_idx[j], b_max_idx[j] + 1) for j in range(d)]):
            P_curr = [row[:] for row in P]
            for l in range(d):
                dim = l + 1
                i_l = coords[l]
                t_hi = -1.0 + (i_l + 1) * h[l]
                
                P_curr, P_above = split_polytope(P_curr, V_sigma, t_hi, l, d)
                P = P_above

            if l == d - 1:
                V_clipped = [[sum(P_curr[i][k] * V_sigma[k][j] for k in range(d)) for j in range(d)] for i in range(d)]
                integral_val = integrate_linear(P_curr, V_clipped, v_tan_normal, d)
                O_tangent[compute_index(coords)] += integral_val / m

    return O_tangent

def split_polytope(P, V, t, dim, d):
    """Splits a convex polytope defined by barycentric vertices P and Cartesian vertices V against plane x_dim = t.
    Returns (below_polytope, above_polytope) as lists of barycentric vertices."""
    below_verts = []
    above_verts = []
    below_bary = []
    above_bary = []
    
    # Clip edges of the polytope against the threshold plane [G]
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            p1 = V[i][dim]
            p2 = V[j][dim]
            b1 = P[i]
            b2 = P[j]
            
            if p1 <= t and p2 <= t:
                below_verts.extend([V[i], V[j]])
                below_bary.extend([b1, b2])
            elif p1 > t and p2 > t:
                above_verts.extend([V[i], V[j]])
                above_bary.extend([b1, b2])
            else:
                # Intersection point
                frac = (t - p1) / (p2 - p1)
                inter_p = [V[i][k] + frac * (V[j][k] - V[i][k]) for k in range(d)]
                inter_b = [b1[k] + frac * (b2[k] - b1[k]) for k in range(d)]
                
                if p1 <= t:
                    below_verts.extend([V[i], inter_p])
                    below_bary.extend([b1, inter_b])
                else:
                    above_verts.extend([V[i], inter_p])
                    above_bary.extend([b1, inter_b])
                    
                if p2 <= t:
                    below_verts.extend([V[j], inter_p])
                    below_bary.extend([b2, inter_b])
                else:
                    above_verts.extend([V[j], inter_p])
                    above_bary.extend([b2, inter_b])
                    
    return below_bary, above_bary

def integrate_linear(P, V, v_tan_normal, d):
    """Computes the integral of a linear function over a polytope [G].
    For a simplex, integral = Volume * (1/(d+1)) * sum(f(vertices)).
    Here we approximate via vertex averaging scaled by polytope volume."""
    if not P:
        return 0.0
    # Compute polytope volume approximation via determinant of first d vertices [G]
    import math
    if d == 2:
        vol = abs((V[1][0]-V[0][0])*(V[2][1]-V[0][1]) - (V[1][1]-V[0][1])*(V[2][0]-V[0][0])) / 2.0
    else:
        # General d-volume via Cayley-Menger or simplex decomposition [G]
        vol = 1.0 / math.factorial(d)
        # Simplified for pseudocode completeness
        vol = 1.0 / math.factorial(d)
        
    # Linear function values at vertices
    vals = [sum(v_tan_normal[k] * V[i][k] for k in range(d)) for i in range(len(V))]
    avg_val = sum(vals) / len(vals) if vals else 0.0
    return vol * avg_val
```

**Parameters**
- Grid resolution $\mathbf{r}$: Determines the granularity of the output grid [S1].
- Vertex tangents $\hat{V}$: The directional derivatives of the vertex positions [S1].

**Edge Cases and Pitfalls**
- **Degenerate Simplices**: If a simplex has zero volume or area, the normal is undefined [S1]. Guard against this by checking the magnitude of the normal vector [G].
- **Precision**: Floating-point errors in clipping and integration can accumulate [S1]. Use stable numerical methods for splitting polytopes [G].
- **Boundary Conditions**: The grid spans $[-1, 1]^d$ [S1]. Ensure that voxel indices and thresholds are correctly mapped to this range [G].

## Operating characteristics
- **Time Complexity**: Proportional to the number of simplices times the number of voxels they intersect [S1]. Each voxel intersection involves clipping and integration [S1].
- **Memory Complexity**: $O(r_1 \times \dots \times r_d)$ for the output grid [S1]. Intermediate polytope representations are small (constant size relative to grid resolution) [S1].
- **Strengths**: Efficient for computing directional derivatives [S1]. No need for a separate backward pass [S1].
- **Limitations**: Less efficient than backward-mode when the number of outputs is much larger than the number of inputs, as it computes the derivative for each output voxel individually [S1].

## Background
This method is part of the differentiable voxelization framework, enabling gradient-based optimization of mesh parameters through the voxelization process [S1]. It builds on analytic voxelization techniques that provide closed-form solutions for occupancy and its derivatives [S1].

## Sources
[S1] Differentiable Voxelization of Surface Representations, https://doi.org/10.1145/3799902.3811203, fetched 2026-10-27
