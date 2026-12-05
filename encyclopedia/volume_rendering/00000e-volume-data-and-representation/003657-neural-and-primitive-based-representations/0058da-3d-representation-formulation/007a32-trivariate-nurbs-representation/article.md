# Trivariate NURBS Representation
Also called: NURBS mapping, Trivariate tensor product NURBS

## Overview
Trivariate NURBS Representation defines a continuous volume by mapping a 3D parametric domain to physical space and attribute space using tensor-product Non-Uniform Rational B-Splines [S1]. It differs from discrete representations like voxel grids by providing an analytical, resolution-independent definition of geometry and attributes, allowing for exact evaluation at any point within the domain [S1].

## How it works
**Inputs and Outputs**
*   **Inputs**: A degree vector $\mathbf{d} = (d_1, d_2, d_3)$, three knot vectors $\tau = (\tau_1, \tau_2, \tau_3)$, a grid of control points $\mathbf{c}_i \in \mathbb{R}^3$, associated scalar weights $w_i$, and scalar attribute values $a_i$ for each control point.
*   **Outputs**: A parametric map $\mathcal{V}: [a_1, a_2] \times [b_1, b_2] \times [c_1, c_2] \rightarrow \Omega \subset \mathbb{R}^3$ for geometry and $\mathcal{A}: [a_1, a_2] \times [b_1, b_2] \times [c_1, c_2] \rightarrow \mathbb{R}$ for attributes [S1].

**Data Structures**
The representation relies on a structured control grid of size $n_1 \times n_2 \times n_3$.
*   **Control Points**: An array of $n = n_1 \times n_2 \times n_3$ vectors $\mathbf{c}_i \in \mathbb{R}^3$.
*   **Weights**: An array of $n$ scalar weights $w_i$.
*   **Attributes**: An array of $n$ scalar values $a_i$.
*   **Knot Vectors**: Three arrays $\tau_1, \tau_2, \tau_3$. The knot vector $\tau_j$ for dimension $j$ contains $n_j + d_j$ knots, denoted $\{t_k^j\}_{k=1}^{n_j+d_j}$ [S1].

**Mathematical Formulation**
The basis functions are trivariate tensor products of univariate B-splines. For a multi-index $\mathbf{i} = (i_1, i_2, i_3)$ and parameter $\mathbf{u} = (u_1, u_2, u_3)$, the basis function is:
$$ \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u}) = \prod_{j=1}^3 \mathcal{B}_{i_j,d_j,\tau_j}(u_j) $$
where $\mathcal{B}_{i_j,d_j,\tau_j}(u_j)$ are linearly independent piecewise polynomials of degree $d_j$ with local support and continuity $C^{(d_j-1)}$ [S1]. The sum of all basis functions over the grid is 1 [S1].

The geometry map $\mathcal{V}(\mathbf{u})$ and attribute map $\mathcal{A}(\mathbf{u})$ are defined as:
$$ \mathcal{V}(\mathbf{u}) := \frac{\sum_{i=1}^n w_i \mathbf{c}_i \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})}{\sum_{i=1}^n w_i \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})} = \begin{pmatrix} \frac{x(\mathbf{u})}{w(\mathbf{u})} \\ \frac{y(\mathbf{u})}{w(\mathbf{u})} \\ \frac{z(\mathbf{u})}{w(\mathbf{u})} \end{pmatrix} $$
$$ \mathcal{A}(\mathbf{u}) := \frac{\sum_{i=1}^n w_i a_i \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})}{\sum_{i=1}^n w_i \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})} = \frac{a(\mathbf{u})}{w(\mathbf{u})} $$
where $x(\mathbf{u}) = \sum w_i c_{i,x} \mathcal{B}_i(\mathbf{u})$, $w(\mathbf{u}) = \sum w_i \mathcal{B}_i(\mathbf{u})$, and similarly for $y, z, a$ [S1].

**Algorithm: Evaluation at Parameter $\mathbf{u}$**
1.  **Identify Active Basis Functions**: For each dimension $j \in \{1, 2, 3\}$, find the knot span index $k_j$ such that $t_{k_j}^j \le u_j < t_{k_j+1}^j$. The non-zero univariate basis functions $\mathcal{B}_{i_j, d_j, \tau_j}(u_j)$ are non-zero only for $i_j \in [k_j - d_j, k_j]$.
2.  **Compute Univariate Basis Values**: For each relevant $i_j$ in the support range, evaluate $\mathcal{B}_{i_j, d_j, \tau_j}(u_j)$ using the Cox-de Boor recursion or a stable evaluation method.
3.  **Compute Trivariate Basis Values**: Compute $\mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})$ for all active multi-indices $\mathbf{i}$ by taking the product of the univariate basis values: $\mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u}) = \mathcal{B}_{i_1, d_1, \tau_1}(u_1) \cdot \mathcal{B}_{i_2, d_2, \tau_2}(u_2) \cdot \mathcal{B}_{i_3, d_3, \tau_3}(u_3)$.
4.  **Compute Denominator**: Calculate $w(\mathbf{u}) = \sum_{i} w_i \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})$.
5.  **Compute Numerators**:
    *   $x(\mathbf{u}) = \sum_{i} w_i c_{i,x} \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})$
    *   $y(\mathbf{u}) = \sum_{i} w_i c_{i,y} \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})$
    *   $z(\mathbf{u}) = \sum_{i} w_i c_{i,z} \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})$
    *   $a(\mathbf{u}) = \sum_{i} w_i a_i \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})$
6.  **Normalize**:
    *   $\mathcal{V}(\mathbf{u}) = (x(\mathbf{u})/w(\mathbf{u}), y(\mathbf{u})/w(\mathbf{u}), z(\mathbf{u})/w(\mathbf{u}))$
    *   $\mathcal{A}(\mathbf{u}) = a(\mathbf{u})/w(\mathbf{u})$

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_trivariate_nurbs(u, degrees, knots, control_points, weights, attributes):
    """
    Evaluates geometry and attribute at parameter u = (u1, u2, u3).
    degrees: tuple (d1, d2, d3)
    knots: list of 3 arrays [tau1, tau2, tau3]
    control_points: list of (x, y, z) tuples, indexed by multi-index i
    weights: list of scalar weights, indexed by multi-index i
    attributes: list of scalar attributes, indexed by multi-index i
    """
    # 1. Determine active indices for each dimension
    active_indices = []
    for dim in range(3):
        d = degrees[dim]
        tau = knots[dim]
        u_val = u[dim]
        # Find knot span k such that tau[k] <= u_val < tau[k+1]
        # Note: Boundary conditions (open/closed) affect this search.
        # Assuming standard clamped or periodic knot vector handling.
        k = find_knot_span(tau, u_val)
        # Basis functions Bi are non-zero for i in [k-d, k]
        start_idx = max(0, k - d)
        end_idx = min(len(tau) - d - 1, k)
        active_indices.append((start_idx, end_idx))

    # 2. Precompute univariate basis values for active ranges
    basis_1d = []
    for dim in range(3):
        d = degrees[dim]
        tau = knots[dim]
        u_val = u[dim]
        start_idx, end_idx = active_indices[dim]
        # Evaluate B-spline basis functions for i in [start_idx, end_idx]
        # Using Cox-de Boor recursion or similar stable algorithm
        vals = []
        for i in range(start_idx, end_idx + 1):
            vals.append(bspline_basis(i, d, tau, u_val))
        basis_1d.append(vals)

    # 3. Iterate over active multi-indices and accumulate sums
    sum_w = 0.0
    sum_x = 0.0
    sum_y = 0.0
    sum_z = 0.0
    sum_a = 0.0

    # Iterate through the cartesian product of active 1D indices
    for i1 in range(active_indices[0][0], active_indices[0][1] + 1):
        for i2 in range(active_indices[1][0], active_indices[1][1] + 1):
            for i3 in range(active_indices[2][0], active_indices[2][1] + 1):
                # Compute trivariate basis value
                b_val = basis_1d[0][i1 - active_indices[0][0]] * \
                        basis_1d[1][i2 - active_indices[1][0]] * \
                        basis_1d[2][i3 - active_indices[2][0]]
                
                # Map multi-index (i1, i2, i3) to flat index if necessary
                # Assuming control_points is accessed via (i1, i2, i3) or flattened
                cp = control_points[i1, i2, i3]
                w = weights[i1, i2, i3]
                a = attributes[i1, i2, i3]
                
                weighted_basis = w * b_val
                
                sum_w += weighted_basis
                sum_x += weighted_basis * cp[0]
                sum_y += weighted_basis * cp[1]
                sum_z += weighted_basis * cp[2]
                sum_a += weighted_basis * a

    # 4. Normalize
    # Guard against division by zero if sum_w is 0 (degenerate case)
    if sum_w == 0:
        return None, None
        
    geometry = (sum_x / sum_w, sum_y / sum_w, sum_z / sum_w)
    attribute = sum_a / sum_w
    
    return geometry, attribute

def find_knot_span(tau, u):
    """
    Finds index k such that tau[k] <= u < tau[k+1].
    Returns k.
    """
    # Binary search or linear scan depending on size
    # Handle boundary cases where u equals last knot
    for k in range(len(tau) - 1):
        if tau[k] <= u < tau[k+1]:
            return k
    return len(tau) - 2 # Fallback for upper bound

def bspline_basis(i, p, tau, u):
    """
    Evaluates the B-spline basis function N_{i,p} at u.
    Uses Cox-de Boor recursion.
    """
    if p == 0:
        if tau[i] <= u < tau[i+1]:
            return 1.0
        else:
            return 0.0
    
    num1 = (u - tau[i]) * bspline_basis(i, p-1, tau, u)
    den1 = tau[i+p] - tau[i]
    val1 = num1 / den1 if den1 != 0 else 0.0
    
    num2 = (tau[i+p+1] - u) * bspline_basis(i+1, p-1, tau, u)
    den2 = tau[i+p+1] - tau[i+1]
    val2 = num2 / den2 if den2 != 0 else 0.0
    
    return val1 + val2
```

**Edge Cases and Pitfalls**
*   **Knot Vector Boundaries**: The domain is defined by the knot vectors. Evaluation outside $[t_{d_1}^1, t_{n_1}^1) \times [t_{d_2}^2, t_{n_2}^2) \times [t_{d_3}^3, t_{n_3}^3)$ is undefined or requires extension strategies not specified in the source [S1].
*   **Zero Weight Sum**: If $\sum w_i \mathcal{B}_i(\mathbf{u}) = 0$, the rational form is undefined. This typically indicates a degenerate control mesh or invalid knot vector [S1].
*   **Continuity**: The continuity across knot spans is $C^{(d_j-1)}$ in dimension $j$. If knots are repeated, continuity is reduced [S1].

## Operating characteristics
*   **Time Complexity**: Evaluation at a single point depends on the number of active basis functions, which is $(d_1+1)(d_2+1)(d_3+1)$. This is constant for fixed degree, making point evaluation very fast [S1].
*   **Memory Complexity**: Storage is proportional to the number of control points $n_1 n_2 n_3$, plus knot vectors. This is significantly more compact than high-resolution voxel grids for smooth data [S1].
*   **Strengths**: Analytical representation allows for exact isosurface extraction and antialiasing without resolution artifacts. It supports arbitrary polynomial degrees and non-uniform knot vectors for local refinement [S1].
*   **Limitations**: Complex geometry may require a large number of control points. Topological changes (e.g., splitting) are difficult to represent compared to implicit or voxel methods [S1].
*   **When to use**: Suitable for smooth, volumetric data where high-quality, resolution-independent rendering is required, and the topology is relatively simple [S1].

## Background
The method originates from the work on direct isosurface visualization of hex-based high-order geometry and attribute representations. It was proposed to exploit ray coherence for accelerating ray tracing of implicit surfaces defined by NURBS, enabling antialiasing of isosurface silhouettes [S1]. The specific formulation using trivariate tensor product NURBS for volume attributes is detailed in the 2011 paper by the authors of the source [S1].

## Sources
[S1] Direct Isosurface Visualization of Hex-Based High-Order Geometry and Attribute Representations, https://doi.org/10.1109/tvcg.2011.103, fetched 2026-10-27
