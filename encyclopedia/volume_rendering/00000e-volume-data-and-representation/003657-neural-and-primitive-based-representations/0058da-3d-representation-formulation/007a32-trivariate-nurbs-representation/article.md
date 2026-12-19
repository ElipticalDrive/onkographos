# Trivariate NURBS Representation
Also called: NURBS mapping, Trivariate tensor product NURBS

## Overview
Trivariate NURBS Representation defines a continuous volume by mapping a 3D parametric domain to physical space and attribute space using tensor-product Non-Uniform Rational B-Splines [S1]. It provides an analytical, resolution-independent definition of geometry and attributes, allowing for exact evaluation at any point within the domain [S1].

## How it works
**Inputs and Outputs**
*   **Inputs**: A degree vector $\mathbf{d} = (d_1, d_2, d_3)$, three knot vectors $\tau = (\tau_1, \tau_2, \tau_3)$, a control grid of size $n_1 \times n_2 \times n_3$ with control points $\mathbf{c}_i \in \mathbb{R}^3$, scalar weights $w_i$, and scalar attribute values $a_i$ [S1].
*   **Outputs**: A geometry map $\mathcal{V}: [a_1, a_2] \times [b_1, b_2] \times [c_1, c_2] \rightarrow \Omega \subset \mathbb{R}^3$ and an attribute map $\mathcal{A}: [a_1, a_2] \times [b_1, b_2] \times [c_1, c_2] \rightarrow \mathbb{R}$ [S1].

**Data Structures**
The representation relies on a structured control grid of size $n_1 \times n_2 \times n_3$ [S1].
*   **Control Points**: An array of $n = n_1 \times n_2 \times n_3$ vectors $\mathbf{c}_i \in \mathbb{R}^3$ [S1].
*   **Weights**: An array of $n$ scalar weights $w_i$ [S1].
*   **Attributes**: An array of $n$ scalar values $a_i$ [S1].
*   **Knot Vectors**: Three arrays $\tau_1, \tau_2, \tau_3$, where $\tau_j = \{t_k^j\}_{k=1}^{n_j+d_j}$ for $j \in \{1, 2, 3\}$ [S1].

**Mathematical Formulation**
The basis functions are trivariate tensor products of univariate B-splines [S1]. For a multi-index $\mathbf{i} = (i_1, i_2, i_3)$ and parameter $\mathbf{u} = (u_1, u_2, u_3)$, the basis function is:
$$ \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u}) = \prod_{j=1}^3 \mathcal{B}_{i_j,d_j,\tau_j}(u_j) $$
where $\mathcal{B}_{i_j,d_j,\tau_j}(u_j)$ are linearly independent piecewise polynomials of degree $d_j$ with local support and $C^{(d_j-1)}$ continuity [S1]. The sum of all basis functions over the grid is 1 [S1].

The geometry map $\mathcal{V}(\mathbf{u})$ and attribute map $\mathcal{A}(\mathbf{u})$ are defined as:
$$ \mathcal{V}(\mathbf{u}) := \frac{\sum_{i=1}^n w_i \mathbf{c}_i \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})}{\sum_{i=1}^n w_i \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})} $$
$$ \mathcal{A}(\mathbf{u}) := \frac{\sum_{i=1}^n w_i a_i \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})}{\sum_{i=1}^n w_i \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})} $$
where $x(\mathbf{u}) = \sum_{i=1}^n w_i c_{i,x} \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})$, $w(\mathbf{u}) = \sum_{i=1}^n w_i \mathcal{B}_{i,\mathbf{d},\tau}(\mathbf{u})$, and similarly for $y, z, a$ [S1].

For a specific knot span $\mathbf{i}$, the patch mapping is defined on the parametric domain $[t_{i_1}^1, t_{i_1+1}^1) \times [t_{i_2}^2, t_{i_2+1}^2) \times [t_{i_3}^3, t_{i_3+1}^3)$ as:
$$ \mathcal{V}_i(\mathbf{u}) := \left( \frac{x_i(\mathbf{u})}{w_i(\mathbf{u})}, \frac{y_i(\mathbf{u})}{w_i(\mathbf{u})}, \frac{z_i(\mathbf{u})}{w_i(\mathbf{u})} \right), \quad \mathcal{A}_i(\mathbf{u}) := \frac{a_i(\mathbf{u})}{w_i(\mathbf{u})} $$
[ S1 ].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_trivariate_nurbs(u, degrees, knots, control_points, weights, attributes):
    """
    Evaluates geometry and attribute at parameter u = (u1, u2, u3).
    degrees: tuple (d1, d2, d3)
    knots: list of 3 arrays [tau1, tau2, tau3]
    control_points: list of (x, y, z) tuples, indexed by multi-index i (0-based)
    weights: list of scalar weights, indexed by multi-index i (0-based)
    attributes: list of scalar attributes, indexed by multi-index i (0-based)
    """
    # 1. Determine active indices for each dimension [G]
    active_ranges = []
    for dim in range(3):
        d = degrees[dim]
        tau = knots[dim]
        u_val = u[dim]
        # Find knot span k such that tau[k] <= u_val < tau[k+1] [G]
        k = find_knot_span(tau, u_val)
        # Basis functions are non-zero for i in [k-d, k] [G]
        start = max(0, k - d)
        end = min(len(tau) - d - 1, k)
        active_ranges.append((start, end))

    # 2. Precompute univariate basis values for active ranges [G]
    basis_1d = []
    for dim in range(3):
        d = degrees[dim]
        tau = knots[dim]
        u_val = u[dim]
        start, end = active_ranges[dim]
        vals = []
        for i in range(start, end + 1):
            vals.append(bspline_basis(i, d, tau, u_val))
        basis_1d.append(vals)

    # 3. Accumulate weighted sums over active multi-indices
    sum_w = 0.0
    sum_x = 0.0
    sum_y = 0.0
    sum_z = 0.0
    sum_a = 0.0

    for i1 in range(active_ranges[0][0], active_ranges[0][1] + 1):
        for i2 in range(active_ranges[1][0], active_ranges[1][1] + 1):
            for i3 in range(active_ranges[2][0], active_ranges[2][1] + 1):
                # Compute trivariate basis value as tensor product [S1]
                b_val = basis_1d[0][i1 - active_ranges[0][0]] * \
                        basis_1d[1][i2 - active_ranges[1][0]] * \
                        basis_1d[2][i3 - active_ranges[2][0]]
                
                cp = control_points[i1, i2, i3]
                w = weights[i1, i2, i3]
                a = attributes[i1, i2, i3]
                
                weighted_basis = w * b_val
                
                sum_w += weighted_basis
                sum_x += weighted_basis * cp[0]
                sum_y += weighted_basis * cp[1]
                sum_z += weighted_basis * cp[2]
                sum_a += weighted_basis * a

    # 4. Normalize geometry and attribute [S1]
    if sum_w == 0.0:
        return None, None  # Guard against division by zero [G]
        
    geometry = (sum_x / sum_w, sum_y / sum_w, sum_z / sum_w)
    attribute = sum_a / sum_w
    
    return geometry, attribute

def find_knot_span(tau, u):
    """Finds index k such that tau[k] <= u < tau[k+1] [G]."""
    # Handle boundary cases where u equals the last knot [G]
    if u >= tau[-1]:
        return len(tau) - 2
    # Linear scan for simplicity; binary search is standard for large vectors [G]
    for k in range(len(tau) - 1):
        if tau[k] <= u < tau[k+1]:
            return k
    return len(tau) - 2

def bspline_basis(i, p, tau, u):
    """Evaluates the B-spline basis function N_{i,p} at u using Cox-de Boor recursion [G]."""
    if p == 0:
        return 1.0 if tau[i] <= u < tau[i+1] else 0.0
    
    num1 = (u - tau[i]) * bspline_basis(i, p-1, tau, u)
    den1 = tau[i+p] - tau[i]
    val1 = num1 / den1 if den1 != 0 else 0.0
    
    num2 = (tau[i+p+1] - u) * bspline_basis(i+1, p-1, tau, u)
    den2 = tau[i+p+1] - tau[i+1]
    val2 = num2 / den2 if den2 != 0 else 0.0
    
    return val1 + val2
```

**Edge Cases and Pitfalls**
*   **Knot Vector Boundaries**: The valid parametric domain is defined by the knot vectors [S1]. Evaluation outside the domain requires extension strategies not specified in the source [S1].
*   **Zero Weight Sum**: If $\sum w_i \mathcal{B}_i(\mathbf{u}) = 0$, the rational form is undefined [S1]. A guard against division by zero is required [G].
*   **Continuity**: Continuity across knot spans is $C^{(d_j-1)}$ in dimension $j$ [S1]. Repeated knots reduce continuity [S1].

## Operating characteristics

## Background
The method originates from direct isosurface visualization of hex-based high-order geometry and attribute representations [S1]. It was proposed to exploit ray coherence for accelerating ray tracing of implicit surfaces and enabling antialiasing of isosurface silhouettes [S1]. The specific formulation using trivariate tensor product NURBS for volume attributes is detailed in the 2011 paper [S1].

## Sources
[S1] Direct Isosurface Visualization of Hex-Based High-Order Geometry and Attribute Representations, https://doi.org/10.1109/tvcg.2011.103, fetched 2026-10-27
