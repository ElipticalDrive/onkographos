# Polynomial Field Integration via Coordinate Moments

Also called: Coordinate Moment Integration, Polynomial Coefficient Integration

## Overview
Polynomial Field Integration via Coordinate Moments computes the integral of an arbitrary scalar or vector field over a voxel by precomputing geometric coordinate moments and combining them with the field's polynomial coefficients [S1, unofficial]. It solves the problem of efficiently integrating multiple different fields over the same clipped geometry without re-traversing the clipping logic [S1, unofficial]. Unlike methods that re-clip or re-integrate for each field, this approach decouples the geometric complexity from the field definition, treating the final integration as a linear algebra operation on the precomputed moments [S1, unofficial].

## How it works
**Inputs:**
- A voxel volume $V$ defined by its intersection with a polyhedron [G].
- A polynomial field representation defined by coefficients [S1, unofficial].
- The polynomial order $N$ determining the required coordinate moments [G].

**Outputs:**
- The scalar integral value of the field over $V$ [S1, unofficial].
- For vector fields, a component-wise integral vector [S1, unofficial].

**Data Structures:**
- **Coordinate Moments:** A set of values $\{M_{ijk}\}$ where $M_{ijk} = \int_V x^i y^j z^k \, dV$ [S1, unofficial]. For order $N$, all combinations where $i+j+k \leq N$ are stored [G].
- **Polynomial Coefficients:** A vector or matrix $\mathbf{C}$ containing the weights for each monomial term in the field expansion [S1, unofficial].

**Steps:**
1. **Compute Coordinate Moments:** Using the geometric decomposition from the parent method, calculate $\int_V x^i y^j z^k \, dV$ for all monomials up to order $N$ [S1, unofficial].
2. **Map Coefficients to Moments:** Identify the coefficient $C_{ijk}$ associated with each monomial $x^i y^j z^k$ in the input field polynomial [S1, unofficial].
3. **Linear Combination:** Compute the total integral $I$ by summing the product of each coefficient and its corresponding moment [S1, unofficial]:
   $$ I = \sum_{i+j+k \leq N} C_{ijk} \cdot M_{ijk} $$
   For a second-order polynomial field $f(x,y,z) = Ax^2 + By^2 + Cz^2 + Dxy + Exz + Fyz + Gx + Hy + Iz + J$, the integral is:
   $$ I = A M_{200} + B M_{020} + C M_{002} + D M_{110} + E M_{101} + F M_{011} + G M_{100} + H M_{010} + I M_{001} + J M_{000} $$
   where $M_{000} = V$ [S1, unofficial].
4. **Post-Processing:** Any further manipulation, such as gradient estimation or field normalization, is performed as a linear algebra problem in the space of polynomial coefficients using the computed moments [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def integrate_polynomial_field(moments, coefficients, order):
    """
    Integrate a polynomial field over a voxel using precomputed coordinate moments.
    
    Args:
        moments: Dictionary mapping tuple (i,j,k) to float M_ijk.
                 Must contain all monomials up to 'order'.
        coefficients: Dictionary mapping tuple (i,j,k) to float C_ijk.
        order: Integer, the maximum degree of the polynomial.
        
    Returns:
        float: The integral of the field over the voxel volume.
    """
    integral = 0.0
    for i in range(order + 1):
        for j in range(order + 1 - i):
            for k in range(order + 1 - i - j):
                m = moments.get((i, j, k), 0.0)
                c = coefficients.get((i, j, k), 0.0)
                integral += c * m
    return integral
```

**Parameters:**
- **Polynomial Order:** Determines the number of moments required [G]. Order 0 requires only volume. Order 1 requires volume and first moments. Order 2 requires volume, first, and second moments [G].

**Edge Cases and Pitfalls:**
- **Missing Moments:** If the parent method does not compute a specific moment, it must be treated as 0 or explicitly handled [G].
- **Coefficient Alignment:** The mapping between coefficients and moments must be exact to avoid incorrect integration [S1, unofficial].
- **Precision:** High-order moments can cause precision issues if not normalized [G]. See [Cancellation Error Reduction via Local Coordinates](5926-cancellation-error-reduction-via-local-coordinates.md) for mitigation strategies [S1, unofficial].

## Subtopics

### [Cancellation Error Reduction via Local Coordinates](5926-cancellation-error-reduction-via-local-coordinates.md)
This method mitigates cancellation errors in volume and moment calculations for simplicial decomposition by shifting the integration domain into a local coordinate system near the origin before calculation. It builds on [Polynomial Field Integration via Coordinate Moments](3791-polynomial-field-integration-via-coordinate-moments.md) by changing the error scaling from cubic to linear with respect to the ratio of the integration domain size to its absolute coordinate position.

### Linear Function Integration over Polytopes
Integrates linear functions over a clipped polytope by triangulating from the first vertex into $(d-1)$-simplices and summing weighted function values [S2].
**Inputs:** Polytope $\mathbf{P} \in \mathbb{R}^{k \times d}$ (barycentric coordinates), vertices $\mathbf{V} \in \mathbb{R}^{k \times n}$ (Cartesian coordinates), and function values $\mathbf{F} \in \mathbb{R}^{d \times m}$ (values at vertices for $m$ functions) [S2].
**Outputs:** $\mathbf{I} \in \mathbb{R}^m$ where $I_j = \int_{\mathbf{P}} f_j(\mathbf{x}) d\mu$ and $f_j(\mathbf{b}) = \mathbf{b}^\top \mathbf{F}_{:,j}$ [S2].
**Steps:**
1. Initialize $\mathbf{I} \leftarrow \mathbf{0} \in \mathbb{R}^m$ [S2].
2. Triangulate from the first vertex into $(d-1)$-simplices. For $i \leftarrow 1$ to $|\mathbf{P}| - (d-1)$:
   a. Compute sub-simplex measure (length for $d=2$, area for $d=3$): $a_i \leftarrow \text{MEASURE}_{d-1}(\mathbf{V}_0, \mathbf{V}_i, \dots, \mathbf{V}_{i+d-2})$ [S2].
   b. Compute average barycentric coords over sub-simplex: $\bar{\mathbf{b}}_i \leftarrow (\mathbf{P}_0 + \mathbf{P}_i + \dots + \mathbf{P}_{i+d-2})/d$ [S2].
   c. Accumulate weighted function values: $\mathbf{I} \leftarrow \mathbf{I} + a_i \cdot \bar{\mathbf{b}}_i^\top \mathbf{F}$ [S2].
3. Return $\mathbf{I}$ [S2].

## Operating characteristics
- **Time Complexity:** The integration step is $O(M)$ where $M$ is the number of monomials [G]. The dominant cost is the precomputation of moments by the parent method [S1, unofficial].
- **Memory Complexity:** $O(M)$ to store the moments [G].
- **Strengths:** Allows simultaneous integration of arbitrary scalar fields or component-wise vector fields with no need to re-clip voxels [S1, unofficial]. Efficient for scenes with many different material properties or fields over the same geometry [S1, unofficial].
- **Limitations:** Requires precomputation of moments. High-order polynomials require many moments, increasing memory and precomputation time [G].
- **When to use:** When multiple fields need to be integrated over the same voxelized geometry [S1, unofficial].
- **When not to use:** When only a single field is integrated and the parent method's direct integration is faster [G].

## Background
Originating from the work on exact general remeshing schemes for conservative voxelization [S1, unofficial], this method leverages the analytic moments computed during the voxelization process. It was presented in "An exact general remeshing scheme applied to conservative voxelization" [S1, unofficial]. The approach extends the concept of moment-based integration to arbitrary polynomial fields, enabling flexible post-processing of voxelized data [S1, unofficial].

## Sources
[S1] An exact general remeshing scheme applied to conservative voxelization, https://arxiv.org/pdf/1412.4941, fetched 2026-10-26 (unofficial)
[S2] Differentiable Voxelization of Surface Representations, https://doi.org/10.1145/3799902.3811203, fetched 2026-10-27
