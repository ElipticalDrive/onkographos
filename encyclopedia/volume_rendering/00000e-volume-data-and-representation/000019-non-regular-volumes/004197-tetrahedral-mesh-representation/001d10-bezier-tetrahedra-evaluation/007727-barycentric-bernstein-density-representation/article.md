# Barycentric Bernstein Density Representation

Also called: Barycentric Bernstein Polynomial Density, Cell Density Encoding

## Overview
Encodes the density distribution (linear attenuation coefficient) within a single tetrahedral cell as a barycentric Bernstein polynomial of degree $d$ [S1]. It allows the density to vary smoothly within the cell rather than being piecewise constant, enabling more accurate integration of light transport along rays passing through the tetrahedron [S1]. It differs from its parent [Bezier Tetrahedra Evaluation](1422-bezier-tetrahedra-evaluation.md) by specifically defining the scalar field (density) using the Bernstein basis, and from [Bernstein Polynomial Space Definition](24927-bernstein-polynomial-space-definition.md) by applying this representation to volumetric density within a mesh cell context [G].

## How it works
**Inputs:**
- A tetrahedral cell $T_j$ with vertices $T_j = (v_0, v_1, v_2, v_3)$ [S1].
- A point $\mathbf{p}$ in 3D space inside the cell [S1].
- Degree $d$ of the polynomial [S1].
- Free coefficients $\beta_{\mathbf{k}}^j$ for all multi-indices $\mathbf{k} = (k_0, k_1, k_2, k_3)$ such that $|\mathbf{k}| = k_0 + k_1 + k_2 + k_3 = d$ [S1].

**Outputs:**
- The scalar density value $f^j(\mathbf{u})$ at the point [S1].

**Data Structures:**
- Each cell $j$ stores an array of free coefficients $\beta_{\mathbf{k}}^j$ [S1].
- The number of coefficients is $\binom{d+3}{3} = \frac{(d+1)(d+2)(d+3)}{6}$ [G].
- The coefficients are indexed by $\mathbf{k} = (k_0, k_1, k_2, k_3)$ [S1].

**Steps:**
1. Compute the barycentric coordinates $\mathbf{u} = (u_0, u_1, u_2, u_3)$ of the point $\mathbf{p}$ relative to the tetrahedron $T_j$ [G].
2. Initialize the density value $f = 0$ [G].
3. Iterate over all multi-indices $\mathbf{k} = (k_0, k_1, k_2, k_3)$ such that $k_0 + k_1 + k_2 + k_3 = d$:
   a. Compute the multinomial coefficient: $\binom{d}{\mathbf{k}} = \frac{d!}{k_0! k_1! k_2! k_3!}$ [S1].
   b. Compute the basis function value: $B_{\mathbf{k}}^d(\mathbf{u}) = \binom{d}{\mathbf{k}} u_0^{k_0} u_1^{k_1} u_2^{k_2} u_3^{k_3}$ [S1].
   c. Add the contribution to the density: $f \leftarrow f + \beta_{\mathbf{k}}^j \cdot B_{\mathbf{k}}^d(\mathbf{u})$ [S1].
4. Return $f$ [G].

**Formula:**
The density function for cell $j$ is given by [S1]:
$$ f^j(\mathbf{u}) = \sum_{|\mathbf{k}|=d} \beta_{\mathbf{k}}^j B_{\mathbf{k}}^d(\mathbf{u}) = \sum_{|\mathbf{k}|=d} \beta_{\mathbf{k}}^j \binom{d}{\mathbf{k}} u_0^{k_0} u_1^{k_1} u_2^{k_2} u_3^{k_3} $$
where:
- $\mathbf{u} = (u_0, u_1, u_2, u_3)$ are the barycentric coordinates [S1].
- $\beta_{\mathbf{k}}^j$ are the free coefficients stored per cell [S1].
- $d$ is the degree [S1].
- $\binom{d}{\mathbf{k}}$ is the multinomial factor [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def factorial(n):
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

def barycentric_bernstein_density(u, beta_coeffs, d):
    """
    Compute density using barycentric Bernstein polynomial.
    
    Args:
        u: tuple/list of 4 barycentric coordinates (u0, u1, u2, u3).
        beta_coeffs: dict mapping tuple (k0, k1, k2, k3) to coefficient value.
                     Only keys with sum(k) == d are valid.
        d: degree of the polynomial.
        
    Returns:
        float: density value.
    """
    density = 0.0
    fact_d = factorial(d)
    
    for k0 in range(d + 1):
        for k1 in range(d + 1 - k0):
            for k2 in range(d + 1 - k0 - k1):
                k3 = d - k0 - k1 - k2
                multinomial = fact_d / (factorial(k0) * factorial(k1) * factorial(k2) * factorial(k3))
                basis_val = multinomial * (u[0]**k0) * (u[1]**k1) * (u[2]**k2) * (u[3]**k3)
                coeff = beta_coeffs.get((k0, k1, k2, k3), 0.0)
                density += coeff * basis_val
                
    return density
```

**Edge Cases and Pitfalls:**
- Precision: For high degrees $d$, computing factorials and powers directly may lead to overflow or underflow. Use logarithms or recursive computation of basis functions if necessary [G].
- Boundary: The representation is defined within the tetrahedron. Outside, barycentric coordinates may be negative, leading to extrapolation which may be physically meaningless for density [G].

## Subtopics

### de Casteljau algorithm (trivariate)
An efficient algorithm to compute the value of a polynomial in Bernstein-Bézier (B-form) relative to a tetrahedron, and to generate intermediate values used for subdivision and derivative calculation [S2, unofficial]. It avoids explicit computation of basis functions and multinomial coefficients [S2, unofficial].
- **Definition**: Computes $p(\mathbf{v})$ for a polynomial $p$ of degree $d$ in B-form relative to tetrahedron $T$ [S2, unofficial].
- **Inputs**: Tetrahedron $T = \langle v_0, v_1, v_2, v_3 \rangle$, point $\mathbf{v}$, coefficients $c_{ijkl}$ for $i+j+k+l=d$ [S2, unofficial].
- **Steps**:
  1. Initialization: For all indices such that $i + j + k + l = d$, set $c_{ijkl}^{[0]} := c_{ijkl}$ [S2, unofficial].
  2. Iteration Loop: For $m = 1$ to $d$:
     a. For all indices such that $i + j + k + l = d - m$, compute:
        $$ c_{ijkl}^{[m]} := \phi_0(\mathbf{v}) c_{i+1,j,k,l}^{[m-1]} + \phi_1(\mathbf{v}) c_{i,j+1,k,l}^{[m-1]} + \phi_2(\mathbf{v}) c_{i,j,k+1,l}^{[m-1]} + \phi_3(\mathbf{v}) c_{i,j,k,l+1}^{[m-1]} $$
        where $\phi_m(\mathbf{v})$ are the barycentric coordinates of $\mathbf{v}$ relative to $T$ [S2, unofficial].
  3. Result: $p(\mathbf{v}) = c_{0000}^{[d]}$ [S2, unofficial].
- **Parameters**: $T$ must be non-degenerate for barycentric coordinates to be well-defined [S2, unofficial].
- **Pitfalls**: Requires non-degenerate tetrahedron [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Smooth density variation within cells; compatible with ray marching in tetrahedral meshes [S1].
- **Limitations**: Higher memory usage than piecewise constant; requires solving for coefficients from sample data [G].
- **When to use**: When smooth density variation within tetrahedral cells is required for accurate volume rendering [S1].

## Background
Originated in the context of projected tetrahedra volume rendering, where cell density distribution is encoded as a barycentric Bernstein polynomial to allow for varying material properties and accurate attenuation calculation [S1]. The de Casteljau algorithm for trivariate Bernstein-Bézier polynomials is based on work by Paul de Casteljau (1959, 1963) for univariate and bivariate cases, extended to trivariate [S2, unofficial].

## Sources
[S1] Projected Tetrahedra Revisited: A Barycentric Formulation Applied to ..., https://www.cs.jhu.edu/~rht//RHT%20Papers/2006/Projected%20Tetrahedra%20Revisited.pdf, fetched 2026-10-27
[S2] Lagrange interpolation and quasi-interpolation using trivariate splines on a uniform partition, https://ub-madoc.bib.uni-mannheim.de/36138/1/Dissertation_Georg_Hubert_Schneider.pdf, fetched 2026-11-04 (unofficial)
