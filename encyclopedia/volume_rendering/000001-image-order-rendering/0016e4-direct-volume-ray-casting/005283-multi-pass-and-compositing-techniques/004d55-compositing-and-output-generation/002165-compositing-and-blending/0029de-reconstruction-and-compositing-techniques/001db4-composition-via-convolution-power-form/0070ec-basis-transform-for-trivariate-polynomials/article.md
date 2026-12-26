# Basis Transform for Trivariate Polynomials

Also called: B-spline to Bernstein/Power Basis Transform

## Overview
This method transforms a trivariate polynomial representation from the B-spline basis (used in tri-linear or tri-cubic filtering) to either the scaled Bernstein basis or the power basis [S1]. This transformation enables efficient root finding and composition via a Horner scheme, avoiding the memory overhead of storing explicit polynomial descriptions for every voxel in large datasets [S1]. It sets itself apart from naive substitution by leveraging the tensor product structure of the basis to reduce computational complexity [S1].

## How it works
**Inputs:**
- Voxel data values (coefficients in B-spline basis) [S1].
- Polynomial degree $d$ (supported values: 0, 1, 2) [S2, unofficial].

**Outputs:**
- Transformed coefficients in the target basis (scaled Bernstein or power basis) [S1].

**Data Structures:**
- **Basis Vector ($b$):** A vector containing the monomial or Bernstein basis terms [S2, unofficial].
  - For degree 0: $b = [1]$ [S2, unofficial].
  - For degree 1: $b = [1, x, y, z]$ [S2, unofficial].
  - For degree 2: $b = [1, x, y, z, xy, xz, yz, x^2, y^2, z^2]$ [S2, unofficial].
- **Basis Matrix ($B$):** A matrix where each row corresponds to the basis vector of a specific point. Size is $P.rows() \times b.size()$ [S2, unofficial].

**Steps:**
1. **One-Dimensional Basis Transform:** The transformation from 1D B-spline basis to the target basis is a matrix multiplication of the basis vector with a $(d+1) \times (d+1)$ matrix [S1]. To the scaled Bernstein basis, it requires 6 multiplications [S1]. To the power basis, it requires 8 multiplications [S1]. Matrices are constructed to contain zeros and ones, scaled by a constant factor to minimize operations [S1].
2. **N-Dimensional Basis Transform Construction:** The N-dimensional basis is a tensor product of the 1D bases [S1]. The full transform is constructed from $N \cdot (d+1)^{N-1}$ one-dimensional basis transforms [S1]. For trivariate polynomials ($N=3$), this involves combining the 1D transforms across dimensions [S1].
3. **Integration with Horner Scheme:** The basis transform is integrated into a Horner scheme for composition [S1]. This separation of single dimensions allows for efficient on-the-fly transformation during rendering, avoiding the storage of explicit polynomial descriptions which would increase memory consumption by a factor of $(d+1)^3$ [S1].

**Formulas & Parameters:**
- Number of 1D transforms for N-dimensions: $N \cdot (d+1)^{N-1}$ [S1].
- Memory overhead avoided by explicit storage: $(d+1)^3$ [S1].
- Multiplication counts for 1D transform: 6 (scaled Bernstein), 8 (power basis) [S1].
- Supported degrees: $d \in \{0, 1, 2\}$ [S2, unofficial].

**Edge Cases and Pitfalls:**
- Degree 0, 1, and 2 are supported. Higher degrees are not mentioned [S2, unofficial].
- Memory consumption is a key concern; storing explicit polynomials increases memory by $(d+1)^3$ [S1].
- Exact matrix values for degrees 1 and 2 are not provided in the sources [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def basis_transform_1d(coeffs, degree, target_basis):
    """Transforms 1D B-spline coefficients to target basis."""
    n = degree + 1
    # Matrix M is (degree+1) x (degree+1)
    # Sources specify multiplication counts: 6 for scaled Bernstein, 8 for power basis.
    # Exact matrix entries depend on target_basis and degree.
    # [G] Standard basis conversion matrices are populated here.
    M = [[0.0] * n for _ in range(n)]
    
    new_coeffs = [0.0] * n
    for i in range(n):
        for j in range(n):
            new_coeffs[i] += M[i][j] * coeffs[j]
    return new_coeffs

def basis_transform_nd(coeffs_3d, degree, target_basis):
    """Transforms 3D B-spline coefficients using tensor product of 1D transforms."""
    n = degree + 1
    # Apply 1D transform along each dimension sequentially
    # Step 1: Transform along X dimension
    for k in range(n):
        for l in range(n):
            col = [coeffs_3d[i][k][l] for i in range(n)]
            transformed = basis_transform_1d(col, degree, target_basis)
            for i in range(n):
                coeffs_3d[i][k][l] = transformed[i]
    # Step 2: Transform along Y dimension
    for i in range(n):
        for l in range(n):
            col = [coeffs_3d[i][j][l] for j in range(n)]
            transformed = basis_transform_1d(col, degree, target_basis)
            for j in range(n):
                coeffs_3d[i][j][l] = transformed[j]
    # Step 3: Transform along Z dimension
    for i in range(n):
        for j in range(n):
            col = [coeffs_3d[i][j][k] for k in range(n)]
            transformed = basis_transform_1d(col, degree, target_basis)
            for k in range(n):
                coeffs_3d[i][j][k] = transformed[k]
    return coeffs_3d
```

## Subtopics

### Basis Matrix Generation
This variant focuses on the construction of the basis matrix $B$ for a set of points [S2, unofficial].
- **Step 1:** Compute the basis vector size by calling `polynomial_basis_vector` with degree 2 on the first point $P(0)$ [S2, unofficial].
- **Step 2:** Initialize basis matrix $B$ of size $(P.rows(), bv.size())$ with zeros [S2, unofficial].
- **Step 3:** For each point $P(i)$, compute its basis vector $bv$ and assign it to row $i$ of $B$ [S2, unofficial].

## Operating characteristics
- **Time Complexity:** The 1D basis transform requires 6 multiplications for scaled Bernstein basis and 8 for power basis [S1]. The N-dimensional transform is constructed from $N \cdot (d+1)^{N-1}$ 1D transforms [S1].
- **Memory Complexity:** Avoids storing explicit polynomial descriptions, reducing memory consumption by a factor of $(d+1)^3$ compared to storing all polynomials explicitly [S1].
- **Performance:** Efficient for large datasets due to on-the-fly transformation and integration with Horner scheme [S1].
- **Limitations:** Only supports degrees 0, 1, and 2 [S2, unofficial]. Exact matrix values for degrees 1 and 2 are not provided in the sources [S1][S2, unofficial].

## Background
The method originates from wavelet-based multiresolution isosurface rendering, where B-spline polynomials are used for tri-linear and tri-cubic filtering [S1]. The transformation to Bernstein or power basis facilitates efficient root finding and composition in volume rendering contexts [S1].

## Sources
[S1] Wavelet-based Multiresolution Isosurface Rendering, https://doi.org/10.2312/vg/vg10/013-020, fetched 2026-10-26
[S2] mwrazam/marchingtets-reconstruction, https://github.com/mwrazam/marchingtets-reconstruction, fetched 2026-10-27 (unofficial)
