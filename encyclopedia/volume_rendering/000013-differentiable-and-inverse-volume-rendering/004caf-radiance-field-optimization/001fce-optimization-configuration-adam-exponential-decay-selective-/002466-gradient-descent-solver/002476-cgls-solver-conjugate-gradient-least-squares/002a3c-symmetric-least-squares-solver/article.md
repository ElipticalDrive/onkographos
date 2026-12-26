# Symmetric Least Squares Solver
## Overview
The Symmetric Least Squares Solver solves the linear system $Ax = b$ for a symmetric matrix $A$ using an SVD-based pseudoinverse [S1, unofficial]. It returns the solution vector $x$ and the squared residual error $\|Ax - b\|^2$ [S1, unofficial].

## How it works
**Inputs:**
- $A$: A symmetric $3 \times 3$ matrix, stored as upper triangular elements `m00, m01, m02, m11, m12, m22` [S1, unofficial].
- $b$: A 3-element vector [G].
- `svd_tol`: Tolerance for SVD convergence or singular value classification [S1, unofficial].
- `svd_sweeps`: Number of iterations for the SVD algorithm [S1, unofficial].
- `pinv_tol`: Threshold for inverting eigenvalues; eigenvalues with magnitude below this are treated as zero to ensure numerical stability [S1, unofficial].

**Outputs:**
- $x$: The solution vector [S1, unofficial].
- `residual`: The squared residual error $\|Ax - b\|^2$ [S1, unofficial].

**Data Structures:**
- `SMat3`: A symmetric $3 \times 3$ matrix stored with 6 floats: `m00, m01, m02, m11, m12, m22` [S1, unofficial].
- `Vector3`: A 3-element vector [G].

**Steps:**
1. **SVD Decomposition**: Call `getSymmetricSvd(A, VTAV, V, svd_tol, svd_sweeps)` to compute the eigenvectors $V$ and the diagonalized eigenvalues $VTAV$ [S1, unofficial].
2. **Pseudoinverse Calculation**: Call `pseudoinverse(out pinv, VTAV, V, pinv_tol)` to compute the pseudoinverse $A^+$ by inverting the eigenvalues in $VTAV$ and thresholding those below `pinv_tol` [S1, unofficial].
3. **Solution**: Compute $x = A^+ b$ using matrix-vector multiplication [S1, unofficial].
4. **Residual**: Calculate and return $\|Ax - b\|^2$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def solve_symmetric_least_squares(A_upper_tri, b, svd_tol, svd_sweeps, pinv_tol):
    # Step 1: SVD Decomposition (standard Jacobi eigenvalue algorithm for symmetric 3x3) [G]
    V, eigenvalues = get_symmetric_svd(A_upper_tri, svd_tol, svd_sweeps)
    
    # Step 2: Compute Pseudoinverse
    # Invert eigenvalues, thresholding near-zero values
    lambda_inv = [1.0 / lam if abs(lam) > pinv_tol else 0.0 for lam in eigenvalues]
    
    # A_plus = V * diag(lambda_inv) * V^T
    pinv = compute_pseudoinverse_matrix(V, lambda_inv)
    
    # Step 3: Solve for x
    x = mat_vec_mul(pinv, b)
    
    # Step 4: Compute Residual Error ||Ax - b||^2
    residual = calc_error(A_upper_tri, x, b)
    
    return x, residual

def get_symmetric_svd(A_upper_tri, tol, sweeps):
    """Standard Jacobi eigenvalue decomposition for symmetric 3x3 matrix [G]."""
    A = upper_tri_to_full(A_upper_tri)
    n = 3
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    D = [A[i][i] for i in range(n)]
    for _ in range(sweeps):
        for p in range(n):
            for q in range(p + 1, n):
                if abs(A[p][q]) < tol:
                    continue
                theta = 0.5 * math.atan2(2.0 * A[p][q], D[q] - D[p])
                c, s = math.cos(theta), math.sin(theta)
                D[p], D[q] = c*c*D[p] + s*s*D[q] + 2*c*s*A[p][q], s*s*D[p] + c*c*D[q] - 2*c*s*A[p][q]
                for i in range(n):
                    if i != p and i != q:
                        A[i][p], A[i][q] = c*A[i][p] + s*A[i][q], -s*A[i][p] + c*A[i][q]
                        A[p][i], A[q][i] = c*A[p][i] + s*A[q][i], -s*A[p][i] + c*A[q][i]
                A[p][q] = A[q][p] = 0.0
                for i in range(n):
                    V[i][p], V[i][q] = c*V[i][p] + s*V[i][q], -s*V[i][p] + c*V[i][q]
    return V, D

def compute_pseudoinverse_matrix(V, lambda_inv):
    """Computes V * diag(lambda_inv) * V^T explicitly [S1, unofficial]."""
    n = len(V)
    pinv = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            val = 0.0
            for k in range(n):
                val += V[i][k] * lambda_inv[k] * V[j][k]
            pinv[i][j] = val
    return pinv

def mat_vec_mul(M, v):
    """Matrix-vector multiplication M * v"""
    n = len(M)
    result = [0.0] * n
    for i in range(n):
        for j in range(n):
            result[i] += M[i][j] * v[j]
    return result

def calc_error(A_upper_tri, x, b):
    """Computes ||Ax - b||^2"""
    A = upper_tri_to_full(A_upper_tri)
    Ax = mat_vec_mul(A, x)
    diff = [Ax[i] - b[i] for i in range(3)]
    return sum(d * d for d in diff)

def upper_tri_to_full(upper_tri):
    """Converts [m00, m01, m02, m11, m12, m22] to 3x3 matrix"""
    m00, m01, m02, m11, m12, m22 = upper_tri
    return [
        [m00, m01, m02],
        [m01, m11, m12],
        [m02, m12, m22]
    ]
```

**Parameters:**
- `pinv_tol`: Threshold for inverting eigenvalues. Eigenvalues with magnitude less than this are treated as zero [S1, unofficial]. Typical value not given in the sources.
- `svd_tol`: Tolerance for SVD convergence. Typical value not given in the sources.
- `svd_sweeps`: Number of sweeps for the SVD algorithm. Typical value not given in the sources.

**Edge Cases and Pitfalls:**
- **Singular/Ill-conditioned Matrices**: The `pinv_tol` parameter handles near-zero eigenvalues, preventing division by zero and stabilizing the solution [S1, unofficial].
- **Symmetry Assumption**: The method assumes $A$ is symmetric, as the decomposition and storage format rely on this property [S1, unofficial].
- **Dimensionality**: The implementation is specific to $3 \times 3$ matrices (`SMat3`, `Vector3`) [S1, unofficial].

## Subtopics

### [General Least Squares Solver](4941-general-least-squares-solver.md)
Solves the overdetermined linear system $Ax = b$ for a non-symmetric matrix $A$ by explicitly forming the normal equations $A^T A x = A^T b$. Choose when $A$ is not symmetric.

### [Symmetric Pseudo-Inverse Calculation](5517-symmetric-pseudo-inverse-calculation.md)
Computes the pseudoinverse of a symmetric matrix from its eigenvectors and diagonal eigenvalues, handling near-zero eigenvalues via a threshold to ensure numerical stability. This is the core linear algebra primitive used by the Symmetric Least Squares Solver.

### [GPU Volume Reconstruction via Conjugate Gradient](14433-gpu-volume-reconstruction-via-conjugate-gradient.md)
Reconstructs spatially varying volume properties by solving the ill-conditioned linear system $Wa = o$ using Conjugate Gradient minimization on the GPU, avoiding explicit storage of the large sparse matrix $W$. Choose for large-scale volume rendering where explicit SVD is too expensive.

## Operating characteristics
- **Strengths**: Provides a direct solution for symmetric systems; handles singular or ill-conditioned matrices via eigenvalue thresholding [S1, unofficial].
- **Limitations**: Explicitly forms the pseudoinverse, which is computationally expensive for large matrices; limited to symmetric matrices and $3 \times 3$ dimensions [S1, unofficial].
- **When to Use**: Small, dense, symmetric linear systems where stability is critical [S1, unofficial].
- **When Not to Use**: Not given in the sources.

## Background
The method is implemented in the `DualContouringCSharp` repository by tuckbone [S1, unofficial]. Typical value not given in the sources.

## Sources
[S1] tuckbone/DualContouringCSharp, https://github.com/tuckbone/DualContouringCSharp, fetched 2026-10-26 (unofficial)
