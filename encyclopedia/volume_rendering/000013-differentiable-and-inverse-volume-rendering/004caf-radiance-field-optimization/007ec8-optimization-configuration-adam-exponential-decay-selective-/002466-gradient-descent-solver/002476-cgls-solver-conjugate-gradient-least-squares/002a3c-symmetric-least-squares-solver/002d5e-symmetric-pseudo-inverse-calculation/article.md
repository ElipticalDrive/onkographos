# Symmetric Pseudo-Inverse Calculation

Also called: Pseudoinverse Calculation

## Overview
Computes the Moore-Penrose pseudoinverse of a symmetric matrix using its eigen-decomposition (eigenvectors $V$ and eigenvalues $D$), inverting eigenvalues while thresholding near-zero values for numerical stability [S1, unofficial]. It differs from the General Least Squares Solver by exploiting symmetry to avoid full SVD, and from the GPU Volume Reconstruction solver by operating on small dense symmetric systems [General Least Squares Solver](4941-general-least-squares-solver.md), [GPU Volume Reconstruction via Conjugate Gradient](14433-gpu-volume-reconstruction-via-conjugate-gradient.md).

## How it works
**Inputs:**
- $V$: A $3 \times 3$ matrix where columns are the eigenvectors of the symmetric matrix [S1, unofficial].
- $D$: A diagonal matrix containing the eigenvalues on the diagonal ($d_{00}, d_{11}, d_{22}$), stored as `SMat3` [S1, unofficial].
- `tol`: A floating-point threshold for truncating small eigenvalues [S1, unofficial].

**Outputs:**
- $Out$: A $3 \times 3$ matrix representing the pseudoinverse $A^+$ [S1, unofficial].

**Data Structures:**
- `Mat3`: A $3 \times 3$ matrix with fields `m00` through `m22` [S1, unofficial].
- `SMat3`: A symmetric $3 \times 3$ matrix storing eigenvalues on the diagonal `m00`, `m11`, `m22` [S1, unofficial].

**Steps:**
1. **Truncate Eigenvalues:** For each diagonal element $d_k$ of $D$ ($k \in \{0, 1, 2\}$), compute the truncated inverse $d'_k = \text{pinv}(d_k, \text{tol})$ [S1, unofficial].
2. **Construct Pseudoinverse:** Compute the elements of $Out$ using the formula $Out_{ij} = \sum_{k=0}^{2} V_{ik} \cdot d'_k \cdot V_{jk}$ for all $i, j \in \{0, 1, 2\}$ [S1, unofficial].
3. **Return:** The matrix $Out$ [S1, unofficial].

**Formulas:**
$$ \text{pinv}(x, \text{tol}) = \begin{cases} 0 & \text{if } |x| < \text{tol} \text{ or } |1/x| < \text{tol} \\ 1/x & \text{otherwise} \end{cases} $$ [S1, unofficial].

**Parameters:**
- `tol`: The threshold for considering an eigenvalue zero. Not given in the sources for this specific method, though [S3, unofficial] uses an absolute magnitude of $0.1$ for singular values in a related QEF context.

**Edge Cases and Pitfalls:**
- **Near-Zero Eigenvalues:** If an eigenvalue is close to zero, its inverse becomes large, leading to numerical instability; the threshold prevents this by setting the inverse to zero [S1, unofficial].
- **Symmetry Requirement:** The input matrix must be symmetric, as indicated by the `SMat3` input type [S1, unofficial].
- **Precision:** Using absolute truncation is robust for normalized vectors but can cause feature loss if area-weighted normals are used [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Mat3:
    def __init__(self, m00, m01, m02, m10, m11, m12, m20, m21, m22):
        self.m00 = m00; self.m01 = m01; self.m02 = m02
        self.m10 = m10; self.m11 = m11; self.m12 = m12
        self.m20 = m20; self.m21 = m21; self.m22 = m22

class SMat3:
    def __init__(self, m00, m11, m22):
        self.m00 = m00; self.m11 = m11; self.m22 = m22

def pinv(x: float, tol: float) -> float:
    if abs(x) < tol or abs(1.0 / x) < tol:
        return 0.0
    return 1.0 / x

def symmetric_pseudo_inverse(V: Mat3, d: SMat3, tol: float) -> Mat3:
    d0 = pinv(d.m00, tol)
    d1 = pinv(d.m11, tol)
    d2 = pinv(d.m22, tol)
    
    out_m00 = V.m00 * d0 * V.m00 + V.m01 * d1 * V.m01 + V.m02 * d2 * V.m02
    out_m01 = V.m00 * d0 * V.m10 + V.m01 * d1 * V.m11 + V.m02 * d2 * V.m12
    out_m02 = V.m00 * d0 * V.m20 + V.m01 * d1 * V.m21 + V.m02 * d2 * V.m22
    out_m10 = V.m10 * d0 * V.m00 + V.m11 * d1 * V.m01 + V.m12 * d2 * V.m02
    out_m11 = V.m10 * d0 * V.m10 + V.m11 * d1 * V.m11 + V.m12 * d2 * V.m12
    out_m12 = V.m10 * d0 * V.m20 + V.m11 * d1 * V.m21 + V.m12 * d2 * V.m22
    out_m20 = V.m20 * d0 * V.m00 + V.m21 * d1 * V.m01 + V.m22 * d2 * V.m02
    out_m21 = V.m20 * d0 * V.m10 + V.m21 * d1 * V.m11 + V.m22 * d2 * V.m12
    out_m22 = V.m20 * d0 * V.m20 + V.m21 * d1 * V.m21 + V.m22 * d2 * V.m22
    
    return Mat3(out_m00, out_m01, out_m02,
                out_m10, out_m11, out_m12,
                out_m20, out_m21, out_m22)
```

## Subtopics

### 3x3 Symmetric Matrix Pseudo-Inverse via Eigen-decomposition
Computes the pseudo-inverse of a 3x3 symmetric matrix by leveraging its eigen-decomposition [S2, unofficial]. It uses auxiliary arrays `w` for inverse eigenvalues and `u` for eigenvectors, and supports minimizing toward a specified `midpoint` [S2, unofficial].

### QEF Pseudoinverse with Absolute Truncation
Computes the pseudoinverse of $A^T A$ (where $A^T A$ is symmetric) by inverting singular values $s_i$ and truncating $1/s_i$ to $0$ if $|s_i| < 0.1$ [S3, unofficial]. It uses normalized vectors instead of area-weighted normals to ensure robustness against noise, as singular values become proportional to the number of vectors aligning with the eigenvector [S3, unofficial].

## Operating characteristics
Time Complexity: Not given in the sources.
Memory Complexity: Not given in the sources.
Strengths and Limitations: Not given in the sources.
When to use / When not to use: Not given in the sources.

## Background
Originated in the context of dual contouring and implicit modeling, where symmetric matrices arise from quadratic error functions (QEF) [S1, S2, S3, unofficial]. The method is used to find the minimizer of the QEF by computing the pseudoinverse of the system matrix [S3, unofficial].

## Sources
[S1] tuckbone/DualContouringCSharp, https://github.com/tuckbone/DualContouringCSharp, fetched 2026-10-26 (unofficial)
[S2] ChessQian/DualContouring, https://github.com/ChessQian/DualContouring, fetched 2026-10-26 (unofficial)
[S3] PDF Dual Contouring: "The Secret Sauce", https://people.eecs.berkeley.edu/~jrs/meshpapers/SchaeferWarren2.pdf, fetched 2026-10-27 (unofficial)
