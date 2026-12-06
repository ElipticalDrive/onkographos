# QR Decomposition for QEF

Also called: QEF QR Decomposition Method, QR representation for QEFs

## Overview
QR Decomposition for QEFs is an alternative numerical representation for Quadratic Error Functions that delivers double-precision accuracy using only single-precision floats [S1, S2, unofficial]. It solves the numerical instability issues inherent in standard QEF representations, particularly in flat regions where large cancellation errors occur [S1, S2, unofficial]. By storing the QEF in an upper-triangular form derived from QR decomposition, the method avoids the need for double-precision storage, which is often prohibitive in space-bound applications [S1, S2, unofficial].

## How it works
**Inputs and Outputs**
**Inputs:** A set of $N$ plane equations defining the QEF, where each plane $i$ is defined by a normal vector $n_i$ and a scalar offset $d_i$, such that the signed distance is $n_i \cdot x - d_i = 0$ [G].
**Outputs:** A compact representation of the QEF consisting of 10 floats, and optionally the minimizing vertex position $\hat{x}$ [S1, unofficial].

**Data Structures**
The QEF is stored as a struct containing 10 single-precision floats [S1, unofficial]. These correspond to the entries of the upper triangular matrix resulting from the QR decomposition of the augmented matrix $(A \ b)$:
- $\hat{A}$: An upper triangular $3 \times 3$ matrix (6 floats).
- $\hat{b}$: A column vector of length 3 (3 floats).
- $r$: A scalar residual (1 float).
Total size: 10 floats [S1, unofficial].

**Steps**
1. **Initialization**: Initialize the QEF representation [S2, unofficial]. If starting from a single plane $(n, d)$, the matrix $(A \ b)$ is $1 \times 4$ [G]. The QR decomposition of a single row is trivial: $\hat{A}$ is the first row of $n$ (padded with zeros to be $3 \times 3$ upper triangular), $\hat{b}$ is $d$ (padded with zeros), and $r = 0$ [G]. Alternatively, start with an empty QEF (zero matrix) and add planes one by one [S2, unofficial].
2. **Decomposition (for initial setup)**: If constructing the QEF from scratch using all planes at once, compute the QR decomposition of the $N \times 4$ augmented matrix $(A \ b)$ [G]. This can be done using Householder reflections or Givens rotations [S1, S2, unofficial]. The result is the $5 \times 4$ upper triangular form [S2, unofficial]. Extract $\hat{A}$ (rows 1-3, cols 1-3), $\hat{b}$ (rows 1-3, col 4), and $r$ (row 4, col 4) [S2, unofficial]. Note: Row 5 is all zeros [S2, unofficial].
3. **Merging QEFs (Incremental Update)**: To add a new plane or merge two existing QEFs:
   a. Form an $8 \times 4$ matrix by stacking the upper triangular matrices of the two QEFs [S1, unofficial]. Let $M_1$ and $M_2$ be the $4 \times 4$ upper triangular forms (including the zero row for $r$) of the two QEFs [G]. The combined matrix is:
      $$ M_{combined} = \begin{pmatrix} M_1 \\ M_2 \end{pmatrix} $$
      This matrix has the structure:
      $$ \begin{pmatrix} x & x & x & x \\ 0 & x & x & x \\ 0 & 0 & x & x \\ 0 & 0 & 0 & x \\ x & x & x & x \\ 0 & x & x & x \\ 0 & 0 & x & x \\ 0 & 0 & 0 & x \end{pmatrix} $$
   b. Apply a sequence of Givens rotations to $M_{combined}$ to zero out the entries below the diagonal in the first three rows, restoring the upper triangular form [S1, unofficial]. This involves rotating rows to eliminate the non-zero entries in the lower block that correspond to the positions of zeros in the upper block of the target form [G]. Specifically, Givens rotations are applied to zero out the entries in rows 5-8 that are in columns 1-3, and then further rotations to restore the strict upper triangular structure for the top 3 rows [G].
   c. The resulting top 3 rows of the transformed matrix give the new $\hat{A}$ and $\hat{b}$ [G]. The 4th row gives the new $r$ [G]. The bottom rows are discarded [G].
   d. This process takes approximately 150 arithmetic operations [S1, unofficial].
4. **Evaluating Error**: To evaluate $E[x]$ for a point $x$:
   a. Compute $v = \hat{A}x - \hat{b}$ [S1, unofficial].
   b. Compute $E[x] = v \cdot v + r^2$ [S1, unofficial].
5. **Solving for Vertex Position**:
   a. Check if $\hat{A}$ is non-singular [S2, unofficial].
   b. If non-singular, solve $\hat{A}\hat{x} = \hat{b}$ using back substitution [S2, unofficial].
   c. If $\hat{A}$ is nearly singular (common in flat regions with noisy normals), compute the SVD of $\hat{A}$ [S1, unofficial]. Form the pseudo-inverse by truncating singular values with magnitude less than 0.1 [S1, S2, unofficial]. Use this pseudo-inverse to solve for $\hat{x}$, minimizing the distance to the centroid of the intersection points $p_i$ [S1, S2, unofficial].

**Formulas**
The standard QEF is defined as:
$$ E[x] = (Ax - b)^T (Ax - b) $$
where $A$ is an $N \times 3$ matrix with rows $n_i^T$, and $b$ is an $N \times 1$ vector with entries $d_i$ [G].

The QR decomposition computes an orthogonal matrix $Q$ such that:
$$ Q \begin{pmatrix} A & b \end{pmatrix} = \begin{pmatrix} \hat{A} & \hat{b} \\ 0 & r \\ 0 & 0 \end{pmatrix} $$
Here, $\hat{A}$ is $3 \times 3$ upper triangular, $\hat{b}$ is $3 \times 1$, and $r$ is a scalar [S1, unofficial]. The bottom two rows of the decomposed matrix are zero because $Q$ is orthogonal and the original matrix has rank at most 3 (assuming $N \ge 3$) [G].

The QEF can be rewritten using the orthogonality of $Q$ ($Q^T Q = I$):
$$ E[x] = (\hat{A}x - \hat{b})^T (\hat{A}x - \hat{b}) + r^2 $$
This allows evaluation by computing the product of the vector $\hat{A}x - \hat{b}$ with itself and then adding $r^2$ [S1, unofficial].

**Parameters**
- Singular value truncation threshold: 0.1 [S1, S2, unofficial].
- Merge cost: ~150 arithmetic operations [S1, unofficial].
- Storage: 10 single-precision floats per QEF [S1, unofficial].

**Edge Cases and Pitfalls**
- **Flat regions**: In flat regions, $b$ has entries on the order of $10^3$, so $\hat{A}x - \hat{b}$ has entries on the order of $10^{-3}$ when $x$ is in flat regions. The computed $E[x]$ is on the order of $10^{-6}$, avoiding the large cancellation errors of the standard form [S1, S2, unofficial].
- **Near-singularity**: During dual contouring, $\hat{A}$ is often nearly singular due to noisy normals that are nearly coplanar. This causes the minimizing $\hat{x}$ to lie far outside the defining cube [S1, S2, unofficial]. The SVD truncation step mitigates this [S1, S2, unofficial].
- **Merge cost**: Merging two QEFs using the QR representation takes approximately 150 operations, compared to 10 operations for the normal equation representation [S1, S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def qr_decompose(M):
    """QR decomposition of M (N x 4) using Givens rotations. Returns 4x4 R matrix."""
    R = [[0.0]*4 for _ in range(4)]
    for i in range(min(4, len(M))):
        for j in range(4):
            R[i][j] = M[i][j]
    for j in range(4):
        for i in range(j + 1, len(M)):
            if R[i][j] != 0.0 or R[j][j] != 0.0:
                c, s = givens(R[j][j], R[i][j])
                for k in range(4):
                    r_j = R[j][k]
                    r_i = R[i][k]
                    R[j][k] = c * r_j + s * r_i
                    R[i][k] = -s * r_j + c * r_i
    return R

def givens(a, b):
    """Computes c, s such that [c s; -s c] * [a; b] = [r; 0]"""
    if b == 0.0:
        return 1.0, 0.0
    if a == 0.0:
        return 0.0, 1.0
    r = math.sqrt(a*a + b*b)
    c = a / r
    s = b / r
    return c, s

def build_qef(planes):
    """Builds QEF from a list of planes (nx, ny, nz, d). Returns (A, b, r)."""
    M = [list(p) for p in planes]
    R = qr_decompose(M)
    A = [[R[0][0], R[0][1], R[0][2]],
         [0.0, R[1][1], R[1][2]],
         [0.0, 0.0, R[2][2]]]
    b = [R[0][3], R[1][3], R[2][3]]
    r = R[3][3]
    return A, b, r

def merge_qefs(qef1, qef2):
    """Merges two QEFs. Returns new (A, b, r)."""
    A1, b1, r1 = qef1
    A2, b2, r2 = qef2
    # Form 4x4 upper triangular matrices for each QEF
    R1 = [[0.0]*4 for _ in range(4)]
    for i in range(3):
        for j in range(i, 3):
            R1[i][j] = A1[i][j]
        R1[i][3] = b1[i]
    R1[3][3] = r1
    R2 = [[0.0]*4 for _ in range(4)]
    for i in range(3):
        for j in range(i, 3):
            R2[i][j] = A2[i][j]
        R2[i][3] = b2[i]
    R2[3][3] = r2
    # Stack into 8x4 matrix
    M = R1 + R2
    R = qr_decompose(M)
    A = [[R[0][0], R[0][1], R[0][2]],
         [0.0, R[1][1], R[1][2]],
         [0.0, 0.0, R[2][2]]]
    b = [R[0][3], R[1][3], R[2][3]]
    r = R[3][3]
    return A, b, r

def evaluate_qef(qef, x):
    """Evaluates QEF error for point x. Returns scalar error."""
    A, b, r = qef
    vx = A[0][0]*x[0] + A[0][1]*x[1] + A[0][2]*x[2] - b[0]
    vy = A[1][1]*x[1] + A[1][2]*x[2] - b[1]
    vz = A[2][2]*x[2] - b[2]
    return vx*vx + vy*vy + vz*vz + r*r

def solve_qef(qef, centroid):
    """Solves for minimizing vertex x. Returns (x, is_singular)."""
    A, b, r = qef
    det = A[0][0] * A[1][1] * A[2][2]
    if abs(det) > 1e-6:
        x2 = b[2] / A[2][2]
        x1 = (b[1] - A[1][2]*x2) / A[1][1]
        x0 = (b[0] - A[0][1]*x1 - A[0][2]*x2) / A[0][0]
        return (x0, x1, x2), False
    else:
        # Sources do not provide SVD implementation details; use a standard 3x3 SVD routine [G].
        # Truncate singular values < 0.1, compute pseudo-inverse, solve Ax=b, minimize distance to centroid.
        return centroid, True
```

## Operating characteristics
**Time Complexity:**
- Decomposition: $O(N)$ for $N$ planes if done incrementally with Givens rotations, or $O(N^3)$ if done via standard QR on the full matrix [G].
- Merging: Approximately 150 arithmetic operations per merge [S1, unofficial].
- Evaluation: $O(1)$ (constant time, 3x3 matrix-vector multiply and dot product) [G].
- Solving: $O(1)$ for back substitution, or $O(1)$ for SVD-based pseudo-inverse (fixed size 3x3) [G].

**Memory Complexity:**
- 10 floats per QEF [S1, S2, unofficial]. This is half the space required for double-precision storage of the same information [S1, S2, unofficial].

**Performance:**
- In flat regions, the standard QEF representation suffers from large cancellation errors because $b$ has entries on the order of $10^3$, leading to $E[x]$ on the order of $10^{-6}$ with significant loss of precision [S1, S2, unofficial]. The QR representation mitigates this by ensuring $\hat{A}x - \hat{b}$ has entries on the order of $10^{-3}$, resulting in a more accurate $E[x]$ [S1, S2, unofficial].
- Mesh simplification using the QR representation produces significantly fewer polygons than the standard representation for the same error threshold. For example, simplifying the "temple" model to an error of 0.014 resulted in 36K polygons with QR vs. 78K with the standard representation [S1, unofficial]. The temple was defined over a $256^3$ unit grid [S1, unofficial].

**Strengths:**
- Double-precision accuracy with single-precision floats [S1, S2, unofficial].
- Reduced memory footprint [S1, S2, unofficial].
- Better stability in flat regions [S1, S2, unofficial].
- Better results in mesh simplification [S1, unofficial].

**Limitations:**
- Merging QEFs is slower than simply adding 10 floats (150 ops vs. 10 ops) [S1, unofficial].
- Requires Givens rotations or QR decomposition implementation [G].
- Near-singular $\hat{A}$ still requires SVD and pseudo-inverse computation, which is more complex than back substitution [S1, S2, unofficial].

## Background
The QR Decomposition for QEFs was introduced as an alternative to the standard QEF representation to address numerical instability in dual contouring [S1, S2, unofficial]. The method is based on the QR decomposition of the augmented matrix $(A \ b)$ [S1, S2, unofficial]. The technique was popularized in the context of dual contouring of Hermite data [S1, S2, unofficial]. The use of Givens rotations for merging QEFs and the truncation of small singular values for handling near-singularity are based on earlier work by Kobbelt et al. and Lindstrom [S1, S2, unofficial]. The reference to Golub and Van Loan indicates the foundational linear algebra techniques used [S1, S2, unofficial].

## Sources
[S1] PDF Dual Contouring of Hermite Data - Rice University, https://www.cs.rice.edu/~jwarren/papers/dualcontour.pdf, fetched 2026-10-27 (unofficial)
[S2] Dual Contouring, https://web.archive.org/web/20060906091758id_/http://www.cs.wustl.edu/%7Etaoju/research/dualContour.pdf, fetched 2026-10-29 (unofficial)
