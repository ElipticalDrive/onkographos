# QEF Numerical Solvers

## Overview
QEF Numerical Solvers are a suite of linear algebra routines for solving the Quadratic Error Function system $(A^T A)x = A^T b$ and evaluating the resulting residual error [S1, S2, unofficial]. They compute the optimal vertex position for dual contouring and surface nets by finding the point that best satisfies plane constraints [S1, S2, unofficial]. Unlike the assembly step in [QEF Solver Initialization](4722-qef-solver-initialization.md), which constructs $A^T A$ and $A^T b$, these solvers focus on numerically extracting $x$ and the error metric [S1, S2, unofficial]. The suite provides iterative refinement, pseudo-inverse inversion, QR decomposition, Jacobi eigensolving, and rank estimation [S1, unofficial].

## How it works

### Inputs and Outputs
The primary solver, `calcPoint(halfA, b, btb, midpoint, rvalue, box, mat)`, takes pre-assembled QEF components and a target region, returning the optimal vertex position and the L2 residual error [S1, unofficial].
- **Inputs**:
  - `halfA`: A compressed representation of the symmetric matrix $A^T A$ (6 floats for the upper triangle) [S1, unofficial].
  - `b`: The vector $A^T b$ (3 floats) [S1, unofficial].
  - `btb`: The scalar $b^T b$ (1 float) [S1, unofficial].
  - `midpoint`: A target point (3 floats) used as a heuristic or initial guess for the minimizer [S1, unofficial].
  - `box`: A bounding box (min/max coordinates) constraining the search space to the voxel [S1, unofficial].
  - `mat`: Storage for matrix operations [S1, unofficial].
- **Outputs**:
  - `rvalue`: The computed minimizer vector $x$ (3 floats) [S1, unofficial].
  - Return value: The L2 error of the QEF system [S1, unofficial].

### Data Structures
The solver operates on standard 3D vectors and 3x3 symmetric matrices.
- **Matrix Storage**: The matrix $A^T A$ is stored in `halfA` as the upper triangular elements $[M_{00}, M_{01}, M_{02}, M_{11}, M_{12}, M_{22}]$ [S1, unofficial].
- **Vector Storage**: Vectors $A^T b$ and the solution $x$ are stored as 3-element arrays or `Vector3` objects [S1, S2, unofficial].

### Steps and Formulas

#### 1. Iterative Refinement (Method 0 or 2)
This method refines an initial guess by moving along the residual direction [S1, unofficial].
1. Initialize `guess` with `midpoint` [S1, unofficial].
2. Compute the residual vector $r = b - A \cdot guess$ [S1, unofficial].
   $$ r_i = b_i - \sum_{j=0}^{2} A_{ij} \cdot guess_j $$
3. Compute the squared L2 norm of the residual: $\delta = \|r\|^2$ [S1, unofficial].
4. Define tolerance threshold: $\delta_0 = \delta \cdot \text{TOLERANCE}^2$, where $\text{TOLERANCE} = 0.0001f$ [S1, unofficial].
5. Iterate while $i < n$ (max iterations) and $\delta > \delta_0$:
   a. Compute the denominator:
      $$ div = r^T (A \cdot r) = \sum_{i=0}^{2} r_i \left( \sum_{j=0}^{2} A_{ij} r_j \right) $$
   b. If $|div| < 10^{-7}$, break to avoid division by zero [S1, unofficial].
   c. Compute step size: $\alpha = \delta / div$ [S1, unofficial].
   d. Update guess: $guess \leftarrow guess + \alpha \cdot r$ [S1, unofficial].
   e. Recompute $r$ and $\delta$ [S1, unofficial].
6. If the resulting `guess` lies within `box`, return it [S1, unofficial].

#### 2. Fixed-Point Iteration (Method 0 or 1)
This method applies a scaled residual update to approximate the solution [S1, unofficial].
1. Compute the trace of $A^T A$: $c = \sum_{i=0}^{2} A_{ii}$ [S1, unofficial].
2. If $c = 0$, return (singular matrix) [S1, unofficial].
3. Compute scaling factor: $c = 0.75 / c$ [S1, unofficial].
4. Initialize `guess` with `midpoint` [S1, unofficial].
5. Compute residual $r = b - A \cdot guess$ [S1, unofficial].
6. Iterate $n$ times:
   a. Update guess: $guess \leftarrow guess + c \cdot r$ [S1, unofficial].
   b. Recompute $r$ [S1, unofficial].

#### 3. QR Decomposition
The `qr(eqs, num, rvalue)` function performs QR decomposition on a system `eqs` of size `num` (default 4) with a default tolerance of $10^{-6}$ [S1, unofficial]. It outputs the solution in `rvalue` [S1, unofficial].

#### 4. Jacobi Eigensolver
The `jacobi(a, d, v)` function computes eigenvectors/values of a 3x3 symmetric matrix $a$, destroying $a$ in the process [S1, unofficial]. Outputs $d$ (eigenvalues sorted by decreasing modulus) and $v$ (corresponding eigenvectors) [S1, unofficial].

#### 5. Pseudo-Inverse
The `matInverse(mat, midpoint, rvalue, w, u)` function inverts a 3x3 symmetric matrix via pseudo-inverse, using `midpoint` to minimize towards [S1, unofficial]. Outputs `rvalue` (pseudo-inverse), `w` (inverse eigenvalues), and `u` (eigenvectors) [S1, unofficial].

#### 6. Error Evaluation
The residual error for a given position $x$ is computed as [S2, unofficial]:
$$ E(x) = x^T (A^T A) x - 2 x^T (A^T b) + b^T b $$
In implementation, this is calculated as:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
atax = (A^T A) * pos
error = dot(pos, atax) - 2 * dot(pos, atb) + btb
```
Calling this without a solved solution throws an `ArgumentException` [S2, unofficial].

### Pseudocode
The following Python-like pseudocode implements the iterative refinement and error evaluation described in [S1, unofficial] and [S2, unofficial]. It assumes standard vector/matrix operations.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solve_qef_iterative(halfA, b, btb, midpoint, box, max_iter=10, tolerance=0.0001):
    """
    Solves the QEF system (A^T A)x = A^T b using iterative refinement.
    halfA: [M00, M01, M02, M11, M12, M22] representing symmetric matrix A^T A.
    b: [b0, b1, b2] representing A^T b.
    btb: scalar b^T b.
    midpoint: [x, y, z] initial guess.
    box: BoundingBox with min and max coordinates.
    Returns: (solution_vector, residual_error)
    """
    # Reconstruct full symmetric matrix A from halfA
    A = [
        [halfA[0], halfA[1], halfA[2]],
        [halfA[1], halfA[3], halfA[4]],
        [halfA[2], halfA[4], halfA[5]]
    ]
    
    guess = list(midpoint)
    
    # Compute initial residual r = b - A * guess
    r = [b[i] - sum(A[i][j] * guess[j] for j in range(3)) for i in range(3)]
    delta = sum(r_i ** 2 for r_i in r)
    delta0 = delta * tolerance * tolerance
    
    for i in range(max_iter):
        if delta <= delta0:
            break
            
        # div = r^T * (A * r)
        Ar = [sum(A[i][j] * r[j] for j in range(3)) for i in range(3)]
        div = sum(r[i] * Ar[i] for i in range(3))
        
        if abs(div) < 1e-7:
            break
            
        alpha = delta / div
        guess = [guess[i] + alpha * r[i] for i in range(3)]
        
        # Recompute residual
        r = [b[i] - sum(A[i][j] * guess[j] for j in range(3)) for i in range(3)]
        delta = sum(r_i ** 2 for r_i in r)
        
    # Check bounds
    if (box.min.x <= guess[0] <= box.max.x and
        box.min.y <= guess[1] <= box.max.y and
        box.min.z <= guess[2] <= box.max.z):
        solution = guess
    else:
        solution = guess  # Source does not specify fallback behavior [S1, unofficial]

    # Calculate L2 residual error E(x) = x^T (A^T A) x - 2 x^T (A^T b) + b^T b
    # halfA represents A^T A, b represents A^T b
    ata_x = [sum(halfA_row[j] * solution[j] for j in range(3)) 
             for halfA_row in [
                 [halfA[0], halfA[1], halfA[2]],
                 [halfA[1], halfA[3], halfA[4]],
                 [halfA[2], halfA[4], halfA[5]]
             ]]
             
    term1 = sum(solution[i] * ata_x[i] for i in range(3))
    term2 = 2 * sum(solution[i] * b[i] for i in range(3))
    error = term1 - term2 + btb
    
    return solution, error
```

### Parameters and Edge Cases
- **TOLERANCE**: $0.0001f$ is the default tolerance for QR decomposition and is used in the iterative method's threshold calculation [S1, unofficial].
- **Max Iterations**: Not given in the sources.
- **Singular Matrices**: If the trace of $A^T A$ is zero, the fixed-point method returns immediately without updating the guess [S1, unofficial]. Rank estimation is available via `estimateRank` [S1, unofficial].
- **Boundary Clamping**: The solution must lie within the voxel bounding box; if the iterative method produces a point outside, the source does not specify a fallback [S1, unofficial].
- **Precision Pitfalls**: Flat regions cause large cancellation errors in standard normal equations, which QR decomposition mitigates by storing the QEF in upper-triangular form [S2, unofficial].

## Subtopics

### [QR Decomposition for QEF](23507-qr-decomposition-for-qef.md)
QR Decomposition for QEFs is an alternative numerical representation that delivers double-precision accuracy using only single-precision floats. It solves numerical instability issues in flat regions where large cancellation errors occur in standard normal equations. By storing the QEF in an upper-triangular form derived from QR decomposition, it avoids the need for double-precision storage, which is prohibitive in space-bound applications. Choose this when numerical stability is critical and memory is constrained. See [QR Decomposition for QEF](23507-qr-decomposition-for-qef.md).

### QEF Error Evaluation
Computes the residual error $E(x) = x^T (A^T A) x - 2 x^T (A^T b) + b^T b$ for a given position [S2, unofficial]. It is used to verify the quality of the solved vertex. Calling this without a solved solution throws an `ArgumentException` [S2, unofficial].

### Quadric Simplification Solvers
Three linear solvers used in quadric-based mesh simplification: QR factorization, Cholesky decomposition, and Conjugate Gradient (CG) [S3]. QR provides the most optimal error (96% relative error on Fighter dataset) but is ~2x slower than Cholesky (99%) and CG (105%) [S3]. Cholesky is efficient but complex to implement. CG was chosen for its simplicity and performance while maintaining comparable optimality [S3].

## Operating characteristics

- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: On the Fighter dataset (15,000 systems), QR had the lowest error but was twice as slow as Cholesky and CG [S3].
- **Strengths**: Handles singular matrices via pseudo-inverse [S1, unofficial]. Iterative method is simple and low-memory [S1, unofficial]. QR provides high precision in single-float [S2, unofficial].
- **Limitations**: QR is slower than Cholesky/CG [S3]. Iterative method requires careful tolerance tuning [S1, unofficial].
- **When to Use**: Use iterative refinement for speed in well-conditioned cases; use QR for flat regions or high-precision requirements; use pseudo-inverse for robustness against singularities [S1, unofficial][S3].

## Background

The suite provides linear algebra functions for solving QEF systems [S1, unofficial]. The QR variant addresses single-precision instability in flat surface regions [S2, unofficial]. The quadric simplification solvers were evaluated in the context of streaming tetrahedral mesh simplification [S3]. The methods are widely used in real-time graphics and geometry processing for surface extraction and mesh simplification [S1, S2, unofficial][S3].

## Sources

[S1] aewallin/dualcontouring, https://github.com/aewallin/dualcontouring, fetched 2026-10-26 (unofficial)
[S2] tuckbone/DualContouringCSharp, https://github.com/tuckbone/DualContouringCSharp, fetched 2026-10-26 (unofficial)
[S3] Streaming Simplification of Tetrahedral Meshes, https://doi.org/10.1109/tvcg.2007.21, fetched 2026-11-04
