# CGLS Solver (Conjugate Gradient Least Squares)
Also called: Sparse Linear Least Squares Solver
## Overview
The CGLS solver is a sparse linear least squares solver designed to solve the problem $\min_x \|Ax - b\|^2$ without explicitly forming the normal equations $A^TAx = A^Tb$ [S1, unofficial]. It addresses the ill-conditioning inherent in the normal equations, which suffer from a quadratic condition number relative to the underlying matrix $A$ [S1, unofficial]. By operating directly on the rectangular matrix $A$, CGLS provides numerically stable results for large or rank-deficient problems where direct factorization of $A^TA$ may fail or produce inaccurate results [S1, unofficial]. It is distinguished from its sibling [Gradient Descent Solver](3280-gradient-descent-solver.md) by its iterative conjugate gradient structure tailored for least-squares objectives, whereas the gradient descent solver uses fixed or adaptive step sizes (e.g., Adam) and accumulates gradients via atomic additions [S1, unofficial].

## How it works
The method solves the linear least squares problem by applying the Conjugate Gradient algorithm to the normal equations implicitly, using matrix-vector products with $A$ and $A^T$ [S1, unofficial]. To accelerate convergence, Jacobi preconditioning is applied [S1, unofficial].

**Inputs and Outputs:**
- Input: Sparse matrix $A \in \mathbb{R}^{m \times n}$, vector $b \in \mathbb{R}^m$.
- Output: Solution vector $x \in \mathbb{R}^n$.
- Preconditioner: Jacobi preconditioning is applied to achieve faster convergence [S1, unofficial]. The exact preconditioner form is not specified in the sources [G].

**Data Structures:**
- $A$: Stored in a sparse format to allow efficient matrix-vector products [S1, unofficial].
- Vectors $x, r, p, z, q, s$: Dense vectors of size $n$ or $m$ as appropriate [G].

**Algorithm Steps:**
1. Compute Jacobi preconditioner diagonal $M^{-1} = \text{diag}(A^T A)^{-1}$ [S1, unofficial].
2. Initialize $x_0 = 0$, $r_0 = b$, $p_0 = A^T r_0$ [G].
3. Apply preconditioning to $p_0$: $z_0 = M^{-1} p_0$ [G].
4. For $k = 0, 1, \dots$ until convergence:
   a. Compute $q_k = A z_k$.
   b. Compute step size $\alpha_k = \frac{r_k^T r_k}{q_k^T q_k}$ [G].
   c. Update solution $x_{k+1} = x_k + \alpha_k p_k$ [G].
   d. Update residual $r_{k+1} = r_k - \alpha_k q_k$ [G].
   e. Compute $s_k = A^T r_{k+1}$.
   f. Apply preconditioning: $z_{k+1} = M^{-1} s_k$ [G].
   g. Compute direction update $\beta_k = \frac{s_k^T s_k}{p_k^T p_k}$ [G].
   h. Update search direction $p_{k+1} = z_{k+1} + \beta_k p_k$ [G].

**Formulas:**
- Objective: $\min_x \|Ax - b\|^2$ [S1, unofficial].
- Jacobi Preconditioner: $M = \text{diag}(A^T A)$ [S1, unofficial].

**Parameters:**
- Convergence tolerance: Not given in the sources [G].
- Maximum iterations: Not given in the sources [G].

**Edge Cases and Pitfalls:**
- Ill-conditioning: The method is specifically chosen to handle ill-conditioned systems where $A^TA$ is singular or near-singular [S1, unofficial].
- Rank deficiency: CGLS provides stable results for almost rank-deficient problems [S1, unofficial].
- Performance: CGLS is generally slower than explicitly computing $A^TA$ and $A^Tb$ for moderately sized problems [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cgls_solver(A, b, max_iter=1000, tol=1e-6):
    """
    Solves min ||Ax - b||^2 using Conjugate Gradient Least Squares with Jacobi Preconditioning.
    A is a sparse matrix supporting matvec(A, v) and rmatvec(A, v).
    """
    m, n = A.shape
    
    # 1. Compute Jacobi Preconditioner M^-1 = diag(A^T A)^-1
    col_norms_sq = [0.0] * n
    for j in range(n):
        s = 0.0
        for i in range(m):
            val = A[i, j]
            if val != 0:
                s += val * val
        col_norms_sq[j] = s
    inv_diag = [1.0 / max(d, 1e-12) for d in col_norms_sq]
    
    def matvec(v):
        res = [0.0] * m
        for i in range(m):
            for j in range(n):
                val = A[i, j]
                if val != 0:
                    res[i] += val * v[j]
        return res
        
    def rmatvec(v):
        res = [0.0] * n
        for j in range(n):
            for i in range(m):
                val = A[i, j]
                if val != 0:
                    res[j] += val * v[i]
        return res
        
    def precondition(v):
        return [v[j] * inv_diag[j] for j in range(n)]
        
    def dot(u, v):
        return sum(ui * vi for ui, vi in zip(u, v))
        
    # 2. Initialize
    x = [0.0] * n
    r = list(b)
    p = rmatvec(r)
    z = precondition(p)
    r_norm_sq = dot(r, r)
    
    for k in range(max_iter):
        if r_norm_sq < tol * tol:
            break
            
        q = matvec(z)
        q_norm_sq = dot(q, q)
        if q_norm_sq == 0:
            break
            
        alpha = r_norm_sq / q_norm_sq
        x = [x[j] + alpha * p[j] for j in range(n)]
        r = [r[i] - alpha * q[i] for i in range(m)]
        
        r_norm_sq = dot(r, r)
        if r_norm_sq < tol * tol:
            break
            
        s = rmatvec(r)
        z = precondition(s)
        
        s_norm_sq = dot(s, s)
        p_norm_sq = dot(p, p)
        if p_norm_sq == 0:
            break
            
        beta = s_norm_sq / p_norm_sq
        p = [z[j] + beta * p[j] for j in range(n)]
        
    return x
```

## Subtopics

### [Conjugate Gradient Solver for Compressive Volume Rendering](4270-conjugate-gradient-solver-for-compressive-volume-rendering.md)
This method recovers missing pixels in a rendered volume image by solving a regularized least-squares optimization problem using the Conjugate Gradient algorithm. It allows reconstruction from a subset of pixels, reducing total rendering time compared to full volume rendering. It differs from its parent [CGLS Solver (Conjugate Gradient Least Squares)](3285-cgls-solver-conjugate-gradient-least-squares.md) by explicitly defining the regularization term $H$ via B-spline convolution and the sampling matrix $S$ for pixel dropping, whereas the parent focuses on the general numerical stability of the least-squares formulation.

### [Symmetric Least Squares Solver](4723-symmetric-least-squares-solver.md)
The Symmetric Least Squares Solver solves the linear system $Ax = b$ for a symmetric matrix $A$ using an SVD-based pseudoinverse. It returns the solution vector $x$ and the squared residual error $\|Ax - b\|^2$.

### [Adaptive Grid Optical Tomography](13834-adaptive-grid-optical-tomography.md)
Adaptive Grid Optical Tomography is a volumetric reconstruction method that represents the 3D density field using an adaptive octree grid of piecewise constant basis functions, allowing for higher effective resolution and better memory efficiency than uniform grids by using fewer basis functions in uniform regions. It solves the problem of reconstructing dynamic, semi-transparent phenomena (such as smoke and flames) from multi-view video sequences by iteratively refining the grid resolution only where the reconstruction error is high, combined with a visual hull constraint to restrict the solution space. Unlike uniform grid approaches, which quickly exhaust memory limits for high-resolution multi-camera setups, this method uses 20-25% of the memory while achieving comparable accuracy.

### [Matrix-Free PCG Solver](16777-matrix-free-pcg-solver.md)
The Matrix-Free PCG Solver is a method for solving the global normal system $Hx=g$ arising in closed-form radiance-field optimization. It evaluates the matrix-vector product $Hu$ directly from rasterization records without constructing the global observation or normal matrices $H$. Unlike factorization-based solvers that explicitly assemble and decompose the normal matrix, this variant maintains smaller GPU memory by never materializing $A$ and $H$.

### [CGLS with Non-Negativity Projection](18343-cgls-with-non-negativity-projection.md)
This method solves the linear least squares problem $S a = p$ for the coefficient vector $a$ by applying the Conjugate Gradient Least Squares (CGLS) algorithm. It is specifically designed for tomographic reconstruction where the physical quantity (density) must be non-negative. Unlike the standard [CGLS Solver (Conjugate Gradient Least Squares)](3285-cgls-solver-conjugate-gradient-least-squares.md) which operates in the full space, this variant projects the solution onto the non-negative subspace at every iteration to enforce physical validity, using the number of iterations as an implicit regularization parameter.

### Cholesky Solver
Solve $Hc = \eta$ by performing Cholesky decomposition of $H$, followed by forward and backward substitution [S2].

### Scalar Field Expansion Solver
Addresses problems when solving outer vertices of very sparse parent voxels that lack enough neighboring child voxels to create a linear system of equations [S3, unofficial]. Solve sparse cases using the scalar field expansion method described in Appendix B of the source [S3, unofficial]. A pitfall is that Singular Value Decomposition (SVD) often results in incorrect values for these sparse cases, with resulting values being both positive (outside bounds) and negative (inside the model) [S3, unofficial].

## Operating characteristics
- **Time Complexity:** CGLS is generally slower than computing $A^TA$ and $A^Tb$ explicitly for moderately sized problems [S1, unofficial]. The cost per iteration is dominated by sparse matrix-vector multiplications with $A$ and $A^T$ [G].
- **Memory Complexity:** Matrix-free or sparse storage is used, avoiding the explicit formation of the dense $n \times n$ normal matrix $A^TA$ [S1, unofficial].
- **Stability:** Provides numerically more stable results for very large or almost rank-deficient problems compared to solving the normal equations directly [S1, unofficial].
- **Strengths:** Handles ill-conditioned systems better than normal equation solvers [S1, unofficial].
- **Limitations:** Slower convergence or higher per-iteration cost compared to direct solvers for well-conditioned, small-to-medium systems [S1, unofficial].

## Background
The CGLS solver is based on the Conjugate Gradient Least Squares method described by Paige and Saunders [PS82] (cited as [S1, unofficial]). It is used in the context of transfer function optimization for comparative volume rendering to avoid the ill-conditioning of normal equations [S1, unofficial].

## Sources
[S1] Transfer Function Optimization for Comparative Volume Rendering, https://doi.org/10.48550/arxiv.2306.05885, fetched 2026-10-26 (unofficial)
[S2] Moment Bounds are Differentiable: Efficiently Approximating Measures in Inverse Rendering, https://doi.org/10.1145/3730899, fetched 2026-10-27
[S3] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
