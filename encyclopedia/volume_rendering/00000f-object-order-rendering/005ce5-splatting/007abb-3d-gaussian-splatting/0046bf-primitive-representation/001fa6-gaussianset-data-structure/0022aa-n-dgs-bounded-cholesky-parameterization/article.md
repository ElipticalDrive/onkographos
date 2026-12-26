# N-DGS Bounded Cholesky Parameterization

Also called: N-DGS

## Overview
N-DGS parameterizes the joint covariance of 3D Gaussians using bounded Cholesky coefficients multiplied by query diagonal scales to control spatial extent and cross-covariance [S1, unofficial]. It differs from sibling methods like [dGS Direct Regression Parameterization](2821-dgs-direct-regression-parameterization.md) by implicitly deriving the regression operator from the ambient joint Cholesky factor, rather than optimizing operational quantities directly [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Query diagonal scales $\mathbf{s}_q \in \mathbb{R}^C$, spatial Cholesky factor $\mathbf{A} \in \mathbb{R}^{p \times p}$, bounded cross-covariance coefficients $\mathbf{B}_e \in \mathbb{R}^{C \times p}$, and query Cholesky factor $\mathbf{D} \in \mathbb{R}^{C \times C}$ [S1, unofficial].
*   **Output:** Joint covariance blocks $\boldsymbol{\Sigma}_{pp} \in \mathbb{R}^{p \times p}$, $\boldsymbol{\Sigma}_{pq} \in \mathbb{R}^{p \times C}$, and $\boldsymbol{\Sigma}_{qq} \in \mathbb{R}^{C \times C}$ [S1, unofficial].

**Data Structures**
The parameterization relies on the Cholesky decomposition of the joint covariance $\boldsymbol{\Sigma} \in \mathbb{R}^{(p+C) \times (p+C)}$ [G]. The lower Cholesky factor $\mathbf{L}$ is partitioned into spatial ($p$) and query ($C$) blocks [G]:
$$
\mathbf{L} = \begin{pmatrix} \mathbf{A} & \mathbf{0} \\ \mathbf{B} & \mathbf{D} \end{pmatrix}
$$
where $\mathbf{A}$ and $\mathbf{D}$ are lower triangular, and $\mathbf{B} \in \mathbb{R}^{C \times p}$ is the cross-covariance Cholesky component [G]. N-DGS parameterizes $\mathbf{B}$ as $\mathbf{B} = \text{diag}(\mathbf{s}_q) \mathbf{B}_e$ with $|\mathbf{B}_{e,jk}| \leq 1$ for all entries [S1, unofficial].

**Numbered Steps**
1.  Scale bounded coefficients: $\mathbf{B} \leftarrow \text{diag}(\mathbf{s}_q) \mathbf{B}_e$ [S1, unofficial].
2.  Compute spatial covariance block: $\boldsymbol{\Sigma}_{pp} \leftarrow \mathbf{A}\mathbf{A}^\top$, where $(\boldsymbol{\Sigma}_{pp})_{ii} = (\mathbf{A}\mathbf{A}^\top)_{ii}$ [S1, unofficial].
3.  Compute cross-covariance block: $\boldsymbol{\Sigma}_{pq} \leftarrow \mathbf{A}\mathbf{B}^\top$ [S1, unofficial].
4.  Compute query covariance block: $\boldsymbol{\Sigma}_{qq} \leftarrow \mathbf{B}\mathbf{B}^\top + \mathbf{D}\mathbf{D}^\top$ [S1, unofficial].
5.  Assemble joint covariance $\boldsymbol{\Sigma} = \begin{pmatrix} \boldsymbol{\Sigma}_{pp} & \boldsymbol{\Sigma}_{pq} \\ \boldsymbol{\Sigma}_{pq}^\top & \boldsymbol{\Sigma}_{qq} \end{pmatrix}$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def diag(v):
    n = len(v)
    M = [[0.0]*n for _ in range(n)]
    for i in range(n): M[i][i] = v[i]
    return M

def solve(M, b):
    # Solve M @ x = b for x using Gaussian elimination with partial pivoting
    n = len(b)
    A = [row[:] for row in M]
    x = b[:]
    for i in range(n):
        pivot = i
        for j in range(i+1, n):
            if abs(A[j][i]) > abs(A[pivot][i]): pivot = j
        A[i], A[pivot] = A[pivot], A[i]
        x[i], x[pivot] = x[pivot], x[i]
        for j in range(i+1, n):
            factor = A[j][i] / A[i][i]
            for k in range(i, n): A[j][k] -= factor * A[i][k]
            x[j] -= factor * x[i]
    for i in range(n-1, -1, -1):
        x[i] /= A[i][i]
        for j in range(i):
            x[j] -= A[j][i] * x[i]
    return x

def ndgs_parameterize(A, B_e, D, s_q):
    # A: (p, p) lower triangular, B_e: (C, p) bounded, D: (C, C) lower triangular, s_q: (C,)
    B = diag(s_q) @ B_e
    Sigma_pp = A @ A.T
    Sigma_pq = A @ B.T
    Sigma_qq = B @ B.T + D @ D.T
    return Sigma_pp, Sigma_pq, Sigma_qq

def ndgs_shift(Sigma_pq, Sigma_qq, delta):
    # Sigma_pq: (p, C), Sigma_qq: (C, C), delta: (C,)
    x = solve(Sigma_qq, delta)
    return Sigma_pq @ x
```

**Formulas and Definitions**
*   $\mathbf{s}_q$: Diagonal of the query covariance $\boldsymbol{\Sigma}_{qq}$ [S1, unofficial].
*   $\mathbf{B}_e$: Bounded Cholesky coefficient matrix with entries in $[-1, 1]$ [S1, unofficial].
*   $\boldsymbol{\Sigma}_{pp}$: Spatial block of the joint covariance, where $(\boldsymbol{\Sigma}_{pp})_{ii} = (\mathbf{A}\mathbf{A}^\top)_{ii}$ [S1, unofficial].
*   $\boldsymbol{\Sigma}_{pq}$: Cross-covariance block between spatial and query dimensions [S1, unofficial].
*   $\boldsymbol{\Sigma}_{qq}$: Query covariance block [S1, unofficial].
*   Bounded norm: $\|\mathbf{B}\|_2 \leq \|\mathbf{B}\|_F \leq \sqrt{p} \|\mathbf{s}_q\|_2$ [S1, unofficial].
*   Cross-covariance row bound: $\|(\boldsymbol{\Sigma}_{pq})_{i,:}\|_2 \leq \sqrt{p} \|\mathbf{s}_q\|_2 \sqrt{(\boldsymbol{\Sigma}_{pp})_{ii}}$ [S1, unofficial].
*   Rendered shift: $\Delta \mu_{\text{N-DGS}} = \boldsymbol{\Sigma}_{pq} \boldsymbol{\Sigma}_{qq}^{-1} \delta = \mathbf{M}_{\text{N-DGS}} \delta$ [S1, unofficial].
*   Normalized cross-covariance: $\mathbf{K} = \boldsymbol{\Sigma}_{pp}^{-1/2} \boldsymbol{\Sigma}_{pq} \boldsymbol{\Sigma}_{qq}^{-1/2}$ [S1, unofficial].
*   Whitened shift: $\Delta \mu_{\text{N-DGS}} = \boldsymbol{\Sigma}_{pp}^{1/2} \mathbf{K} \mathbf{h}$ where $\mathbf{h} = \boldsymbol{\Sigma}_{qq}^{-1/2} \delta$ [S1, unofficial].
*   Basis-independent bound: $\left\| \boldsymbol{\Sigma}_{pp}^{-1/2} \Delta \mu_{\text{N-DGS}} \right\|_2 \leq \left\| \boldsymbol{\Sigma}_{qq}^{-1/2} \delta \right\|_2$ [S1, unofficial].

**Parameters**
*   $\mathbf{s}_q$: Query diagonal scales [S1, unofficial].
*   $\mathbf{B}_e$: Bounded coefficients constrained to $[-1, 1]$ [S1, unofficial].

**Edge Cases and Pitfalls**
1.  **Interpretation of Off-Diagonals:** Off-diagonal entries of $\mathbf{A}$ contribute to both $\boldsymbol{\Sigma}_{pq}$ and the spatial extent $(\boldsymbol{\Sigma}_{pp})_{ii}$; they should not be interpreted as producing cross-covariance independently of spatial scale [S1, unofficial].
2.  **Ill-Conditioned Query Covariance:** A bound on $\boldsymbol{\Sigma}_{pq}$ alone does not bound the shift $\Delta \mu$ [S1, unofficial]. The inverse query covariance $\boldsymbol{\Sigma}_{qq}^{-1}$ and the query deviation $\delta$ also enter the calculation [S1, unofficial]. A narrow or ill-conditioned query covariance can amplify the regression operator [S1, unofficial].

## Subtopics

### [dGS Direct Regression Parameterization](2821-dgs-direct-regression-parameterization.md)
dGS is a parameterization for 3D Gaussian Splatting that computes conditional opacity and position directly from explicit per-primitive parameters, avoiding the query-block inversion and covariance correction required by N-DGS. It replaces the joint covariance-derived conditioning with a Cholesky factor for opacity precision, a spatial coupling factor for position, and a coupling vector to tie them, enabling faster slicing and differentiable optimization of Gaussian positions without local minima.

### [Conditional-coordinate parameterization](2822-conditional-coordinate-parameterization.md)
Conditional-coordinate parameterization provides a non-redundant, smooth bijection between the space of joint Gaussian covariances and a set of operational quantities: conditional spatial covariance, query-space precision, and a regression operator. It solves the problem of efficiently representing and optimizing the cross-covariance between spatial and query dimensions in differentiable Gaussian splatting by avoiding the computational cost and instability of inverting the query covariance block during rendering. Unlike N-DGS, which derives the regression operator from a joint Cholesky factor, this method directly optimizes the regression operator and precision, treating the coupling as a block shear.

### N-DGS Covariance-Derived Regression
In N-DGS, the off-diagonal entries of $\mathbf{A}$ contribute to both cross-covariance and spatial extent, meaning they cannot be interpreted as producing cross-covariance independently of spatial scale [S1, unofficial]. N-DGS derives the regression operator implicitly from covariance blocks, requiring inversion of the query block to compute the conditional mean [S1, unofficial]. This contrasts with dGS, which directly parameterizes the regression operator $\mathbf{M}$, avoiding this inversion [S1, unofficial].

### dGS Exact Implicit Joint Gaussian
The dGS joint covariance $\boldsymbol{\Sigma}^*$ is defined by conditional covariance $\boldsymbol{\Sigma}_{\text{cond}}$, regression operator $\mathbf{M}$, and query precision $\boldsymbol{\Pi}$ [S1, unofficial]. Its blocks are $\Sigma_{qq}^* = \frac{1}{2\lambda_o} \mathbf{V}_{qq}^{-1}$, $\Sigma_{pq}^* = \frac{1}{2\lambda_o} \mathbf{V}_{pq} \text{diag}(\boldsymbol{\Lambda})$, and $\Sigma_{pp}^* = \boldsymbol{\Sigma}_{\text{cond}} + \frac{1}{2\lambda_0} \mathbf{V}_{pq} \text{diag}(\boldsymbol{\Lambda}) \mathbf{V}_{qq} \text{diag}(\boldsymbol{\Lambda}) \mathbf{V}_{pq}^\top$ [S1, unofficial]. The opacity exponent corresponds to the query-marginal quadratic form $-\lambda_o \delta^\top \mathbf{V}_{qq} \delta$ [S1, unofficial]. The coupling strength is controlled by $\boldsymbol{\Lambda} \in [0, 1]^C$, where $\boldsymbol{\Lambda}=0$ decouples position from query and $\boldsymbol{\Lambda}=1$ enables full coupling [S1, unofficial]. The internal factorization of $\mathbf{M}$ into $\mathbf{V}_{pq}$ and $\boldsymbol{\Lambda}$ is not claimed to be bijective [S1, unofficial]. Standard Gaussian splatting uses an unnormalized Gaussian kernel, so the normalization factor is omitted from the renderer [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity**
*   **Memory:** The parameter count matches the joint covariance parameter count $\frac{p(p+1)}{2} + pC + \frac{C(C+1)}{2}$ [S1, unofficial].
*   **Time:** Rendering requires computing the conditional mean shift $\Delta \mu = \boldsymbol{\Sigma}_{pq} \boldsymbol{\Sigma}_{qq}^{-1} \delta$, which involves inverting $\boldsymbol{\Sigma}_{qq}$ ($O(C^3)$) and matrix-vector multiplication [S1, unofficial]. N-DGS derives the regression operator implicitly from covariance blocks, requiring inversion of the query block, whereas dGS directly parameterizes the regression operator $\mathbf{M}$, avoiding this inversion [S1, unofficial].

**Measured Performance**
On two trained MCMC scenes with six views each, opacity-weighted $\|\Delta \mu\|/\bar{s}$ has median 0.29–0.30 and 99th percentile 4.8–7.0 for N-DGS [S1, unofficial].

**Strengths and Limitations**
*   **Strengths:** Provides a bounded parameterization for cross-covariance [S1, unofficial].
*   **Limitations:** The regression operator is implicit, making it harder to control directly compared to dGS [S1, unofficial]. The shift can be amplified by ill-conditioned query covariance [S1, unofficial]. The bounded Cholesky coefficients do not directly bound the shift, only the cross-covariance norm [S1, unofficial].

**When to Use**
Use N-DGS when the implicit parameterization is acceptable and the query covariance is well-conditioned [S1, unofficial].

**When Not to Use**
Avoid N-DGS if direct control over the regression operator is required or if the query covariance is likely to be ill-conditioned [S1, unofficial].

## Background
N-DGS parameterizes the joint covariance using bounded Cholesky coefficients multiplied by query diagonal scales to control spatial extent and cross-covariance [S1, unofficial].

## Sources
[S1] Direct Conditional Parameterization for N-Dimensional Splatting, https://arxiv.org/abs/2610.22778, fetched 2026-10-30 (unofficial)
