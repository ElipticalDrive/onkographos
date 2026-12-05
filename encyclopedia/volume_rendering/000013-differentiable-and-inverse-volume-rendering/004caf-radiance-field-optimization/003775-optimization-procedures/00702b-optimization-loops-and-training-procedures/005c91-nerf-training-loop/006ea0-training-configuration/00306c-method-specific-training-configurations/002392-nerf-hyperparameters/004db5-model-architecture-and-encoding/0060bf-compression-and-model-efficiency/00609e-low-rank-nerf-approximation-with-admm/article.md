# Low Rank NeRF Approximation with ADMM

Also called: TT Decompression via ADMM, Tensor Train NeRF Compression

## Overview
This method reduces the storage size of a trained Neural Radiance Field (NeRF) by decomposing its fully connected layer weight matrices into a Tensor Train (TT) format [S1, unofficial]. It solves the resulting rank-constrained optimization problem using the Alternating Direction Method of Multipliers (ADMM) to minimize reconstruction error while enforcing low-rank structure [S1, unofficial]. It differs from sibling methods like [CCNeRF](15008-ccnerf.md) by explicitly using ADMM to iteratively enforce the TT rank constraint during optimization, rather than relying solely on post-hoc compression or differentiable rank approximation [S1, unofficial].

## How it works
**Inputs:**
- Trained NeRF weight matrices $\mathbf{W}_i \in \mathbb{R}^{n_1 \times n_2}$ for each fully connected layer $i$ [S1, unofficial].
- Target rank $r$ [S1, unofficial].
- Penalty parameter $\rho$ [S1, unofficial].
- Rendering loss function $l(\mathbf{W}_i) = ||\mathbf{c}' - \mathbf{c}_{gt}||_2^2$, where $\mathbf{c}'$ is rendered pixel value and $\mathbf{c}_{gt}$ is ground truth [S1, unofficial].

**Outputs:**
- Low-rank TT cores $\mathbf{Q}_{1i} \in \mathbb{R}^{n_1 \times r}$ and $\mathbf{Q}_{2i} \in \mathbb{R}^{r \times n_2}$ for each layer [S1, unofficial].
- Bias vectors $\mathbf{b}_i$ remain unchanged [S1, unofficial].

**Data Structures:**
- $\mathbf{W}_i$: Original weight matrix.
- $\mathbf{Z}_i$: Auxiliary variable for ADMM, same shape as $\mathbf{W}_i$.
- $\mathbf{U}_i$: Dual multiplier (scaled Lagrange multiplier), same shape as $\mathbf{W}_i$.
- $\mathbf{Q}_{1i}, \mathbf{Q}_{2i}$: TT cores. The first dimension of $\mathbf{Q}_{1i}$ and last dimension of $\mathbf{Q}_{2i}$ are neglected/squeezed in storage, resulting in sizes $n_1 \times r$ and $r \times n_2$ respectively [S1, unofficial].

**Parameters:**
- $r$: Target rank controlling compression ratio. Typical values: 40, 50, 70, 90 [S1, unofficial].
- $\rho$: Positive penalty parameter [S1, unofficial].

**Algorithm:**
The optimization minimizes the augmented Lagrangian:
$$ \mathcal{L}(\mathbf{W}_i, \mathbf{Z}_i, \mathbf{U}_i) = l(\mathbf{W}_i) + \frac{\rho}{2}||\mathbf{W}_i - \mathbf{Z}_i + \mathbf{U}_i||_F^2 + \frac{\rho}{2}||\mathbf{U}_i||_F^2 $$
where $l(\mathbf{W}_i)$ is the reconstruction error [S1, unofficial]. The bias terms $\mathbf{b}_i$ are rank 1 and are excluded from this optimization [S1, unofficial].

1. Initialize $\mathbf{W}_i^0$ from the trained NeRF [S1, unofficial]. Initialize $\mathbf{Z}_i^0 = \mathbf{W}_i^0$ and $\mathbf{U}_i^0 = \mathbf{0}$ [G]. Set iteration counter $t=0$.
2. While not converged:
    a. **W-update**: Update $\mathbf{W}_i$ by minimizing the Lagrangian with respect to $\mathbf{W}_i$:
       $$ \mathbf{W}_i^{t+1} = \arg\min_{\mathbf{W}_i} \mathcal{L}(\mathbf{W}_i^t, \mathbf{Z}_i^t, \mathbf{U}_i^t) $$
       This step is solved using gradient descent [S1, unofficial].
    b. **Z-update**: Update auxiliary variable $\mathbf{Z}_i$ by minimizing the Lagrangian with respect to $\mathbf{Z}_i$:
       $$ \mathbf{Z}_i^{t+1} = \arg\min_{\mathbf{Z}_i} \mathcal{L}(\mathbf{W}_i^{t+1}, \mathbf{Z}_i, \mathbf{U}_i^t) $$
       This step involves projecting the matrix into the TT format with rank $r$ [S1, unofficial]. Let $\Pi_r(\cdot)$ denote the operation that decomposes a matrix into TT format and truncates to rank $r$:
       $$ \mathbf{Z}_i^{t+1} = \Pi_r(\mathbf{W}_i^{t+1} + \mathbf{U}_i^t) $$
    c. **U-update**: Update the dual multiplier:
       $$ \mathbf{U}_i^{t+1} = \mathbf{U}_i^t + \mathbf{W}_i^{t+1} - \mathbf{Z}_i^{t+1} $$
    d. Increment $t$.
3. After convergence, the final weights are approximated by the TT cores $\mathbf{Q}_{1i}$ and $\mathbf{Q}_{2i}$ derived from $\mathbf{Z}_i$ (or $\mathbf{W}_i$ if $\mathbf{W}_i \approx \mathbf{Z}_i$) [S1, unofficial]. The first dimension of $\mathbf{Q}_{1i}$ and last dimension of $\mathbf{Q}_{2i}$ are removed for storage [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def low_rank_nerf_admm(W_init, r, rho, num_iterations, render_loss_fn, lr):
    """
    W_init: Initial weight matrix W_i of shape (n1, n2)
    r: Target rank
    rho: Positive penalty parameter
    num_iterations: Number of ADMM iterations
    render_loss_fn: Function computing rendering error l(W) and its gradient grad_l(W)
    lr: Learning rate for gradient descent
    """
    n1, n2 = len(W_init), len(W_init[0])
    W = [row[:] for row in W_init]
    Z = [row[:] for row in W_init]
    U = [[0.0] * n2 for _ in range(n1)]
    
    for t in range(num_iterations):
        # Step 1: W-update
        # Minimize L(W, Z^t, U^t) w.r.t W using gradient descent
        # Gradient of L w.r.t W is: grad_l(W) + rho * (W - Z + U)
        grad_l = render_loss_fn.compute_gradient(W)
        grad_L = [[grad_l[i][j] + rho * (W[i][j] - Z[i][j] + U[i][j]) for j in range(n2)] for i in range(n1)]
        W = [[W[i][j] - lr * grad_L[i][j] for j in range(n2)] for i in range(n1)]
        
        # Step 2: Z-update
        # Z^{t+1} = Pi_r(W^{t+1} + U^t)
        # For 2D matrices, TT projection with rank r is equivalent to truncated SVD [G]
        M = [[W[i][j] + U[i][j] for j in range(n2)] for i in range(n1)]
        U_svd, S_svd, Vt_svd = svd(M)
        # Truncate to rank r
        U_r = [[U_svd[i][k] for k in range(r)] for i in range(n1)]
        S_r = S_svd[:r]
        Vt_r = [[Vt_svd[k][j] for j in range(n2)] for k in range(r)]
        # Reconstruct Z
        Z = [[sum(U_r[i][k] * S_r[k] * Vt_r[k][j] for k in range(r)) for j in range(n2)] for i in range(n1)]
        
        # Step 3: U-update
        # U^{t+1} = U^t + W^{t+1} - Z^{t+1}
        U = [[U[i][j] + W[i][j] - Z[i][j] for j in range(n2)] for i in range(n1)]
        
    # Extract TT cores from Z
    U_svd, S_svd, Vt_svd = svd(Z)
    sqrt_S = [s**0.5 for s in S_svd[:r]]
    Q1 = [[U_svd[i][k] * sqrt_S[k] for k in range(r)] for i in range(n1)]
    Q2 = [[sqrt_S[k] * Vt_svd[k][j] for j in range(n2)] for k in range(r)]
    return Q1, Q2

def svd(M):
    """Standard singular value decomposition [G]. Returns U, S, Vt."""
    # Implementation relies on standard linear algebra routines [G]
    pass
```

**Edge Cases and Pitfalls:**
- Bias parameters $\mathbf{b}_i$ are not optimized and remain rank 1 [S1, unofficial].
- The projection operator $\Pi_r$ must be implemented correctly to ensure the TT structure is maintained [S1, unofficial].
- The penalty parameter $\rho$ is a positive value that influences convergence speed and stability [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial]. Depends on the number of ADMM iterations and the cost of gradient descent and TT projection [G].
- **Memory Complexity:** Reduces storage from $O(n_1 n_2)$ to $O(r(n_1 + n_2))$ per layer [S1, unofficial].
- **Measured Performance:** Experiments used ranks 40, 50, 70, 90 [S1, unofficial].
- **Strengths:** Guarantees low-rank property without significant performance degradation [S1, unofficial].
- **Limitations:** Requires iterative optimization; convergence depends on $\rho$ and initialization [S1, unofficial].

## Background
Originated in the context of light field compression, where NeRF model size is a bottleneck for transmission [S1, unofficial]. The method applies Tensor Train decomposition [35] and ADMM [36] to solve the rank-constrained optimization problem [S1, unofficial].

## Sources
[S1] Distilled Low Rank Neural Radiance Field with Quantization for Light Field Compression, https://core.ac.uk/works/391353499, fetched 2026-10-30 (unofficial)
