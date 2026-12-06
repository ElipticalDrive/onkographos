# Low Rank NeRF Approximation with ADMM

Also called: TT Decompression via ADMM, Tensor Train NeRF Compression

## Overview
This method reduces the model size of a trained Neural Radiance Field (NeRF) by decomposing its fully connected layer weights into a Tensor Train (TT) format using the Alternating Direction Method of Multipliers (ADMM) [S1, unofficial]. It solves the rank-constrained optimization problem to minimize approximation error while enforcing low-rank structure, addressing the issue that straightforward decomposition causes significant quality degradation [S1, unofficial]. It differs from sibling methods like [CCNeRF](15008-ccnerf.md) by explicitly using ADMM to iteratively enforce the TT rank constraint during the weight update process rather than relying solely on post-hoc compression or differentiable rank approximation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF model with fully connected layer weights $\mathbf{W}_i \in \mathbb{R}^{n_1 \times n_2}$ for each layer $i$, where $n_1$ is the input channel count and $n_2$ is the output channel count [S1, unofficial]. The target rank $r$ is specified [S1, unofficial].
*   **Output:** Low-rank Tensor Train cores $\mathbf{Q}_{1i} \in \mathbb{R}^{n_1 \times r}$ and $\mathbf{Q}_{2i} \in \mathbb{R}^{r \times n_2}$ for each layer $i$, such that $\mathbf{W}_i \approx \mathbf{Q}_{1i} \mathbf{Q}_{2i}$ [S1, unofficial]. Bias parameters $\mathbf{b}_i$ remain unchanged [S1, unofficial].

**Data Structures:**
*   $\mathbf{W}_i$: Full-rank weight matrix of shape $(n_1, n_2)$ [S1, unofficial].
*   $\mathbf{Z}_i$: Auxiliary variable matrix of shape $(n_1, n_2)$, used to enforce the rank constraint [S1, unofficial].
*   $\mathbf{U}_i$: Dual multiplier matrix of shape $(n_1, n_2)$ [S1, unofficial].
*   $\mathbf{Q}_{1i}$: First TT core, shape $(n_1, r)$ [S1, unofficial].
*   $\mathbf{Q}_{2i}$: Second TT core, shape $(r, n_2)$ [S1, unofficial].
*   $\rho$: Scalar penalty parameter [S1, unofficial].

**Formulas:**
The optimization minimizes the reconstruction loss $l(\mathbf{W}_i) = ||\mathbf{c}' - \mathbf{c}_{gt}||_2^2$ subject to the constraint that $\mathbf{W}_i$ has rank at most $r$ [S1, unofficial]. This is formulated as an augmented Lagrangian problem [S1, unofficial]:

$$
\mathcal{L}(\mathbf{W}_i, \mathbf{Z}_i, \mathbf{U}_i) = l(\mathbf{W}_i) + g(\mathbf{Z}_i) + \frac{\rho}{2}||\mathbf{W}_i - \mathbf{Z}_i + \mathbf{U}_i||_F^2 + \frac{\rho}{2}||\mathbf{U}_i||_F^2
$$

where $\mathbf{Z}_i$ is constrained to be in the TT format of rank $r$ [S1, unofficial]. The term $g(\mathbf{Z}_i)$ is an indicator function for the low-rank constraint, handled by the projection operator [S1, unofficial].

**Parameters:**
*   $r$: Target rank controlling compression ratio. Typical experimental values are 40, 50, 70, and 90 [S1, unofficial].
*   $\rho$: Positive penalty parameter. Value not given in the sources [S1, unofficial].

**Algorithm Steps:**
For each layer $i$ with weight $\mathbf{W}_i$:

1.  **Initialize:** Set $\mathbf{Z}_i^0 = \mathbf{W}_i^0$, $\mathbf{U}_i^0 = \mathbf{0}$ [G].
2.  **Iterate until convergence:**
    a.  **W-update:** Update $\mathbf{W}_i$ by minimizing the Lagrangian with respect to $\mathbf{W}_i$ using gradient descent [S1, unofficial]:
        $$
        \mathbf{W}_i^{t+1} = \arg\min_{\mathbf{W}_i} \mathcal{L}(\mathbf{W}_i^t, \mathbf{Z}_i^t, \mathbf{U}_i^t)
        $$
        In practice, this involves computing the gradient of the reconstruction loss $l(\mathbf{W}_i)$ and the quadratic penalty term, then taking a step with a learning rate [S1, unofficial].
    b.  **Z-update:** Update $\mathbf{Z}_i$ by minimizing the Lagrangian with respect to $\mathbf{Z}_i$ [S1, unofficial]. This step enforces the rank constraint via the projection operator $\Pi_r$ [S1, unofficial]:
        $$
        \mathbf{Z}_i^{t+1} = \Pi_r(\mathbf{W}_i^{t+1} + \mathbf{U}_i^t)
        $$
        Here, $\Pi_r(\cdot)$ is the operation that decomposes a matrix into the Tensor Train format truncated to rank $r$ [S1, unofficial]. The specific algorithm for $\Pi_r$ is referenced to external literature [36] and not detailed in the source [S1, unofficial].
    c.  **U-update:** Update the dual multiplier [S1, unofficial]:
        $$
        \mathbf{U}_i^{t+1} = \mathbf{U}_i^t + \mathbf{W}_i^{t+1} - \mathbf{Z}_i^{t+1}
        $$
3.  **Final Decomposition:** After convergence, the final weights are approximated by the TT cores $\mathbf{Q}_{1i}$ and $\mathbf{Q}_{2i}$ derived from $\mathbf{Z}_i$ [S1, unofficial]. The first dimension of $\mathbf{Q}_{1i}$ and the last dimension of $\mathbf{Q}_{2i}$ (which are size 1 in the formal TT definition) are neglected/squeezed, resulting in shapes $n_1 \times r$ and $r \times n_2$ respectively [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def low_rank_nerf_admm(W, rank_r, rho, num_iterations, learning_rate):
    """
    Compress NeRF layer weights using ADMM.
    
    Args:
        W: Initial weight matrix of shape (n1, n2).
        rank_r: Target rank r.
        rho: Penalty parameter.
        num_iterations: Number of ADMM iterations.
        learning_rate: Step size for W-update gradient descent.
        
    Returns:
        Q1: First TT core of shape (n1, r).
        Q2: Second TT core of shape (r, n2).
    """
    n1, n2 = len(W), len(W[0])
    Z = [[W[i][j] for j in range(n2)] for i in range(n1)]
    U = [[0.0 for _ in range(n2)] for _ in range(n1)]
    
    for t in range(num_iterations):
        # Step 1: W-update
        # Minimize L(W, Z, U) w.r.t W using gradient descent.
        # grad_L = grad_l(W) + rho * (W - Z + U)
        grad_l = gradient_of_rendering_loss(W) # Standard backpropagation through NeRF [G]
        grad_W = [[grad_l[i][j] + rho * (W[i][j] - Z[i][j] + U[i][j]) for j in range(n2)] for i in range(n1)]
        W = [[W[i][j] - learning_rate * grad_W[i][j] for j in range(n2)] for i in range(n1)]
        
        # Step 2: Z-update
        # Z = Pi_r(W + U)
        # Pi_r projects the matrix onto the set of matrices with TT rank <= r.
        Z = project_to_tt_rank(W, U, rank_r) # External TT truncation algorithm [S1, unofficial]
        
        # Step 3: U-update
        U = [[U[i][j] + W[i][j] - Z[i][j] for j in range(n2)] for i in range(n1)]
        
    # Final Decomposition
    Q1, Q2 = factorize_low_rank_matrix(Z, rank_r)
    return Q1, Q2

def project_to_tt_rank(A, U, r):
    """
    Standard TT projection via truncated SVD [G].
    Returns the rank-r approximation of (A + U).
    """
    M = [[A[i][j] + U[i][j] for j in range(len(A[0]))] for i in range(len(A))]
    U_mat, S_vec, Vt_mat = svd(M) # Standard singular value decomposition [G]
    Q1 = [[U_mat[i][k] * (S_vec[k] ** 0.5) for k in range(r)] for i in range(len(U_mat))]
    Q2 = [[(S_vec[k] ** 0.5) * Vt_mat[k][j] for j in range(len(Vt_mat[0]))] for k in range(r)]
    return [[sum(Q1[i][k] * Q2[k][j] for k in range(r)) for j in range(len(Q2[0]))] for i in range(len(Q1))]

def factorize_low_rank_matrix(Z, r):
    """
    Factorize matrix Z into Q1 (n1 x r) and Q2 (r x n2) via truncated SVD [G].
    """
    U_mat, S_vec, Vt_mat = svd(Z)
    Q1 = [[U_mat[i][k] * (S_vec[k] ** 0.5) for k in range(r)] for i in range(len(U_mat))]
    Q2 = [[(S_vec[k] ** 0.5) * Vt_mat[k][j] for j in range(len(Vt_mat[0]))] for k in range(r)]
    return Q1, Q2
```

**Edge Cases and Pitfalls:**
*   **Bias Parameters:** Bias vectors $\mathbf{b}_i$ are rank 1 and are not included in the ADMM optimization; they remain unchanged [S1, unofficial].
*   **Projection Complexity:** The exact implementation of $\Pi_r$ (TT decomposition/truncation) is not provided in the source and requires external reference [36] [S1, unofficial].
*   **Precision:** The method relies on the accuracy of the gradient computation for the rendering loss [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of ADMM iterations and the cost of gradient computation per iteration [S1, unofficial]. Each iteration requires a forward/backward pass through the NeRF to compute the loss gradient, plus the projection step [S1, unofficial].
*   **Memory Complexity:** Reduces the storage of weights from $O(n_1 n_2)$ to $O(r(n_1 + n_2))$ per layer [S1, unofficial].
*   **Performance:** The method aims to reduce model size for efficient transmission of light fields [S1, unofficial]. The compression ratio is controlled by $r$ [S1, unofficial].
*   **Strengths:** Guarantees low-rank property without severe performance degradation compared to straightforward decomposition [S1, unofficial].
*   **Limitations:** Requires iterative optimization after initial training [S1, unofficial]. The exact TT projection algorithm is external [S1, unofficial].

## Background
The method is proposed in the context of light field compression, where the large model size of NeRF makes it less efficient to transmit than compressed light field views [S1, unofficial]. It builds on the idea of treating camera pose parameters as trainable variables for structured light fields [S1, unofficial]. The use of ADMM for tensor rank optimization is referenced from prior work [36] [S1, unofficial].

## Sources
[S1] Distilled Low Rank Neural Radiance Field with Quantization for Light Field Compression, https://core.ac.uk/works/391353499, fetched 2026-10-30 (unofficial)
