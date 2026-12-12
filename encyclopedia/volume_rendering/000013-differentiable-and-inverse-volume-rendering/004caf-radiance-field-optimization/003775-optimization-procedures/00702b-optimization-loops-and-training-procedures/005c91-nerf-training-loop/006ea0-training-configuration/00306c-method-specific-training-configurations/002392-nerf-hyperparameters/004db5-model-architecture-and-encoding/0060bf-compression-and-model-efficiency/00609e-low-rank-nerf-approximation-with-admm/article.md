# Low Rank NeRF Approximation with ADMM

Also called: TT Decompression via ADMM, Tensor Train NeRF Compression

## Overview
This method reduces the model size of a trained Neural Radiance Field (NeRF) by decomposing its fully connected layer weight matrices into Tensor Train (TT) format [S1, unofficial]. It solves the resulting rank-constrained optimization problem using the Alternating Direction Method of Multipliers (ADMM) to minimize reconstruction error while enforcing low-rank structure [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Pre-trained NeRF weight matrices $\mathbf{W}_i \in \mathbb{R}^{n_1 \times n_2}$ for each fully connected layer $i$, and ground-truth pixel values $\mathbf{c}_{gt}$ for a set of training views [S1, unofficial].
*   **Output:** Low-rank TT cores $\mathbf{Q}_{1i}$ and $\mathbf{Q}_{2i}$ for each layer, replacing the original weights [S1, unofficial].

**Data Structures:**
*   **Weight Matrix:** $\mathbf{W}_i$ of size $n_1 \times n_2$ [S1, unofficial].
*   **TT Cores:** $\mathbf{Q}_{1i} \in \mathbb{R}^{n_1 \times r}$ and $\mathbf{Q}_{2i} \in \mathbb{R}^{r \times n_2}$, where $r$ is the target rank [S1, unofficial]. Note: The original formulation defines $\mathbf{Q}_{1i} \in \mathbb{R}^{1 \times n_1 \times r}$ and $\mathbf{Q}_{2i} \in \mathbb{R}^{r \times n_2 \times 1}$, but the first dimension of $\mathbf{Q}_{1i}$ and last dimension of $\mathbf{Q}_{2i}$ are neglected/squeezed for implementation [S1, unofficial].
*   **Dual Variable:** $\mathbf{U}_i \in \mathbb{R}^{n_1 \times n_2}$ [S1, unofficial].
*   **Auxiliary Variable:** $\mathbf{Z}_i \in \mathbb{R}^{n_1 \times n_2}$ [S1, unofficial].

**Parameters:**
*   **Target Rank ($r$):** Controls compression ratio. Typical values in experiments: 40, 50, 70, 90 [S1, unofficial].
*   **Penalty Parameter ($\rho$):** Positive scalar for the augmented Lagrangian [S1, unofficial].
*   **Bias ($\mathbf{b}_i$):** Remains unchanged (rank 1) and is not optimized [S1, unofficial].

**Algorithm Steps:**
The optimization minimizes the augmented Lagrangian $\mathcal{L}$:
$$
\mathcal{L}(\mathbf{W}_i, \mathbf{Z}_i, \mathbf{U}_i) = l(\mathbf{W}_i) + g(\mathbf{Z}_i) + \frac{\rho}{2}||\mathbf{W}_i - \mathbf{Z}_i + \mathbf{U}_i||_F^2 + \frac{\rho}{2}||\mathbf{U}_i||_F^2
$$
where $l(\mathbf{W}_i) = ||\mathbf{c}' - \mathbf{c}_{gt}||_2^2$ is the reconstruction error, and $g(\mathbf{Z}_i)$ enforces the TT structure constraint [S1, unofficial].

1.  **Initialization:** Initialize $\mathbf{W}_i^{(0)}$ with the pre-trained weights. Initialize $\mathbf{Z}_i^{(0)} = \mathbf{W}_i^{(0)}$ and $\mathbf{U}_i^{(0)} = \mathbf{0}$ [G]. Set iteration counter $t=0$.
2.  **W-Update:** Update $\mathbf{W}_i$ by minimizing the Lagrangian with respect to $\mathbf{W}_i$ using gradient descent: $\mathbf{W}_i^{(t+1)} = \arg\min_{\mathbf{W}_i} \mathcal{L}(\mathbf{W}_i, \mathbf{Z}_i^{(t)}, \mathbf{U}_i^{(t)})$ [S1, unofficial].
3.  **Z-Update:** Update $\mathbf{Z}_i$ by projecting the current weight estimate onto the low-rank TT manifold: $\mathbf{Z}_i^{(t+1)} = \Pi_r(\mathbf{W}_i^{(t+1)} + \mathbf{U}_i^{(t)})$ [S1, unofficial]. Here, $\Pi_r(\cdot)$ denotes the operation that decomposes the matrix into the TT format truncated to the desired rank $r$ [S1, unofficial].
4.  **U-Update:** Update the dual multiplier: $\mathbf{U}_i^{(t+1)} = \mathbf{U}_i^{(t)} + \mathbf{W}_i^{(t+1)} - \mathbf{Z}_i^{(t+1)}$ [S1, unofficial].
5.  **Iteration:** Increment $t$. Repeat steps 2-4 until convergence or a maximum number of iterations is reached [G].
6.  **Final Decomposition:** After convergence, the final weights are approximated by the TT cores: $\mathbf{W}_i \approx \mathbf{Q}_{1i} \cdot \mathbf{Q}_{2i}$, where $\mathbf{Q}_{1i}$ and $\mathbf{Q}_{2i}$ are derived from $\mathbf{Z}_i^{(final)}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def low_rank_nerf_admm(weights, gt_images, target_rank, rho, max_iters, lr):
    # weights: dict mapping layer index to matrix W_i of shape (n1, n2)
    # gt_images: list of ground truth pixel vectors c_gt
    # target_rank: integer r
    # rho: float penalty parameter
    # max_iters: integer
    # lr: float learning rate
    
    # Initialize auxiliary and dual variables as matrices of same shape as W
    Z = {k: W.copy() for k, W in weights.items()}
    U = {k: np.zeros_like(W) for k, W in weights.items()}
    
    for t in range(max_iters):
        # W-update: gradient descent on augmented Lagrangian
        # Loss l(W) = ||c'(W) - c_gt||^2
        # Gradient of ||W - Z + U||^2 w.r.t W is 2*(W - Z + U)
        loss_grads = compute_rendering_gradients(weights, gt_images)
        for k in weights:
            lagrangian_grad = loss_grads[k] + rho * (weights[k] - Z[k] + U[k])
            weights[k] = weights[k] - lr * lagrangian_grad
        
        # Z-update: project (W + U) to low-rank TT manifold
        for k in weights:
            temp = weights[k] + U[k]
            # Truncated SVD to enforce rank r
            U_svd, S_svd, Vt_svd = np.linalg.svd(temp, full_matrices=False)
            # Reconstruct matrix with top r singular values
            Z[k] = U_svd[:, :target_rank] @ np.diag(S_svd[:target_rank]) @ Vt_svd[:target_rank, :]
        
        # U-update: dual multiplier update
        for k in weights:
            U[k] = U[k] + weights[k] - Z[k]
            
    # Final decomposition: extract TT cores from converged Z
    compressed_cores = {}
    for k in weights:
        U_svd, S_svd, Vt_svd = np.linalg.svd(Z[k], full_matrices=False)
        Q1 = U_svd[:, :target_rank] * np.sqrt(S_svd[:target_rank])
        Q2 = np.sqrt(S_svd[:target_rank])[:, np.newaxis] @ Vt_svd[:target_rank, :]
        compressed_cores[k] = (Q1, Q2)
    return compressed_cores

def compute_rendering_gradients(weights, gt_images):
    # Standard backpropagation through the NeRF rendering pipeline
    # Returns gradient of l(W) = ||c'(W) - c_gt||^2 w.r.t each weight matrix
    return {k: autograd.compute_gradient(weights[k], gt_images) for k in weights}
```

**Edge Cases and Pitfalls:**
*   **Bias Parameters:** Bias vectors $\mathbf{b}_i$ are rank 1 and are not included in the low-rank optimization; they remain unchanged [S1, unofficial].
*   **Approximation Error:** Straightforward decomposition without ADMM causes large approximation errors; ADMM mitigates this by jointly optimizing weights and rank constraints [S1, unofficial].
*   **Camera Pose:** If camera poses are not fixed, they may be treated as trainable variables alongside weights during initialization, but this is separate from the ADMM compression step [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of ADMM iterations and the cost of gradient descent per iteration [S1, unofficial].
*   **Memory Complexity:** Reduces storage from $O(n_1 n_2)$ to $O(r(n_1 + n_2))$ per layer [G].
*   **Strengths:** Effective compression of MLP weights while maintaining reconstruction quality better than naive low-rank approximation [S1, unofficial].
*   **Limitations:** Requires iterative optimization after initial training. Performance degrades if rank $r$ is too low [S1, unofficial].
*   **When to use:** When model size is a bottleneck for transmission or storage, and some additional training time is acceptable [S1, unofficial].
*   **When not to use:** When real-time inference is critical and the overhead of TT multiplication is too high, or if the scene requires very high-frequency details that low-rank approximation cannot capture [G].

## Background
Originated in the context of light field compression, where transmitting compressed NeRF models is more efficient than transmitting compressed views [S1, unofficial]. The method leverages Tensor Train decomposition [35] and ADMM [36] to solve the rank-constrained optimization problem, addressing the large model size of initial NeRF implementations [S1, unofficial].

## Sources
[S1] Distilled Low Rank Neural Radiance Field with Quantization for Light Field Compression, https://core.ac.uk/works/391353499, fetched 2026-10-30 (unofficial)
