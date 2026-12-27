# Low-Rank Constrained NeRF (LR-NeRF)
Also called: LR-NeRF via ADMM, Low-Rank Constrained NeRF (LR-NeRF) via ADMM
## Overview
LR-NeRF is a weight regularization technique applied to Neural Radiance Fields to enforce low-rank structure on the network parameters, facilitating subsequent compression steps such as Tensor Train decomposition and quantization [S1, unofficial]. It differs from standard NeRF optimization by introducing a specific low-rank constraint on the MLP weights during a finetuning phase, rather than relying solely on standard gradient descent [S1, unofficial].
## How it works
LR-NeRF operates as a post-training or mid-training optimization step that modifies the learned weights of a NeRF MLP to satisfy a low-rank property [S1, unofficial]. This prepares the network for efficient representation via Tensor Train (TT) decomposition [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF MLP with weight tensors $W_i$ and bias vectors $b_i$ for each layer $i$ [S1, unofficial].
*   **Output:** Finetuned weights $W^r_i$ and biases $b_i$ that exhibit a low-rank structure with a target rank $r$ [S1, unofficial].

**Data Structures:**
*   The optimization operates directly on the weight tensors $W_i$ and bias vectors $b_i$ [S1, unofficial]. No specific bit-packing or alternative storage format is applied during the LR-NeRF step itself; the low-rank property is enforced as a mathematical constraint on the tensor structure [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Start with the weights $W_i$ and biases $b_i$ from a standard NeRF training run [S1, unofficial].
2.  **ADMM Optimization:** Apply the Alternating Direction Method of Multipliers (ADMM) to optimize the weights under a low-rank constraint [S1, unofficial].
3.  **Result:** The resulting weights $W^r_i$ become low-rank with the target rank $r$ [S1, unofficial]. This step bonds the low-rank optimization with subsequent quantization, guaranteeing the low-rank property while allowing weight quantification without degrading compression performance [S1, unofficial].

**Formulas:**
The core mechanism involves minimizing an objective function subject to a rank constraint [S1, unofficial]. While the exact ADMM formulation details (penalty parameters, Lagrange multipliers) are not explicitly provided in the source text, the operation is described as minimizing reconstruction error subject to $\text{rank}(W_i) \le r$ [S1, unofficial].

**Parameters:**
*   $r$: The target rank for the weight tensors [S1, unofficial].
*   ADMM hyperparameters (step size, penalty parameter): Not given in the sources.

**Edge Cases and Pitfalls:**
*   The low-rank constraint must balance compression ratio and reconstruction fidelity, though exact thresholds are not specified [S1, unofficial].
*   The method requires an additional optimization step after initial training, increasing pipeline complexity [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def lr_nerf_finetune(nerf_weights, target_rank, max_iter=100, tol=1e-4, rho=1.0):
    """Finetunes NeRF weights under a low-rank constraint using ADMM."""
    W = [layer.copy() for layer in nerf_weights]
    Z = [layer.copy() for layer in W]
    Y = [layer.copy() for layer in W]
    for it in range(max_iter):
        # Update primal variable W by minimizing augmented Lagrangian
        # Exact gradient computation depends on the NeRF loss function [G]
        for i in range(len(W)):
            W[i] = W[i] - (rho / (1.0 + rho)) * (Z[i] - Y[i])
        # Update auxiliary variable Z via low-rank projection (SVD truncation)
        for i in range(len(Z)):
            U, S, Vt = np.linalg.svd(Z[i], full_matrices=False)
            S_trunc = S.copy()
            S_trunc[target_rank:] = 0.0
            Z[i] = U @ np.diag(S_trunc) @ Vt
        # Update dual variable
        for i in range(len(Y)):
            Y[i] = Y[i] + rho * (W[i] - Z[i])
        # Check convergence
        if max(np.linalg.norm(W[i] - Z[i], 'fro') for i in range(len(W))) < tol:
            break
    return Z
```
## Subtopics

### [QDLR-NeRF](18137-qdlr-nerf.md)
QDLR-NeRF is a light field compression method that learns a Neural Radiance Field (NeRF) from input views, optimizes its MLP weights under a low-rank constraint using the Alternating Direction Method of Multipliers (ADMM), decomposes the weights into Tensor Train (TT) components to create a distilled network (DLR-NeRF), and quantizes the distilled weights to produce a compact representation (QDLR-NeRF). It differs from standard NeRF by using a single MLP and trainable camera parameters to halve the parameter count, and from its parent LR-NeRF by adding network distillation and global codebook quantization to further reduce model size to 3.3% of the original while maintaining reconstruction quality.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Prepares the network for highly efficient compression (Tensor Train + Quantization) by ensuring the weights are inherently low-rank [S1, unofficial].
*   **Limitations:** Requires an additional ADMM optimization step after initial training [S1, unofficial].
*   **When to use:** When the goal is to compress a NeRF model significantly via Tensor Train decomposition and quantization, as in [QDLR-NeRF](18137-qdlr-nerf.md) [S1, unofficial].
## Background
LR-NeRF was introduced in the context of light field compression, specifically as part of the pipeline for Distilled Low Rank Neural Radiance Field with Quantization [S1, unofficial]. It was developed to address the need for compact representations of light fields, leveraging the low-rank structure of neural network weights to enable efficient storage and transmission [S1, unofficial]. The method builds on the principles of differentiable volume rendering and ADMM optimization [S1, unofficial].
## Sources
[S1] Distilled Low Rank Neural Radiance Field with Quantization for Light Field Compression, https://core.ac.uk/works/391353499, fetched 2026-10-30 (unofficial)
