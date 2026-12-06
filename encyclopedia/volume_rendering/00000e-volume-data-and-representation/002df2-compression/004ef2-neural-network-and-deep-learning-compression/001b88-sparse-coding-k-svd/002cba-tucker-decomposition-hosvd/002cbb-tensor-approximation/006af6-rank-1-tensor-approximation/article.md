# Rank-1 Tensor Approximation
Also called: CP Rank-1, Outer Product Approximation, Rank-1 Tensor Decomposition
## Overview
Rank-1 Tensor Approximation represents a volume dataset modeled as an $N$-th order tensor $\mathbf{A} \in \mathbb{R}^{I_1 \times \dots \times I_N}$ as a single outer product of basis vectors scaled by a scalar [S1, book]. It serves as the fundamental building block for higher-rank approximations and provides the simplest form of tensor factorization [S1, book]. It is distinguished from its siblings by its minimal structural complexity: unlike Tucker Decomposition which uses a core tensor, or Tensor-Train which uses a chain of cores, Rank-1 approximation uses no core tensor, relying solely on the alignment of mode vectors [G].
## How it works
**Inputs and Outputs:**
- Input: An $N$-th order real tensor $\mathbf{A} \in \mathbb{R}^{I_1 \times I_2 \times \dots \times I_N}$ representing the volume data [S1, book].
- Output: A rank-1 approximation tensor $\tilde{\mathbf{A}}$ defined by a scalar $\lambda$ and $N$ basis vectors $\mathbf{u}^{(k)}$ [S1, book].

**Data Structures:**
- $\lambda \in \mathbb{R}$: A single scalar value [S1, book].
- $\mathbf{u}^{(k)} \in \mathbb{R}^{I_k}$: A vector of length $I_k$ for each mode $k=1 \dots N$ [S1, book].
- Total storage: $1 + \sum_{k=1}^N I_k$ values, compared to $\prod_{k=1}^N I_k$ for the original tensor [G].

**Parameters:**
- `num_iterations`: Number of ALS update cycles (typical values not given in the sources) [G].

**Method:**
The rank-1 approximation $\tilde{\mathbf{A}}$ is constructed via the outer product of the basis vectors, scaled by $\lambda$ [S1, book]:

$$
\tilde{\mathbf{A}} = \lambda \cdot \mathbf{u}^{(1)} \otimes \mathbf{u}^{(2)} \otimes \dots \otimes \mathbf{u}^{(N)}
$$

Where $\otimes$ denotes the tensor product (outer product) [S1, book]. The element at index $(i_1, i_2, \dots, i_N)$ is:

$$
\tilde{A}_{i_1, i_2, \dots, i_N} = \lambda \cdot u^{(1)}_{i_1} \cdot u^{(2)}_{i_2} \cdot \dots \cdot u^{(N)}_{i_N}
$$

**Computation Steps:**
1. **Initialization:** Define the target rank-1 structure by initializing the $N$ basis vectors $\mathbf{u}^{(k)}$ [G].
2. **Optimization:** Determine $\lambda$ and $\mathbf{u}^{(k)}$ to minimize the reconstruction error $\|\mathbf{A} - \tilde{\mathbf{A}}\|_F^2$ [G]. This is typically solved iteratively by alternating updates of each vector while holding others fixed [G].
   - For a fixed set of vectors $\mathbf{u}^{(j)}$ ($j \neq k$), the optimal $\mathbf{u}^{(k)}$ is proportional to the matricization of $\mathbf{A}$ along mode $k$, multiplied by the product of the other vectors [G].
   - The scalar $\lambda$ is computed as the inner product of $\mathbf{A}$ with the normalized rank-1 tensor [G].
3. **Construction:** Compute the outer product of the optimized vectors and scale by $\lambda$ [S1, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def rank_1_approximation(tensor_A, num_iterations=10):
    """
    Computes a rank-1 approximation of tensor A using Alternating Least Squares.
    tensor_A: N-dimensional numpy array of shape (I_1, ..., I_N).
    Returns: lambda_val, list of vectors [u_1, ..., u_N]
    """
    N = tensor_A.ndim
    shapes = tensor_A.shape
    
    # Initialize vectors randomly
    vectors = [np.random.rand(shapes[k]) for k in range(N)]
    
    for _ in range(num_iterations):
        for k in range(N):
            # Compute product of all vectors except u_k
            prod = np.ones(1)
            for j in range(N):
                if j == k: continue
                prod = np.kron(prod, vectors[j])
                
            # Matricize tensor_A along mode k
            axes = [k] + [j for j in range(N) if j != k]
            A_k = np.transpose(tensor_A, axes).reshape(shapes[k], -1)
            
            # Update u_k: A_k @ product_vec
            u_k = A_k @ prod
            norm = np.linalg.norm(u_k)
            if norm > 0:
                u_k = u_k / norm
            vectors[k] = u_k
            
    # Compute lambda as the inner product <A, u_1 x ... x u_N>
    rank_1_tensor = vectors[0]
    for k in range(1, N):
        rank_1_tensor = np.kron(rank_1_tensor, vectors[k])
    lambda_val = float(np.sum(tensor_A * rank_1_tensor))
    
    return lambda_val, vectors
```

**Edge Cases:**
- **Scaling Ambiguity:** The decomposition is not unique with respect to scaling; $\lambda \mathbf{u}^{(1)} \otimes \mathbf{u}^{(2)}$ is identical to $(\lambda c) (c^{-1}\mathbf{u}^{(1)}) \otimes \mathbf{u}^{(2)}$ [G]. Normalization (e.g., $\|\mathbf{u}^{(k)}\|=1$) is required for stable implementation [G].
- **Zero Tensor:** If $\mathbf{A}$ is zero, all vectors and $\lambda$ are zero [G].
- **Degenerate Input:** If the tensor has rank 0, approximation is trivial; if rank 1, error is zero [G].
## Subtopics

### Linear Combination of Rank-1 Approximations
Also known as: CP Decomposition, CANDECOMP/PARAFAC.
This variant extends the rank-1 approximation by summing $R$ rank-1 terms: $\tilde{\mathbf{A}} = \sum_{r=1}^R \lambda_r \cdot \mathbf{u}^{(1)}_r \otimes \mathbf{u}^{(2)}_r \otimes \dots \otimes \mathbf{u}^{(N)}_r$ [S1, book]. It is chosen when a single rank-1 tensor cannot capture the volume's complexity [G]. It differs from Tucker Decomposition by using a diagonal core tensor (implicit in the sum) rather than a dense core, often leading to better interpretability and lower storage for sparse structures [G].

### Multi-Light Tensor Factorization
This variant represents a 5D multi-light appearance tensor $\mathcal{G}_a^{\text{5D}}$ via factorization: $\mathcal{G}_a^{\text{5D}} = \sum_k \sum_{m \in XYZ} \mathbf{v}_{a,k}^m \circ \mathbf{M}_{a,k}^{\tilde{m}} \circ \mathbf{e}_k^m \circ \mathbf{b}_k^m$ [S2]. It decodes view-dependent color using neural features per light index $l$, while decoding other shading properties (normals, material properties) using mean features along the lighting dimension [S2]. The mean feature $\bar{a}_{\mathbf{x}} = \frac{\sum_l a_{\mathbf{x},l}}{P}$ and per-light feature $a_{\mathbf{x},l} = \mathcal{G}_a^{\text{5D}}(\mathbf{x}, l)$ are computed, then decoded as $c_{\mathbf{x}}, \mathbf{n}_{\mathbf{x}}, \boldsymbol{\beta}_{\mathbf{x}} = \mathcal{D}_c(a_{\mathbf{x},l}), \mathcal{D}_{\mathbf{n}}(\bar{a}_{\mathbf{x}}), \mathcal{D}_{\boldsymbol{\beta}}(\bar{a}_{\mathbf{x}})$ [S2]. Parameter $P$ is the number of lighting conditions, used as the divisor for computing the mean feature [S2].

## Operating characteristics
**Time Complexity:**
- Iterative optimization converges in a small number of steps for well-conditioned data, but convergence is not guaranteed to be global [G].
**Memory Complexity:**
- Storage is $O(\sum I_k)$, a significant reduction from $O(\prod I_k)$ for the full tensor [G].
**Strengths:**
- Maximum compression ratio for a single term [G].
- Simple structure [G].
**Limitations:**
- Poor approximation quality for complex, multi-component volume data (high rank) [G].
- Sensitive to initialization [G].
**When to use:**
- When the volume data is dominated by a single coherent structure or trend [G].
- As a preliminary step or component in higher-rank decompositions [G].
**When not to use:**
- For general volume compression where high fidelity is required; use CP (Rank-R) or Tucker instead [G].
## Background
The rank-1 approximation is identified as the parallel factor analysis (PARAFAC) or canonical decomposition (CANDECOMP) [S1, book]. It serves as the atomic unit for constructing higher-rank approximations in tensor-based volume compression pipelines [S1, book].
## Sources
[S1] Multiscale Tensor Approximation for Volume Data, https://www.ifi.uzh.ch/dam/jcr:00000000-5bd6-887a-ffff-ffffb737772b/TA_Volumes.pdf, fetched 2026-10-29 (book)
[S2] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
