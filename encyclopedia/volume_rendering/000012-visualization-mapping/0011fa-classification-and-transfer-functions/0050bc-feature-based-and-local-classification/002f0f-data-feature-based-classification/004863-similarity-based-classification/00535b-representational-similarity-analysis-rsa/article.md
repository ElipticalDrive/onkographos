# Representational Similarity Analysis (RSA)
## Overview
Representational Similarity Analysis (RSA) evaluates the relational structure (geometry of the manifold) induced over an entire set of views, complementing pointwise similarity metrics [S1, unofficial]. It assesses whether a reconstructed latent space captures the same representational organization as a ground-truth space by correlating their pairwise similarity structures [S1, unofficial]. Unlike pointwise measures that compare individual codes, RSA compares the global geometry of the representational spaces [S1, unofficial].

## How it works
**Inputs:**
- A set of $N$ views $\{x_1, \dots, x_N\}$ [S1, unofficial].
- Two representational spaces (e.g., from two different scenes or models), denoted by $m \in \{1, 2\}$ [S1, unofficial].
- For each view $i$ and space $m$, a latent vector $z_i^{(m)} \in \mathbb{R}^{d_m}$ [S1, unofficial].

**Outputs:**
- A scalar RSA score $\rho_{RSA}$ representing the Pearson correlation between the dissimilarity structures of the two spaces [S1, unofficial].

**Data Structures:**
- Latent vectors: $z_i^{(m)}$ [S1, unofficial].
- Normalized vectors: $\hat{z}_i^{(m)}$ [S1, unofficial].
- Representational Similarity Matrix (RSM): $S^{(m)} \in \mathbb{R}^{N \times N}$ [S1, unofficial].
- Dissimilarity Matrix: $D^{(m)} \in \mathbb{R}^{N \times N}$ [S1, unofficial].

**Steps:**
1. **Normalization:** Map each latent vector onto the unit hypersphere using L2-normalization [S1, unofficial]:
   $$ \hat{z}_i^{(m)} = \frac{z_i^{(m)}}{\|z_i^{(m)}\|_2 + \epsilon} $$
   where $\epsilon$ is a small constant to prevent division by zero [S1, unofficial].

2. **RSM Construction:** For each representational space $m$, construct the RSM $S^{(m)}$ where entries are cosine similarities between normalized vectors [S1, unofficial]:
   $$ S_{ij}^{(m)} = k(\hat{z}_i^{(m)}, \hat{z}_j^{(m)}) = (\hat{z}_i^{(m)})^\top \hat{z}_j^{(m)} $$
   for $1 \le i, j \le N$ [S1, unofficial].

3. **Dissimilarity Matrix:** Define the dissimilarity matrix $D^{(m)}$ as [S1, unofficial]:
   $$ D_{ij}^{(m)} = 1 - S_{ij}^{(m)} $$

4. **RSA Score:** Compute $\rho_{RSA}$ as the Pearson correlation coefficient between the vectorized upper triangular (off-diagonal) entries of the dissimilarity matrices of the two spaces [S1, unofficial]:
   $$ \rho_{RSA} = \text{corr}(\text{vec}_{\triangle} D^{(1)}, \text{vec}_{\triangle} D^{(2)}) $$
   where $\text{vec}_{\triangle}(\cdot)$ denotes vectorization of the upper triangular off-diagonal entries [S1, unofficial]. A high $\rho_{RSA}$ indicates that pairs of views that are similar (or dissimilar) in one latent space tend to be similarly related in the other [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def representational_similarity_analysis(latents_1, latents_2, epsilon=1e-8):
    """
    Compute RSA score between two sets of latent vectors.
    
    Args:
        latents_1: np.ndarray of shape (N, d1)
        latents_2: np.ndarray of shape (N, d2)
        epsilon: float, small constant for numerical stability
        
    Returns:
        rho_rsa: float, Pearson correlation of dissimilarity matrices
    """
    N = latents_1.shape[0]
    
    # Step 1: L2 Normalization
    # Add epsilon to denominator to prevent division by zero
    norms_1 = np.linalg.norm(latents_1, axis=1, keepdims=True) + epsilon
    norms_2 = np.linalg.norm(latents_2, axis=1, keepdims=True) + epsilon
    z_hat_1 = latents_1 / norms_1
    z_hat_2 = latents_2 / norms_2
    
    # Step 2: Construct RSMs (Cosine Similarity)
    # S_m[i, j] = dot(z_hat_m[i], z_hat_m[j])
    S_1 = np.dot(z_hat_1, z_hat_1.T)
    S_2 = np.dot(z_hat_2, z_hat_2.T)
    
    # Step 3: Dissimilarity Matrices
    D_1 = 1.0 - S_1
    D_2 = 1.0 - S_2
    
    # Step 4: Vectorize upper triangular off-diagonal entries
    # Get indices of upper triangular part excluding diagonal
    idx = np.triu_indices(N, k=1)
    vec_D_1 = D_1[idx]
    vec_D_2 = D_2[idx]
    
    # Compute Pearson correlation
    # corr(a, b) = cov(a, b) / (std(a) * std(b))
    mean_1 = np.mean(vec_D_1)
    mean_2 = np.mean(vec_D_2)
    diff_1 = vec_D_1 - mean_1
    diff_2 = vec_D_2 - mean_2
    
    cov = np.mean(diff_1 * diff_2)
    std_1 = np.std(vec_D_1)
    std_2 = np.std(vec_D_2)
    
    if std_1 == 0 or std_2 == 0:
        return 0.0 # Avoid division by zero if variance is zero [G]
        
    rho_rsa = cov / (std_1 * std_2)
    return rho_rsa
```

**Parameters:**
- $\epsilon$: Small constant for numerical stability in normalization. Not given in the sources. [G]

**Edge Cases and Pitfalls:**
- **Autocorrelation in Training Trajectories:** RSA collapses across all views into a single scalar per epoch, resulting in strong autocorrelation in the training trajectory [S1, unofficial]. Treating training steps as independent observations for statistical testing (like Bayes factor) would inflate the effective sample size and yield spuriously decisive evidence [S1, unofficial].
- **Zero Variance:** If the dissimilarity vectors have zero variance, the Pearson correlation is undefined. The pseudocode handles this by returning 0.0 [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Provides a global perspective on representational structure, crucial for assessing if the geometry of the manifold is preserved [S1, unofficial]. Complements pointwise similarity measures [S1, unofficial].
- **Limitations:** Sensitive to autocorrelation in sequential evaluations (e.g., training epochs) [S1, unofficial]. Requires a set of views to compute pairwise relationships [S1, unofficial].

## Background
- **Origin:** RSA is defined in the context of evaluating latent spaces in differentiable rendering, specifically in the paper "MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding" [S1, unofficial].
- **History:** The method is attributed to reference [40] in the source, which is not explicitly named in the provided text [S1, unofficial].
- **Usage:** Used to assess whether a reconstructed latent space captures the same representational organization as a ground-truth latent space [S1, unofficial].

## Sources
[S1] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
