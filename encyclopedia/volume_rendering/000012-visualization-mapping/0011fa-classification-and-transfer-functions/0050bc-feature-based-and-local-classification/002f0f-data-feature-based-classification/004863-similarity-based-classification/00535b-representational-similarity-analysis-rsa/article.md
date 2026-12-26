# Representational Similarity Analysis (RSA)
## Overview
Representational Similarity Analysis (RSA) evaluates the global relational structure (manifold geometry) induced over a set of views, complementing pointwise similarity measures by assessing whether a reconstructed latent space captures the same representational organization as a ground-truth space [S1, unofficial]. It is chosen when the preservation of pairwise relationships between data points is more critical than the alignment of individual feature vectors [S1, unofficial].

## How it works
**Inputs:**
- Two sets of latent vectors representing the same $N$ views: $\{z_i^{(1)}\}_{i=1}^N$ from space 1 and $\{z_i^{(2)}\}_{i=1}^N$ from space 2, where $z_i^{(m)} \in \mathbb{R}^{d_m}$ [S1, unofficial].
- A small numerical stability constant $\epsilon$ (e.g., $10^{-8}$) [G].

**Outputs:**
- The RSA score $\rho_{RSA}$, a Pearson correlation coefficient between the dissimilarity structures of the two spaces [S1, unofficial].

**Data Structures:**
- Representational Similarity Matrix (RSM) $S^{(m)} \in \mathbb{R}^{N \times N}$ for each space $m \in \{1, 2\}$ [S1, unofficial].
- Dissimilarity Matrix $D^{(m)} \in \mathbb{R}^{N \times N}$ [S1, unofficial].

**Steps:**
1. **Normalize:** Map each latent vector onto the unit hypersphere using L2-normalization:
   $$ \hat{z}_i^{(m)} = \frac{z_i^{(m)}}{\|z_i^{(m)}\|_2 + \epsilon} $$
   for $m \in \{1, 2\}$ and $i = 1, \dots, N$ [S1, unofficial].

2. **Construct RSM:** For each representational space $m$, compute the cosine similarity between all pairs of normalized vectors to form $S^{(m)}$:
   $$ S_{ij}^{(m)} = k(\hat{z}_i^{(m)}, \hat{z}_j^{(m)}) = (\hat{z}_i^{(m)})^\top \hat{z}_j^{(m)} $$
   where $1 \le i, j \le N$ [S1, unofficial].

3. **Compute Dissimilarity:** Define the dissimilarity matrix $D^{(m)}$ as:
   $$ D_{ij}^{(m)} = 1 - S_{ij}^{(m)} $$
   [S1, unofficial].

4. **Vectorize:** Extract the upper triangular (off-diagonal) entries from both $D^{(1)}$ and $D^{(2)}$ using the vectorization operator $\text{vec}_{\triangle}(\cdot)$ [S1, unofficial].

5. **Correlate:** Compute the RSA score $\rho_{RSA}$ as the Pearson correlation coefficient between the vectorized dissimilarity matrices:
   $$ \rho_{RSA} = \text{corr}(\text{vec}_{\triangle} D^{(1)}, \text{vec}_{\triangle} D^{(2)}) $$
   [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def representational_similarity_analysis(z1, z2, epsilon=1e-8):
    """
    Compute RSA score between two sets of latent vectors.
    
    Args:
        z1: numpy array of shape (N, d1)
        z2: numpy array of shape (N, d2)
        epsilon: float for numerical stability
        
    Returns:
        rho_rsa: float, Pearson correlation of dissimilarity matrices
    """
    N = z1.shape[0]
    
    # Step 1: L2-normalize
    norm1 = np.linalg.norm(z1, axis=1, keepdims=True) + epsilon
    z1_hat = z1 / norm1
    
    norm2 = np.linalg.norm(z2, axis=1, keepdims=True) + epsilon
    z2_hat = z2 / norm2
    
    # Step 2: Construct RSMs (Cosine Similarity)
    S1 = z1_hat @ z1_hat.T
    S2 = z2_hat @ z2_hat.T
    
    # Step 3: Compute Dissimilarity Matrices
    D1 = 1.0 - S1
    D2 = 1.0 - S2
    
    # Step 4: Vectorize upper triangular (off-diagonal) entries
    i, j = np.triu_indices(N, k=1)
    vec_D1 = D1[i, j]
    vec_D2 = D2[i, j]
    
    # Step 5: Pearson Correlation
    mean1 = np.mean(vec_D1)
    mean2 = np.mean(vec_D2)
    diff1 = vec_D1 - mean1
    diff2 = vec_D2 - mean2
    cov = np.mean(diff1 * diff2)
    std1 = np.std(vec_D1, ddof=0)
    std2 = np.std(vec_D2, ddof=0)
    
    if std1 == 0 or std2 == 0:
        return 0.0
        
    rho_rsa = cov / (std1 * std2)
    return rho_rsa
```

**Parameters:**
- $\epsilon$: Numerical stability constant. Typical value: $10^{-8}$ [G].

**Edge Cases and Pitfalls:**
- **Autocorrelation:** RSA collapses across all views into a single scalar per epoch, resulting in strong autocorrelation in the training trajectory [S1, unofficial]. Treating training steps as independent observations for statistical testing (e.g., Bayes factor) would inflate the effective sample size and yield spuriously decisive evidence [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N^2 d)$ for normalization and matrix multiplication, where $N$ is the number of views and $d$ is the latent dimension [G]. The correlation step is $O(N^2)$ [G].
- **Memory Complexity:** $O(N^2)$ to store the RSMs and dissimilarity matrices [G].
- **Strengths:** Provides a principled way to assess whether the reconstructed latent space captures the same representational organization as the ground-truth, preserving the geometry of the manifold [S1, unofficial].
- **Limitations:** Not suitable for per-view statistical testing due to autocorrelation; requires a set of views rather than individual point evaluation [S1, unofficial].

## Background
RSA was introduced as a higher-level measure to evaluate the relational structure induced over an entire set of views, complementing pointwise similarity [S1, unofficial]. It is used to assess whether the reconstructed latent space captures the same representational organization as the ground-truth latent space [S1, unofficial].

## Sources
[S1] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
