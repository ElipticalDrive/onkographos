# Error-Capture Energy Fraction (Ecap)

Also called: Ecap, Seed-Deviation Error Capture, error-capture energy

## Overview
Error-Capture Energy Fraction (Ecap) is a field-space consistency metric that quantifies the directional alignment between a signed reconstruction error and the subspace spanned by ensemble deviations [S1, unofficial]. It measures the fraction of the squared L2 norm of the reconstruction error that lies within the seed-deviation subspace, serving as a diagnostic for whether ensemble variations capture the structure of the reconstruction error [S1, unofficial]. Unlike the parent Reconstruction Error (RE) Metric, which measures pixel-wise magnitude discrepancy, Ecap evaluates whether the error is structurally explained by the ensemble's uncertainty [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:**
  - $m^*$: Ground truth field.
  - $\{\hat{m}_k\}_{k=1}^K$: Ensemble of $K$ reconstructed fields from different seeds.
  - $M$: Number of grid points (spatial discretization size).
- **Outputs:**
  - $E_{cap} \in [0, 1]$: The fraction of error energy captured by the ensemble deviation subspace.
  - $E_{cap}^{rand} = r/M$: The rank-matched isotropic random expectation for enrichment comparison.

**Data Structures:**
- **Signed Reconstruction Error ($e$):** A vector of size $M$.
  - Layout: $e_i = \bar{m}_i - m^*_i$, where $\bar{m} = \frac{1}{K}\sum_{k=1}^K \hat{m}_k$ is the ensemble mean.
- **Ensemble Deviations ($\delta_k$):** Vectors of size $M$.
  - Layout: $\delta_k = \hat{m}_k - \bar{m}$.
- **Orthonormal Basis ($Q$):** Matrix of size $M \times r$.
  - Layout: Columns are orthonormal vectors spanning the subspace $S_{ens}$.

**Steps:**
1. **Compute Ensemble Mean and Error:**
   Calculate the ensemble mean $\bar{m}$ and the signed reconstruction error vector $e$:
   $$ \bar{m} = \frac{1}{K} \sum_{k=1}^K \hat{m}_k $$
   $$ e = \bar{m} - m^* $$

2. **Compute Ensemble Deviations:**
   For each seed $k \in \{1, \dots, K\}$, compute the deviation from the mean:
   $$ \delta_k = \hat{m}_k - \bar{m} $$
   Note that $\sum_{k=1}^K \delta_k = 0$, implying linear dependence.

3. **Determine Subspace Rank:**
   Construct the matrix $D \in \mathbb{R}^{M \times K}$ where columns are $\delta_k$. Compute the numerical rank $r$ of $D$ using Singular Value Decomposition (SVD) with a relative tolerance $\tau = 10^{-8}$ on the singular values.
   $$ r = \text{rank}(D) \le K - 1 $$
   [G] In standard implementations with $K=10$ and sufficient field variation, $r$ is typically $K-1$.

4. **Construct Orthonormal Basis:**
   Compute the SVD of $D$: $D = U \Sigma V^T$. The first $r$ columns of $U$ form the orthonormal basis matrix $Q \in \mathbb{R}^{M \times r}$ for the subspace $S_{ens} = \text{span}\{\delta_1, \dots, \delta_K\}$.

5. **Compute Projection Operator:**
   Define the orthogonal projection operator onto $S_{ens}$:
   $$ P_{ens} = Q Q^T $$

6. **Calculate Ecap:**
   Compute the squared L2 norm of the projected error and the total squared L2 norm of the error:
   $$ E_{cap} = \frac{\| P_{ens} e \|^2}{\| e \|^2} = \frac{\| Q^T e \|^2}{\| e \|^2} $$
   [G] Handle the edge case where $\|e\| = 0$ by defining $E_{cap} = 0$ or NaN, as the error is zero.

7. **Calculate Enrichment:**
   Compute the isotropic random expectation baseline:
   $$ E_{cap}^{rand} = \frac{r}{M} $$
   Report the enrichment ratio $E_{cap} / E_{cap}^{rand}$.

**Parameters:**
- **$K$ (Number of seeds):** Typical value is 10 [S1, unofficial].
- **$\tau$ (SVD tolerance):** Relative tolerance for rank determination, typically $10^{-8}$ [S1, unofficial].
- **$M$ (Grid size):** Depends on the control grid discretization. In the source experiments, $M = 4320$ for a $30 \times 18 \times 8$ grid [S1, unofficial].

**Pitfalls:**
- **Ensemble Reuse Inflation:** High $E_{cap}$ can be artificially inflated because the same finite ensemble is used to construct both the error $e$ (via the mean) and the deviation span $S_{ens}$ [S1, unofficial]. This is addressed by the Split-Seed Validation Test.
- **Generic Spatial Structure:** Alignment may arise from shared smooth, low-frequency modes between the error and deviations, rather than scene-specific alignment [S1, unofficial]. This is addressed by the Longitude Rotation Null Test.
- **Discretization Dependence:** $E_{cap}$ depends on the chosen control-grid discretization and the Euclidean inner product definition [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_ecap(ensemble_fields, ground_truth, tolerance=1e-8):
    """
    Compute the Error-Capture Energy Fraction (Ecap).
    
    Args:
        ensemble_fields: np.ndarray of shape (K, M), where K is number of seeds, M is grid points.
        ground_truth: np.ndarray of shape (M,), the ground truth field.
        tolerance: float, relative tolerance for SVD rank determination.
        
    Returns:
        ecap: float, the error-capture energy fraction.
        ecap_rand: float, the rank-matched isotropic random expectation.
        r: int, the numerical rank of the ensemble deviation subspace.
    """
    K, M = ensemble_fields.shape
    
    # Step 1: Compute Ensemble Mean and Error
    ensemble_mean = np.mean(ensemble_fields, axis=0)
    error = ensemble_mean - ground_truth
    
    # Edge case: Zero error
    error_norm_sq = np.sum(error**2)
    if error_norm_sq == 0:
        return 0.0, 0.0, 0
    
    # Step 2: Compute Ensemble Deviations
    # delta_k = m_hat_k - m_bar
    deviations = ensemble_fields - ensemble_mean[np.newaxis, :]
    
    # Step 3: Determine Subspace Rank
    # D is M x K
    D = deviations.T # Shape (K, M) -> Transpose to (M, K) for SVD if needed, 
                     # but numpy svd works on (M, K) directly.
    
    # Compute SVD of D (M x K)
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    
    # Determine rank r based on relative tolerance
    # Relative tolerance: singular values < tol * max(S) are considered zero
    max_s = S[0] if len(S) > 0 else 0
    r = np.sum(S > tolerance * max_s)
    
    if r == 0:
        return 0.0, 0.0, 0
        
    # Step 4: Construct Orthonormal Basis Q
    # Q is M x r
    Q = U[:, :r]
    
    # Step 5 & 6: Calculate Ecap
    # P_ens = Q @ Q.T
    # || P_ens e ||^2 = || Q.T e ||^2
    projected_error = Q.T @ error # Shape (r,)
    projected_error_norm_sq = np.sum(projected_error**2)
    
    ecap = projected_error_norm_sq / error_norm_sq
    
    # Step 7: Calculate Enrichment Baseline
    ecap_rand = r / M
    
    return ecap, ecap_rand, r
```

## Subtopics

### Longitude Rotation Null Test
A test using a structured null hypothesis to check if Ecap exceeds generic spatial structure alignment by disrupting longitudinal alignment while preserving radial/latitudinal structure [S1, unofficial]. It cyclically rotates ensemble-deviation fields $\delta_k$ relative to the signed error field $e$ through all 29 nonzero longitude shifts [S1, unofficial]. In implementation, it is equivalent to keeping the deviation span fixed and cyclically shifting the signed field error [S1, unofficial]. The mean $\mu$ of the shifted Ecap values is computed and compared to the original Ecap [S1, unofficial]. A non-rotated Ecap exceeding this mean indicates that longitudinal alignment contributes to the observed overlap beyond generic spatial structure [S1, unofficial].

### Split-Seed Validation Test
A test to verify if a subspace learned from one subset of seeds captures the error of a disjoint seed subset, preventing inflation from ensemble reuse [S1, unofficial]. It splits $K$ seeds into two groups $A$ and $B$ [S1, unofficial]. The span $S_A$ is constructed from deviations in $A$, and the signed ensemble mean error $e_B$ is constructed from $B$ [S1, unofficial]. The metric $E_{cap}^{B \to A} = \|P_A e_B\|^2 / \|e_B\|^2$ is computed [S1, unofficial]. For $K=10$, all 252 ordered choices of $A$ (126 complementary partitions evaluated in both directions) are enumerated [S1, unofficial]. The mean and 2.5th/97.5th percentile interval of this distribution are reported [S1, unofficial]. This explicitly tests whether the subspace captures error from a disjoint subset, rather than evaluating the subspace and error from the exact same finite ensemble [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Dominated by the SVD of the deviation matrix $D \in \mathbb{R}^{M \times K}$, which is $O(M K^2)$ or $O(M^2 K)$ depending on implementation, and the projection $Q^T e$, which is $O(M r)$ [S1, unofficial]. For typical values ($M=4320, K=10$), this is computationally inexpensive.
- **Memory Complexity:** $O(M K)$ to store the ensemble deviations and $O(M r)$ for the basis $Q$ [S1, unofficial].
- **Measured Performance:** In the source experiments with $M=4320$ and $K=10$, the isotropic baseline $E_{cap}^{rand}$ is approximately $0.002$ (or $0.2\%$) [S1, unofficial]. Under matched-model conditions, reported $E_{cap}$ values were substantially larger than this baseline (e.g., $3.6\%$ to $17.9\%$ depending on the regime) [S1, unofficial].
- **Strengths:** Provides a directional consistency check that complements magnitude-based metrics like RE. It detects if ensemble uncertainty captures the structure of the reconstruction error.
- **Limitations:** Sensitive to grid discretization. Can be inflated by ensemble reuse and generic spatial correlations. Requires an ensemble of reconstructions, not just a single field.
- **When to use:** When evaluating the consistency of an ensemble-based reconstruction method, specifically to verify that the ensemble variations are relevant to the reconstruction error.
- **When not to use:** When only a single reconstruction is available, or when the goal is to measure absolute pixel-wise accuracy rather than structural consistency.

## Background
Ecap was introduced in the context of joint thermodynamic reconstruction and error localization in neural tomography [S1, unofficial]. It serves as a complementary field-space consistency test to other diagnostics like partial correlation analysis [S1, unofficial]. The method was developed to address the need for verifying that ensemble-based uncertainty estimates are not only statistically consistent but also structurally aligned with the actual reconstruction errors [S1, unofficial].

## Sources
[S1] Image Fidelity is Not Field Fidelity: Joint Thermodynamic Reconstruction and Error Localization in Neural Tomography, https://doi.org/10.48550/arxiv.2609.28868, fetched 2026-10-26 (unofficial)
