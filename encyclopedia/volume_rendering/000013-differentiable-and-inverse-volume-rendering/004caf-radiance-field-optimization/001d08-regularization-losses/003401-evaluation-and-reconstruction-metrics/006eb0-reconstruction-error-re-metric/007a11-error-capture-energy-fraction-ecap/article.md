# Error-Capture Energy Fraction (Ecap)

Also called: Ecap, Seed-Deviation Error Capture, error-capture energy

## Overview
Error-Capture Energy Fraction (Ecap) is a field-space consistency metric that projects the signed reconstruction error onto the subspace spanned by ensemble deviations to measure the fraction of error energy captured by seed variations [S1, unofficial]. It quantifies the directional alignment of the error with the ensemble deviations, complementing magnitude-based metrics like the parent Reconstruction Error (RE) Metric by evaluating whether ensemble uncertainty structurally explains the reconstruction error [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Ground truth field $m^*$, ensemble of $K$ reconstructed fields $\{\hat{m}_k\}_{k=1}^K$, and grid size $M$ [S1, unofficial].
- **Outputs:** $E_{cap} \in [0, 1]$ (fraction of error energy captured), $E_{cap}^{rand} = r/M$ (isotropic random expectation), and numerical rank $r$ [S1, unofficial].

**Data Structures:**
- **Signed Reconstruction Error ($e$):** Vector of size $M$, defined as $e = \bar{m} - m^*$, where $\bar{m}$ is the ensemble mean [S1, unofficial].
- **Ensemble Deviations ($\delta_k$):** Vectors of size $M$, defined as $\delta_k = \hat{m}_k - m$ [S1, unofficial].
- **Orthonormal Basis ($Q$):** Matrix of size $M \times r$ spanning the deviation subspace $S_{ens}$ [S1, unofficial].

**Steps:**
1. **Compute Ensemble Mean and Error:** Calculate $\bar{m} = \frac{1}{K} \sum_{k=1}^K \hat{m}_k$ and $e = \bar{m} - m^*$ [S1, unofficial].
2. **Compute Ensemble Deviations:** For each seed $k \in \{1, \dots, K\}$, compute $\delta_k = \hat{m}_k - m$ [S1, unofficial]. Note that $\sum_{k=1}^K \delta_k = 0$ removes one degree of freedom [S1, unofficial].
3. **Determine Subspace Rank:** Construct the deviation matrix and compute its numerical rank $r$ using Singular Value Decomposition (SVD) with a relative tolerance of $10^{-8}$ on the singular values [S1, unofficial]. The rank satisfies $r \le K - 1$ [S1, unofficial].
4. **Construct Orthonormal Basis:** Extract the first $r$ left singular vectors to form the orthonormal basis matrix $Q \in \mathbb{R}^{M \times r}$ for $S_{ens} = \text{span}\{\delta_1, \dots, \delta_K\}$ [S1, unofficial].
5. **Compute Projection Operator:** Define the orthogonal projection operator onto $S_{ens}$ as $P_{ens} = Q Q^T$ [S1, unofficial].
6. **Calculate Ecap:** Compute the fraction of the squared L2 norm of the signed reconstruction error lying within the seed-deviation subspace:
   $$ E_{cap} = \frac{\| P_{ens} e \|^2}{\| e \|^2} = \frac{\| Q^T e \|^2}{\| e \|^2} \in [0, 1] $$
   [S1, unofficial]
7. **Calculate Enrichment:** Compute the rank-matched isotropic random expectation $E_{cap}^{rand} = r/M$ and report the enrichment ratio $E_{cap} / E_{cap}^{rand}$ [S1, unofficial].

**Parameters:**
- **$K$ (Number of seeds):** Typical value is 10 [S1, unofficial].
- **$\tau$ (SVD tolerance):** Relative tolerance for rank determination, typically $10^{-8}$ [S1, unofficial].
- **$M$ (Grid size):** Depends on control-grid discretization; in source experiments, $M = 4320$ for a $30 \times 18 \times 8$ grid [S1, unofficial].

**Pitfalls:**
- **Ensemble Reuse Inflation:** High $E_{cap}$ can be artificially inflated because the same finite ensemble constructs both the signed error $e$ and the deviation span [S1, unofficial].
- **Generic Spatial Structure:** Alignment may arise from shared smooth, low-frequency modes between the error and deviations rather than scene-specific alignment [S1, unofficial].
- **Discretization Dependence:** $E_{cap}$ depends on the chosen control-grid discretization and Euclidean inner product definition [S1, unofficial].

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
        
    # Step 2: Compute Ensemble Deviations (delta_k = m_hat_k - m)
    deviations = ensemble_fields - ground_truth[np.newaxis, :]
    
    # Step 3 & 4: Determine Rank and Construct Orthonormal Basis Q
    # D is M x K
    D = deviations.T 
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    
    # Determine rank r based on relative tolerance
    max_s = S[0] if len(S) > 0 else 0
    r = int(np.sum(S > tolerance * max_s))
    
    if r == 0:
        return 0.0, 0.0, 0
        
    Q = U[:, :r]
    
    # Step 5 & 6: Calculate Ecap
    projected_error = Q.T @ error
    projected_error_norm_sq = np.sum(projected_error**2)
    
    ecap = projected_error_norm_sq / error_norm_sq
    
    # Step 7: Calculate Enrichment Baseline
    ecap_rand = r / M
    
    return ecap, ecap_rand, r
```

## Subtopics

### Longitude Rotation Null Test
A test using a structured null hypothesis to check if Ecap exceeds generic spatial structure alignment by disrupting longitudinal alignment while preserving radial/latitudinal structure [S1, unofficial]. It cyclically rotates ensemble-deviation fields $\delta_k$ relative to the signed error field $e$ through all 29 nonzero longitude shifts, keeping $e$ fixed and applying the shift to all $\delta_k$ [S1, unofficial]. In implementation, it is equivalent to keeping the deviation span fixed and cyclically shifting the signed field error [S1, unofficial]. The mean $\mu$ of the shifted Ecap values is computed and compared to the original Ecap [S1, unofficial]. A non-rotated Ecap exceeding this mean indicates that longitudinal alignment contributes to the observed overlap beyond generic spatial structure [S1, unofficial].

### Split-Seed Validation Test
A test to verify if a subspace learned from one subset of seeds captures the error of a disjoint seed subset, preventing inflation from ensemble reuse [S1, unofficial]. It splits $K$ seeds into two groups $A$ and $B$ [S1, unofficial]. The span $S_A$ is constructed from deviations in $A$, and the signed ensemble mean error $e_B$ is constructed from $B$ [S1, unofficial]. The metric $E_{cap}^{B \to A} = \|P_A e_B\|^2 / \|e_B\|^2$ is computed [S1, unofficial]. For $K=10$, all 252 ordered choices of $A$ (126 complementary partitions evaluated in both directions) are enumerated [S1, unofficial]. The mean and 2.5th/97.5th percentile interval of this distribution are reported [S1, unofficial]. This explicitly tests whether the subspace captures error from a disjoint subset, rather than evaluating the subspace and error from the exact same finite ensemble [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** In source experiments with $M=4320$ and $K=10$, the isotropic baseline $E_{cap}^{rand}$ is approximately $0.002$ [S1, unofficial]. Under matched-model conditions, reported $E_{cap}$ values were substantially larger than this baseline, ranging from $2.5\%$ to $17.9\%$ depending on the regime [S1, unofficial].
- **Strengths and Limitations:** Provides a directional consistency check that complements magnitude-based metrics [S1, unofficial]. Sensitive to grid discretization and susceptible to inflation from ensemble reuse and generic spatial correlations [S1, unofficial].
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
Ecap was introduced in neural tomography to evaluate field-space consistency alongside thermodynamic reconstruction diagnostics [S1, unofficial]. It serves as a complementary field-space consistency test to other diagnostics like partial correlation analysis [S1, unofficial]. The method was developed to verify that ensemble-based uncertainty estimates are structurally aligned with actual reconstruction errors [S1, unofficial].

## Sources
[S1] Image Fidelity is Not Field Fidelity: Joint Thermodynamic Reconstruction and Error Localization in Neural Tomography, https://doi.org/10.48550/arxiv.2609.28868, fetched 2026-10-26 (unofficial)
