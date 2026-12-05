# AUSE Metric (Area Under the Sparsification Error)
Also called: AUSE, Area Under the Sparsification Error, Sparsification Analysis

## Overview
The Area Under the Sparsification Error (AUSE) metric evaluates the quality of uncertainty quantification in neural fields by measuring how effectively a ranking scalar $z$ allows the average error to decrease when voxels flagged as least trustworthy are systematically discarded [S1, unofficial]. It distinguishes itself from standard error metrics by assessing the calibration of uncertainty—specifically, whether high uncertainty values accurately correspond to high actual errors—rather than just the magnitude of the error itself [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ground truth depth map $D^{GT}$ and predicted depth map $\bar{D}$ for a set of voxels/pixels [S1, unofficial]. A ranking scalar field $z$ (e.g., ensemble standard deviation $\sigma_{ens}$, mean error estimate $\bar{E}$, or random values) [S1, unofficial]. Integration limit $t_{max}$ (typically 0.95) [S1, unofficial].
*   **Outputs:** Raw AUSE value and normalized AUSE (nAUSE) for cross-condition comparison [S1, unofficial].

**Data Structures:**
*   **Voxel List:** Array of $N$ voxel indices $i=1 \dots N$ [G].
*   **Error Array:** $\epsilon_{mean,i}$ representing the mean error for each voxel $i$ [S1, unofficial].
*   **Ranking Array:** $z_i$ values for each voxel $i$ [S1, unofficial].

**Steps:**
1.  **Compute Errors:** Calculate the error $\epsilon_{mean,i}$ for each voxel $i$ [S1, unofficial].
2.  **Sort Voxels:** Sort all $N$ voxels in descending order of the ranking scalar $z$ [S1, unofficial].
3.  **Define Kept Set:** For a sparsification level $t \in [0, 1]$, define the kept set $K_z(t)$ as the subset retaining the lowest-ranked $(1-t)$ fraction of voxels [S1, unofficial]. Specifically, $K_z(t)$ contains the voxels with the lowest $z$ values, which are considered most trustworthy [S1, unofficial].
4.  **Compute Risk:** Calculate the mean error over the kept set $K_z(t)$:
    $$ \text{Risk}_z(t) = \frac{1}{|K_z(t)|} \sum_{i \in K_z(t)} \epsilon_{mean,i} $$
    At $t=0$, all curves retain all voxels [S1, unofficial].
5.  **Compute Oracle Risk:** Repeat steps 2-4 using the oracle ranking scalar $z = \epsilon_{mean}$ (the actual error) [S1, unofficial]. This yields $\text{Risk}_{oracle}(t)$, which decreases fastest as it removes the largest errors first [S1, unofficial].
6.  **Compute Random Risk:** The random baseline is the exact expected uniform-retention curve, which is constant and equal to the global mean error for all $t$, not a finite permutation average [S1, unofficial].
7.  **Compute Sparsification Error:** For each $t$, compute the gap to the oracle:
    $$ SE_z(t) = \text{Risk}_z(t) - \text{Risk}_{oracle}(t) \ge 0 $$
    [S1, unofficial].
8.  **Integrate:** Compute the Area Under the Sparsification Error curve by integrating $SE_z(t)$ from $t=0$ to $t_{max}$:
    $$ \text{AUSE}_z = \int_0^{t_{max}} SE_z(t) \, dt $$
    In practice, this is computed using a discretized $t$-grid [S1, unofficial].
9.  **Normalize (Optional):** To compare across conditions, normalize by the AUSE of a random ranking:
    $$ \text{nAUSE}_z = \frac{\text{AUSE}_z}{\text{AUSE}_{random}} $$
    A value of 0 indicates perfect ranking (identical to oracle), 1 indicates no better than random, and $>1$ indicates worse than random [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_ause(errors: np.ndarray, ranking: np.ndarray, t_max: float = 0.95, num_bins: int = 100) -> float:
    """
    Compute the Area Under the Sparsification Error (AUSE).
    
    Args:
        errors: Array of mean errors epsilon_mean_i for N voxels.
        ranking: Array of ranking scalar z_i for N voxels.
        t_max: Integration limit (default 0.95).
        num_bins: Number of discretization steps for t.
        
    Returns:
        AUSE value.
    """
    N = len(errors)
    total_error = np.sum(errors)
    global_mean = total_error / N
    
    # Discretize t from 0 to t_max
    t_values = np.linspace(0, t_max, num_bins)
    
    # Precompute sorted errors for oracle (descending)
    sorted_errors_oracle = np.sort(errors)[::-1]
    cumsum_oracle = np.cumsum(sorted_errors_oracle)
    
    # Precompute sorted errors for custom ranking (descending by z)
    sorted_indices = np.argsort(ranking)[::-1]
    sorted_errors_custom = errors[sorted_indices]
    cumsum_custom = np.cumsum(sorted_errors_custom)
    
    risk_oracle = np.zeros_like(t_values)
    risk_custom = np.zeros_like(t_values)
    
    for i, t in enumerate(t_values):
        n_keep = int(N * (1 - t))
        if n_keep == 0:
            risk_oracle[i] = 0.0
            risk_custom[i] = 0.0
            continue
            
        n_remove = N - n_keep
        
        # Oracle: keep smallest n_keep errors (suffix of descending sort)
        if n_remove == 0:
            sum_kept_oracle = total_error
        else:
            sum_kept_oracle = total_error - cumsum_oracle[n_remove - 1]
        risk_oracle[i] = sum_kept_oracle / n_keep
        
        # Custom: keep smallest n_keep z-values (suffix of custom sort)
        if n_remove == 0:
            sum_kept_custom = total_error
        else:
            sum_kept_custom = total_error - cumsum_custom[n_remove - 1]
        risk_custom[i] = sum_kept_custom / n_keep
        
    # Random baseline is constant global mean
    risk_random = np.full_like(t_values, global_mean)
    
    # Sparsification error
    se = risk_custom - risk_oracle
    
    # Integrate using trapezoidal rule
    ause = np.trapz(se, t_values)
    return ause

def compute_nause(errors: np.ndarray, ranking: np.ndarray, t_max: float = 0.95) -> float:
    """
    Compute normalized AUSE.
    """
    N = len(errors)
    random_ranking = np.random.rand(N)
    
    ause_custom = compute_ause(errors, ranking, t_max)
    ause_random = compute_ause(errors, random_ranking, t_max)
    
    if ause_random == 0:
        return 0.0
    return ause_custom / ause_random
```

**Parameters:**
*   $t_{max}$: Integration limit, typically 0.95 [S1, unofficial].
*   Ranking Scalar $z$: Can be $\sigma_{ens}$, $\bar{E}$, $\epsilon_{mean}$, or random [S1, unofficial].

**Pitfalls:**
*   Raw AUSE combines the scale of reconstruction error with ranking quality; it should not be used for comparing relative ranking performance across conditions with different error scales; use nAUSE instead [S1, unofficial].
*   The random baseline is the exact expected uniform-retention curve (global mean error), not a finite permutation average [S1, unofficial].
*   $t_{max}=0.95$ is required to avoid noisy terminal spikes when few voxels remain [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \log N)$ due to sorting, where $N$ is the number of voxels/pixels [G]. The integration step is $O(T)$ where $T$ is the number of discretization bins [G].
*   **Memory Complexity:** $O(N)$ to store errors and rankings [G].
*   **Strengths:** Provides a single scalar metric for uncertainty calibration [S2]. It is sensitive to the ability of the uncertainty estimate to identify high-error regions [S2].
*   **Limitations:** Sensitive to the scale of errors (hence the need for nAUSE) [S1, unofficial]. Performance can be noisy at high $t$ values (few voxels remaining), mitigated by $t_{max}=0.95$ [S1, unofficial].
*   **When to use:** When evaluating the calibration of uncertainty estimates in neural fields, particularly in inverse rendering or depth estimation tasks where identifying unreliable predictions is crucial [S2].
*   **When not to use:** When only the absolute accuracy of the depth map is of interest, not the reliability of the uncertainty estimate [S2].

## Background
The AUSE metric was introduced by Ilg et al. (2018) and Poggi et al. (2020) as a standard protocol for assessing neural-field uncertainty quantification [S1, unofficial]. It has been adopted in subsequent works such as Shen et al. (2022), Sünderhauf et al. (2023), and Goli et al. (2024) [S1, unofficial]. In the context of volume rendering and neural fields, it is used to evaluate how well uncertainty heatmaps align with actual depth errors, as demonstrated in evaluations of methods like FisherRF (baseline AUSE: 0.327) and SA-ResGS (reduced to 0.297) [S2].

## Sources
[S1] Image Fidelity is Not Field Fidelity: Joint Thermodynamic Reconstruction and Error Localization in Neural Tomography, https://doi.org/10.48550/arxiv.2609.28868, fetched 2026-10-26 (unofficial)
[S2] SA-ResGS: Self-augmented Residual 3D Gaussian Splatting for Next Best View Selection, https://doi.org/10.1007/978-3-032-37013-6_17, fetched 2026-10-29
