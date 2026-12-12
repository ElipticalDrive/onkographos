# Spearman Correlation
Also called: Spearman Rank Correlation Coefficient, Spearman's rank correlation coefficient

## Overview
Spearman correlation is a rank-based similarity metric that captures monotonic (possibly non-linear) agreement between feature dimensions by computing the Pearson correlation on the ranks of the entries [S1, unofficial]. Unlike Pearson correlation, which measures linear co-variation, Spearman is robust to non-linear but order-preserving distortions [S1, unofficial]. It probes a stricter notion of equivalence than cosine similarity: a reconstruction can align in aggregate direction (high cosine) yet have poorly coordinated feature dimensions (low Pearson correlation) [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Two feature vectors $a, b \in \mathbb{R}^d$ representing the same data point or region across two conditions (e.g., rendered vs. target, or two ensemble members) [S1, unofficial].
*   **Output:** A scalar similarity score $\rho_S \in [-1, 1]$ [G].

**Data Structures:**
*   The method operates on the raw values of the feature vectors [G]. No persistent data structures are required beyond the input vectors and temporary rank arrays [G].

**Steps:**
1.  **Rank Transformation:** Replace each element in $a$ and $b$ with its rank within its respective vector [S1, unofficial]. Let $R(a)$ and $R(b)$ be the rank-transformed vectors [G].
    *   For a vector $v$ of length $d$, the rank $R(v)_i$ is the position of $v_i$ when the elements of $v$ are sorted in ascending order [G].
    *   Ties are typically handled by assigning the average rank of the tied values [G].
2.  **Compute Pearson Correlation on Ranks:** Calculate the Pearson correlation coefficient between $R(a)$ and $R(b)$ [S1, unofficial].

**Formula:**
Let $R(a)_k$ and $R(b)_k$ be the ranks of the $k$-th feature dimension for $k=1 \dots d$ [G]. Let $\bar{R}_a$ and $\bar{R}_b$ be the mean ranks of $a$ and $b$ respectively [G].

$$
\rho_S = \frac{\sum_{k=1}^d (R(a)_k - \bar{R}_a)(R(b)_k - \bar{R}_b)}{\sqrt{\sum_{k=1}^d (R(a)_k - \bar{R}_a)^2} \sqrt{\sum_{k=1}^d (R(b)_k - \bar{R}_b)^2}}
$$

**Parameters:**
*   **Dimension $d$:** The number of feature dimensions being compared [G]. Typical values depend on the feature representation (e.g., latent vector size) [G]. Not given in the sources [S1, unofficial].
*   **Tie-breaking:** Average rank is the standard approach [G].

**Edge Cases and Pitfalls:**
*   **Constant Vectors:** If all elements in $a$ or $b$ are identical, the variance is zero, and the correlation is undefined [G].
*   **Ties:** If many values are identical, the rank transformation reduces the effective resolution of the metric. The sources do not specify a threshold for tie-handling [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def spearman_correlation(a: list[float], b: list[float]) -> float:
    """
    Computes the Spearman rank correlation coefficient between two vectors.
    """
    d = len(a)
    if d != len(b):
        raise ValueError("Vectors must have the same length")
    if d == 0:
        return 0.0

    # Step 1: Rank transformation
    # Helper to compute ranks with average tie-breaking
    def get_ranks(values: list[float]) -> list[float]:
        # Create list of (value, original_index)
        indexed_values = [(v, i) for i, v in enumerate(values)]
        # Sort by value
        indexed_values.sort(key=lambda x: x[0])
        
        ranks = [0.0] * d
        i = 0
        while i < d:
            # Find the start of the current tie group
            j = i
            while j < d and indexed_values[j][0] == indexed_values[i][0]:
                j += 1
            # Assign average rank to all elements in the tie group
            # Ranks are 1-based
            avg_rank = (i + 1 + j) / 2.0
            for k in range(i, j):
                original_idx = indexed_values[k][1]
                ranks[original_idx] = avg_rank
            i = j
        return ranks

    rank_a = get_ranks(a)
    rank_b = get_ranks(b)

    # Step 2: Compute Pearson correlation on ranks
    mean_a = sum(rank_a) / d
    mean_b = sum(rank_b) / d

    numerator = 0.0
    denom_a = 0.0
    denom_b = 0.0

    for k in range(d):
        diff_a = rank_a[k] - mean_a
        diff_b = rank_b[k] - mean_b
        numerator += diff_a * diff_b
        denom_a += diff_a ** 2
        denom_b += diff_b ** 2

    denominator = (denom_a * denom_b) ** 0.5
    
    if denominator == 0:
        return 0.0 # Undefined for constant vectors; returns 0.0 as fallback [G]
        
    return numerator / denominator
```

## Subtopics

### Partial Spearman Correlation
A statistical method to determine if the association between cross-seed instability ($\sigma_{ens}$) and ensemble mean error ($\epsilon_{mean}$) persists after controlling for an oracle inverse-emissivity proxy ($\bar{E}$), treating low-emissivity regions as a signal-strength confound [S2, unofficial]. It is chosen when one needs to isolate the rank-based relationship between two variables from the influence of a third confounding variable [S2, unofficial].

**Definition:**
It computes the standard partial Pearson correlation on the rank-transformed variables [S2, unofficial].

**Steps:**
1.  Compute the baseline signal-strength confound proxy for each voxel: $\bar{E} = 1/E$, where $E > 0$ is the total local emissivity summed over all spectral channels [S2, unofficial].
2.  Rank-transform the variables $\sigma_{ens}$, $\epsilon_{mean}$, and $\bar{E}$ [S2, unofficial].
3.  Compute the standard partial Pearson correlation on the rank-transformed variables using the formula below [S2, unofficial].

**Formula:**
$$
\rho(\sigma_{ens}, \epsilon_{mean} | \bar{E}) = \frac{\rho(\sigma_{ens}, \epsilon_{mean}) - \rho(\sigma_{ens}, \bar{E})\rho(\bar{E}, \epsilon_{mean})}{\sqrt{(1 - \rho^2(\sigma_{ens}, \bar{E}))(1 - \rho^2(\bar{E}, \epsilon_{mean}))}}
$$
where $\rho(x, y)$ denotes the standard Pearson correlation between the rank-transformed variables $x$ and $y$ [S2, unofficial].

**Parameters:**
*   **Grid Resolution:** 30×18×8 longitude-latitude-radius grid, with radial coordinates spanning 1.05-3 R⊙ [S2, unofficial].

**Pitfalls:**
*   Mismatch conditions intentionally retain the nominal, unscaled Ground Truth (GT) emissivity for $\bar{E}$ to ensure it remains an oracle probe of the underlying physical signal rather than an observation-consistent proxy [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(d \log d)$ per pair of vectors due to the sorting step required for rank transformation, where $d$ is the feature dimension [G].
*   **Memory Complexity:** $O(d)$ for storing the rank arrays [G].
*   **Strengths:** Robust to non-linear monotonic relationships; invariant to monotonic transformations of the feature values [S1, unofficial].
*   **Limitations:** Undefined for constant vectors [G].
*   **When to use:** When the relationship between feature dimensions is expected to be monotonic but not necessarily linear [S1, unofficial].

## Background
Spearman correlation is derived from the Pearson correlation coefficient but applied to ranked data [S1, unofficial]. It is used in volume rendering visualization mapping to assess the fidelity of rendered features against target features, particularly when the rendering process may introduce non-linear distortions that preserve the relative ordering of values but alter their magnitudes [S1, unofficial]. It is often compared with cosine similarity and Pearson correlation to probe different aspects of equivalence: direction, linear structure, and monotonic structure [S1, unofficial].

## Sources
[S1] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
[S2] Image Fidelity is Not Field Fidelity: Joint Thermodynamic Reconstruction and Error Localization in Neural Tomography, https://doi.org/10.48550/arxiv.2609.28868, fetched 2026-10-26 (unofficial)
