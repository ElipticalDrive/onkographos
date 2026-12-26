# Spearman Correlation

Also called: Spearman Rank Correlation Coefficient, Spearman's rank correlation coefficient

## Overview
Spearman correlation is a rank-based similarity metric that captures monotonic (possibly non-linear) agreement between feature dimensions by computing the Pearson correlation on the ranks of the entries [S1, unofficial]. Unlike Pearson correlation, which measures linear co-variation, Spearman is robust to non-linear but order-preserving distortions [S1, unofficial]. It differs from [Cosine Similarity](14953-cosine-similarity.md) by measuring per-dimension rank agreement rather than aggregate direction, and from [Representational Similarity Analysis (RSA)](14970-representational-similarity-analysis-rsa.md) by correlating across feature dimensions rather than across views [S1, unofficial]. A reconstruction can align in aggregate direction (high cosine) yet have poorly coordinated feature dimensions (low Pearson correlation) [S1, unofficial]. The gap between Pearson ($\rho_P$) and Spearman ($\rho_S$) further indicates whether mismatch is driven by a few outlier dimensions (large gap) or is a systematic non-linear warp (small gap) [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Two feature vectors $\mathbf{z}_{render}, \mathbf{z}_{target} \in \mathbb{R}^d$ representing the rendered and target feature dimensions [S1, unofficial].
- Output: A scalar $\rho_S \in [-1, 1]$ representing the rank correlation [S1, unofficial].

**Data Structures:**
- Feature vectors are $d$-dimensional vectors $\mathbf{z} \in \mathbb{R}^d$ [S1, unofficial].
- Ranks are stored as floating-point arrays of length $d$ to accommodate averaged ranks for ties [G].

**Steps:**
1. **Rank Transformation:** Replace each element in $\mathbf{z}_{render}$ and $\mathbf{z}_{target}$ with its rank within the respective vector [S1, unofficial]. Let $R(\mathbf{z})$ denote the rank-transformed vector [G]. For a vector $\mathbf{v}$ of length $d$, the rank $r_i$ of element $v_i$ is its position in the sorted order of $\mathbf{v}$ (1-indexed) [G]. Ties are handled by averaging the ranks of the tied values [G].
2. **Compute Pearson Correlation on Ranks:** Calculate the Pearson correlation coefficient on the rank-transformed vectors $R(\mathbf{z}_{render})$ and $R(\mathbf{z}_{target})$ [S1, unofficial].

**Formula:**
Let $r_{i}$ be the rank of the $i$-th element in $\mathbf{z}_{render}$ and $s_{i}$ be the rank of the $i$-th element in $\mathbf{z}_{target}$ [S1, unofficial]. The Spearman correlation coefficient $\rho_S$ is defined as:

$$
\rho_S = \frac{\sum_{i=1}^d (r_i - \bar{r})(s_i - \bar{s})}{\sqrt{\sum_{i=1}^d (r_i - \bar{r})^2} \sqrt{\sum_{i=1}^d (s_i - \bar{s})^2}}
$$

where $\bar{r}$ and $\bar{s}$ are the mean ranks of the respective vectors [S1, unofficial].

**Parameters:**
- Dimension $d$: The dimensionality of the feature vectors $\mathbf{z}_{render}, \mathbf{z}_{target} \in \mathbb{R}^d$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Ties:** If feature values are not distinct, rank ties occur [G]. Standard practice is to assign the average of the ranks that would have been assigned to the tied values [G].
- **Zero Variance:** If all values in a rank-transformed vector are identical, the denominator becomes zero and the correlation is undefined [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def spearman_correlation(z_render, z_target):
    """
    Compute Spearman rank correlation between two feature vectors.
    
    Args:
        z_render: List or array of floats, length d.
        z_target: List or array of floats, length d.
        
    Returns:
        float: Spearman correlation coefficient.
    """
    d = len(z_render)
    if d != len(z_target):
        raise ValueError("Vectors must have the same length")
    
    # Step 1: Rank transformation
    ranks_render = get_ranks(z_render)
    ranks_target = get_ranks(z_target)
    
    # Step 2: Compute Pearson correlation on ranks
    mean_r = sum(ranks_render) / d
    mean_s = sum(ranks_target) / d
    
    numerator = 0.0
    denom_r = 0.0
    denom_s = 0.0
    
    for i in range(d):
        r_i = ranks_render[i]
        s_i = ranks_target[i]
        
        diff_r = r_i - mean_r
        diff_s = s_i - mean_s
        
        numerator += diff_r * diff_s
        denom_r += diff_r ** 2
        denom_s += diff_s ** 2
        
    if denom_r == 0 or denom_s == 0:
        return float('nan')  # Undefined correlation
        
    return numerator / (math.sqrt(denom_r) * math.sqrt(denom_s))

def get_ranks(values):
    """
    Compute ranks for a list of values, handling ties by averaging.
    
    Args:
        values: List or array of floats.
        
    Returns:
        List of floats: Ranks (1-indexed).
    """
    n = len(values)
    # Create list of (value, original_index)
    indexed_values = [(v, i) for i, v in enumerate(values)]
    # Sort by value
    indexed_values.sort(key=lambda x: x[0])
    
    ranks = [0.0] * n
    
    i = 0
    while i < n:
        # Find the end of the current tie group
        j = i
        while j < n and indexed_values[j][0] == indexed_values[i][0]:
            j += 1
        
        # Average rank for the group [i, j)
        # Ranks are 1-indexed: i+1 to j
        avg_rank = (i + 1 + j) / 2.0
        
        for k in range(i, j):
            original_index = indexed_values[k][1]
            ranks[original_index] = avg_rank
            
        i = j
        
    return ranks
```

## Subtopics

### Partial Spearman Correlation
A statistical method to determine if the association between cross-seed instability ($\sigma_{ens}$) and ensemble mean error ($\epsilon_{mean}$) persists after controlling for an oracle inverse-emissivity proxy ($\bar{E}$), treating low-emissivity regions as a signal-strength confound [S2, unofficial]. It involves rank-transforming the variables $\sigma_{ens}$, $\epsilon_{mean}$, and $\bar{E}$, then computing the standard partial Pearson correlation on the rank-transformed variables [S2, unofficial]. The formula is:
$$
\rho(\sigma_{ens}, \epsilon_{mean} | \bar{E}) = \frac{\rho(\sigma_{ens}, \epsilon_{mean}) - \rho(\sigma_{ens}, \bar{E})\rho(\bar{E}, \epsilon_{mean})}{\sqrt{(1 - \rho^2(\sigma_{ens}, \bar{E}))(1 - \rho^2(\bar{E}, \epsilon_{mean}))}}
$$
[S2, unofficial]. The baseline signal-strength confound proxy is computed as $\bar{E} = 1/E$, where $E > 0$ is the total local emissivity summed over all spectral channels [S2, unofficial]. In mismatch conditions, the nominal, unscaled Ground Truth (GT) emissivity is intentionally retained for $\bar{E}$ to ensure it remains an oracle probe of the underlying physical signal rather than an observation-consistent proxy [S2, unofficial]. This method was evaluated on a 30×18×8 longitude-latitude-radius grid, with radial coordinates spanning 1.05-3 R⊙ [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Strengths and Limitations:** Not given in the sources [G].
- **When to use/not to use:** Not given in the sources [G].

## Background
Spearman correlation is the rank-based (monotonic) counterpart of Pearson correlation [S1, unofficial]. In the context of volume rendering and feature-based classification, it is used to probe the equivalence of feature representations, particularly when non-linear distortions are expected [S1, unofficial].

## Sources
[S1] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
[S2] Image Fidelity is Not Field Fidelity: Joint Thermodynamic Reconstruction and Error Localization in Neural Tomography, https://doi.org/10.48550/arxiv.2609.28868, fetched 2026-10-26 (unofficial)
