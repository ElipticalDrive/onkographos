# BACON-based Nesting
## Overview
BACON-based Nesting is a method to create a sequence of nested neural Signed Distance Functions (SDFs) by leveraging the inherent levels of detail (LODs) of a BACON network [S1, unofficial]. It solves the problem of generating a hierarchy of SDFs sorted by inference time and geometric detail without requiring separate training runs for each level [S1, unofficial]. Unlike [MLP Capacity-based Nesting](24488-mlp-capacity-based-nesting.md), which relies on spectral bias across distinct MLPs, this method exploits the multiresolution architecture of BACON to define a single network that naturally produces nested neighborhoods [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A trained BACON network with $m$ levels of detail (LODs). Let $f_{\theta_j}: \mathbb{R}^3 \rightarrow \mathbb{R}$ denote the SDF function for the $j$-th LOD, where $j \in \{1, \dots, m\}$ [S1, unofficial].
- **Output:** A sequence of nested SDFs $f_{\theta_1} \triangleright \dots \triangleright f_{\theta_m}$ and a set of thresholds $\delta_i$ that guarantee the nesting condition [S1, unofficial].

**Data Structures:** Not given in the sources. [S1, unofficial][S2]

**Parameters:**
- $\epsilon$: A small positive number added to the infinity norm difference to ensure strict inequality for the nesting condition [S1, unofficial]. Value: Not given in the sources. [S1, unofficial][S2]

**Steps:**
1. Let $f_{\theta_j}$ be $m$ LODs of a BACON network [S1, unofficial].
2. Define $\varepsilon_j := |f_{\theta_j} - f_{\theta_{j-1}}|_\infty + \epsilon$, where $\epsilon > 0$ is a small number and $|f|_\infty = \sup \{|f(p)|; p \in \mathbb{R}^3\}$ [S1, unofficial].
3. Calculate thresholds $\delta_i$ using Proposition 1: $\delta_m = \varepsilon_m$ and $\delta_{i-1} := \delta_i + \varepsilon_i$ for $i = 2, \dots, m$ [S1, unofficial].
4. The sequence satisfies $f_{\theta_1} \triangleright \dots \triangleright f_{\theta_m}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_bacon_thresholds(f_theta, epsilon):
    """
    Compute nesting thresholds for a sequence of BACON LODs.
    
    Args:
        f_theta: List of m callable functions [f_1, ..., f_m] (0-indexed in Python).
        epsilon: Small positive scalar.
        
    Returns:
        deltas: List of m thresholds [delta_1, ..., delta_m].
    """
    m = len(f_theta)
    epsilons = [0.0] * (m + 1)  # 1-indexed for direct mapping to math notation
    
    # Step 1: Compute upper bounds epsilon_j for j=2..m
    # The sources do not specify how to compute the global supremum |f|_inf over R^3.
    # In practice, it must be approximated over a bounded domain [G].
    for j in range(2, m + 1):
        max_diff = 0.0
        # Approximate supremum over a bounded domain [G]
        for x in range(-10, 11):
            for y in range(-10, 11):
                for z in range(-10, 11):
                    p = (x * 0.1, y * 0.1, z * 0.1)
                    diff = abs(f_theta[j-1](p) - f_theta[j-2](p))
                    if diff > max_diff:
                        max_diff = diff
        epsilons[j] = max_diff + epsilon
        
    # Step 2: Calculate thresholds delta_i
    deltas = [0.0] * (m + 1)
    deltas[m] = epsilons[m]
    
    for i in range(m, 1, -1):
        deltas[i-1] = deltas[i] + epsilons[i]
        
    return deltas[1:]  # Return 1-indexed list [delta_1, ..., delta_m]
```

**Edge Cases and Pitfalls:**
- **Infinity Norm Computation:** The definition of $\varepsilon_j$ relies on the global supremum $|f|_\infty$ over $\mathbb{R}^3$ [S1, unofficial]. Computing this exactly is intractable; in practice, it must be approximated over a bounded domain, which may yield loose bounds if the domain is not chosen carefully [G].

## Subtopics

### BANF
BANF is a technique that builds on BACON but uses filtering during optimization, allowing for a band-limited frequency decomposition [S2]. This allows the application of SDF to have an SDF in multiple levels of detail [S2]. It addresses the issue of undesirable visual artifacts from high-frequency details that can arise in standard BACON applications [S2].

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources. [S1, unofficial][S2]

**Measured Performance:** Not given in the sources. [S1, unofficial][S2]

**Strengths and Limitations:**
- **Strengths:** Natural sorting by inference time; theoretically guaranteed nesting via calculated thresholds [S1, unofficial].
- **Limitations:** Requires a BACON network architecture; computation of infinity norms for threshold calculation is non-trivial and may require approximation [G].

**When to Use:** Use when a BACON network is already available or when the multiresolution nature of BACON is beneficial for the application [G].

**When Not to Use:** Use [MLP Capacity-based Nesting](24488-mlp-capacity-based-nesting.md) if a standard MLP architecture is required or if BACON is not applicable [G]. Use BANF if band-limited frequency decomposition is needed to avoid high-frequency artifacts [S2].

## Background
BACON-based Nesting was introduced in the paper "Neural Implicit Mapping via Nested Neighborhoods" [S1, unofficial]. It leverages the BACON network, a multiresolution neural network for representing SDFs [S1, unofficial]. The theoretical foundation is provided by Proposition 1, which establishes the conditions for nesting based on the infinity norm differences between LODs [S1, unofficial].

## Sources
[S1] Neural Implicit Mapping via Nested Neighborhoods, https://arxiv.org/abs/2201.09147v2, fetched 2026-10-26 (unofficial)
[S2] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
