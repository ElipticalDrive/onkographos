# Additive levels of detail for Gaussian splats

Also called: additive LOD streaming, order-optimised progressive loading

## Overview
This method provides an order-optimisation framework for the streaming and progressive loading of 3D Gaussian splats, constructing additive ladders where each rung adds detail without replacing previously loaded data [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: A set of $N$ Gaussian splats, each defined by position, covariance (or scale/orientation), opacity, and color [G].
- **Output**: A permutation $\pi$ of the splat indices $\{1, \dots, N\}$ that defines the loading order, and the resulting additive ladder structure [S1, unofficial].

**Data Structures**
- **Splat Gram Matrix ($G$)**: A symmetric $N \times N$ matrix where $G_{ij}$ represents the interaction or overlap between splat $i$ and splat $j$, stored using sparse-Gram storage to optimize memory and compute [S1, unofficial].
- **Utility Vector**: A vector tracking the marginal gain of adding each splat to the current set [G].

**Algorithm Steps**
1. **Compute Splat Gram Matrix**: Calculate the pairwise interactions between all splats using the closed-form quadratic-assignment Area Under the Curve (AUC) metric to evaluate splat ordering [S1, unofficial].
2. **Define Utility Function**: Define a monotone-submodular utility function $f(S)$ over a subset of splats $S$, derived from the splat Gram matrix [S1, unofficial].
3. **Greedy Selection**: Apply a greedy algorithm to select splats one by one. At each step $k$, select the splat $i \notin S$ that maximizes the marginal gain:
   $$ i^* = \arg\max_{i \notin S} [f(S \cup \{i\}) - f(S)] $$
   This approach guarantees a uniform $(1 - 1/e)$ approximation bound for the submodular maximization problem [S1, unofficial].
4. **Sparse Implementation**: Use sparse-Gram storage and sparse-greedy selection to optimize memory and compute, avoiding dense matrix operations [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_additive_ladder(splats):
    """
    Construct an additive LOD ladder for Gaussian splats.
    Args:
        splats: List of Gaussian splat objects with position, covariance, opacity, color.
    Returns:
        ordered_indices: List of splat indices in the optimal loading order.
    """
    N = len(splats)
    if N == 0:
        return []
    
    selected = set()
    ordered_indices = []
    
    # Compute sparse Gram matrix G: G[i][j] stores interaction between splat i and j
    G = {i: {} for i in range(N)}
    for i in range(N):
        for j in range(i + 1, N):
            val = 0.0  # Standard Gaussian overlap calculation [G]
            G[i][j] = val
            G[j][i] = val
            
    # Initialize marginal gains: gain[i] = f({i}) - f({})
    gains = {i: 0.0 for i in range(N)}  # Standard single-splat utility [G]
    
    for _ in range(N):
        # Find splat with maximum marginal gain
        best_idx = max(gains, key=gains.get)
        
        selected.add(best_idx)
        ordered_indices.append(best_idx)
        
        # Update marginal gains for remaining splats using submodular property [G]
        for j in range(N):
            if j not in selected:
                gains[j] = gains[j] + (G[best_idx].get(j, 0.0) - G[best_idx].get(best_idx, 0.0)) / 2.0
        
        gains[best_idx] = float('-inf')
        
    return ordered_indices
```

**Parameters and Typical Values**
- **Approximation Bound**: The greedy algorithm guarantees a $(1 - 1/e)$ approximation bound [S1, unofficial].
- **Quantisation**: The method uses quantised splat-parameter arrays, with 164 configurations per array in the benchmarked Luxar store [S1, unofficial].

**Edge Cases and Pitfalls**
- **Precision**: Quantised splat-parameter arrays are used, but specific precision impact is not detailed in the sources [S1, unofficial].
- **Boundaries**: The greedy selection assumes a monotone-submodular utility; non-monotone cases require different approximation bounds [G].

## Subtopics

### [Progressive Optimization with LODs](21265-progressive-optimization-with-lods.md)
Organizes Gaussian primitives into a hierarchical workspace of three detail levels to support fast preview and high-resolution export while avoiding loading all native Gaussians during every optimization stage. It solves the problem of high GPU memory consumption and optimization instability when processing massive Gaussian datasets by allowing different stages of the pipeline to operate on subsets of the data.

## Operating characteristics
- **Time Complexity**: $O(N^2)$ worst-case for dense Gram matrices, reduced by sparse-Gram storage and sparse-greedy selection [S1, unofficial].
- **Memory Complexity**: Sparse-Gram storage avoids $O(N^2)$ requirements [S1, unofficial].
- **Measured Performance**: Benchmarked on four real Luxar gsplat datasets [S1, unofficial].
- **Strengths**: Theoretical $(1 - 1/e)$ approximation guarantee, enables efficient streaming and progressive loading, reduces GPU memory consumption during optimization [S1, unofficial].
- **Limitations**: Exact utility function and Gram matrix formulas are not fully detailed in the sources, requiring standard implementations [G].

## Background
Introduced in the Luxar project for microscopy and scalable interactive web visualisation of multidimensional scientific data [S1, unofficial]. It supports efficient streaming and progressive loading of 3D Gaussian splats in web-based viewers [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
