# Additive levels of detail for Gaussian splats

Also called: additive LOD streaming, order-optimised progressive loading

## Overview
This method provides an order-optimisation framework for the streaming and progressive loading of Gaussian splats [S1, unofficial]. It solves the problem of managing large-scale Gaussian datasets by building additive ladders where each rung adds detail without replacing previously loaded data [S1, unofficial]. Unlike substitutive LOD methods, it accumulates splats in a fixed priority order to enable efficient progressive rendering [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: A set of Gaussian splats [S1, unofficial].
- **Output**: A prioritized permutation of splats defining the loading order, and additive ladders (prefixes of the permutation) for streaming [S1, unofficial].

**Data Structures**
- **Splat Gram Matrix**: A matrix representing pairwise interactions used to compute a monotone-submodular utility function [S1, unofficial].
- **Sparse-Gram Storage**: A compressed representation of the Gram matrix that retains only significant interactions to optimize memory and compute [S1, unofficial].

**Algorithm Steps**
1. Compute a closed-form quadratic-assignment AUC to evaluate splat ordering [S1, unofficial].
2. Calculate a monotone-submodular utility function on the splat Gram matrix [S1, unofficial].
3. Apply a greedy selection algorithm that guarantees a uniform $(1 - 1/e)$ approximation bound [S1, unofficial].
4. Implement using sparse-Gram storage and sparse-greedy selection to optimize memory and compute [S1, unofficial].
5. Generate additive ladders by taking prefixes of the ordered set [S1, unofficial].

**Formulas**
Not given in the sources.

**Parameters**
Not given in the sources.

**Edge Cases and Pitfalls**
Not given in the sources.

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_additive_lod(splats, gram_matrix, threshold=0.0):
    """
    Construct additive LOD ladder for Gaussian splats using sparse-greedy selection.
    splats: List of splat indices [0, N-1].
    gram_matrix: Sparse dict mapping (i, j) tuples to interaction values.
    threshold: Minimum marginal gain to stop early.
    Returns: List of sets representing ladder rungs.
    """
    N = len(splats)
    selected = set()
    remaining = set(range(N))
    ladders = []
    
    while remaining:
        best_gain = -1.0
        best_idx = -1
        
        for idx in remaining:
            # Marginal gain: utility(S U {idx}) - utility(S)
            # For submodular set functions on a Gram matrix, this is typically
            # the sum of interactions between idx and selected, plus self-interaction.
            gain = gram_matrix.get((idx, idx), 0.0)
            for s_idx in selected:
                gain += gram_matrix.get((idx, s_idx), 0.0) + gram_matrix.get((s_idx, idx), 0.0)
            
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
        
        if best_gain < threshold:
            break
            
        selected.add(best_idx)
        remaining.remove(best_idx)
        ladders.append(set(selected))
        
    return ladders
```
*(Note: Exact closed-form quadratic-assignment AUC formula not provided in sources [S1, unofficial].)*

## Subtopics

### [Progressive Optimization with LODs](21265-progressive-optimization-with-lods.md)
Organizes splats into low, mid, and high-resolution ladders for optimization stability, integrating ERP-aware differentiable rendering into the optimization loop. Choose when you need to optimize large datasets efficiently rather than just stream them.

### [Level-of-Detail Grammar](3113-level-of-detail-grammar.md)
Defines a grammar for generating LOD variants. Choose when you need structured, rule-based LOD generation.

### [Dynamic Loading and Progressive Update](4577-dynamic-loading-and-progressive-update.md)
Focuses on dynamic updates and progressive refinement during runtime. Choose when the scene changes frequently.

### [CP-LOD (Coverage-Preserving Prefix LOD)](9646-cp-lod-coverage-preserving-prefix-lod.md)
Preserves coverage metrics in prefix LODs. Choose when visual fidelity of coverage is critical.

## Operating characteristics
- **Time and Memory Complexity**: Sparse-Gram storage and sparse-greedy selection optimize memory and compute [S1, unofficial]. Exact complexity bounds are not given in the sources.
- **Performance**: Benchmarked on four real Luxar gsplat datasets [S1, unofficial].
- **Strengths**: Guarantees a uniform $(1 - 1/e)$ approximation bound for the ordering problem [S1, unofficial].
- **Limitations**: Not given in the sources.

## Background
The method originates from the Luxar project, which focuses on Gaussian splatting for microscopy and scalable interactive web visualization of multidimensional scientific data [S1, unofficial]. It was developed as a companion theory document to the main Luxar text, addressing the need for efficient streaming of large Gaussian datasets [S1, unofficial]. The approach leverages submodular optimization theory, specifically the greedy algorithm's approximation guarantee for monotone submodular functions, to solve the splat ordering problem [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
