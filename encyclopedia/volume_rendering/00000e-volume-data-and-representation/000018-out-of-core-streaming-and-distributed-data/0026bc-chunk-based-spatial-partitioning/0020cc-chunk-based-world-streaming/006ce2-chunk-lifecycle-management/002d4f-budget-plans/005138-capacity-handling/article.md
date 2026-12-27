# Capacity Handling

Also called: Block Quota Rounding, Budget Assignment, Integer Budget Allocation

## Overview
Capacity Handling is the procedure that determines the retention quota $K_b$ for each block based on diagonal scores $D_i$, smoothed to reduce disparity [S1, unofficial]. It converts continuous block quotas from Equation (5) into integer budgets $K_b$ that sum exactly to $K$ while respecting block capacities $n_b$ [S1, unofficial]. It sets itself apart from simple rounding or stochastic sampling by using a multi-pass largest-remainder algorithm that explicitly handles capacity clipping [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:**
    *   $K$: Target total retained Gaussian count [S1, unofficial].
    *   $\tilde{K}_b$: Continuous quota for block $b$ derived from logarithmic smoothing [S1, unofficial].
    *   $n_b$: Capacity (number of Gaussians) of block $b$ [S1, unofficial].
    *   $B$: Total number of blocks [S1, unofficial].
*   **Output:**
    *   $K_b$: Integer budget for block $b$, where $0 \le K_b \le n_b$ and $\sum_{b=1}^B K_b = K$ [S1, unofficial].

**Data Structures:**
*   The algorithm uses parallel arrays indexed by block ID to store continuous quotas, block capacities, integer budgets, and fractional residuals [S1, unofficial].

**Steps:**
1.  **Clip and Initialize:** For each block $b$, clip the continuous quota $\tilde{K}_b$ to the valid range $[0, n_b]$ and initialize the integer budget $K_b$ to the floor of the clipped value [S1, unofficial]:
    $$ \hat{K}_b = \min\{n_b, \max(0, \tilde{K}_b)\} $$
    $$ K_b \leftarrow \lfloor \hat{K}_b \rfloor $$
2.  **Compute Deficit and Residuals:** Calculate the remaining budget $H$ and the fractional residuals $f_b$ for each block [S1, unofficial]:
    $$ H = K - \sum_{b=1}^B K_b $$
    $$ f_b = \hat{K}_b - K_b $$
3.  **Iterative Allocation:** While $H > 0$:
    *   Identify eligible blocks: those where $K_b < n_b$ [S1, unofficial].
    *   Sort eligible blocks by descending $f_b$, breaking ties by ascending block index [S1, unofficial].
    *   Determine the number of units to distribute in this pass: $u = \min(H, \text{number of eligible blocks})$ [S1, unofficial].
    *   Increment $K_b$ by 1 for the first $u$ blocks in the sorted list [S1, unofficial].
    *   Update $H \leftarrow H - u$ and decrement $f_b$ by 1 for each allocated block [S1, unofficial].
    *   Repeat until $H = 0$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def capacity_handling(K, continuous_quotas, block_capacities):
    """
    Converts continuous quotas to integer budgets respecting capacities.
    
    Args:
        K (int): Target total retained count.
        continuous_quotas (list[float]): Continuous quotas K_tilde_b for each block.
        block_capacities (list[int]): Capacities n_b for each block.
        
    Returns:
        list[int]: Integer budgets K_b for each block.
    """
    B = len(block_capacities)
    K_int = [0] * B
    
    # Step 1: Clip and Initialize
    clipped_quotas = [0.0] * B
    for b in range(B):
        val = continuous_quotas[b]
        if val < 0:
            val = 0.0
        elif val > block_capacities[b]:
            val = float(block_capacities[b])
        clipped_quotas[b] = val
        K_int[b] = int(val)  # Floor for positive values
        
    # Step 2: Compute Deficit and Residuals
    current_sum = sum(K_int)
    H = K - current_sum
    residuals = [clipped_quotas[b] - K_int[b] for b in range(B)]
    
    # Step 3: Iterative Allocation
    while H > 0:
        # Identify eligible blocks: K_b < n_b
        eligible_indices = [b for b in range(B) if K_int[b] < block_capacities[b]]
        
        if not eligible_indices:
            break  # No eligible blocks remain; H should be 0 if K <= sum(n_b)
            
        # Sort by descending residual, then ascending block index
        eligible_indices.sort(key=lambda b: b)
        eligible_indices.sort(key=lambda b: residuals[b], reverse=True)
        
        # Number of units to give
        u = min(H, len(eligible_indices))
        
        # Distribute units
        for i in range(u):
            b = eligible_indices[i]
            K_int[b] += 1
            residuals[b] -= 1
            H -= 1
            
    return K_int
```

**Parameters:**
*   $K$: Target retained count [S1, unofficial].
*   $\tilde{K}_b$: Continuous block quota from logarithmic smoothing [S1, unofficial].
*   $n_b$: Block capacity [S1, unofficial].

**Edge Cases and Pitfalls:**
*   If no quota is clipped, one pass reduces to largest-remainder rounding [S1, unofficial].
*   Clipping can create a larger deficit, requiring multiple passes [S1, unofficial].
*   For $K = 0$ or disabled smoothing, the initial budgets are returned unchanged [S1, unofficial].

## Subtopics

### [Deterministic Integer Allocation](16520-deterministic-integer-allocation.md)
Deterministic Integer Allocation converts continuous expected Gaussian counts $B p_n$ into integer allocations $k_n^\bullet$ for $N$ anchors, ensuring the total count sums exactly to a budget $B$ without sorting or handling ties. It sets itself apart from stochastic multinomial sampling by providing a deterministic, tie-free result with $O(N)$ complexity, relying on a fixed phase to eliminate variance while maintaining the expected value property.

## Operating characteristics

## Background
Capacity Handling is part of the SplatQ method, introduced in "SplatQ: Interaction-Aware Pruning of 3D Gaussian Splatting via Quadratic Selection" [S1, unofficial].

## Sources
[S1] SplatQ: Interaction-Aware Pruning of 3D Gaussian Splatting via Quadratic Selection, https://arxiv.org/abs/2610.13503, fetched 2026-10-29 (unofficial)
