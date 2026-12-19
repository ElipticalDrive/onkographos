# Incremental Subrange Integration


## Overview
Incremental Subrange Integration is an algorithm for computing the exact $n \times n$ pre-integration lookup table in $O(n^2)$ time, avoiding the $O(n^3)$ cost of brute-force integration [S1]. It solves the problem that standard incremental composition fails because the non-linear opacity correction depends on the number of composited intervals $|j-i|$, which varies across the lookup table [S1]. Unlike brute-force methods, it reuses previously computed subrange integrals by organizing them along diagonals where $|j-i|$ is constant [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A transfer function with $n_t$ entries (sample values).
*   **Output:** An $n \times n$ pre-integration lookup table, where $n$ is typically equal to or a small constant factor of $n_t$ [S1].

**Data Structures:**
*   **Lookup Table:** An $n \times n$ matrix storing pre-integrated color and opacity values for all pairs of transfer function endpoints $(i, j)$ [S1].
*   **Subrange-Integral Table:** For each diagonal of length $n_r$ (where $n_r = |j-i|$), a table is constructed to store intermediate integration results [S1].
    *   The transfer function (size $n_t$) is separated into bins of length $n_r$ [S1].
    *   Each bin stores $2n_r$ integration values: computed incrementally from left-to-right and right-to-left [S1].
    *   Total entries per sub-integral table: $O(n_t)$ [S1].

**Formulas:**
The core challenge is the non-linear opacity correction required when compositing intervals of different lengths [S1]. The opacity value from the transfer function ($\alpha_{\text{from xfer func}}$) represents opacity per unit in world space [S1]. To composite it correctly over a range of $|j-i|$ intervals with world-space sampling slab width $\Delta$, the opacity must be corrected before compositing [S1]:

$$
\alpha_{\text{for compositing}} = 1 - (1 - \alpha_{\text{from xfer func}})^{\frac{\Delta}{|j - i|}}
$$

This correction must be applied to the $\alpha$ values before compositing; it cannot be applied to a composited sequence of color values [S1].

**Steps:**
1.  **Diagonal Processing:** Iterate through all $2n$ diagonals of the $n \times n$ lookup table. Each diagonal corresponds to a fixed difference $n_r = |j - i|$ [S1].
2.  **Bin Construction:** For a diagonal of length $n_r$, divide the transfer function into bins of length $n_r$ [S1].
3.  **Subrange Computation:** For each bin, compute subrange integrals incrementally:
    *   **Left-hand subrange:** Start with a subrange $i \rightarrow x$. Expand it to $i \rightarrow (x + 1)$ by compositing a new value behind it (using the corrected opacity) [S1].
    *   **Right-hand subrange:** Start with a subrange $x \rightarrow j$. Expand it to $(x - 1) \rightarrow j$ by compositing one value in the front (using the corrected opacity) [S1].
    *   Store the $2n_r$ intermediate results in the sub-integral table for this bin [S1].
4.  **Bin Composition:** Composite two subrange-integral pairs from adjacent bins to construct the final integral of length $n_r$ for the diagonal [S1].
5.  **Reverse Direction:** For entries where $i > j$ (below the main diagonal), reverse the view direction. Compute integrals and composite operations in the opposite direction (back-to-front) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_preintegration_table(tf, n, delta):
    """
    Computes the n x n pre-integration lookup table using incremental subrange integration.
    
    Args:
        tf: List of (color, opacity) tuples, size n.
        n: Dimension of the lookup table and number of transfer function entries.
        delta: World-space sampling slab width.
        
    Returns:
        lookup_table: n x n matrix of (color, opacity) tuples.
    """
    lookup_table = [[None] * n for _ in range(n)]
    
    # Iterate over all diagonals defined by the difference dr = j - i
    for dr in range(-(n - 1), n):
        nr = abs(dr)
        
        # Handle diagonal elements (i == j)
        if nr == 0:
            for i in range(n):
                lookup_table[i][i] = tf[i]
            continue
            
        # Compute bin integrals for this diagonal length
        num_bins = (n + nr - 1) // nr
        bins = []
        
        for b in range(num_bins):
            start = b * nr
            end = min(start + nr, n)
            size = end - start
            
            # Left-to-right integration for the entire bin
            c_lr, a_lr = tf[start]
            a_corr = 1 - (1 - a_lr) ** (delta / nr)
            for k in range(1, size):
                nc, na = tf[start + k]
                na_corr = 1 - (1 - na) ** (delta / nr)
                a_lr = a_lr + (1 - a_lr) * na_corr
                c_lr = c_lr + (1 - a_lr) * nc * na_corr
            left_val = (c_lr, a_lr)
            
            # Right-to-left integration for the entire bin
            c_rl, a_rl = tf[end - 1]
            a_corr = 1 - (1 - a_rl) ** (delta / nr)
            for k in range(1, size):
                nc, na = tf[end - 1 - k]
                na_corr = 1 - (1 - na) ** (delta / nr)
                a_rl = na_corr + (1 - na_corr) * a_rl
                c_rl = nc * na_corr + (1 - na_corr) * c_rl
            right_val = (c_rl, a_rl)
                
            bins.append({'left': left_val, 'right': right_val})
            
        # Fill the diagonal using pre-computed bin integrals
        for i in range(n):
            j = i + dr
            if not (0 <= j < n):
                continue
                
            b_i = i // nr
            b_j = j // nr
            
            if b_i == b_j:
                # Range lies within a single bin
                lookup_table[i][j] = bins[b_i]['left']
            else:
                # Range spans two adjacent bins
                c1, a1 = bins[b_i]['right']
                c2, a2 = bins[b_j]['left']
                
                # Composite front (left_bin) and back (right_bin)
                new_a = a1 + (1 - a1) * a2
                new_c = c1 + (1 - a1) * c2 * a2
                lookup_table[i][j] = (new_c, new_a)
                
    return lookup_table
```

**Parameters:**
*   $n$: Number of sample values (transfer function entries) [S1].
*   $\Delta$: World-space sampling slab width [S1].

**Edge Cases and Pitfalls:**
*   **Non-linear Opacity Correction:** Simple addition of new intervals to previously computed integrals is invalid because the opacity scaling depends on $|j-i|$. If the number of ranges changes, the scaling for previously computed color values becomes incorrect [S1].
*   **Ordering Problems:** Simplifying the integration to occur within a single sampling slab can cause ordering problems, especially with multiple spikes in the transfer function (e.g., thin "isoslabs") [S1].
*   **Below Diagonal:** For $i > j$, the view direction must be reversed, and compositing must be performed in the opposite direction [S1].

## Subtopics

### [Weighted Lookup Table Computation](23830-weighted-lookup-table-computation.md)
A method for generating pre-integrated lookup tables that incorporate lighting effects by applying spatially varying scaling functions to transfer function colors. It uses Incremental Subrange Integration as a first step to compute the base tables in $O(n^2)$ time, then combines three intermediate tables to handle linearly varying lighting.

## Operating characteristics
*   **Time Complexity:** $O(n^2)$ for an $n \times n$ lookup table, where $n$ is the number of sample values [S1]. This is a significant improvement over the $O(n^3)$ brute-force method [S1].
*   **Memory Complexity:** $O(n_t)$ per diagonal's subrange-integral table, where $n_t$ is the number of transfer function entries. Total memory is proportional to the number of diagonals times $n_t$, which is $O(n^2)$ overall [S1].
*   **Performance:** Allows interactive generation of lookup tables in software for transfer functions with a large number of entries, without approximation or hardware assistance [S1].
*   **Strengths:** Exact computation, no approximation, software-only implementation, interactive speed for large transfer functions [S1].
*   **Limitations:** Requires $O(n^2)$ memory for the lookup table and intermediate tables.

## Background
Incremental Subrange Integration was proposed by Roettger and Ertl in 2004 as part of their work on high-quality lighting and efficient pre-integration for volume rendering [S1]. It was introduced to address the computational bottleneck of generating pre-integration lookup tables for large transfer functions, which previously required $O(n^3)$ time or hardware assistance [S1]. The method is applicable to any pre-integrated rendering method, including cell projection, ray casting, and hardware-accelerated algorithms [S1].

## Sources
[S1] High-Quality Lighting and Efficient Pre-Integration for Volume Rendering, https://www.cs.ucdavis.edu/~ma/papers/vissym04a.pdf, fetched 2026-10-29
