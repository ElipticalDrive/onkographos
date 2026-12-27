# Weighted Lookup Table Computation

Also called: Back-weighted lookup tables, Front-weighted lookup tables

## Overview
Weighted Lookup Table Computation generates pre-integrated lookup tables for lighting effects (diffuse and specular) by applying spatially varying scaling functions (ramps) to transfer function colors during integration [S1]. Unlike standard pre-integration, where the lookup table entry depends only on the opacity values at the endpoints, weighted tables depend on the integration range $(i, j)$ [S1]. This dependency is resolved by computing three intermediate tables and combining them, allowing the method to run in $O(n^2)$ time [S1].

## How it works
**Inputs:**
- Transfer function size $n_t$ (number of bins) [S1].
- Pre-integration table size $n \times n$ [S1].
- Opacity values $\alpha_k$ and color values $C_k$ for each transfer function sample $k \in [0, n_t-1]$ [S1].

**Outputs:**
- Three intermediate lookup tables:
  1. $C^1$: Standard pre-integrated lookup table (unweighted) [S1].
  2. $C^G_{front}$: Table computed with a global ramp weighting function increasing from front to back (index $k$) [S1].
  3. $C^G_{back}$: Table computed with a global ramp weighting function decreasing from front to back (index $n_t - k$) [S1].
- Final weighted lookup tables $C^W$ derived from the intermediates [S1].

**Data Structures:**
- The lookup tables are 2D arrays of size $n \times n$ [S1]. Each entry $(i, j)$ stores a 3D color vector $(r, g, b)$ [S1].
- Intermediate tables store the same format but represent integrals with modified color weights [S1].

**Steps:**
1. **Compute Standard Table ($C^1$):**
   Run the standard incremental subrange integration algorithm on the original transfer function colors $C_k$ to populate $C^1$ [S1]. This represents the unweighted color value [S1].
2. **Compute Globally Ramped Tables ($C^G$):**
   - Create a modified transfer function where each color $C_k$ is multiplied by its index $k$ (for front-weighted) or $n_t - k$ (for back-weighted) [S1]. Opacity values are used as-is in the compositing formula [S1].
   - Run the standard incremental subrange integration algorithm on these modified colors to populate $C^G_{front}$ and $C^G_{back}$ respectively [S1].
3. **Compute Final Weighted Tables ($C^W$):**
   For each entry $(i, j)$ in the lookup table where $i < j$:
   - Calculate the weighted color using the formula:
     $$C_{i \rightarrow j}^W = \frac{C_{i \rightarrow j}^G - i C_{i \rightarrow j}^1}{j - i}$$
     where $C_{i \rightarrow j}^G$ is the value from the appropriate globally ramped table ($C^G_{front}$ or $C^G_{back}$ depending on the desired weighting direction), $C_{i \rightarrow j}^1$ is the value from the standard table, $i$ is the front sample index, and $j$ is the back sample index [S1].

**Formulas:**
The opacity factor $A_x$ for term $x$ in the integration sum is defined as [S1]:
$$A_x = (1 - \alpha_i)(1 - \alpha_{i+1})\dots(1 - \alpha_{x-1}) \alpha_x$$
The derivation relies on the fact that the desired weighted integral $C_{i \rightarrow j}^W$ with a local ramp $W(x) = \frac{x-i}{j-i}$ can be expressed as [S1]:
$$C_{i \rightarrow j}^W = \frac{1}{j-i} \sum_{x=i}^{j} (x-i) A_x C_x$$
This is equivalent to [S1]:
$$C_{i \rightarrow j}^W = \frac{1}{j-i} \left( \sum_{x=i}^{j} x A_x C_x - i \sum_{x=i}^{j} A_x C_x \right)$$
The first sum is $C_{i \rightarrow j}^G$ and the second is $C_{i \rightarrow j}^1$ [S1].

**Parameters:**
- $n_t$: Number of transfer function bins [S1].
- $n_r$: Number of samples per bin [S1].

**Edge Cases and Pitfalls:**
- Division by zero: If $i = j$, the denominator $j-i$ is zero. This case corresponds to a single-sample interval and should be handled separately or avoided by ensuring $i < j$ for weighted entries [G].
- Precision: The subtraction $C^G - i C^1$ may suffer from catastrophic cancellation if $i$ is large and $C^G \approx i C^1$. Use high-precision arithmetic if necessary [G].
- Lighting direction: Front-weighted tables are used when lighting varies from front to back; back-weighted when it varies from back to front [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_weighted_lookup_tables(transfer_function, n_r):
    """
    transfer_function: list of tuples (alpha, r, g, b) for each bin.
    n_r: number of samples per bin.
    Returns: weighted_lookup_table (n x n array of (r, g, b))
    """
    n_t = len(transfer_function)
    n = n_t // n_r

    def compute_preintegration(tf, n_r):
        """Standard incremental subrange integration for a single diagonal [G]."""
        size = len(tf) // n_r
        table = [[(0.0, 0.0, 0.0) for _ in range(size)] for _ in range(size)]
        for i in range(size):
            T = 1.0
            C_acc = (0.0, 0.0, 0.0)
            for j in range(i, size):
                for s in range(n_r):
                    alpha = tf[j * n_r + s][0]
                    color = tf[j * n_r + s][1:]
                    T *= (1.0 - alpha)
                    C_acc = (color[0] * alpha * T + C_acc[0] * (1.0 - alpha),
                             color[1] * alpha * T + C_acc[1] * (1.0 - alpha),
                             color[2] * alpha * T + C_acc[2] * (1.0 - alpha))
                table[i][j] = C_acc
        return table

    # Step 1: Compute standard table C^1
    C1 = compute_preintegration(transfer_function, n_r)

    # Step 2: Compute globally ramped tables C^G
    tf_front = [(alpha, r * k, g * k, b * k) for k, (alpha, r, g, b) in enumerate(transfer_function)]
    tf_back = [(alpha, r * (n_t - k), g * (n_t - k), b * (n_t - k)) for k, (alpha, r, g, b) in enumerate(transfer_function)]

    C_G_front = compute_preintegration(tf_front, n_r)
    C_G_back = compute_preintegration(tf_back, n_r)

    # Step 3: Compute final weighted tables
    weighted_table = [[(0.0, 0.0, 0.0) for _ in range(n)] for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            denom = j - i
            c1 = C1[i][j]
            c_g_f = C_G_front[i][j]
            c_g_b = C_G_back[i][j]

            # Front-weighted
            weighted_table[i][j] = (
                (c_g_f[0] - i * c1[0]) / denom,
                (c_g_f[1] - i * c1[1]) / denom,
                (c_g_f[2] - i * c1[2]) / denom
            )
            # Back-weighted would use c_g_b similarly
    return weighted_table
```

## Operating characteristics
- **Time Complexity:** $O(n^2)$, where $n$ is the number of bins in the lookup table [S1]. This is because there are $2n$ diagonals in the $n \times n$ table, and each requires a single range-integral table computation of $O(n_t)$ operations, leading to $(2n_t)(2n) = O(n^2)$ total time [S1].
- **Memory Complexity:** Not given in the sources.
- **Performance:** The method allows interactive generation of lit pre-integration tables, similar to standard pre-integration [S1].
- **Strengths:** Incorporates lighting effects (diffuse and specular) into pre-integration, providing higher visual quality than unweighted pre-integration [S1].
- **Limitations:** More complex to implement than standard pre-integration due to the need for three intermediate tables and the combination step [S1]. The weighting function depends on the integration range, requiring the specific derivation to avoid $O(n^4)$ complexity [S1].

## Background
The method was introduced in the paper "High-Quality Lighting and Efficient Pre-Integration for Volume Rendering" by Ma et al. (2004) [S1]. It extends the concept of pre-integration to include lighting by applying scaling functions to transfer function colors during integration [S1]. The key insight is that the dependency of the weighting function on the integration range can be resolved using globally ramped intermediate tables, allowing efficient computation [S1].

## Sources
[S1] High-Quality Lighting and Efficient Pre-Integration for Volume Rendering, https://www.cs.ucdavis.edu/~ma/papers/vissym04a.pdf, fetched 2026-10-29
