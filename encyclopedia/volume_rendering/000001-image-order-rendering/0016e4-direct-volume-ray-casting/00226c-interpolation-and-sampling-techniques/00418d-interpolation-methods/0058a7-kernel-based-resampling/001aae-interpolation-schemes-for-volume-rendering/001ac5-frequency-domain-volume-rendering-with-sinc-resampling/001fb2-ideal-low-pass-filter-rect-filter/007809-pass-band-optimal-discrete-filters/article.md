# Pass-Band Optimal Discrete Filters

Also called: Hsu and Marzetta filters, Pass-band Optimal Filters

## Overview
Pass-band optimal discrete filters are a family of separable interpolation kernels designed to minimize smoothing artifacts for specific, fixed interpolation offsets [S1]. Unlike continuous filters that define a single shape, these filters are constructed by optimizing discrete weight sets for specific sample displacements and interpolating between them [S1]. They are distinguished from their parent [Ideal Low-Pass Filter (Rect Filter)](2085-ideal-low-pass-filter-rect-filter.md) by their practical optimization for discrete data, trading off stop-band performance (postaliasing) for superior pass-band fidelity [S1].

## How it works
**Inputs:**
*   Target interpolation offset $o \in [0, 1]$ [S1].
*   Filter length $N$ (must be odd) [S1].
*   Pass-band cutoff frequency $f_m$ [S1].

**Outputs:**
*   A set of interpolation weights for resampling data at offset $o$ [G].

**Data Structures:**
The method relies on precomputed discrete filters [S1]. For a given offset $o$, the filter is defined by a sequence of weights $w_i$ corresponding to sample indices relative to the target position [G].

**Steps:**
1.  **Precomputation (Offline):**
    1.  Define a range of discrete offsets spanning $[0, 1]$ [S1].
    2.  For each discrete offset $o_k$, solve a weighted Chebyshev minimization problem [S1]. The objective is to find a discrete filter $W$ whose Fourier transform $H(f)$ minimizes the weighted departure from the ideal low-pass response up to frequency $f_m < f_N$ [S1].
    3.  Store the resulting optimal weight vectors for each $o_k$ [G].
    4.  Construct a continuous filter function by interpolating between the adjacent precomputed discrete filters [S1].
2.  **Runtime Interpolation:**
    1.  Determine the fractional interpolation offset $o$ for the target sample position relative to the grid [G].
    2.  Identify the two precomputed discrete filters corresponding to the offsets bracketing $o$ (i.e., $o_k \le o < o_{k+1}$) [S1].
    3.  Interpolate the weights from these two filters to obtain the final weight set for offset $o$ [S1].
    4.  Apply the weights to the neighboring sample points to compute the resampled value [G].

**Parameters:**
*   $f_m$: The frequency up to which the filter approximates the ideal response. Typical values are $f_m = 0.3$ for 5-point filters and $f_m = 0.4$ for 9-point filters [S1].
*   $N$: Filter length. Must be odd [S1].

**Pitfalls:**
*   **Asymmetry:** The design method handles only odd-length discrete filters, resulting in asymmetric underlying continuous filters [S1].
*   **Postaliasing:** The design process ignores postaliasing (stop-band behavior), leading to relatively poor performance in the stop band [S1].
*   **Gradient Calculation:** The filters are more difficult to calculate and manipulate for derivatives than standard continuous filters [S1].
*   **Fixed Offset Optimization:** Performance is optimal only at the specific offsets for which the discrete filters were designed [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_optimal_filters(offsets, filter_length, f_m):
    """
    Precompute optimal discrete filters for a sequence of offsets.
    offsets: list of floats in [0, 1]
    filter_length: int, must be odd
    f_m: float, pass-band cutoff frequency
    Returns: list of weight vectors, one per offset
    """
    optimal_filters = []
    for o in offsets:
        # Step not given in sources: solve weighted Chebyshev minimization program
        # to find filter W minimizing departure from ideal low-pass up to f_m
        weights = solve_chebyshev_minimization(o, filter_length, f_m)
        optimal_filters.append(weights)
    return optimal_filters

def get_interpolated_weights(offset, optimal_filters, offset_step):
    """
    Retrieve interpolated weights for a given fractional offset.
    offset: float in [0, 1]
    optimal_filters: list of precomputed weight vectors
    offset_step: float, step size between precomputed offsets
    """
    idx = int(offset / offset_step)
    frac = (offset / offset_step) - idx
    
    w_low = optimal_filters[idx]
    w_high = optimal_filters[min(idx + 1, len(optimal_filters) - 1)]
    
    return [w_low[i] * (1.0 - frac) + w_high[i] * frac for i in range(len(w_low))]

def resample_1d(data, target_pos, optimal_filters, offset_step):
    """
    Resample a 1D signal at a specific target position.
    """
    grid_pos = int(target_pos)
    offset = target_pos - grid_pos
    
    weights = get_interpolated_weights(offset, optimal_filters, offset_step)
    
    # Apply weights to neighboring samples
    result = 0.0
    for i, w in enumerate(weights):
        result += data[grid_pos + i] * w
    return result
```

## Operating characteristics
*   **Time Complexity:** The 5-point optimal filter is approximately twice the cost of cubic filters in an $O(r^3)$ algorithm [S1]. The 9-point filter is comparable in cost to a windowed sinc filter of radius 4.78 [S1]. Both are roughly two orders of magnitude more expensive than trilinear interpolation [S1].
*   **Memory Complexity:** Requires storage for precomputed filter weights for each offset step [G]. The size depends on the filter length $N$ and the number of offset steps [G].
*   **Strengths:** Excellent pass-band performance with minimal smoothing [S1]. Ideal for applications where preserving high-frequency detail is critical and postaliasing is less of a concern [S1].
*   **Limitations:** Poor stop-band performance (postaliasing) [S1]. Asymmetric filters [S1]. Difficult to compute gradients [S1]. Not recommended for general-purpose reconstruction where aliasing artifacts are visible [S1].
*   **When to use:** Image and volume resampling at a fixed offset when minimal smoothing is the primary goal [S1].
*   **When not to use:** General-purpose volume rendering where aliasing artifacts are unacceptable, or when gradient information is required [S1].

## Background
Pass-band optimal discrete filters were described by Hsu and Marzetta [8] and recommended for use in volume rendering by Carlbom [3] [S1]. They are based on the principle of optimizing discrete filters for specific interpolation offsets using Chebyshev minimization [S1]. The method was evaluated in the context of volume rendering reconstruction filters, where it was found to offer a trade-off between smoothing and aliasing [S1].

## Sources
[S1] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
