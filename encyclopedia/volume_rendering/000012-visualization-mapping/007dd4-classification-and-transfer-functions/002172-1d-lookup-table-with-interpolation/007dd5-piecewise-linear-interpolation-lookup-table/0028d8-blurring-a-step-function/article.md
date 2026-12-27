# Blurring a Step Function

Also called: Blur Step Function, Step Function Blurring

## Overview
Blurring a Step Function is an algorithm that convolves a 1D step function with a rectangular pulse to yield a piecewise linear spline [S1]. It operates on input arrays `x` and `y` [S1].

## How it works
**Inputs:**
- `x`: Array of domain values where the step function changes [S1].
- `y`: Array of range values corresponding to `x` [S1].
- `r`: Half-width of the rectangular pulse used for convolution [S1].

**Outputs:**
- `xr`: Array of sorted endpoints defining the spline intervals [S1].
- `yr`: Array of blurred function values at `xr` [S1].

**Data Structures:** The algorithm operates on standard 1D arrays [G]. The output arrays `xr` and `yr` are aligned such that the function is linear between `xr[i]` and `xr[i+1]` [G].

**Parameters:**
- `r`: The half-width of the rectangular pulse [S1].

**Algorithm Steps:**
1. **Expand and Sort Endpoints:** Concatenate arrays $x - r$ and $x + r$, then sort them to get `xr` and `sortidx` [S1][S3, unofficial]. Note: `sort()` must return both values and indices (argsort behavior) [S1].
2. **Compute First Difference Slope ($y'$):** Compute the difference between adjacent $y$ values, handling boundaries by padding with zeros, and divide by $2r$ [S1]. Here, $[y, 0]$ denotes $y$ concatenated with a zero, and $[0, y]$ denotes a zero concatenated with $y$ [G].
3. **Compute Second Difference Term ($y''$):** Concatenate $y'$ and $-y'$, then reorder using `sortidx`, excluding the last element [S1].
4. **Integrate to Get Output Values ($yr$):** Compute the interval widths $dx = xr[1:] - xr[:-1]$ [G]. Compute the cumulative sum of $y''$. Multiply the interval widths by this cumulative sum, then take the cumulative sum of the result [S1]. Prepend a zero to the final result [S1]. Some implementations clamp the minimum value to 0 to ensure non-negativity [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def blur_stepfun(x, y, r):
    """
    Convolve a step function defined by x, y with a rectangular pulse of half-width r.
    
    Args:
        x: Array of domain values.
        y: Array of range values.
        r: Half-width of the rectangular pulse.
        
    Returns:
        xr: Array of sorted endpoints.
        yr: Array of blurred function values at xr.
    """
    # Step 1: Expand and sort endpoints
    endpoints = np.concatenate([x - r, x + r])
    sort_indices = np.argsort(endpoints)
    xr = endpoints[sort_indices]
    
    # Step 2: Compute y' = ([y, 0] - [0, y]) / (2r)
    y_pad_end = np.concatenate([y, np.zeros_like(y[..., :1])])
    y_pad_start = np.concatenate([np.zeros_like(y[..., :1]), y])
    y_prime = (y_pad_end - y_pad_start) / (2.0 * r)
    
    # Step 3: Compute y'' = concatenate([y', -y'])[sortidx[:-1]]
    y_neg = -y_prime
    y_concat = np.concatenate([y_prime, y_neg])
    y_double_prime = y_concat[sort_indices[:-1]]
    
    # Step 4: Compute yr = [0, cumsum((xr[1:] - xr[:-1]) * cumsum(y''))]
    dx = xr[1:] - xr[:-1]
    cum_y2 = np.cumsum(y_double_prime)
    yr = np.concatenate([[0.0], np.cumsum(dx * cum_y2)])
    
    # Clamp to non-negative if required by application [S3, unofficial]
    yr = np.maximum(yr, 0.0)
    
    return xr, yr
```

**Edge Cases and Pitfalls:** Not given in the sources [S1].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01804, fetched 2026-10-26
[S2] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S3] rongduo/DOFGS_implementation, https://github.com/rongduo/DOFGS_implementation, fetched 2026-10-27 (unofficial)
