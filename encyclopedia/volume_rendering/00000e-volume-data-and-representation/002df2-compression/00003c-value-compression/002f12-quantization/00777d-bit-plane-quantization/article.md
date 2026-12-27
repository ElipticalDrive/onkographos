# Bit Plane Quantization

Also called: Multi-byte integer quantization

## Overview
Bit plane quantization is a lossy compression technique that represents each wavelet coefficient as a sum of a small number of one-byte integers (bit planes) with common offsets and steps, enabling efficient entropy coding [S1]. It differs from scalar quantization by iteratively decomposing the dynamic range of residuals into multiple discrete levels, allowing for finer control over the approximation error relative to the original data magnitude [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of wavelet coefficients $F_i$ (treated as a one-dimensional array of double-precision floats for $i=1, \dots, N$), a relative tolerance parameter $\varepsilon$, and the maximum value of the physical space data $\max |f_{i_x, i_y, i_z}|$ [S1].
*   **Output:** The number of bit planes $J$, offsets $F_{\min}^{\langle j \rangle}$, quantization steps $\delta^{\langle j \rangle}$, and the quantized bit planes $Q_i^{\langle j \rangle}$ for $j=1, \dots, J$ [S1].

**Data Structures:**
*   **Residuals:** An array $F^{\langle j \rangle}$ of size $N$, storing the remaining unquantized value at iteration $j$ [S1].
*   **Bit Planes:** An array $Q^{\langle j \rangle}$ of size $N$, storing integers in the range $[0, 255]$ [S1].
*   **Parameters:** Scalars $F_{\min}^{\langle j \rangle}$, $F_{\max}^{\langle j \rangle}$, $\delta^{\langle j \rangle}$, and the plane counter $j$ [S1].

**Algorithm:**
The method iteratively extracts one-byte integers from the residuals until the quantization step size falls below a threshold $\varepsilon_F$ [S1].

1.  Initialize the residual array: $F_i^{\langle 1 \rangle} = F_i$ for all $i=1, \dots, N$ [S1].
2.  Calculate the error threshold $\varepsilon_F$ using the user-specified tolerance $\varepsilon$, the maximum physical value, and the empirical constant $\eta = 1.75$:
    $$ \varepsilon_F = \frac{\varepsilon \max |f_{i_x, i_y, i_z}|}{\eta} $$
    [S1].
3.  Set the alphabet size $q = 256$ and the plane index $j = 1$ [S1].
4.  Repeat the following steps:
    a. Find the minimum and maximum of the current residuals:
    $$ F_{\min}^{\langle j \rangle} = \min_{k=1, \dots, N} F_k^{\langle j \rangle} $$
    $$ F_{\max}^{\langle j \rangle} = \max_{k=1, \dots, N} F_k^{\langle j \rangle} $$
    [S1].
    b. Determine the quantization step $\delta^{\langle j \rangle}$:
    If $(F_{\max}^{\langle j \rangle} - F_{\min}^{\langle j \rangle}) / (q - 1) > \varepsilon_F$, set $\delta^{\langle j \rangle} = (F_{\max}^{\langle j \rangle} - F_{\min}^{\langle j \rangle}) / (q - 1)$; otherwise set $\delta^{\langle j \rangle} = \varepsilon_F$ [S1].
    c. Compute the quantized integer for each coefficient:
    $$ Q_i^{\langle j \rangle} = \left[ \frac{F_i^{\langle j \rangle} - F_{\min}^{\langle j \rangle}}{\delta^{\langle j \rangle}} \right] $$
    where $[\cdot]$ denotes rounding to the nearest integer [S1].
    d. Update the residual for the next iteration:
    $$ F_i^{\langle j+1 \rangle} = F_i^{\langle j \rangle} - (Q_i^{\langle j \rangle} \delta^{\langle j \rangle} + F_{\min}^{\langle j \rangle}) $$
    [S1].
    e. Increment $j \leftarrow j + 1$ [S1].
    f. Stop when $\delta^{\langle j \rangle} < \varepsilon_F$ [S1].

**Approximation:**
The original coefficient $F_i$ is approximated by the sum of the contributions from all bit planes:
$$ F_i \approx \sum_{j=1}^J (Q_i^{(j)} \delta^{\langle j \rangle} + F_{\min}^{\langle j \rangle}) $$
[S1]. The approximation error is bounded by the final step size:
$$ |F_i - \tilde{F}_i| \le \delta^{\langle J \rangle} $$
[S1].

**Parameters:**
*   $\varepsilon$: Relative tolerance, representing the desired $L^\infty$ error in physical space normalized by $\max |f|$ [S1].
*   $\eta$: Empirical constant, fixed at $1.75$, ensuring $\|f - \tilde{f}\|_\infty / \max |f| \approx \varepsilon$ for four levels of wavelet transform [S1].
*   $q$: Alphabet size, fixed at $256$ to match the C `char` type [S1].

**Edge Cases and Pitfalls:**
*   The constant $\eta = 1.75$ is specific to four levels of wavelet transform; using a different number of levels may require recalibration to maintain the desired error bound [S1].
*   The method assumes the input data can be treated as a one-dimensional array; spatial indexing is handled prior to this stage [S1].
*   The definition specifies $J < 8$ planes for double-precision data; exceeding this limit is unnecessary and violates the source's design constraint [S1].
*   The source's stop condition $\delta^{\langle j \rangle} < \varepsilon_F$ refers to the natural step size before clamping, as step 4b explicitly clamps $\delta^{\langle j \rangle}$ to $\varepsilon_F$ [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bit_plane_quantization(F, epsilon, max_f, eta=1.75):
    """
    Quantize wavelet coefficients F into bit planes.
    
    Args:
        F: List of double-precision floats (wavelet coefficients).
        epsilon: Relative tolerance (L-infinity error in physical space / max|f|).
        max_f: Maximum absolute value in physical space.
        eta: Empirical constant (default 1.75).
        
    Returns:
        J: Number of bit planes.
        offsets: List of F_min for each plane.
        steps: List of delta for each plane.
        bit_planes: List of lists, where bit_planes[j] contains Q_i for plane j.
    """
    N = len(F)
    # Step 1: Initialize residuals
    residuals = list(F)
    
    # Step 2: Calculate error threshold
    epsilon_F = (epsilon * max_f) / eta
    
    # Step 3: Initialize parameters
    q = 256
    j = 1
    offsets = []
    steps = []
    bit_planes = []
    
    while True:
        # Step 4a: Find min and max
        F_min = min(residuals)
        F_max = max(residuals)
        
        # Step 4b: Determine step size (check natural step against epsilon_F)
        natural_step = (F_max - F_min) / (q - 1)
        
        # Step 4f: Stop when natural step < epsilon_F (matches source convergence criterion)
        if natural_step < epsilon_F:
            break
            
        step = max(natural_step, epsilon_F)
        
        # Step 4c: Compute quantized integers (round to nearest integer)
        Q = [round((r - F_min) / step) for r in residuals]
        
        # Step 4d: Update residuals
        new_residuals = [r - (q_val * step + F_min) for r, q_val in zip(residuals, Q)]
        
        # Store results for this plane
        offsets.append(F_min)
        steps.append(step)
        bit_planes.append(Q)
        
        # Update residuals for next iteration
        residuals = new_residuals
        
        # Step 4e: Increment j
        j += 1
        
    # J is the total count of planes generated
    J = len(offsets)
    
    return J, offsets, steps, bit_planes
```

## Operating characteristics
*   **Memory Usage:** After quantization, the data size is $J/8$ times the original size, where $J$ is the number of bit planes [S1]. Since $J < 8$, the data is compressed by a factor of at least 8 relative to the original double-precision storage, before entropy coding [S1].
*   **Time Complexity:** Not given in the sources.
*   **Strengths:** It allows for precise control over the approximation error via the tolerance parameter $\varepsilon$ [S1]. The use of one-byte integers facilitates efficient entropy coding [S1].
*   **Limitations:** The constant $\eta = 1.75$ is empirical and specific to four levels of wavelet transform; different transform depths may require adjustment [S1]. The method is lossy, introducing noise with amplitude $\varepsilon_F$ [S1].

## Background
Bit plane quantization was introduced in the context of wavelet-based data compression for three-dimensional numerical simulations on regular grids, specifically for turbulent flows [S1]. It is part of the WaveRange compression framework [S1].

## Sources
[S1] WaveRange: wavelet-based data compression for three-dimensional numerical simulations on regular grids, https://doi.org/10.1007/s12650-021-00813-8, fetched 2026-10-29
