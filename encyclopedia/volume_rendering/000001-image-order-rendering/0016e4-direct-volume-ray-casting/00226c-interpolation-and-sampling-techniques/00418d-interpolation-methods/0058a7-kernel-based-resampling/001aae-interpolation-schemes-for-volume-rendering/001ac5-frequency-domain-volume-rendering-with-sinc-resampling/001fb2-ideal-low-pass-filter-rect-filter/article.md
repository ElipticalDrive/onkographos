# Ideal Low-Pass Filter (Rect Filter)

Also called: Ideal Kernel Reconstruction, Ideal Reconstruction Filter, Sinc Filter, Sinc interpolation, Sine function reconstruction, rect filter

## Overview
The Ideal Low-Pass Filter (Rect Filter) is the theoretical optimum for band-limited signal reconstruction, defined in the frequency domain as a rectangular function that passes all frequencies below the Nyquist limit and suppresses all higher frequencies [S2, unofficial][S3]. It serves as the reference standard for interpolation quality in volume rendering, providing error-free reconstruction for properly sampled band-limited signals [S2, unofficial]. Unlike practical approximations such as linear or cubic filters, it is distinguished by its perfect frequency response, though this comes at the cost of infinite spatial extent and severe ringing artifacts when truncated [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A discrete sampled signal (e.g., a 3D volume grid), a target sampling position, and a truncation radius [S2, unofficial][S3].
- **Output:** The interpolated value at the target position [S2, unofficial].

**Data Structures:**
- The filter is defined by its frequency response $H(\nu)$ and its spatial kernel $h(x)$ [S2, unofficial][S3].
- In 3D, the kernel is separable: $h_I(x, y, z) = h(x)h(y)h(z)$ [S3].

**Formulas:**
1.  **Frequency Domain Definition:**
    The filter $H(\nu)$ is defined as:
    $$
    H(\nu) = \begin{cases} 
    1, & \text{if } |\nu| < f_N \\
    0, & \text{if } |\nu| = f_N \\
    0, & \text{otherwise}
    \end{cases}
    $$
    where $f_N$ is the Nyquist frequency, defined as half the sampling frequency along each axis [S2, unofficial][S3].

2.  **Spatial Domain Kernel (1D):**
    The inverse Fourier transform of the rect function is the sinc function:
    $$
    \text{sinc}(z) = \frac{\sin(\pi z)}{\pi z}
    $$
    [S2, unofficial]

3.  **Spatial Domain Kernel (3D):**
    For a 3D volume with Nyquist frequency $f_N$, the ideal reconstruction filter is:
    $$
    h_I(x, y, z) = (2f_N)^3 \text{sinc}(2f_N x) \text{sinc}(2f_N y) \text{sinc}(2f_N z)
    $$
    [S3]

**Steps:**
1.  **Define Nyquist Frequency:** Determine $f_N$ as half the sampling frequency along each axis [S2, unofficial][S3].
2.  **Compute Kernel Weights:** For a target position, calculate the distance $d$ to each sample point in the support region [S3].
3.  **Evaluate Separable Kernel:** Compute the 1D sinc weight for each axis using $h(d) = \text{sinc}(2 f_N d)$ [S3].
4.  **Convolution:** Sum the product of the sample values and their corresponding separable kernel weights [S2, unofficial].
5.  **Truncation:** Since the sinc function has infinite extent, truncate the kernel to a finite radius $R$ for practical computation [S2, unofficial].
6.  **Windowing (Optional):** Multiply the truncated sinc kernel by a window function $W(x)$ to reduce truncation artifacts [S1, unofficial].

**Parameters:**
-   **Truncation Radius ($R$):** The spatial extent of the kernel included in the convolution. A larger $R$ reduces artifacts but increases computation [S2, unofficial].
-   **Window Function:** A function that smoothly tapers the kernel to zero at the truncation boundary (e.g., Hamming, Hanning) [S1, unofficial]. Can be adaptive to local detail [S1, unofficial].

**Edge Cases and Pitfalls:**
-   **Infinite Extent:** The ideal filter has infinite spatial support, making exact implementation impossible [S3].
-   **Ringing (Gibbs Phenomenon):** Truncating the sinc function in the spatial domain introduces high-frequency leakage in the frequency domain, causing visible ringing artifacts [S2, unofficial].
-   **Large Ripple Ratio:** Early truncation results in a large ratio of side-lobe amplitude to main-lobe amplitude, degrading image quality [S2, unofficial].
-   **Non-Band-Limited Signals:** If the input signal contains frequencies above the Nyquist limit, the ideal filter cannot remove aliasing, and artifacts will persist [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sinc(z):
    """Standard normalized sinc function: sin(pi*z)/(pi*z)."""
    if z == 0.0:
        return 1.0
    return math.sin(math.pi * z) / (math.pi * z)

def ideal_low_pass_filter_3d(volume_grid, grid_spacing, target_pos, truncation_radius_samples, window_func=None):
    """
    Performs 3D interpolation using a separable Ideal Low-Pass Filter.
    
    Args:
        volume_grid: 3D array of sample values.
        grid_spacing: Distance between adjacent grid samples.
        target_pos: Tuple (x, y, z) of the target sampling coordinate.
        truncation_radius_samples: Maximum number of grid steps to include.
        window_func: Optional callable W(dist) to apply to weights per-axis.
        
    Returns:
        Interpolated value.
    """
    nyquist_freq = 1.0 / (2.0 * grid_spacing)
    half_width = int(truncation_radius_samples)
    result = 0.0
    scale = (2.0 * nyquist_freq) ** 3  # (2f_N)^3 factor from S3
    
    # Map target position to grid coordinates
    base_x = int(target_pos[0] / grid_spacing)
    base_y = int(target_pos[1] / grid_spacing)
    base_z = int(target_pos[2] / grid_spacing)
    
    for dx in range(-half_width, half_width + 1):
        for dy in range(-half_width, half_width + 1):
            for dz in range(-half_width, half_width + 1):
                dist_x = abs((base_x + dx) * grid_spacing - target_pos[0])
                dist_y = abs((base_y + dy) * grid_spacing - target_pos[1])
                dist_z = abs((base_z + dz) * grid_spacing - target_pos[2])
                
                w_x = sinc(2.0 * nyquist_freq * dist_x)
                w_y = sinc(2.0 * nyquist_freq * dist_y)
                w_z = sinc(2.0 * nyquist_freq * dist_z)
                
                weight = w_x * w_y * w_z
                if window_func is not None:
                    weight *= window_func(dist_x) * window_func(dist_y) * window_func(dist_z)
                
                result += volume_grid[base_x + dx][base_y + dy][base_z + dz] * weight
                    
    return result * scale
```

## Subtopics

### [Pass-Band Optimal Discrete Filters](23852-pass-band-optimal-discrete-filters.md)
Pass-band optimal discrete filters are a family of separable interpolation kernels designed to minimize smoothing artifacts for specific, fixed interpolation offsets. Unlike the continuous Ideal Low-Pass Filter, these filters are constructed by optimizing discrete weight sets for specific sample displacements and interpolating between them. They trade off stop-band performance (postaliasing) for superior pass-band fidelity, making them more practical for discrete data than the ideal filter.

### Reconstruction Filter Conditions
Six conditions that reconstruction filters must satisfy to be suitable for visualization algorithms based on derivatives [S4, unofficial]:
1.  The function should be continuous [S4, unofficial].
2.  The derivative of the function should be continuous [S4, unofficial].
3.  The function should be symmetrical [S4, unofficial].
4.  The value should be one at $x=0$ and zero at $x=nx$ (locations of other samples) for interpolating filters [S4, unofficial].
5.  When data is constant, the reconstructed value should be the same constant [S4, unofficial].
6.  When sample values are a linear function of place, reconstructed values should also be a linear function of place [S4, unofficial].
Using a filter that does not satisfy these conditions leads to visible artifacts, especially in 3D visualization [S4, unofficial].

### Overshoot Metric
A quantitative measure of filter quality representing ringing/overshoot, defined as the maximum value of the convolution of the filter with a unit step function minus 1 [S3].
Formula:
$$
O(h) = \max(\rho_s * h) - 1
$$
where $\rho_s$ is 1 if $x > 0$ and 0 otherwise, and $*$ denotes convolution [S3].

### Optical Low-Pass Filtering for Aliasing Elimination
Uses an optical low-pass filter to eliminate high-order diffractions caused by pixelated SLM sampling, preventing aliasing in the reconstructed image [S5]. The filter is placed at the observer end (or moves with the observer) [S5]. The filter bandwidth must pass components with frequencies less than half of the pixel (sampling) frequency [S5]. This imposes a narrow viewing angle, known as the keyhole effect [S5].

## Operating characteristics
-   **Time Complexity:** $O(N)$ per output sample, where $N$ is the number of samples in the truncated support region [S2, unofficial].
-   **Memory Complexity:** Not given in the sources. [G]
-   **Performance:** Theoretical quality is perfect for band-limited signals [S2, unofficial]. However, in practice, it is seldom used due to the trade-off between computation time (kernel width) and artifact avoidance (kernel extent) [S2, unofficial].
-   **Strengths:** Best possible theoretical reconstruction quality; extracts primary spectrum and suppresses alias spectra perfectly if the signal is band-limited [S3].
-   **Limitations:** Infinite spatial extent; severe ringing artifacts upon truncation; high computational cost if large support is used to mitigate ringing [S1, unofficial][S2, unofficial].
-   **When to use:** Not given in the sources. [G]
-   **When not to use:** In real-time or resource-constrained applications where ringing artifacts are unacceptable and computational efficiency is required [S2, unofficial].

## Background
The Ideal Low-Pass Filter originates from classical signal processing theory, specifically the Whittaker–Shannon interpolation formula [S2, unofficial][S3]. In the context of volume rendering, it was evaluated as a baseline for reconstruction filters by Levoy [S3] and discussed in surveys by Mueller et al. [S1, unofficial]. The filter corresponds to the rectangular function in the frequency domain and the sinc function in the spatial domain [S2, unofficial].

## Sources
[S1] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
[S3] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
[S4] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S5] Digital Holographic Three-Dimensional Video Displays, https://doi.org/10.1109/jproc.2010.2098430, fetched 2026-10-26
