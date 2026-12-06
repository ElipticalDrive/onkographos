# Band-Pass Test for Noise
Also called: Band-Pass Test, Yoon et al. Band-Pass Noise Metric
## Overview
The Band-Pass Test for Noise measures how band-pass a procedural noise function is by computing the difference between the noise and a down-up-sampled version of itself [S1, S2]. Inspired by wavelet noise, it serves as a quality metric within optimization procedures [S1, S2]. It is distinct from sibling methods like the Chi-Square Goodness-of-Fit Test, which evaluates amplitude distribution, and the Autocorrelation Periodicity Test, which detects repeating patterns [S1, S2].
## How it works
**Inputs and Outputs:**
- Input: A noise function $N$ and a domain of evaluation. [G]
- Output: A scalar metric representing the magnitude of the difference between the original noise and its down-up-sampled reconstruction. [G]

**Data Structures:**
- Not given in the sources. Implementation typically requires storing noise values in a grid or evaluating them on the fly. [G]

**Steps:**
1. Evaluate the noise function $N$ at a set of points to obtain the original signal. [G]
2. Downsample the signal to a coarser resolution. [G]
3. Upsample the downsampled signal back to the original resolution. [G]
4. Compute the difference between the original signal and the reconstructed signal. [S1, S2]
5. Calculate a metric from the difference. The sources do not specify the exact aggregation function. [G]

**Formulas:**
Let $N(p)$ be the noise value at point $p$. [G]
Let $D_{down}$ be the downsampling operator and $D_{up}$ be the upsampling operator. [G]
The reconstructed noise is $N_{recon}(p) = D_{up}(D_{down}(N))(p)$. [G]
The difference is $D(p) = N(p) - N_{recon}(p)$. [G]
The metric is derived from $D(p)$. [G]

**Parameters:**
- The downsampling factor (ratio between original and downsampled resolution) is not given in the sources. [G] A common choice would be a factor of 2.

**Edge Cases and Pitfalls:**
- The choice of upsampling method (nearest neighbor, linear, etc.) affects the result. [G] Nearest neighbor is the simplest reconstruction.
- The sources do not specify how to handle boundary conditions. [G] Standard boundary handling (clamping or wrapping) should be applied.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def band_pass_test(noise_func, grid_size, downsample_factor):
    """
    Computes the band-pass metric for a noise function.
    
    Args:
        noise_func: A callable that returns noise value for a 3D point.
        grid_size: The resolution of the evaluation grid (e.g., 64).
        downsample_factor: The factor by which to downsample (e.g., 2).
        
    Returns:
        A scalar metric representing the band-pass quality (mean squared difference).
    """
    # Step 1: Evaluate original noise on a 3D grid
    original_grid = []
    for x in range(grid_size):
        for y in range(grid_size):
            for z in range(grid_size):
                p = (x / grid_size, y / grid_size, z / grid_size)
                original_grid.append(noise_func(p))
    
    # Step 2: Downsample by taking every downsample_factor-th point
    downsampled_grid = []
    stride = downsample_factor
    for x in range(0, grid_size, stride):
        for y in range(0, grid_size, stride):
            for z in range(0, grid_size, stride):
                idx = (x * grid_size * grid_size + y * grid_size + z)
                downsampled_grid.append(original_grid[idx])
                
    # Step 3: Upsample using nearest-neighbor reconstruction
    reconstructed_grid = []
    downsampled_stride = grid_size // downsample_factor
    for x in range(grid_size):
        for y in range(grid_size):
            for z in range(grid_size):
                dx = x // downsample_factor
                dy = y // downsample_factor
                dz = z // downsample_factor
                d_idx = dz * downsampled_stride * downsampled_stride + dy * downsampled_stride + dx
                reconstructed_grid.append(downsampled_grid[d_idx])

    # Step 4 & 5: Compute difference and aggregate (MSE as standard example)
    diff_sum = 0.0
    count = len(original_grid)
    for i in range(count):
        diff = original_grid[i] - reconstructed_grid[i]
        diff_sum += diff * diff
    return diff_sum / count
```
## Subtopics

### [Chi-Square Goodness-of-Fit Test for Noise](17149-chi-square-goodness-of-fit-test-for-noise.md)
Measures amplitude distribution quality. Choose when verifying statistical distribution.

### [Autocorrelation Periodicity Test](17150-autocorrelation-periodicity-test.md)
Detects periodicity. Choose when checking for unwanted repeating patterns.

### [Bartlett’s Method for Power Spectrum Estimation](17459-bartlett-s-method-for-power-spectrum-estimation.md)
Estimates power spectrum. Choose when detailed spectral analysis is needed.

## Operating characteristics
- Time Complexity: Not given in the sources. [G] Standard implementation is $O(N)$ where $N$ is the number of sample points.
- Memory Complexity: Not given in the sources. [G] Requires $O(N)$ to store the original, downsampled, and reconstructed grids.
- Strengths: Simple to implement; directly relates to the band-pass nature of noise; inspired by wavelet noise theory. [G]
- Limitations: Does not provide a full spectral analysis; sensitive to the downsampling/upsampling strategy; less comprehensive than full power spectrum estimation. [G]
- When to use: When optimizing noise functions for band-pass characteristics or comparing noise types based on this specific metric. [G]
- When not to use: When full spectral information is required or when amplitude distribution is the primary concern. [G]
## Background
The Band-Pass Test was presented by Yoon et al. in [YLC04, YL08]. It is inspired by wavelet noise [CD05]. It was used as one of several analysis tools for measuring the quality of noise within an optimization procedure, alongside the Chi-square goodness-of-fit test and the autocorrelation periodicity test [S1, S2].
## Sources
[S1] A Survey of Procedural Noise Functions, https://doi.org/10.1111/j.1467-8659.2010.01827.x, fetched 2026-10-27
[S2] PDF State of the Art in Procedural Noise Functions, https://www-sop.inria.fr/reves/Basilic/2010/LLCDDELPZ10/LLCDDELPZ10STARPNF.pdf, fetched 2026-10-27
