# Equivalent Number of Look (ENL)
## Overview
Equivalent Number of Look (ENL) is a reference-free metric that quantifies the smoothness of homogeneous regions in a reconstructed image, primarily used to evaluate the denoising quality of volume reconstruction filters [S1]. It distinguishes itself from contrast-based metrics like CNR by focusing exclusively on noise variance in uniform areas rather than feature-background differentiation [S1].
## How it works
**Inputs and Outputs:**
- Input: A reconstructed volume or image slice, and a set of $N_r$ manually selected homogeneous regions [S1].
- Output: A scalar value representing the ENL [S1].

**Data Structures:**
- Regions: A collection of $N_r$ homogeneous regions $r$, defined by manually labeled masks or coordinate arrays on different slices of the reconstructed tomogram [S1].
- Region Statistics: For each region $r$, the mean intensity $l_r$ and variance $r^2_r$ are computed from the pixel values contained within the region [S1].

**Steps:**
1. Select $N_r$ homogeneous regions within the reconstructed image or tomogram slices [S1].
2. For each region $r$, compute the mean intensity $l_r$ and the variance $r^2_r$ of the pixel values contained within it [S1].
3. Compute the ENL using the formula:
   $$ ENL = \frac{1}{N_r} \sum_{r=1}^{N_r} \frac{l_r^2}{r^2_r} $$
   where $l_r$ is the mean and $r^2_r$ is the variance in the $r$-th homogeneous region [S1].

**Parameters:**
- $N_r$: The number of homogeneous regions selected. The sources do not specify a default value, noting that regions are often manually labeled on different slices of the reconstructed tomogram [S1].

**Edge Cases and Pitfalls:**
- If the variance $r^2_r$ in a homogeneous region is exactly zero (perfectly uniform), the term $\frac{l_r^2}{r^2_r}$ becomes undefined. In practice, a small epsilon is added to the variance to prevent division by zero [G].
- Region selection must strictly avoid edges or features, as the metric is designed to evaluate noise in uniform areas [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_enl(region_arrays):
    """
    Compute Equivalent Number of Look (ENL) for a set of homogeneous regions.
    
    Args:
        region_arrays: A list of 1D or 2D arrays containing pixel values for each homogeneous region.
        
    Returns:
        float: The ENL value.
    """
    if not region_arrays:
        return 0.0
        
    total_enl = 0.0
    n_regions = len(region_arrays)
    epsilon = 1e-9  # [G] Guard against division by zero for perfectly uniform regions
    
    for region in region_arrays:
        l_r = sum(region) / len(region)
        r2_r = sum((x - l_r) ** 2 for x in region) / len(region)
        
        # Add a small epsilon to variance to prevent division by zero [G]
        r2_r += epsilon
        total_enl += (l_r ** 2) / r2_r
        
    return total_enl / n_regions
```
## Subtopics

### [Smoothing Metric](23858-smoothing-metric.md)
The Smoothing Metric is a quantitative measure of filter quality representing smoothing, defined as one minus the normalized energy of the filter's Fourier transform within the Nyquist region. It evaluates reconstruction filters by comparing their spectral energy distribution against an ideal filter within the passband.

## Operating characteristics
- **Strengths:** Provides a direct measure of noise homogeneity, which is critical for evaluating denoising algorithms in cryo-electron tomography [S1].
- **Limitations:** Requires identification of homogeneous regions, which relies on manual selection on different slices of the reconstructed tomogram [S1]. It focuses exclusively on noise variance in uniform areas rather than feature-background differentiation [S1].
- **When to use:** When evaluating the smoothness of reconstructed volumes, particularly in scientific imaging like cryo-ET, where noise uniformity is a key quality indicator [S1].
## Background
The ENL metric was introduced in the context of cryo-electron tomography reconstruction and denoising [S1]. It is used alongside CNR and SNR to evaluate the performance of different reconstruction and denoising strategies [S1]. The metric is particularly relevant in fields where homogeneous background regions are expected [S1].
## Sources
[S1] Adaptive differentiable grids for cryo-electron tomography reconstruction and denoising, https://doi.org/10.1093/bioadv/vbad131, fetched 2026-10-27
