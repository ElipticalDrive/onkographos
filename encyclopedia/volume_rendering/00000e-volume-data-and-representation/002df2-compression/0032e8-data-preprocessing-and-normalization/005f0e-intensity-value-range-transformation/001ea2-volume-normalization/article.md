# Volume Normalization


## Overview
Volume Normalization maps the scalar values of a volume tensor $V$ from an arbitrary input range $[V_{min}, V_{max}]$ to a standardized output range, typically $[0, 1]$ [S1, unofficial]. It solves the problem of incompatible data types and dynamic ranges for downstream processing, such as display, MIP calculations, or universal thresholding for object distinction [G]. Unlike [DICOM Rescale](18529-dicom-rescale-hu-conversion.md) which maps to physical units (HU), or [Dynamic Range Synchronization](22222-dynamic-range-synchronization.md) which aligns multiple volumes, this method performs a global affine transformation on a single volume's intensity distribution [G].

## How it works
**Inputs and Outputs:**
- Input: A volume tensor $V$ containing scalar voxel values [G].
- Output: A normalized volume tensor $V_{norm}$ with values in $[0, 1]$ [S1, unofficial].

**Data Structures:**
- The volume is treated as a dense array or tensor [G]. No specific bit-packing is required for the algorithm itself, though input precision (float32, float64) affects numerical stability [G].

**Steps:**
1. Compute the minimum and maximum values of the input volume:
   $$v_{min} = \min(V)$$
   $$v_{max} = \max(V)$$
2. Calculate the range $R = v_{max} - v_{min}$ [G].
3. Check for degenerate cases where the range is effectively zero. If $R \leq \epsilon$ (where $\epsilon = 10^{-8}$) [S1, unofficial]:
   - If $v_{max} > 0.0$, set all voxels in $V_{norm}$ to $1.0$ [S1, unofficial].
   - Otherwise, set all voxels in $V_{norm}$ to $0.0$ [S1, unofficial].
4. For non-constant volumes ($R > \epsilon$), apply the linear transformation to each voxel $v \in V$:
   $$v_{norm} = \frac{v - v_{min}}{v_{max} - v_{min}}$$ [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def normalize_volume(volume: list) -> list:
    """
    Normalizes a volume tensor to [0, 1] using min-max scaling.
    Handles constant volumes by setting them to 0.0 or 1.0 based on sign.
    Assumes a flattened 1D representation for simplicity.
    """
    # Step 1: Compute extrema
    vol_min = min(volume)
    vol_max = max(volume)
    
    # Step 2: Calculate range
    range_val = vol_max - vol_min
    
    # Step 3: Handle degenerate/constant volumes
    epsilon = 1e-8
    if range_val <= epsilon:
        if vol_max > 0.0:
            return [1.0 for _ in volume]
        else:
            return [0.0 for _ in volume]
    
    # Step 4: Apply linear transformation
    normalized = [(v - vol_min) / range_val for v in volume]
    
    return normalized
```

**Parameters:**
- $\epsilon$: Numerical stability threshold. Default value: $10^{-8}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Constant Volume:** If $v_{max} - v_{min} \leq 10^{-8}$, division by zero is avoided by checking the sign of $v_{max}$ [S1, unofficial]. Positive constant volumes become $1.0$; non-positive (zero or negative) become $0.0$ [S1, unofficial].
- **Precision:** Standard floating-point arithmetic is assumed [G].

## Subtopics

### [Scalar Field Normalization](1842-scalar-field-normalization.md)
Scalar Field Normalization maps raw voxel intensities from an arbitrary input range $[V_{min}, V_{max}]$ to a standardized output range, typically $[0, 1]$ or $[a, b]$, using a linear transformation based on global extrema. It solves the problem of incompatible data types and dynamic ranges for downstream processing, such as display, MIP calculations, or universal thresholding for object distinction. See [Scalar Field Normalization](1842-scalar-field-normalization.md).

### Sum-allocation Normalizer
A contribution-based normalizer used in 3D Gaussian Splatting densification criteria that replaces the per-view mean weight in the denominator with the per-view total contribution sum [S2, unofficial]. It is defined as:
$$\gamma_i^{\text{sum-alloc}} = \frac{\sum_v \|g_{i,v}\|}{1 + \sum_v W_{i,v}}$$
where $W_{i,v}$ is the per-view total weight [S2, unofficial]. This variant fails outright because the per-view total $W_{i,v}$ grows with the on-screen footprint, reintroducing pixel-count dependence that the per-view mean removes, leading to excessive densification and poor quality [S2, unofficial]. Adjusting the threshold to match the baseline Gaussian count causes divergence on 3 of 4 tested scenes, as the unfloored criterion crosses the $2^{24} \approx 16.8$M trainable limit [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as it requires a single pass to find min/max and a second pass for scaling [G].
- **Memory Complexity:** $O(N)$ for the output tensor [G].
- **Strengths:** Simple, fast, and effective for standardizing data for visualization or thresholding [G].
- **Limitations:** Sensitive to outliers; a single extreme voxel can compress the dynamic range of the majority of the data [G]. Not suitable for data with heavy-tailed distributions without prior outlier removal [G].
- **When to use:** When preparing data for display or algorithms requiring inputs in $[0, 1]$ [G].
- **When not to use:** When the data contains significant outliers that distort the range, or when preserving relative statistical properties (like variance) is more important than absolute range mapping [G].

## Background
Originating from general image and volume processing techniques, min-max normalization is a standard preprocessing step [G]. In the context of 3D Gaussian Splatting, specific variants like the sum-allocation normalizer have been analyzed in recent research on occlusion-aware densification [S2, unofficial].

## Sources
[S1] ValentinKraft/vgs, https://github.com/ValentinKraft/vgs, fetched 2026-10-27 (unofficial)
[S2] Counting Contributions, Not Views: Occlusion-Aware Densification for 3D Gaussian Splatting, https://arxiv.org/abs/2610.27108, fetched 2026-10-26 (unofficial)
