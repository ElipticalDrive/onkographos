# Filter Importance Sampling

Also called: pixel reconstruction filtering via filter importance sampling

## Overview
Filter Importance Sampling (FIS) is a pixel reconstruction technique that warps camera jitter through a filter's distribution and weights radiance by $f(x)/p(x)$, avoiding sample splatting that would break per-pixel mechanisms like adaptive early-stop and inverse-variance blending [S1, unofficial]. It preserves the renderer's strict per-pixel architecture while enabling configurable, smooth image reconstruction [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: Pixel coordinates $(u, v)$, resolution $(W, H)$, camera jitter samples $j_i$ (uniform in $[0,1)$), filter kernel $f(x)$, filter radius $R$ [S1, unofficial].
- **Outputs**: Weighted radiance estimate $L_{\text{pixel}}$ per pixel [S1, unofficial].

**Data Structures**
- **Filter Kernels**: Defined by type (box, triangle, gaussian, blackman, mitchell) and radius $R$ [S1, unofficial].
- **CDF Table**: For filters without analytic inverse CDFs, a 64-bin tabulated cumulative distribution function (CDF) of the absolute filter value $|f(x)|$ is used [S1, unofficial].
- **Per-Pixel Accumulators**:
  - `sum_weighted_radiance`: Accumulator for $\sum w_i \cdot L_i$.
  - `sum_weights`: Accumulator for $\sum w_i$.

**Numbered Steps**
1. **Coordinate Mapping**: Map pixel index $p \in \{0, \dots, \text{resolution}-1\}$ and jitter $j \in [0,1)$ to normalized device coordinates (NDC) in $[0,1)$ using:
   $$ x = \frac{p + j}{\text{resolution}} $$
   This ensures correct tiling and prevents sampling past the image boundary [S1, unofficial].
2. **Jitter Warping**: For each sample $i$, warp the jitter $j_i$ through the filter's distribution to obtain a sample position $x_i$ relative to the pixel center [S1, unofficial].
   - For **box** and **triangle** filters, use the analytic inverse CDF [S1, unofficial].
   - For **gaussian**, **blackman**, and **mitchell** filters, use binary search on the 64-bin tabulated CDF of $|f(x)|$, followed by linear interpolation within the bin [S1, unofficial].
   - The warp must be monotone to preserve stratified/QMC properties [S1, unofficial].
3. **Weight Calculation**: Compute the weight $w_i$ for the sample:
   $$ w_i = \frac{f(x_i)}{p(x_i)} $$
   where $f(x_i)$ is the filter value at the warped position and $p(x_i)$ is the probability density of the sampling distribution [S1, unofficial].
   - For **box** and **triangle** filters, all weights are $1.0$ [S1, unofficial].
   - For filters with negative lobes (e.g., **mitchell**), sample the absolute value $|f(x)|$ and carry the sign in the weight to remain unbiased [S1, unofficial]. The weight normalization ensures $E[w] = 1$ [S1, unofficial].
4. **Accumulation**: Accumulate the weighted radiance and weight sum per pixel:
   $$ \text{sum\_weighted\_radiance} \leftarrow \text{sum\_weighted\_radiance} + w_i \cdot L_i $$
   $$ \text{sum\_weights} \leftarrow \text{sum\_weights} + w_i $$
5. **Final Estimate**: Compute the pixel estimate as the weighted average:
   $$ L_{\text{pixel}} = \frac{\sum w_i \cdot L_i}{\sum w_i} $$
   If $\sum w_i = 0$ (degenerate case, e.g., all samples on negative lobes), fall back to the plain mean of $L_i$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def filter_importance_sampling(pixel_u, pixel_v, resolution_w, resolution_h, jitter_samples, filter_type, filter_radius):
    """
    pixel_u, pixel_v: int, pixel coordinates
    resolution_w, resolution_h: int, image dimensions
    jitter_samples: list of float, camera jitter values in [0, 1)
    filter_type: str, one of 'box', 'triangle', 'gaussian', 'blackman', 'mitchell'
    filter_radius: float, filter radius R
    """
    sum_weighted_radiance = 0.0
    sum_weights = 0.0
    radiance_samples = []

    # Precompute CDF table for filters without analytic inverse CDFs
    cdf_table = None
    if filter_type in ['gaussian', 'blackman', 'mitchell']:
        cdf_table = tabulate_cdf(filter_type, filter_radius, num_bins=64)

    for j in jitter_samples:
        # Step 1: Coordinate Mapping (NDC fix)
        x_ndc = (pixel_u + j) / resolution_w
        y_ndc = (pixel_v + j) / resolution_h

        # Step 2: Jitter Warping
        x_warped = warp_jitter(j, filter_type, filter_radius, cdf_table)

        # Evaluate filter f(x) at warped position
        f_x = evaluate_filter(x_warped, filter_type, filter_radius)

        # Step 3: Weight Calculation
        if filter_type in ['box', 'triangle']:
            w = 1.0
        else:
            # For filters with negative lobes, sample |f| and carry sign in weight
            # p(x) is proportional to |f(x)|, normalized by Z
            Z = get_normalization_constant(filter_type, filter_radius)
            if abs(f_x) < 1e-9:
                w = 0.0
            else:
                w = f_x * Z / abs(f_x)

        # Evaluate radiance at the warped position (standard volume sampling step) [G]
        L_i = evaluate_volume(x_warped, y_ndc)
        radiance_samples.append(L_i)

        sum_weighted_radiance += w * L_i
        sum_weights += w

    # Step 4: Final Estimate
    if sum_weights == 0.0:
        # Degenerate case: fall back to plain mean
        return sum(radiance_samples) / len(radiance_samples) if radiance_samples else 0.0
    return sum_weighted_radiance / sum_weights

def warp_jitter(j, filter_type, filter_radius, cdf_table):
    if filter_type == 'box':
        return -filter_radius + j * 2.0 * filter_radius
    elif filter_type == 'triangle':
        if j < 0.5:
            return -filter_radius + filter_radius * math.sqrt(2.0 * j)
        else:
            return filter_radius - filter_radius * math.sqrt(2.0 * (1.0 - j))
    else:
        return inverse_cdf_tabulated(j, cdf_table, filter_radius)

def evaluate_filter(x, filter_type, filter_radius):
    if filter_type == 'box':
        return 1.0 if abs(x) <= filter_radius else 0.0
    elif filter_type == 'triangle':
        return max(0.0, 1.0 - abs(x) / filter_radius)
    elif filter_type == 'gaussian':
        sigma = filter_radius / math.sqrt(2.0) # [G] Standard sigma-to-radius mapping
        return math.exp(-x * x / (2.0 * sigma * sigma))
    elif filter_type == 'blackman':
        if abs(x) <= filter_radius:
            return 0.42 + 0.5 * math.cos(math.pi * x / filter_radius) + 0.08 * math.cos(2.0 * math.pi * x / filter_radius)
        return 0.0
    elif filter_type == 'mitchell':
        B, C = 1.0/3.0, 1.0/3.0 # [G] Common default parameters
        if abs(x) <= 1.0:
            return (21.0/16.0) - (35.0/16.0)*x*x + (15.0/16.0)*x*x*x
        elif abs(x) <= 2.0:
            return (49.0/16.0) - (73.0/16.0)*x + (31.0/16.0)*x*x - (3.0/16.0)*x*x*x
        return 0.0
    return 0.0

def get_normalization_constant(filter_type, filter_radius):
    # Z = integral(|f(x)|) over support
    if filter_type == 'gaussian':
        sigma = filter_radius / math.sqrt(2.0)
        return math.sqrt(2.0 * math.pi) * sigma
    # For blackman/mitchell, numerical integration over [-R, R]
    # [G] Using 1000-point trapezoidal rule for completeness
    n = 1000
    dx = 2.0 * filter_radius / n
    integral = 0.0
    for i in range(n):
        x = -filter_radius + (i + 0.5) * dx
        integral += abs(evaluate_filter(x, filter_type, filter_radius)) * dx
    return integral

def tabulate_cdf(filter_type, filter_radius, num_bins=64):
    support = 2.0 * filter_radius
    bin_width = support / num_bins
    cdf = [0.0] * (num_bins + 1)
    current = 0.0
    for i in range(num_bins):
        x = -filter_radius + (i + 0.5) * bin_width
        current += abs(evaluate_filter(x, filter_type, filter_radius)) * bin_width
        cdf[i+1] = current
    if cdf[-1] > 0:
        cdf = [c / cdf[-1] for c in cdf]
    return cdf

def inverse_cdf_tabulated(j, cdf_table, filter_radius):
    num_bins = len(cdf_table) - 1
    bin_width = 2.0 * filter_radius / num_bins
    low, high = 0, num_bins
    while low < high:
        mid = (low + high) // 2
        if cdf_table[mid] < j:
            low = mid + 1
        else:
            high = mid
    bin_idx = low
    x_start = -filter_radius + bin_idx * bin_width
    x_end = -filter_radius + (bin_idx + 1) * bin_width
    cdf_start = cdf_table[bin_idx]
    cdf_end = cdf_table[bin_idx+1]
    if cdf_end == cdf_start:
        return x_start
    return x_start + (x_end - x_start) * (j - cdf_start) / (cdf_end - cdf_start)

def evaluate_volume(x_ndc, y_ndc):
    # Standard volume sampling/radiance computation step [G]
    return 1.0
```

**Parameters**
- **Filter Radius**: Measured from the pixel center. Conventional defaults: box 0.5, triangle 1.0, gaussian 1.5, blackman 1.5, mitchell 2.0 [S1, unofficial].
- **Default Filter**: Triangle at radius 1.0 [S1, unofficial]. Box at radius 0.5 is available as an escape hatch for bit-identical comparison with pre-filter renders [S1, unofficial].
- **USD Attributes**: `crust:pixelFilter` (token) for filter type, `crust:pixelFilterRadius` (float) for radius. Defaults to triangle at radius 1.0 [S1, unofficial].

**Edge Cases and Pitfalls**
- **Negative Lobes**: Filters with negative lobes (e.g., Mitchell) must be handled by sampling the absolute value $|f|$ and carrying the sign in the weight to remain unbiased [S1, unofficial].
- **Monotonicity**: The CDF warp must be monotone to preserve stratified/QMC properties [S1, unofficial].
- **Coordinate System**: NDC mapping changed from $(pixel + jitter) / (resolution - 1)$ to $(pixel + jitter) / resolution$ to correctly tile $[0, 1)$ and prevent sampling past the image boundary [S1, unofficial].
- **Degenerate Cases**: If all samples fall on negative lobes (e.g., Mitchell), fall back to the plain mean to avoid division by zero or incorrect weighting [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$ per sample per pixel, same as uniform sampling, as the warp and weight calculation are constant-time operations (or $O(\log N)$ for tabulated CDF with $N=64$ bins) [S1, unofficial].
- **Memory Complexity**: $O(1)$ per pixel for accumulators, plus $O(1)$ for CDF table (64 bins) [S1, unofficial].
- **Measured Performance**: In the Cornell Box scene at 16 samples per pixel, 97% of pixels differ after the coordinate system fix, with a mean absolute difference of 3.1e-3 [S1, unofficial].
- **Strengths**: Preserves per-pixel machinery like adaptive early-stop, OpenQMC per-pixel domain trees, and inverse-variance pass blending [S1, unofficial]. Enables smooth, configurable image reconstruction [S1, unofficial].
- **Limitations**: Requires careful handling of negative lobes and coordinate systems [S1, unofficial].
- **When to Use**: When per-pixel mechanisms are critical and splatting is not feasible [S1, unofficial].

## Background
Filter Importance Sampling was implemented in the Crust renderer to add pixel reconstruction filtering without breaking the renderer's per-pixel architecture [S1, unofficial]. It was introduced in a pull request by doubleailes in July 2026 [S1, unofficial]. The method was chosen over splatting to maintain compatibility with adaptive early-stop, OpenQMC, and inverse-variance blending [S1, unofficial].

## Sources
[S1] Add pixel reconstruction filters via filter importance sampling, https://github.com/doubleailes/Crust/pull/122, fetched 2026-11-06 (unofficial)
