# Intensity-to-Grayscale Mapping

Also called: Intensity Normalization and Gamma Correction, Percentile Normalization, Percentile Normalization with Gamma Compression, luminance mapping

## Overview
Intensity-to-Grayscale Mapping converts a scalar field's magnitude into an 8-bit grayscale luminance index to prepare data for rendering pipelines that require normalized, perceptually optimized inputs [S3, unofficial]. It differs from standard min-max normalization by using robust percentile bounds (typically 2nd and 98th) to mitigate the impact of outliers and specular spikes [S2, unofficial], and applies gamma compression to enhance contrast in low-intensity regions [S3, unofficial].

## How it works
**Inputs:**
- `intensity`: A 1D or N-dimensional array of floating-point scalar values representing the field magnitude [S3, unofficial].
- `gamma`: A float specifying the gamma compression exponent [S3, unofficial].

**Outputs:**
- `result`: An array of 8-bit unsigned integers (`uint8`) with values in $[0, 255]$ [S3, unofficial].

**Data Structures:**
- The input `intensity` is treated as a contiguous array of floats [G].
- The output `result` matches the shape of `intensity` and stores `uint8` values [G].

**Steps:**
1. **Filter Valid Data:** Identify finite values in `intensity` to compute robust statistics [S3, unofficial].
2. **Compute Percentile Bounds:** Calculate $lo$ as the 2nd percentile and $hi$ as the 98th percentile of the finite values [S2, unofficial]. (Alternative implementations use a global minimum $i_{min}$ and maximum $i_{max}$, or a 99th percentile saturation threshold $b_{max}$ [S3, unofficial].)
3. **Handle Degenerate Range:** If $hi - lo < 10^{-6}$, return a zero-filled array of the same shape and dtype as the input to prevent division by zero [S2, unofficial].
4. **Normalize:** Compute the raw normalized value $v = \frac{x - lo}{hi - lo}$ for each element $x$, then clip the result to $[0.0, 1.0]$ [S2, unofficial]. (Global variant: $norm = \max(0.0, \min(1.0, \frac{intensity - i_{min}}{\max(i_{max} - i_{min}, 10^{-9})}))$ [S3, unofficial].)
5. **Apply Gamma Compression:** Compute $compressed = v^{\gamma}$ [S3, unofficial].
6. **Scale to 8-bit:** Compute $result = \text{round}(compressed \times 255)$ and cast to `uint8` [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def intensity_to_grayscale(intensity: np.ndarray, gamma: float = 0.55) -> np.ndarray:
    """
    Map intensity field to 8-bit grayscale using percentile normalization and gamma compression.
    
    Args:
        intensity: Input scalar field (float32 or float64).
        gamma: Gamma compression exponent. Default 0.55 [S3, unofficial].
        
    Returns:
        uint8 array of shape intensity.shape with values [0, 255] [S3, unofficial].
    """
    # Step 1: Filter finite values for robust statistics [S3, unofficial]
    finite_mask = np.isfinite(intensity)
    if not np.any(finite_mask):
        return np.zeros_like(intensity, dtype=np.uint8)
        
    intensity_finite = intensity[finite_mask]
    
    # Step 2: Compute Percentile Bounds (2nd and 98th) [S2, unofficial]
    lo = np.percentile(intensity_finite, 2)
    hi = np.percentile(intensity_finite, 98)
    
    # Step 3: Handle Degenerate Range [S2, unofficial]
    range_val = hi - lo
    if range_val < 1e-6:
        return np.zeros_like(intensity, dtype=np.uint8)
        
    # Step 4: Normalize to [0, 1] and clip [S2, unofficial]
    normalized = np.clip((intensity - lo) / range_val, 0.0, 1.0)
    
    # Step 5: Apply Gamma Compression [S3, unofficial]
    compressed = np.power(normalized, gamma)
    
    # Step 6: Scale to 8-bit and Cast [S3, unofficial]
    result = np.round(compressed * 255).astype(np.uint8)
    
    return result
```

**Parameters:**
- `gamma`: Compression exponent with a default value of 0.55 [S3, unofficial]. Values below 1 expand the mid-range and brighten the low end [S3, unofficial]. Specific models may use 0.7, such as the Saturn model [S3, unofficial].
- Percentiles: 2nd and 98th are standard for robustness against outliers [S2, unofficial].

**Edge Cases:**
- **Division by Zero:** If $hi \approx lo$, the range is checked against $10^{-6}$ and a zero-filled array is returned to prevent division by zero [S2, unofficial]. (Global variants clamp the denominator to $10^{-9}$ instead [S3, unofficial].)
- **Non-Finite Values:** Infinite or NaN values are excluded from percentile calculation via finite masking [S3, unofficial].
- **Precision:** Intermediate calculations use `float32` or higher to prevent quantization errors before the final cast [S2, unofficial].

## Subtopics

### [Luminance Scaling](22241-luminance-scaling.md)
Converts multi-component unsigned char volumes (RGB) to single-component unsigned short volumes via weighted sums, preserving dynamic range in 16-bit space [Brief]. Chosen when reducing multi-channel data for pipelines lacking independent component processing [Brief].

## Operating characteristics
- **Time Complexity:** $O(N)$ for normalization, while percentile calculation typically requires $O(N \log N)$ or $O(N)$ depending on the selection algorithm [G].
- **Memory Complexity:** $O(N)$ for the output array, with $O(N)$ temporary storage for finite masking and percentile computation [G].
- **Performance:** Efficient on CPU/GPU with vectorized operations [G]. The use of percentiles is more expensive than min-max but provides robustness [G].
- **Strengths:** Robust to outliers and specular spikes compared to min-max normalization [S2, unofficial]. Gamma compression improves visibility of low-intensity features [S3, unofficial].
- **Limitations:** Requires a full dataset pass for global statistics, making it unsuitable for real-time streaming where bounds are unknown [G].
- **When to Use:** Pre-processing for volume rendering where contrast in low-intensity regions is critical and outliers are present [S2, S3, unofficial].
- **When Not to Use:** When strict global dynamic range preservation without outlier rejection is required, or when computational resources are extremely limited for percentile calculation [G].

## Background
Originating from techniques in volumetric data visualization and astrophysical field visualization, this method combines robust statistical normalization with perceptual gamma correction [S3, unofficial]. It is used in tools like ClearVolume-plus for medical imaging stacks [S1, unofficial] and in astrophysical visualization for magnetopause and bow shock field data [S3, unofficial]. The approach addresses the limitations of min-max normalization in the presence of extreme values common in scientific datasets [S2, unofficial].

## Sources
[S1] xwghua/clearvolume-plus, https://github.com/xwghua/clearvolume-plus, fetched 2026-10-26 (unofficial)
[S2] devarshh/volumetric-video-4dgs, https://github.com/devarshh/volumetric-video-4dgs, fetched 2026-10-26 (unofficial)
[S3] VitorFigueiredoResearch/AstroSplat-Browser-native-volumetric-visualization-for-astrophysical-vector-fields, https://github.com/VitorFigueiredoResearch/AstroSplat-Browser-native-volumetric-visualization-for-astrophysical-vector-fields, fetched 2026-10-26 (unofficial)
