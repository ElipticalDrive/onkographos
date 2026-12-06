# Noise Floor Estimation via MAD and Adaptive Thresholding

Also called: Adaptive Noise Floor Estimation, Static Canvas Decomposition

## Overview
This method generates a soft $[0,1]$ mask from a residual field, gated by a robust per-frame floor calculated from the median and Median Absolute Deviation (MAD) of valid residuals [S1, unofficial]. It distinguishes itself from basic MAD estimation by introducing adaptive thresholding based on per-pixel noise statistics and spatial support filtering to isolate static background from dynamic foreground or noise [S1, unofficial]. It builds on [Noise Floor Estimation via MAD](3105-noise-floor-estimation-via-mad.md) [G].

## How it works
**Inputs:**
- `stack`: Array of shape $(T, H, W, C)$ containing multi-channel data across $T$ frames [S1, unofficial].
- `subject_masks`: Optional list of $T$ binary/soft masks to force inclusion in the static canvas [S1, unofficial].
- Parameters: `MASK_LO_FLOOR`, `MASK_SIGMA_LO`, `MASK_HI_FLOOR`, `MASK_SIGMA_HI` (threshold constants) [S1, unofficial].

**Outputs:**
- `m`: Soft mask array of shape $(T, H, W)$ with values in $[0, 1]$ [S1, unofficial].
- `static_srgb`: Static RGB canvas of shape $(H, W, 3)$ [S1, unofficial].
- `static_depth`: Static depth canvas of shape $(H, W)$ [S1, unofficial].

**Data Structures:**
- `resid`: Array $(T, H, W)$, residual magnitude [S1, unofficial].
- `sigma`: Array $(H, W)$, per-pixel noise floor estimate [S1, unofficial].
- `sigma_g`: Scalar, global sensor noise estimate [S1, unofficial].
- `lo`, `hi`: Arrays $(H, W)$, lower and upper thresholds [S1, unofficial].
- `strong`: Boolean array $(T, H, W)$, pixels where $m \ge 0.5$ [S1, unofficial].
- `mstack`: Array $(H, W)$, mean mask value across frames [S1, unofficial].

**Steps:**

1. **Compute Residuals:**
   For each frame $t$, compute the residual as the maximum absolute difference across channels relative to the median channel value:
   $$ \text{resid}[t] = \max_c \left| \text{stack}[t, :, :, c] - \text{median}(\text{stack}[t, :, :, :], \text{axis}=-1) \right| $$
   [S1, unofficial]

2. **Estimate Noise Statistics:**
   - Compute per-pixel noise floor $\sigma$ as the median of the residual across frames for each pixel:
     $$ \sigma = \text{median}(\text{resid}, \text{axis}=0) $$
   - Compute global sensor noise $\sigma_g$ as the median of $\sigma$:
     $$ \sigma_g = \text{median}(\sigma) $$
   - Cap $\sigma$ by the global estimate to prevent overestimation in noisy regions:
     $$ \sigma \leftarrow \min(\sigma, 3.0 \cdot \sigma_g + 4.0) $$
   [S1, unofficial]

3. **Compute Adaptive Thresholds:**
   For each pixel, calculate lower ($lo$) and upper ($hi$) thresholds using the per-pixel $\sigma$ and constants:
   $$ lo = \max(\text{MASK\_LO\_FLOOR}, \text{MASK\_SIGMA\_LO} \cdot \sigma) $$
   $$ hi = \max(\text{MASK\_HI\_FLOOR}, \text{MASK\_SIGMA\_HI} \cdot \sigma) $$
   [S1, unofficial]

4. **Generate Initial Soft Mask:**
   For each frame $t$, compute the mask $m[t]$ by normalizing the residual against the adaptive thresholds and clipping to $[0, 1]$:
   $$ m[t] = \text{clip}\left( \frac{\text{resid}[t] - lo}{\max(hi - lo, 10^{-6})}, 0, 1 \right) $$
   [S1, unofficial]

5. **Spatial Support Filtering:**
   - Identify strong pixels: `strong` = $(m \ge 0.5)$ [S1, unofficial].
   - Compute spatial support using a $3 \times 3$ box filter (sum of neighbors including self) on `strong` [S1, unofficial].
   - If a strong pixel has support $< \frac{2.5}{9.0}$ (isolated speckles), multiply its mask value by $0.25$ [S1, unofficial].

6. **Soft Halo Application:**
   Apply a soft halo to mask edges using a $3 \times 3$ box filter on $m$:
   $$ m \leftarrow \max\left(m, \text{box3}(m) \cdot 0.8\right) $$
   [S1, unofficial]

7. **Subject Mask Integration:**
   If `subject_masks` are provided, OR them into the mask:
   $$ m[t] \leftarrow \max(m[t], \text{clip}(\text{subject\_masks}[t], 0, 1)) $$
   [S1, unofficial]

8. **Static Canvas Extraction:**
   - Compute `mstack` as the mean of $m$ across all frames for each pixel [S1, unofficial].
   - Identify quiet pixels where `mstack < 0.4` [S1, unofficial].
   - Compute `static_srgb` and `static_depth` as the NaN-median of the input channels over frames where the pixel is quiet [S1, unofficial].

9. **Inpainting:**
   Identify holes in the static canvas where RGB or depth values are not finite [S1, unofficial]. Inpaint these holes using `_inpaint` [S1, unofficial].

**Alternative Floor Calculation:**
The sources also describe a MAD-based floor calculation: compute the median (`med`) and MAD (`mad`) of valid residuals, then calculate `floor = max(med + RESID_K * (1.4826 * mad), RESID_FLOOR_PX)` and clip `(resid - floor) / max(floor, 1e-3)` to $[0, 1]$ [S1, unofficial]. The adaptive thresholding path (Steps 2–4) is used here as it aligns with the method's title and provides per-pixel adaptation [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def _box3(arr: np.ndarray) -> np.ndarray:
    """3x3 box filter (sum of 3x3 neighborhood including self)."""
    padded = np.pad(arr, 1, mode='edge')
    return (padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:] +
            padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:] +
            padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:])

def noise_floor_estimation_and_adaptive_thresholding(
    stack: np.ndarray,
    subject_masks: list[np.ndarray] | None = None,
    mask_lo_floor: float = 0.0,
    mask_sigma_lo: float = 1.0,
    mask_hi_floor: float = 1.0,
    mask_sigma_hi: float = 2.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    stack: (T, H, W, C)
    Returns: m (T, H, W), static_srgb (H, W, 3), static_depth (H, W)
    """
    T, H, W, C = stack.shape
    
    # Step 1: Compute Residuals
    med_channels = np.median(stack, axis=-1, keepdims=True)
    resid = np.abs(stack - med_channels).max(axis=-1)
    
    # Step 2: Estimate Noise Statistics
    sigma = np.median(resid, axis=0)
    sigma_g = np.median(sigma)
    sigma = np.minimum(sigma, 3.0 * sigma_g + 4.0)
    
    # Step 3: Compute Adaptive Thresholds
    lo = np.maximum(mask_lo_floor, mask_sigma_lo * sigma)
    hi = np.maximum(mask_hi_floor, mask_sigma_hi * sigma)
    
    # Step 4: Generate Initial Soft Mask
    m = np.clip((resid - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)
        
    # Step 5: Spatial Support Filtering
    strong = (m >= 0.5)
    support = _box3(strong.astype(float))
    mask_factor = np.where((strong & (support < 2.5 / 9.0)), 0.25, 1.0)
    m = m * mask_factor
    
    # Step 6: Soft Halo
    m = np.maximum(m, _box3(m) * 0.8)
    
    # Step 7: Subject Mask Integration
    if subject_masks is not None:
        m = np.maximum(m, np.clip(np.stack(subject_masks, axis=0), 0.0, 1.0))
            
    # Step 8: Static Canvas Extraction
    mstack = np.mean(m, axis=0)
    quiet = (mstack < 0.4)
    
    # Extract RGB and Depth channels
    rgb_vals = stack[:, :, :, :3] if C >= 3 else np.full((T, H, W, 3), np.nan)
    depth_vals = stack[:, :, :, 3:4] if C >= 4 else np.full((T, H, W, 1), np.nan)
    
    # Compute NaN-median over frames where pixel is quiet
    static_srgb = np.where(quiet[..., None], np.nanmedian(rgb_vals, axis=0), np.nan)
    static_depth = np.where(quiet, np.nanmedian(depth_vals.squeeze(-1), axis=0), np.nan)
    
    # Step 9: Inpainting
    # Inpaint holes using _inpaint (not given in sources)
    # static_srgb = _inpaint(static_srgb, quiet)
    # static_depth = _inpaint(static_depth, quiet)
    
    return m, static_srgb, static_depth
```

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Robust to outliers due to MAD-based floor. Adaptive thresholds handle varying noise levels across the image [S1, unofficial]. Spatial filtering removes noise speckles [G].
- **Limitations:** Assumes static background exists. Inpainting is required for holes, which may introduce artifacts [G].
- **When to use:** When separating static background from dynamic foreground or noise in a video sequence [G].
- **When not to use:** When no static background exists or when noise is non-stationary in a way that violates the MAD assumption [G].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] devarshh/volumetric-video-4dgs, https://github.com/devarshh/volumetric-video-4dgs, fetched 2026-10-26 (unofficial)
