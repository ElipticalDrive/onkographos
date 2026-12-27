# Heuristic Depth Estimation

Also called: pseudo-depth from monocular cues

## Overview
Heuristic Depth Estimation generates a pseudo-depth map from a single RGB image without machine learning, using luminance, local contrast, center bias, and vertical gradient to create a smooth relief [S1, unofficial]. Unlike learned methods that output metric or normalized disparity, this method produces a normalized relative depth map where higher values indicate closer proximity, derived from geometric and photometric priors [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: An RGB image of height $H$ and width $W$, represented as a NumPy array of shape $(H, W, 3)$ with values in $[0, 255]$ (uint8) [S1, unofficial].
- Output: A pseudo-depth map of shape $(H, W)$ with values in $[0, 1]$, where 1 is nearest and 0 is farthest [S1, unofficial].

**Data Structures:**
- `gray`: Float32 array $(H, W)$, normalized to $[0, 1]$ [S1, unofficial].
- `detail`: Float32 array $(H, W)$, representing local contrast energy [S1, unofficial].
- `center`: Float32 array $(H, W)$, radial distance bias [S1, unofficial].
- `vertical`: Float32 array $(H, W)$, vertical position bias [S1, unofficial].
- `depth`: Float32 array $(H, W)$, final combined depth [S1, unofficial].

**Steps:**
1. **Grayscale Conversion:** Convert the RGB image to grayscale and normalize to $[0, 1]$ [S1, unofficial].
   $$ \text{gray} = \frac{\text{Image.convert("L")}}{255.0} $$
2. **Local Contrast (Detail Energy):** Apply a Gaussian blur to `gray` with radius $r_1 = \max(2, W // 64)$ [S1, unofficial]. Compute absolute difference: $\text{diff} = |\text{gray} - \text{blur}_1|$ [S1, unofficial]. Clip `diff` to $[0, 1]$ after scaling by 4.0, convert to uint8, then apply a second Gaussian blur with radius $r_2 = \max(3, W // 48)$ [S1, unofficial]. Divide by 255.0 to get `detail` [S1, unofficial].
3. **Center Bias:** Create coordinate grids $yy, xx \in [0, H-1] \times [0, W-1]$ [S1, unofficial]. Calculate center coordinates $c_x = (W-1)/2.0$, $c_y = (H-1)/2.0$ [S1, unofficial]. Compute normalized radial distance $r$:
   $$ r = \sqrt{ \left(\frac{xx - c_x}{\max(c_x, 1)}\right)^2 + \left(\frac{yy - c_y}{\max(c_y, 1)}\right)^2 } $$
   Compute center bias:
   $$ \text{center} = 1.0 - \text{clip}(r, 0, 1) $$ [S1, unofficial].
4. **Vertical Gradient:** Compute vertical position bias:
   $$ \text{vertical} = \frac{yy}{\max(H-1, 1)} $$ [S1, unofficial]. This assumes objects lower in the frame are closer [S1, unofficial].
5. **Combination:** Combine components with fixed weights [S1, unofficial]:
   $$ \text{depth}_{\text{raw}} = 0.45 \cdot \text{normalize}(\text{detail}) + 0.25 \cdot \text{normalize}(\text{gray}) + 0.20 \cdot \text{center} + 0.10 \cdot \text{vertical} $$ [S1, unofficial].
   Where `normalize(x)` scales $x$ to $[0, 1]$ using 2nd and 98th percentiles [S1, unofficial].
6. **Final Smoothing:** Convert `depth_raw` to uint8, apply Gaussian blur with radius $r_3 = \max(2, W // 96)$ [S1, unofficial]. Divide by 255.0 and apply 2nd/98th percentile normalization [S1, unofficial].

**Parameters:**
- Detail weight: 0.45 [S1, unofficial]
- Luminance weight: 0.25 [S1, unofficial]
- Center bias weight: 0.20 [S1, unofficial]
- Vertical gradient weight: 0.10 [S1, unofficial]
- Gaussian radii: $r_1 = \max(2, W // 64)$, $r_2 = \max(3, W // 48)$, $r_3 = \max(2, W // 96)$ [S1, unofficial]

**Edge Cases and Pitfalls:**
- If the depth range (max - min) is less than $10^{-6}$, return a zero-filled array to avoid division by zero or noise amplification during normalization [S1, unofficial].
- The method assumes a standard perspective projection where lower vertical positions correspond to closer objects [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from PIL import Image, ImageFilter

def _normalize(x: np.ndarray) -> np.ndarray:
    """Normalize array to [0, 1] using 2nd and 98th percentiles."""
    p2 = np.percentile(x, 2)
    p98 = np.percentile(x, 98)
    if p98 - p2 < 1e-6:
        return np.zeros_like(x)
    return np.clip((x - p2) / (p98 - p2), 0, 1)

def heuristic_depth_estimate(rgb: np.ndarray) -> np.ndarray:
    """
    Generate pseudo-depth from RGB image using heuristic cues.
    Args:
        rgb: np.ndarray of shape (H, W, 3), values 0-255 (uint8).
    Returns:
        np.ndarray of shape (H, W), values in [0, 1].
    """
    h, w, _ = rgb.shape
    img = Image.fromarray(rgb.astype(np.uint8))
    
    # 1. Grayscale
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    
    # 2. Local Contrast
    blur1 = np.asarray(
        img.convert("L").filter(ImageFilter.GaussianBlur(radius=max(2, w // 64))),
        dtype=np.float32
    ) / 255.0
    detail = np.abs(gray - blur1)
    detail_scaled = np.clip(detail * 4.0, 0, 1)
    detail_uint8 = (detail_scaled * 255).astype(np.uint8)
    detail_img = Image.fromarray(detail_uint8)
    detail = np.asarray(
        detail_img.filter(ImageFilter.GaussianBlur(radius=max(3, w // 48))),
        dtype=np.float32
    ) / 255.0
    
    # 3. Center Bias
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    r = np.sqrt(((xx - cx) / max(cx, 1)) ** 2 + ((yy - cy) / max(cy, 1)) ** 2)
    center = 1.0 - np.clip(r, 0, 1)
    
    # 4. Vertical Gradient
    vertical = yy / max(h - 1, 1)
    
    # 5. Combine
    depth = (
        0.45 * _normalize(detail) +
        0.25 * _normalize(gray) +
        0.20 * center +
        0.10 * vertical
    )
    
    # 6. Final Smooth
    depth_uint8 = (depth * 255).astype(np.uint8)
    depth_img = Image.fromarray(depth_uint8)
    depth = np.asarray(
        depth_img.filter(ImageFilter.GaussianBlur(radius=max(2, w // 96))),
        dtype=np.float32
    ) / 255.0
    
    return _normalize(depth)
```

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Performance:** Not given in the sources [S1, unofficial].
- **Strengths:** No training data required, deterministic output, simple implementation [G].
- **Limitations:** Produces only relative depth, not metric depth. Accuracy is limited by heuristic assumptions (e.g., center bias, vertical gradient) which may not hold for all scenes [G].
- **When to Use:** Not given in the sources [S1, unofficial].
- **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
Heuristic depth estimation is an older technique rooted in computer vision and image processing, leveraging human perceptual cues such as luminance, contrast, and perspective to infer depth [G]. It is often used in computer graphics for generating pseudo-3D effects [G]. The specific implementation described here adapts monocular depth cues for volumetric video rendering [S1, unofficial].

## Sources
[S1] devarshh/volumetric-video-4dgs, https://github.com/devarshh/volumetric-video-4dgs, fetched 2026-10-26 (unofficial)
