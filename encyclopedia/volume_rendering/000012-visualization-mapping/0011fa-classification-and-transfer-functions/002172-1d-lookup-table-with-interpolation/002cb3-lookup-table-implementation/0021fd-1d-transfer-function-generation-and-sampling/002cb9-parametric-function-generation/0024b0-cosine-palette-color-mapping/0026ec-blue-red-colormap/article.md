# Blue-Red Colormap

Also called: Depth Normalization & Blue-Red Colormap, Depth Visualization, Depth Visualization via Min-Max Normalization, Disparity to Color Depth Conversion, Jet-like Colormap

## Overview
The Blue-Red Colormap converts raw disparity or depth maps into color-coded depth maps for visualization, handling invalid values and normalizing depth to the near-far range [S1, S2, unofficial]. It encodes distance information into a blue-to-red gradient [S2, unofficial]. The method processes raw depth or disparity data through normalization and channel-wise linear mapping [S1, unofficial].

## How it works
**Inputs:**
- Raw depth map $D$ (or disparity map $disp$) [S1, unofficial].
- Near plane distance $near$ and far plane distance $far$ [S1, unofficial].
- Global minimum $min_v$ and maximum $max_v$ of the depth values [S3, unofficial].

**Outputs:**
- RGB color image $C$ with channels $R, G, B \in [0, 1]$ (or $[0, 255]$ uint8) [S2, unofficial].

**Data Structures:**
- `depth`: 2D array of shape $(H, W)$ containing depth values [S3, unofficial].
- `render_buffer`: 2D array of shape $(H, W, 3)$ containing normalized depth vectors or final colors [S3, unofficial].

**Steps:**

1. **Handle Invalid Values:**
   Identify invalid disparity or depth values. Common sentinel values include $10^{10}$ or $2 \times 10^{10}$ [S1, unofficial].

2. **Normalization:**
   Normalize the depth values to the range $[0, 1]$ [S2, unofficial]. Two common approaches exist:
   - **Min-Max Normalization:**
     $$ x = \frac{depth - min_v}{max_v - min_v + \epsilon} $$
     where $\epsilon = 10^{-8}$ prevents division by zero [S2, S3, unofficial].
   - **Near-Far Normalization:**
     $$ x = \frac{depth - near}{far - near} $$
     This maps the rendering volume's near and far planes to 0 and 1 respectively [S1, unofficial].

3. **Channel Computation:**
   Compute the Red, Green, and Blue channels using piecewise linear functions of the normalized value $x \in [0, 1]$ [S2, unofficial]:
   - **Red Channel:**
     $$ R = \text{clip}(2x - 1, 0, 1) $$
   - **Green Channel:**
     $$ G = \text{clip}(1 - |2x - 1|, 0, 1) $$
   - **Blue Channel:**
     $$ B = \text{clip}(1 - 2x, 0, 1) $$
   Here, $\text{clip}(v, a, b)$ clamps $v$ to the range $[a, b]$ [G].

4. **Finalization:**
   Stack the channels into an RGB image. Multiply by 255 and cast to `uint8` for standard image formats [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def blue_red_colormap(depth, near=None, far=None, min_v=None, max_v=None, epsilon=1e-8):
    """
    Converts a depth map to a blue-red colormap.
    
    Args:
        depth: 2D numpy array of depth values.
        near: Optional near plane distance. If provided, uses near-far normalization.
        far: Optional far plane distance.
        min_v: Optional global minimum depth. If provided, uses min-max normalization.
        max_v: Optional global maximum depth.
        epsilon: Small constant to prevent division by zero.
        
    Returns:
        RGB image as uint8 numpy array of shape (H, W, 3).
    """
    # Handle invalid values (sentinels like 1e10 or 2e10)
    invalid_mask = np.isinf(depth) | (depth > 1e9)
    if np.any(invalid_mask):
        if near is not None and far is not None:
            depth[invalid_mask] = far
        else:
            depth[invalid_mask] = np.nan

    # Normalization
    if near is not None and far is not None:
        x = (depth - near) / (far - near + epsilon)
    elif min_v is not None and max_v is not None:
        x = (depth - min_v) / (max_v - min_v + epsilon)
    else:
        raise ValueError("Either (near, far) or (min_v, max_v) must be provided.")

    # Clip to [0, 1]
    x = np.clip(x, 0.0, 1.0)

    # Channel computation
    R = np.clip(2.0 * x - 1.0, 0.0, 1.0)
    G = np.clip(1.0 - np.abs(2.0 * x - 1.0), 0.0, 1.0)
    B = np.clip(1.0 - 2.0 * x, 0.0, 1.0)

    # Finalization
    rgb = np.stack([R, G, B], axis=-1)
    return (rgb * 255).astype(np.uint8)
```

**Parameters:**
- `epsilon`: Default $10^{-8}$ or $10^{-10}$ to prevent division by zero [S1, S2, unofficial].
- `near`, `far`: Rendering plane distances, extracted from generator configuration [S1, S3, unofficial].

**Edge Cases and Pitfalls:**
- **Division by Zero:** Prevented by adding $\epsilon$ to the denominator or using `max(1e-10, denominator)` [S1, S2, unofficial].
- **Invalid Disparities:** Disparities of $10^{10}$ or $2 \times 10^{10}$ indicate no prediction. These must be handled by setting them to the far plane distance or returning a uniform color (e.g., ones) [S1, unofficial].
- **Clipping:** Values outside $[0, 1]$ after normalization should be clipped to avoid out-of-bounds color values [S2, unofficial].

## Subtopics

### Disparity to Depth Conversion & Visualization
This variant specifically handles the conversion from predicted disparity maps to color-coded depth maps [S1, unofficial]. It includes steps to check for all-invalid disparities (returning ones), extract near/far planes, normalize disparity from $[-1, 1]$ to $[0, 1]$ via $disp/2 + 0.5$, convert to depth via $depth = 1/\max(10^{-10}, disp)$, set undefined values to far, normalize depth to $[0, 1]$ relative to near/far, and apply the colormap. It handles sentinel values like $10^{10}$ and $2 \times 10^{10}$ explicitly [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, https://github.com/sanchit1606/DeepScan3D-Single-X-ray-to-3D-CT-Reconstruction-using-Neural-Radiance-Fields-, fetched 2026-10-26 (unofficial)
[S2] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S3] Linyou/taichi-ngp-renderer, https://github.com/Linyou/taichi-ngp-renderer, fetched 2026-10-27 (unofficial)
