# Quantization and Packing for Standard Codecs

Also called: Canvas Packing, Feature Quantization

## Overview
This method maps multichannel floating-point feature planes to fixed-precision integer canvases compatible with standard image and video codecs (e.g., JPEG, AV1) [S1]. It solves the incompatibility between neural volume representations (which output high-dimensional, continuous tensors) and standard compression pipelines (which expect 1- or 3-channel, fixed-bit-depth images) [S1]. It sets itself apart from generic quantization by explicitly coupling the numerical range mapping with spatial channel packing strategies designed to minimize cross-channel mixing artifacts during codec encoding [S1].

## How it works
**Inputs:**
- Appearance planes $P$: A tensor of shape $[C, H, W]$ where $C$ is the number of channels (e.g., $C=48$) [S1].
- Density grid $D$: A tensor representing opacity/density [S1].
- Quantization strategy: `AbsMax` or `Channelwise` [S1].

**Outputs:**
- Packed canvases $Y$: Tensors with $C_{out} \in \{1, 3\}$ channels, ready for codec input [S1].
- Metadata: Quantization bounds $[\alpha, \beta]$ per channel or global [S1].

**Data Structures:**
- **Canvas:** A 3D tensor $Y \in \mathbb{R}^{C_{out} \times H' \times W'}$ with values in $[0, 1]$ (normalized) or integer range depending on codec stage [S1].
- **Bounds:** For `AbsMax`, a single pair $[\alpha, \beta]$. For `Channelwise`, a list of pairs $[\alpha_c, \beta_c]$ for each channel $c$ [S1].

**Steps:**

1. **Quantization Range Estimation:**
   - If `AbsMax`: Determine a fixed range $[\alpha, \beta]$ shared by all channels [S1].
   - If `Channelwise`: For each channel $c$, compute the central 95% range [S1]. Let $\alpha_c$ be the 2.5th percentile and $\beta_c$ be the 97.5th percentile of channel $c$'s values [S1].

2. **Normalization to [0, 1]:**
   For each element $X$ in the input tensor (or per-channel element $X_c$):
   $$
   X_{01} = \mathrm{clip}\left(\frac{X - \alpha}{\beta - \alpha}, 0, 1\right)
   $$
   Dequantization for reconstruction is:
   $$
   \widehat{X} = X_{01}(\beta - \alpha) + \alpha
   $$
   [S1]

3. **Packing:**
   Map the normalized tensor $X_{01}$ to a canvas $Y$ with $C_{out} \in \{1, 3\}$ channels [S1]. Three strategies are defined for appearance planes $P$ with $C=48$ [S1]:
   - **FlattenGray:** Stacks all channels spatially into a single monochrome canvas. For $C=48$, the layout becomes $[1, 6H, 8W]$ [S1]. This avoids cross-channel mixing [S1].
   - **FlattenRGB:** Groups channels into three equal groups (16 channels each). The layout becomes $[3, 4H, 4W]$ [S1].
   - **PixelShuffle:** Rearranges channels into spatial neighborhoods (spatial-to-depth). The layout also becomes $[3, 4H, 4W]$ [S1].

   For the density grid $D$, tile it into a single monochrome canvas (1 channel) and encode as grayscale to avoid mixing across channels [S1].

4. **Codec Encoding:**
   Invoke the codec $\mathcal{C}_q$ on each canvas $Y$ to produce a bitstream $b$ and reconstructed canvas $\widehat{Y}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def quantize_and_pack(tensor, strategy='Channelwise', packing='FlattenGray'):
    """
    Quantize and pack a multichannel tensor for standard codecs.
    
    Args:
        tensor: np.ndarray of shape (C, H, W)
        strategy: 'AbsMax' or 'Channelwise'
        packing: 'FlattenGray', 'FlattenRGB', or 'PixelShuffle'
        
    Returns:
        canvas: np.ndarray of shape (C_out, H', W') in [0, 1]
        bounds: list of (alpha, beta) tuples, one per channel or one global
    """
    C, H, W = tensor.shape
    bounds = []
    quantized = np.zeros_like(tensor)

    if strategy == 'AbsMax':
        alpha = np.min(tensor)
        beta = np.max(tensor)
        bounds.append((alpha, beta))
        for c in range(C):
            quantized[c] = np.clip((tensor[c] - alpha) / (beta - alpha), 0, 1)
    elif strategy == 'Channelwise':
        for c in range(C):
            alpha = np.percentile(tensor[c], 2.5)
            beta = np.percentile(tensor[c], 97.5)
            bounds.append((alpha, beta))
            quantized[c] = np.clip((tensor[c] - alpha) / (beta - alpha), 0, 1)
    else:
        raise ValueError("Unknown strategy")

    if packing == 'FlattenGray':
        # Stacks all channels spatially into a single monochrome canvas.
        # For C=48, H, W -> [1, 6H, 8W]
        canvas = quantized.reshape(1, 6 * H, 8 * W)
    elif packing == 'FlattenRGB':
        # Groups channels into three groups of 16, resulting in [3, 4H, 4W]
        canvas = np.zeros((3, 4 * H, 4 * W))
        for i in range(3):
            group = quantized[i * 16:(i + 1) * 16]
            canvas[i] = group.reshape(4 * H, 4 * W)
    elif packing == 'PixelShuffle':
        # Rearranges channels into spatial neighborhoods, resulting in [3, 4H, 4W]
        canvas = np.zeros((3, 4 * H, 4 * W))
        for i in range(3):
            group = quantized[i * 16:(i + 1) * 16]
            # Reshape (16, H, W) to (4, 4, H, W) then shuffle to (4H, 4W)
            reshaped = group.reshape(4, 4, H, W)
            shuffled = reshaped.transpose(0, 2, 1, 3).reshape(4 * H, 4 * W)
            canvas[i] = shuffled
    else:
        raise ValueError("Unknown packing strategy")

    return canvas, bounds
```

**Edge Cases and Pitfalls:**
- **Precision:** Quantization introduces error. `Channelwise` preserves per-channel dynamic range better than `AbsMax` if channels have different scales [S1].
- **Boundary:** Clipping to $[0, 1]$ discards outliers outside the estimated range [S1].
- **Mixing:** `FlattenGray` avoids cross-channel mixing [S1].

## Subtopics

### 16-bit PNG Parameter Compression
- **Definition:** Compresses parameters into two 8-bit PNG files representing the low and high bytes of 16-bit quantized values [S2, unofficial].
- **Method:** Reshape the parameter grid to a target image side length `n_sidelen`. Compute per-channel min/max. Normalize to $[0, 1]$, scale to $[0, 65535]$, round to `uint16` [S2, unofficial]. Split into low and high bytes. Save as separate PNGs [S2, unofficial].
- **Formula:** $img = \lfloor \frac{grid - mins}{maxs - mins} \times 65535 \rceil$ [S2, unofficial].
- **Parameters:** `n_sidelen` (int): target image side length for reshaping the parameter grid [S2, unofficial].
- **Code:**
  ```python
  img = np.array([...], dtype=np.uint16) # Quantized 16-bit values
  img_l = img & 0xFF
  img_u = (img >> 8) & 0xFF
  ```
  [S2, unofficial]

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** CATRF with this method achieves BD-rate improvements of -40.5% to -63.3% compared to TeTriRF across different codecs and bitrates [S1].
- **Strengths:** Compatible with standard, widely available codecs. `Channelwise` quantization preserves detail in high-dynamic-range channels. `FlattenGray` avoids cross-channel mixing [S1].
- **Limitations:** Quantization error is irreversible. Packing strategies change spatial dimensions (e.g., $[H, W]$ to $[4H, 4W]$ for $C=48$) [S1].

## Background
This method is part of the CATRF (Codec-Adaptive TriPlane Radiance Fields) framework for volumetric content delivery [S1]. It addresses the need to compress neural radiance fields (NeRFs) and similar representations for streaming and storage using standard image/video codecs [S1]. The approach was introduced in the CATRF paper [S1].

## Sources
[S1] CATRF: Codec-Adaptive TriPlane Radiance Fields for Volumetric Content Delivery, https://doi.org/10.1109/cvprf71909.2026.00048, fetched 2026-10-30
[S2] SNU-ARC/GS-Scale, https://github.com/SNU-ARC/GS-Scale, fetched 2026-10-27 (unofficial)
