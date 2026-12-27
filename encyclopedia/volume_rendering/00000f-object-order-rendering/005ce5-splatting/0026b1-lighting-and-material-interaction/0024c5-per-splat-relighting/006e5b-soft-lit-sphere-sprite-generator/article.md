# Soft-Lit Sphere Sprite Generator

Also called: CPU Point Sprite Renderer, Rough-Plastic Sphere Sprite

## Overview
Generates a 2D RGBA sprite representing a softly lit sphere with a restrained rough-plastic highlight, optimized for CPU-based point-cloud rendering without external renderer dependencies [S1, unofficial]. It serves as the visual primitive for the [Per-Splat Relighting](3371-per-splat-relighting.md) pipeline [G].

## How it works
**Inputs:**
- `radius`: Integer, sprite radius in pixels [S1, unofficial].
- `red`, `green`, `blue`: Integers in `[0, 255]`, base color components applied to the sprite [S1, unofficial].

**Outputs:**
- A 2D RGBA image of size `(2 * extent + 1, 2 * extent + 1, 4)` with `uint8` data type, where `extent = radius + 2` [S1, unofficial].

**Data Structures:**
- The sprite is stored as a 2D grid of pixels, each containing four channels: Red, Green, Blue, and Alpha [G].

**Parameters:**
- `radius`: Clamped to a minimum of 2 via `radius = max(radius, 2)` [S1, unofficial].
- Light direction: Fixed vector `[-0.48, -0.58, 0.66]` [S1, unofficial].
- Lighting weights: Ambient `0.64`, Diffuse `0.29`, Rim `0.07` [S1, unofficial].
- Highlight offset: `(0.32, 0.38)` [S1, unofficial].
- Highlight spread: `0.23` [S1, unofficial].
- Highlight intensity: `38.0` [S1, unofficial].

**Steps:**
1. **Grid Generation**: Compute grid coordinates `xx, yy` from `-extent` to `extent` where `extent = radius + 2` [S1, unofficial]. Normalize to `nx, ny` by dividing by `extent` [G].
2. **Sphere Masking**: Compute `squared_radius = nx**2 + ny**2` [S1, unofficial]. Determine `inside = squared_radius <= 1.0` [S1, unofficial]. Compute `nz = sqrt(clip(1.0 - squared_radius, 0.0, 1.0))` [S1, unofficial].
3. **Lighting Calculation**: Define light direction `light = [-0.48, -0.58, 0.66]` and normalize it [S1, unofficial]. Compute diffuse lighting `diffuse = clip(nx*lx + ny*ly + nz*lz, 0.0, 1.0)` and rim lighting `rim = clip(nz, 0.0, 1.0)` [S1, unofficial].
4. **Illumination & Highlight**: Combine lighting components: `illumination = 0.64 + 0.29 * diffuse + 0.07 * rim` [S1, unofficial]. Compute highlight: `highlight = exp(-(((nx + 0.32)/0.23)**2 + ((ny + 0.38)/0.23)**2))` [S1, unofficial].
5. **Color Compositing**: Multiply base RGB by illumination, add `38.0 * highlight`, clip to `[0, 255]` [S1, unofficial].
6. **Alpha Generation**: Compute edge alpha: `edge = clip((1.03 - sqrt(squared_radius)) * radius, 0.0, 1.0)` [S1, unofficial]. Set alpha to `edge * 255.0` for inside pixels, `0.0` outside [S1, unofficial].
7. **Output**: Concatenate RGB and alpha channels, convert to `uint8`, and return as a PIL Image [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from PIL import Image

def generate_soft_lit_sphere_sprite(radius: int, red: int, green: int, blue: int) -> Image.Image:
    radius = max(radius, 2)
    extent = radius + 2
    x = np.arange(-extent, extent + 1)
    y = np.arange(-extent, extent + 1)
    xx, yy = np.meshgrid(x, y)
    nx = xx / extent
    ny = yy / extent
    squared_radius = nx**2 + ny**2
    inside = squared_radius <= 1.0
    nz = np.sqrt(np.clip(1.0 - squared_radius, 0.0, 1.0))
    light = np.array([-0.48, -0.58, 0.66])
    light = light / np.linalg.norm(light)
    lx, ly, lz = light
    diffuse = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    rim = np.clip(nz, 0.0, 1.0)
    illumination = 0.64 + 0.29 * diffuse + 0.07 * rim
    highlight = np.exp(-(((nx + 0.32) / 0.23)**2 + ((ny + 0.38) / 0.23)**2))
    base = np.array([red, green, blue], dtype=np.float64)
    rgb = base[None, None, :] * illumination[..., None]
    rgb += 38.0 * highlight[..., None]
    rgb = np.clip(rgb, 0, 255)
    edge = np.clip((1.03 - np.sqrt(squared_radius)) * radius, 0.0, 1.0)
    alpha = edge * 255.0
    alpha[~inside] = 0.0
    sprite = np.stack([rgb[..., 0], rgb[..., 1], rgb[..., 2], alpha], axis=-1).astype(np.uint8)
    return Image.fromarray(sprite, mode='RGBA')
```

**Edge Cases and Pitfalls:**
- **Radius < 2**: The algorithm clamps `radius` to 2 to ensure sufficient resolution for the highlight and edge effects [S1, unofficial].
- **Precision**: Floating-point operations should be performed in `float32` or higher to avoid quantization artifacts in the highlight and alpha gradients [G].
- **Boundary Conditions**: The `clip` function is critical for `nz` and `diffuse` to prevent NaNs or negative values when `squared_radius` slightly exceeds 1.0 due to floating-point error [G].

## Operating characteristics
- **Time Complexity**: $O(R^2)$ where $R$ is the sprite radius, as the operations are element-wise across the grid [G].
- **Memory Complexity**: $O(R^2)$ for the output sprite, with no auxiliary data structures required [G].
- **Performance**: Not given in the sources.
- **Strengths**: No external renderer dependencies; lightweight; produces visually pleasing "rough-plastic" highlights that approximate complex lighting [S1, unofficial].
- **Limitations**: Fixed light direction; does not support dynamic lighting changes per-splat without regenerating the sprite; limited to spherical primitives [G].

## Background
Not given in the sources [G].

## Sources
[S1] Amazingren/Gaussian-JEPA, https://github.com/Amazingren/Gaussian-JEPA, fetched 2026-10-27 (unofficial)
