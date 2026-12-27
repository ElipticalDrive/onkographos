# Image Sampling

Also called: Grid Sample, Material Image Sampling, Point Color Resolution

## Overview
Image Sampling resolves the color of a rendered point by sampling a texture image at given UV coordinates, serving as the final color retrieval step in materials that utilize image textures [S1, unofficial]. It acts as the leaf node in the ray-primitive intersection hierarchy, translating normalized texture coordinates into discrete pixel values [S1, unofficial]. It differs from [Image Bounds Check](15846-image-bounds-check.md) by performing the actual data retrieval and coordinate mapping rather than merely validating coordinate validity [S1, unofficial].

## How it works
**Inputs:**
- `material`: An object containing `base_color` (default color), `image_index` (index into a texture array), and potentially `uv` coordinates.
- `uv`: A 2D vector $(u, v)$ in normalized texture space.
- `images`: A collection of flat image arrays, where each image is stored as a contiguous array of RGBA bytes.

**Outputs:**
- `color`: A 3-channel RGB color (byte tuple or float vector) sampled from the image, or `material.base_color` if sampling fails or is not configured.

**Data Structures:**
- Image array: Flat 1D array of bytes. Layout is row-major RGBA. Each pixel occupies 4 bytes: $R_0, G_1, B_2, A_3$.
- Dimensions: `width` ($W$) and `height` ($H$) in pixels.

**Steps:**
1. **Validation**: If `material.image_index` is `None` or `uv` is `None`, return `material.base_color` [S1, unofficial].
2. **Image Retrieval**: Retrieve the image array corresponding to `material.image_index` [S1, unofficial].
3. **Dimension Check**: Get $W$ and $H$. If $W \le 0$ or $H \le 0$, return `None` (or handle as error) [S1, unofficial].
4. **Coordinate Wrapping**: Wrap $u$ and $v$ to the $[0, 1)$ range using modulo arithmetic:
   $$ u' = u \pmod 1.0 $$
   $$ v' = v \pmod 1.0 $$
   [S1, unofficial]
5. **Pixel Coordinate Calculation**: Convert normalized coordinates to integer pixel indices $(x, y)$:
   $$ x = \lfloor u' \times W \rfloor $$
   $$ y = \lfloor v' \times H \rfloor $$
   Clamp $x$ to $[0, W-1]$ and $y$ to $[0, H-1]$ [S1, unofficial].
6. **Linear Index Calculation**: Calculate the byte offset in the flat array:
   $$ \text{index} = (y \times W + x) \times 4 $$
   [S1, unofficial]
7. **Color Extraction**: Read bytes at `index`, `index+1`, and `index+2` corresponding to R, G, and B channels. Return as a 3-channel color. Alpha is discarded in the standard return [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_images_at_xy(material, uv, images):
    # Step 1: Validation
    if material.image_index is None or uv is None:
        return material.base_color
    
    # Step 2: Image Retrieval
    img = images[material.image_index]
    
    # Step 3: Dimension Check
    width = img.width
    height = img.height
    
    if width <= 0 or height <= 0:
        return None  # Pitfall: Invalid dimensions [S1, unofficial]
    
    # Step 4: Coordinate Wrapping
    u = uv[0] % 1.0
    v = uv[1] % 1.0
    
    # Step 5: Pixel Coordinate Calculation
    # Cast to int (floor) and clamp
    x = int(u * width)
    y = int(v * height)
    
    # Clamp to [0, width-1] and [0, height-1]
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    
    # Step 6: Linear Index Calculation
    # RGBA layout: 4 bytes per pixel
    index = (y * width + x) * 4
    
    # Step 7: Color Extraction
    # Assuming img.data is a byte array or list of integers 0-255
    r = img.data[index]
    g = img.data[index + 1]
    b = img.data[index + 2]
    
    return (r, g, b)
```

**Parameters:**
- Modulo operator: Standard floating-point modulo. Behavior for negative inputs should be consistent with wrapping to $[0, 1)$ [S1, unofficial].
- Casting: Truncation towards zero (floor for positive values) is implied by "casting to int" in the context of positive UVs [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Invalid Dimensions**: If width or height is $\le 0$, the method returns `None` [S1, unofficial].
- **Boundary Clamping**: The method explicitly clamps coordinates to $[0, W-1]$ and $[0, H-1]$ after wrapping, ensuring no out-of-bounds access [S1, unofficial].
- **Alpha Handling**: The standard sampling returns only RGB. Alpha is ignored in the output color [S1, unofficial].

## Subtopics

### Image Format Conversion (Float to Int)
A CUDA kernel variant that converts a float-based 3-channel image into a 32-bit integer 4-channel image with fully opaque alpha [S2, unofficial]. It iterates over pixels using a grid-stride loop: `for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < w * h; i += step)` [S2, unofficial]. It computes 2D coordinates from the linear index: `x = i % w; y = i / w;` [S2, unofficial]. Each of the three source float channels is clamped and scaled to $[0, 255]$, shifted to the correct byte positions, and combined with a fixed alpha of `0xFF` into the output frame buffer [S2, unofficial]. Parameters include `step` (grid-stride increment, typically `blockDim.x * gridDim.x`) and `w, h` (image dimensions) [S2, unofficial]. This variant is used for preparing texture data for rendering pipelines that require integer formats [S2, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$ per sample. The operation involves constant-time arithmetic, modulo, and array access.
- **Memory Complexity**: $O(1)$ auxiliary space. The image data is accessed but not copied.
- **Performance**: Extremely fast, limited only by memory bandwidth if reading from VRAM. The CUDA variant [S2, unofficial] leverages parallel execution across pixels.
- **Strengths**: Simple, deterministic, and efficient for point-based color lookup.
- **Limitations**: No filtering (nearest-neighbor). High-frequency textures may exhibit aliasing. Does not handle mipmaps or anisotropic filtering.
- **When to use**: When point-color resolution is sufficient, or as a base for more complex sampling.
- **When not to use**: When smooth interpolation is required (use bilinear/trilinear sampling instead).

## Background
Originating from implementations in 3D Gaussian Splatting dataset builders and splatterers, this method provides a straightforward mechanism for resolving material colors from image textures [S1, unofficial][S2, unofficial]. It is commonly found in real-time rendering pipelines where simplicity and speed are prioritized over high-quality texture filtering. The CUDA variant [S2, unofficial] reflects optimizations for GPU-based texture format conversion.

## Sources
[S1] yumehiko/3dgs-dataset-builder, https://github.com/yumehiko/3dgs-dataset-builder, fetched 2026-10-27 (unofficial)
[S2] osreboot/Gaussian-Splatterer, https://github.com/osreboot/Gaussian-Splatterer, fetched 2026-11-03 (unofficial)
