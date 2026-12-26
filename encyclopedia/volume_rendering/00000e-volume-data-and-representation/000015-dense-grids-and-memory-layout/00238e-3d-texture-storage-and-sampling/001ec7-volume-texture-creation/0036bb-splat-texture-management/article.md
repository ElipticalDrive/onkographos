# Splat Texture Management

Also called: DataArrayTexture creation, SH texture padding

## Overview
Splat Texture Management allocates a GPU texture buffer and pads spherical harmonic (SH) coefficient data to a fixed capacity required by the rendering pipeline [S1, unofficial]. It ensures the input array matches the expected dimensions and configures the texture for nearest-neighbor sampling [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** `data` (array of unsigned 32-bit integers containing splat parameters), `maxSplats` (integer, maximum number of splats supported by the texture buffer) [S1, unofficial].
- **Output:** A configured texture object ready for GPU upload.

**Data Structures:**
- **Texture:** 3D array texture with dimensions $(width, height, depth)$.
- **Format:** Integer RGBA format.
- **Type:** Unsigned integer type.
- **Filters:** Nearest-neighbor for both minification and magnification.
- **Mipmaps:** Disabled.

**Steps:**
1. **Validate Input:** Check if `data` is empty or undefined. If so, set the effective size to 1 to prevent degenerate texture dimensions [S1, unofficial].
2. **Calculate Padded Size:** Determine the required buffer capacity. For SH textures, the padded size is calculated as:
   $$ \text{paddedSize} = \text{maxSplats} \times 4 $$
   [S1, unofficial].
3. **Resize Data:** If the input `data.length` is less than `paddedSize`, allocate a new array of size `paddedSize`, copy the original data into it, and replace the original reference [S1, unofficial].
4. **Create Texture:** Instantiate the texture using the resized data and the specified dimensions [S1, unofficial].
5. **Configure Properties:** Set the format to integer RGBA, type to unsigned integer, filters to nearest-neighbor, and disable mipmap generation [S1, unofficial].

**Parameters:**
- `maxSplats`: Integer. The maximum number of splats the texture buffer can hold, used to compute padding dimensions and buffer capacity [S1, unofficial].

**Edge Cases:**
- **Empty Data:** If `data.length` is zero or undefined, the effective size is clamped to 1 to prevent degenerate texture dimensions [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants representing the target texture configuration
FORMAT_RGBA_INTEGER = 0
TYPE_UNSIGNED_INT = 0
FILTER_NEAREST = 0

class Texture:
    def __init__(self, data, width, height, depth):
        self.data = data
        self.width = width
        self.height = height
        self.depth = depth
        self.format = None
        self.type = None
        self.min_filter = None
        self.mag_filter = None
        self.generate_mipmaps = None

def create_splat_texture(data, max_splats, width, height, depth):
    # Step 1: Validate input
    if data is None or len(data) == 0:
        effective_size = 1
    else:
        effective_size = len(data)

    # Step 2: Calculate padded size
    padded_size = max_splats * 4

    # Step 3: Resize data if necessary
    if effective_size < padded_size:
        new_data = [0] * padded_size
        for i in range(effective_size):
            new_data[i] = data[i]
        data = new_data
        effective_size = padded_size

    # Step 4: Create Texture
    texture = Texture(data, width, height, depth)

    # Step 5: Configure Properties
    texture.format = FORMAT_RGBA_INTEGER
    texture.type = TYPE_UNSIGNED_INT
    texture.min_filter = FILTER_NEAREST
    texture.mag_filter = FILTER_NEAREST
    texture.generate_mipmaps = False

    return texture
```

## Subtopics

### [Splat Texture Upload](24639-splat-texture-upload.md)
[24639-splat-texture-upload.md]: Uploads pre-processed 3D Gaussian splat data (centers, scales, covariances, colors) from CPU to GPU 2D textures in chunks, separating data transfer from matrix transformation computation. Choose this when managing memory limits via `maxVertexes` and requiring asynchronous processing for large splat volumes.

## Operating characteristics
**Time and Memory Complexity:**
- Memory scales linearly with `maxSplats` due to the fixed padding multiplier of 4 [S1, unofficial].
- Time complexity is $O(\text{maxSplats})$ for padding allocation and data copying when resizing is required [G]. Texture creation steps are constant relative to data size, though actual GPU allocation time depends on driver implementation [G].

**Measured Performance and Scaling:**
- Not given in the sources.

**Strengths and Limitations:**
- **Strengths:** Ensures consistent buffer sizes for GPU shaders, preventing out-of-bounds errors. Nearest-neighbor filtering is efficient for discrete splat data [S1, unofficial].
- **Limitations:** Padding introduces memory overhead for sparse inputs. The fixed multiplier of 4 may not be optimal for all SH orders [S1, unofficial].

**When to Use:**
- Preparing splat data for Gaussian Splatting rendering where fixed-size buffers are required [S1, unofficial].

**When Not to Use:**
- Dynamic resizing without reallocation, or higher-order interpolation for splat centers [G].

## Background
This method originates from the `Gaussian-Splat-Lite` project, which adapts 3D Gaussian Splatting for efficient rendering [S1, unofficial]. The technique of padding SH textures to a multiple of 4 and configuring array textures with integer formats is documented in the project's source code [S1, unofficial].

## Sources
[S1] WilliamLiu-1997/Gaussian-Splat-Lite, https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite, fetched 2026-10-27 (unofficial)
