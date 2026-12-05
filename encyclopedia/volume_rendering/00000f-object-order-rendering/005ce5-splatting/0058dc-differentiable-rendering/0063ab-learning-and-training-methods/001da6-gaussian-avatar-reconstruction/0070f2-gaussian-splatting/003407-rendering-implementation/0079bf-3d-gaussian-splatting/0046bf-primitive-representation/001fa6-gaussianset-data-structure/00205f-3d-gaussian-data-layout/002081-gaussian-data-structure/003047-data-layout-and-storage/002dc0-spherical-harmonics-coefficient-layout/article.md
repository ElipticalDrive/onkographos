# Spherical Harmonics Coefficient Layout

Also called: Per-Dimension SH Storage, SH Buffer Layout

## Overview
This layout defines the memory organization for Spherical Harmonics (SH) coefficients in 3D Gaussian Splatting, storing per-splat color variation data in a contiguous `FloatBuffer` [S1, unofficial]. It groups data by splat index, then coefficient index, then spatial dimension (x, y, z), optimizing for sequential coefficient retrieval during rendering [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A collection of $N$ Gaussian splats, each containing SH coefficients up to a specified degree.
- Output: A contiguous `FloatBuffer` of size $N \times D \times 3$, where $D$ is the number of SH coefficients per channel [S1, unofficial].

**Data Structures:**
The coefficients are stored in a single flat buffer using a Structure-of-Arrays (SoA) pattern [S1, unofficial]. The memory order is strictly grouped by splat, then coefficient index, then spatial dimension [S1, unofficial].
- **Splat Index ($i$):** $0 \dots N-1$
- **Coefficient Index ($d$):** $0 \dots D-1$
- **Spatial Dimension ($c$):** $0$ (Red), $1$ (Green), $2$ (Blue) [S1, unofficial]

The total number of coefficients $D$ (referred to as `shDimensions` in the source) depends on the SH degree and is calculated via `Splats.dimensionsForDegree(shDegree)` [S1, unofficial].

**Indexing Formula:**
For a splat $i$, coefficient $d$, and channel $c$, the linear buffer index is:
$$ \text{index} = (i \times D + d) \times 3 + c $$
This formula maps the 3D logical coordinates to the 1D flat buffer [S1, unofficial].

**Steps:**
1. Determine the SH degree and calculate $D$ using `Splats.dimensionsForDegree(shDegree)` [S1, unofficial].
2. Allocate a `FloatBuffer` of size $N \times D \times 3$ using 32-bit floating-point values [S1, unofficial].
3. Iterate through each splat $i$ from $0$ to $N-1$ [S1, unofficial].
4. For each splat, iterate through each coefficient index $d$ from $0$ to $D-1$ [S1, unofficial].
5. For each coefficient, write the three spatial components to the buffer at indices `((i * D) + d) * 3 + 0`, `+1`, and `+2` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def write_sh_coefficients(splats, sh_degree):
    """
    Writes SH coefficients into a flat buffer in Per-Dimension layout.
    
    Args:
        splats: List of N Splat objects.
        sh_degree: The degree of SH to store.
        
    Returns:
        A flat list of floats representing the buffer.
    """
    # Calculate number of coefficients per channel based on degree [G]
    sh_dimensions = (sh_degree + 1) ** 2
    
    n = len(splats)
    buffer_size = n * sh_dimensions * 3
    buffer = [0.0] * buffer_size
    
    for i in range(n):
        splat = splats[i]
        for d in range(sh_dimensions):
            buffer[(i * sh_dimensions + d) * 3 + 0] = splat.sh_x[d]
            buffer[(i * sh_dimensions + d) * 3 + 1] = splat.sh_y[d]
            buffer[(i * sh_dimensions + d) * 3 + 2] = splat.sh_z[d]
            
    return buffer
```

**Parameters:**
- `sh_degree`: Integer. Typical value is 3 [S1, unofficial].
- `sh_dimensions` ($D$): Integer. Total coefficients per channel, calculated per degree [S1, unofficial].

**Edge Cases:**
- **Degree Mismatch:** Ensure the buffer size matches the expected $D$ for the given degree [S1, unofficial].
- **Precision:** SH coefficients are stored as 32-bit floats; ensure the buffer type matches to avoid truncation [S1, unofficial].

## Subtopics

### [SH Coefficient Interleaving](15882-sh-coefficient-interleaving.md)
SH Coefficient Interleaving packs coefficients into a single contiguous array by grouping coefficients by channel rather than by degree. It differs from the per-dimension layout by ensuring all color channels for a specific SH degree are stored adjacently, optimizing for vectorized processing of the RGB triplet during the final color computation step. Choose this variant when rendering shaders require tightly packed RGB triplets per degree to maximize SIMD utilization. [SH Coefficient Interleaving](15882-sh-coefficient-interleaving.md)

### Spherical Harmonics Texture Management
In streaming or LOD-based implementations, SH coefficients are stored in separate GPU textures keyed by block identifiers rather than a single flat buffer [S2, unofficial]. The management process iterates over SH keys, reusing existing textures, marking them for update if `needsUpdate` is true, or creating new textures from extra data if present [S2, unofficial]. Choose this variant when memory bandwidth is constrained or when dynamic texture atlases are required for streamed scenes.

### INT8 Spherical Harmonics
Some acceleration methods use INT8 quantization for SH coefficients to reduce memory traffic and bandwidth [S3, unofficial]. This variant compresses the coefficient data, requiring dequantization during the rendering or preprocessing stage, and is often paired with hardware acceleration features like Tensor Cores [S3, unofficial]. Choose this variant when operating on hardware with dedicated integer tensor units and when precision loss from quantization is acceptable for the target resolution.

## Operating characteristics
- **Memory Complexity:** $O(N \times D)$ floats, where $D$ is the number of coefficients per channel [S1, unofficial].
- **Access Pattern:** Sequential access within a splat's coefficients is cache-friendly; random access by splat index is $O(1)$ using the indexing formula [S1, unofficial].
- **Strengths:** Simple indexing logic; highly compatible with standard buffer layouts in graphics APIs and compute shaders [S1, unofficial].
- **Limitations:** May require gathering operations in shaders if the rendering pipeline expects interleaved RGB data per coefficient [S1, unofficial].
- **Performance:** Rendering speed is bound by GPU memory bandwidth; quantized variants (INT8) offer significant bandwidth savings on supported hardware [S3, unofficial].
- **Scaling:** Buffer size scales linearly with splat count $N$ and degree $D$ [S1, unofficial].
- **When to use:** Standard offline or real-time rendering where memory layout simplicity and predictable indexing are prioritized.
- **When not to use:** Streaming scenarios requiring dynamic texture management or hardware-constrained environments requiring INT8 quantization.

## Background
This layout is a standard component of the 3D Gaussian Splatting rendering pipeline, specifically within the data structure management for Gaussian primitives [S1, unofficial]. It originates from the implementation details of popular 3DGS libraries and engines, such as JSplat and Gaussian-Splat-Lite, which define how spectral color information is stored alongside position, scale, and rotation [S1, unofficial][S2, unofficial].

## Sources
[S1] JSplat, https://github.com/javagl/JSplat, fetched 2026-10-30 (unofficial)
[S2] WilliamLiu-1997/Gaussian-Splat-Lite, https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite, fetched 2026-10-27 (unofficial)
[S3] RoofGS: Roofline-Guided End-to-End Acceleration of 3D Gaussian Splatting, https://arxiv.org/abs/2608.15785, fetched 2026-10-29 (unofficial)
