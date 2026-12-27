# Byte-depth ladder scaling
Also called: RGBA16/32 scaling, Wider channel encoding

## Overview
Byte-depth ladder scaling is a texture format selection strategy for the UVW atlas that increases the addressable world volume by widening the bit-depth of the RGB color channels, without altering the fundamental bijection between pixel color and voxel coordinates [S1, unofficial]. It distinguishes itself from sibling methods by treating the color channel width as the primary lever for scale, allowing the system to jump from meter-scale to planetary-scale environments while maintaining the "color-is-address" property [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** Target world volume dimensions (axis size $N$), voxel resolution (e.g., 1 cm/voxel), and hardware constraints (VRAM limits, GPU driver support) [S1, unofficial].
*   **Output:** A texture format specification (e.g., `RGBA16UI`, `RGBA32F`) and the corresponding atlas dimensions or array structure [S1, unofficial].

**Data Structures**
The atlas is a 2D texture (or texture array) where each pixel stores a 4-component vector [S1, unofficial]. The layout depends on the chosen bit-depth:
*   **RGBA8:** 4 bytes per pixel. Channels are 8-bit unsigned integers [S1, unofficial].
*   **RGBA16UI:** 8 bytes per pixel. Channels are 16-bit unsigned integers [S1, unofficial].
*   **RGBA16F:** 8 bytes per pixel. Channels are 16-bit floating-point numbers [S1, unofficial].
*   **RGBA32F:** 16 bytes per pixel. Channels are 32-bit floating-point numbers [S1, unofficial].
*   **RGBA32UI:** 16 bytes per pixel. Channels are 32-bit unsigned integers [S1, unofficial].

**Numbered Steps**
1.  **Determine Axis Size Requirement:** Calculate the maximum coordinate $N$ required for the world along any single axis [S1, unofficial].
2.  **Select Format:** Choose a format from the ladder that satisfies $N$ while maintaining bit-exact identity if required by downstream consumers (e.g., picking buffers, ControlNet conditioning) [S1, unofficial].
    *   If $N \le 256$: Use `RGBA8` [S1, unofficial].
    *   If $256 < N \le 1024$: Use `RGBA16F` (lossy above 1024) or `RGBA16UI` (exact) [S1, unofficial].
    *   If $1024 < N \le 65,536$: Use `RGBA16UI` [S1, unofficial].
    *   If $65,536 < N \le 16,777,216$ ($2^{24}$): Use `RGBA32F` (exact) or `RGBA32UI` (exact) [S1, unofficial].
    *   If $N > 16,777,216$: Use `RGBA32UI` [S1, unofficial].
3.  **Handle Addressing Limits:**
    *   If the required atlas dimensions ($N \times N$) exceed single-texture limits (e.g., $65,536 \times 65,536 = 4.29$ billion pixels for `RGBA16`), shard the atlas into a texture array [S1, unofficial].
    *   For scales exceeding millions of voxels per axis, storage becomes the constraint rather than addressing; implement sparse virtual-tile data structures (e.g., GigaVoxels/Crassin) where the coordinate space remains bijective within each leaf tile [S1, unofficial].
4.  **Configure Rendering:**
    *   Set output color space to `LinearSRGBColorSpace` to prevent gamma conversion from altering the byte values [S1, unofficial].
    *   Disable tone mapping (`NoToneMapping`) to ensure byte-faithful display [S1, unofficial].
    *   Enable MSAA to smooth cube edges, as the hover-decode mechanism is removed [S1, unofficial].
    *   Cap pixel ratio at `min(devicePixelRatio, 2)` to balance quality and performance [S1, unofficial].

**Formulas**
*   **Total Addressable Voxels:** $V_{total} = N_u \times N_v \times N_w$, where $N_c = 2^{B_c}$ and $B_c$ is the bit-width per channel [S1, unofficial].
*   **World Volume:** $V_{world} = N \times (\text{voxel\_size})^3$ [S1, unofficial].

**Parameters**
*   **RGBA8:** 8-bit per channel. Axis size 256. Cube size 2.5 m @ 1 cm/voxel. Total addressable $2^{24}$ (16.7M). Identity: byte-perfect. GPU Support: Universal [S1, unofficial].
*   **RGBA16UI:** 16-bit per channel. Axis size 65,536. Cube size 655 m @ 1 cm/voxel. Total addressable $2^{48}$ (281T). Identity: uint16-perfect. GPU Support: WebGL2 + `EXT_color_buffer_integer` [S1, unofficial].
*   **RGBA16F:** 16-bit float per channel. Axis size $\le 1024$ (limited by mantissa). Cube size 10 m @ 1 cm/voxel. Total addressable $\approx 10^9$ (exact). Identity: lossy >1024. GPU Support: WebGL2 native [S1, unofficial].
*   **RGBA32F:** 32-bit float per channel. Axis size $2^{24}$ (16.7M). Cube size 167 km. Total addressable $4.7 \times 10^{21}$. Identity: exact $\le 2^{24}$, lossy past. GPU Support: WebGL2 native [S1, unofficial].
*   **RGBA32UI:** 32-bit integer per channel. Axis size $2^{32}$ (4.29B). Cube size 42,000 km. Total addressable $7.9 \times 10^{28}$. Identity: uint32-perfect. GPU Support: WebGL2 + `EXT_color_buffer_integer` [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Float Precision Loss:** `RGBA16F` and `RGBA32F` lose bit-exact integer identity above $2^{24}$ (for 32F) or 1024 (for 16F mantissa) [S1, unofficial]. This compromises the byte-perfect property required for downstream consumers like ControlNet conditioning and picking buffers [S1, unofficial].
*   **Hardware Support:** `EXT_color_buffer_integer` is desktop-only in some contexts; Quest 3 Adreno 740 supports it, but older mobile devices may not [S1, unofficial].
*   **VRAM Constraints:** Scaling from $256^3$ to $1024^3$ doubles the per-pixel atlas cost to 8 B; a $4096^2$ atlas requires 128 MB VRAM [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def select_atlas_format(target_axis_size: int, require_byte_perfect: bool) -> str:
    """
    Selects the appropriate RGBA format for the UVW atlas based on world scale.
    
    Args:
        target_axis_size: The maximum coordinate value along any axis (N).
        require_byte_perfect: If True, integer formats are preferred to avoid float precision loss.
        
    Returns:
        A string representing the texture format (e.g., 'RGBA8', 'RGBA16UI').
    """
    if target_axis_size <= 256:
        return "RGBA8"
    
    if target_axis_size <= 1024:
        if require_byte_perfect:
            return "RGBA16UI"
        else:
            return "RGBA16F"
            
    if target_axis_size <= 65536:
        return "RGBA16UI"
        
    if target_axis_size <= 16777216: # 2^24
        if require_byte_perfect:
            return "RGBA32UI"
        else:
            return "RGBA32F"
            
    if require_byte_perfect:
        return "RGBA32UI"
    else:
        return "RGBA32F"

def configure_render_pass(config: dict) -> dict:
    """
    Configures the rendering pass to preserve byte values.
    """
    # Set output color space to linear to skip gamma conversion
    config["color_space"] = "LinearSRGBColorSpace"
    
    # Disable tone mapping to prevent curve shifts
    config["tone_mapping"] = "NoToneMapping"
    
    # Enable MSAA for edge smoothing
    config["msaa"] = True
    
    # Cap pixel ratio for performance
    config["pixel_ratio"] = min(config.get("device_pixel_ratio", 1.0), 2)
    
    return config
```

## Subtopics

### Sparse Virtual-Tile Data Structures
A storage optimization used when scaling to millions of voxels per axis, where storage becomes the constraint rather than addressing [S1, unofficial]. It maintains bijective coordinate space within each leaf tile [S1, unofficial]. Choose when VRAM is exhausted by dense grids [S1, unofficial]. [Link](24535-world-coord-keyed-canonical-encoding-via-bidirectional-uvw-r.md)

### Texture Array Sharding
A memory layout technique used when atlas dimensions exceed single-texture limits (e.g., $65,536 \times 65,536$ pixels) [S1, unofficial]. It keeps VRAM bounded by populated voxels [S1, unofficial]. Choose when using `RGBA16UI` for large worlds [S1, unofficial]. [Link](24535-world-coord-keyed-canonical-encoding-via-bidirectional-uvw-r.md)

## Operating characteristics
*   **Time Complexity:** O(1) lookup for voxel coordinates via texture sampling, regardless of scale [S1, unofficial].
*   **Memory Complexity:** Scales linearly with the number of populated voxels in the atlas [S1, unofficial]. For dense grids, VRAM usage is $N^2 \times \text{bytes\_per\_pixel}$ [S1, unofficial]. For scales exceeding millions of voxels per axis, storage becomes the constraint rather than addressing [S1, unofficial].
*   **Measured Performance:** Estimated VRAM ~80–100 MB for typical setups [S1, unofficial]. FPS is vsync-locked on GPUs post-2018, and solid at 90 Hz on Quest 3 [S1, unofficial].
*   **Strengths:** Simple bijection; no complex coordinate transformations; scalable from meters to planetary scales [S1, unofficial].
*   **Limitations:** Float formats lose precision at large scales; integer formats require specific GPU extensions; VRAM can become a bottleneck at very large scales without sparsity [S1, unofficial].
*   **When to Use:** When the world volume exceeds the addressable range of the current format (e.g., >256^3 for RGBA8) and byte-perfect coordinate retrieval is required [S1, unofficial].
*   **When Not to Use:** When the scene is small enough for RGBA8, or when hardware does not support the required extensions (e.g., `EXT_color_buffer_integer`) and float precision loss is unacceptable [S1, unofficial].

## Background
Byte-depth ladder scaling is part of the World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas technique, introduced in discussions surrounding the Lyra project [S1, unofficial]. It addresses the limitation of 8-bit color channels (256^3 voxels) by leveraging wider color channels to expand the addressable space while maintaining the "color-is-address" property [S1, unofficial].

## Sources
[S1] RFC: World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas (alternative to frame-keyed Sparse3DCache), https://github.com/nv-tlabs/lyra/issues/60, fetched 2026-10-25 (unofficial)
