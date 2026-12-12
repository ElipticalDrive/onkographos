# Mipmap Generation

Also called: 3D Texture Mipmap Generation, Compute Shader Mipmap Generation, Volume Mipmapping

## Overview
Mipmap generation creates a hierarchy of downscaled volume data representations to enable multi-resolution rendering and faster traversal [S2, unofficial]. It solves the problem of visual artifacts caused by mismatched sampling rates between the source data and the rendering resolution by selecting and interpolating from a hierarchy of pre-computed, downsampled data levels [S1, unofficial]. When the volume is viewed from a distance, the GPU samples from a smaller, more appropriate mipmap level instead of the full-resolution texture, which reduces aliasing artefacts and improves rendering speed [S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A base volume texture (Level 0).
*   **Output:** A mipmap chain where Level 0 is always the original data, Level 1 is 2x downsampling, level 2 is 3x downsampling, and level n is (n+1)x downsampling [S2, unofficial].

**Data Structures:**
The mipmap level is managed via a `MipmapLevel` structure containing:
*   `sizeX_`, `sizeY_`, `sizeZ_`: Integer dimensions of the current level [S2, unofficial].
*   `dataCpu_`: Pointer to CPU-side data [S2, unofficial].
*   `dataGpu_`: CUDA array or GPU buffer handle [S2, unofficial].
*   `dataTex_`: CUDA texture object or GPU texture reference [S2, unofficial].
*   `cpuDataCounter_`, `gpuDataCounter_`: Usage counters for synchronization [S2, unofficial].
*   `parent_`: Reference to the parent Volume object [S2, unofficial].

**Parameters:**
*   **Filter Mode:**
    *   `MipmapFilterMode::AVERAGE`: Applies average filtering when generating the mipmap level [S2, unofficial].
    *   `MipmapFilterMode::HALTON`: Uses Halton sampling to select voxels when generating the mipmap level [S2, unofficial].
*   **WebGPU Specific:**
    *   `UNFILTERABLE`: Boolean define to switch between sampler-based filtering and `textureLoad`-based averaging for formats like `RGBA32F` on devices lacking `float32-filterable` capability [S5, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Set `current_dim` to the grid resolution and `mip_level` to 0 [S1, unofficial].
2.  **Loop Condition:** While `current_dim` $\ge 1$: set resolution and mip uniforms [S1, unofficial].
3.  **Check Existence:** Verify if the current `mip_level` texture exists via `mipmapCheckOrCreate` before creating it [S2, unofficial].
4.  **Dispatch Compute:** Bind each 3D texture face as a write-only image texture at the next mip level using RGBA8 format [S1, unofficial]. Dispatch compute work groups sized to $\lceil \text{current\_dim} / 8 \rceil$ in all three dimensions [S1, unofficial].
5.  **Filtering Logic:** For each output voxel, determine the corresponding region in the previous level [S1, unofficial][S5, unofficial]. In `AVERAGE` mode, sample the 8 neighboring voxels (forming a $2 \times 2 \times 2$ block) and compute their arithmetic mean [S3, unofficial][S5, unofficial]. In `HALTON` mode, use Halton sequence sampling to select representative voxels [S2, unofficial]. For WebGPU unfilterable formats, use `textureLoad` to read the 8 texels directly and average them, avoiding standard sampler filtering which would cause invalid commands [S5, unofficial].
6.  **Synchronization:** Insert memory barriers for texture fetch and shader image access [S1, unofficial].
7.  **Iteration:** Increment `mip_level` by 1 and halve the `current_dim` for the next iteration [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_mipmap_chain(base_texture, filter_mode="AVERAGE"):
    """Generates a mipmap chain for a 3D volume texture following the dispatch loop [S1, unofficial]."""
    current_dim = base_texture.width
    mip_level = 0
    if not base_texture.has_mip_level(0):
        base_texture.allocate_mip_level(0)
    while current_dim >= 1:
        next_dim = current_dim // 2
        if next_dim == 0:
            break
        if not base_texture.has_mip_level(mip_level + 1):
            base_texture.allocate_mip_level(mip_level + 1, next_dim)
        src_tex = base_texture.get_mip_level(mip_level)
        dst_tex = base_texture.get_mip_level(mip_level + 1)
        num_groups = (current_dim + 7) // 8
        dispatch_compute_shader(src_tex, dst_tex, num_groups, filter_mode)
        memory_barrier()
        mip_level += 1
        current_dim = next_dim

def dispatch_compute_shader(src, dst, groups, mode):
    """Simulates compute shader dispatch for 3D volume downsampling [S1, unofficial]."""
    for z in range(groups[2]):
        for y in range(groups[1]):
            for x in range(groups[0]):
                out_coord = (x * 8, y * 8, z * 8)
                if mode == "AVERAGE":
                    sum_val = vec4(0.0)
                    for dz in range(2):
                        for dy in range(2):
                            for dx in range(2):
                                src_coord = (out_coord[0] + dx, out_coord[1] + dy, out_coord[2] + dz)
                                sum_val += src.read(src_coord)
                    dst.write(out_coord, sum_val / 8.0)
                elif mode == "HALTON":
                    # Halton sampling implementation details not fully specified in sources [S2, unofficial]
                    pass
                else:
                    raise ValueError("Unknown filter mode")

def memory_barrier():
    """Ensures texture fetch completion and shader image access validity [S1, unofficial]."""
    pass
```

**Edge Cases and Pitfalls:**
*   **Odd Dimensions:** If a source dimension is odd, the $2 \times 2 \times 2$ load block shifts, causing spatial bias in the sampling [S5, unofficial]. This affects float textures specifically when using the unfilterable fallback [S5, unofficial].
*   **Unfilterable Formats:** 32-bit float formats (`RGBA32F`, `R32F`, `RG32F`) are unfilterable on devices without the `float32-filterable` capability [S5, unofficial]. Using standard filtered sampling causes invalid WebGPU commands and zeroed results [S5, unofficial].
*   **Read-Write Conflicts:** When transitioning from specific memory layouts (like clipmap layers) to a linear mipmap array, intermediate textures may be required to avoid read-write conflicts during generation [S2, unofficial].

## Subtopics

### [Atlas Mipmapping](2639-atlas-mipmapping.md)
Atlas Mipmapping addresses the undersampling artifacts that occur when a distant surfel covers few pixels but retains its full-resolution texture tile, causing a single pixel to span multiple texels during a bilinear fetch.

### [Mipmap Filtering](4541-mipmap-filtering.md)
Mipmap filtering is a pre-filtering technique that avoids aliasing artifacts when a projected texture's resolution exceeds the sample resolution, and mitigates block-like discontinuities when the projected resolution is lower than the target resolution. It solves the problem of visual artifacts caused by mismatched sampling rates between the source data and the rendering resolution by selecting and interpolating from a hierarchy of pre-computed, downsampled data levels. It sets itself apart from simple nearest-neighbor sampling by providing continuous interpolation across spatial dimensions and LOD levels, and from pure downsampling by actively managing the transition between levels to prevent visible seams.

### [GPU 3D Mip Chain Generation](5067-gpu-3d-mip-chain-generation.md)
`generateMipChain3d` is a GPU primitive that fills a 3D texture's mip chain by executing per-(level, z-slice) render passes, targeting specific Z-slices via `GPURenderPassColorAttachment.depthSlice`. It mirrors the 2D `generateMipChain` approach but extends it to 3D volumes, enabling efficient downsampling for both display (box filter) and acceleration (max-value pyramid) purposes. Unlike standard mipmaps which store averaged or filtered values for display, this method supports building a per-field max pyramid in deviation space to enable transfer-function-adaptive skipping during volume ray marching, allowing dynamic region skipping based on live contrast settings without rebuilding the structure.

### [Shadow Volume Mipmap Generation](5724-shadow-volume-mipmap-generation.md)
Shadow Volume Mipmap Generation constructs a 3-level mipmap chain for a shadow volume texture using bitwise OR accumulation to preserve shadow presence across downsampled resolutions. It sets itself apart from standard 3D mipmap generation by using logical OR instead of averaging or min/max filtering.

### [Voxel Mipmap Generation](12422-voxel-mipmap-generation.md)
Voxel Mipmap Generation creates a hierarchy of downsampled voxel representations from a primary volume buffer to enable rendering at varying scales or distances. It differs from standard texture downsampling by explicitly managing the transition from specific memory layouts (such as clipmap layers or display buffers) to a linear mipmap array, often requiring intermediate textures to avoid read-write conflicts. Unlike [Adaptive Rendering](18776-adaptive-rendering.md) which uses coarse data for masking, or [JPEG-Clear for 3D voxmaps](20067-jpeg-clear-for-3d-voxmaps.md) which stores difference files, this method relies on fixed geometric downsampling across levels.

### [Clipmap Voxel Storage with Mipmap Generation](13504-clipmap-voxel-storage-with-mipmap-generation.md)
A voxel storage structure using clipmaps that generates mipmaps for inner clipmaps and the largest clipmap via compute shaders, copying regions between textures to handle axis-aligned downsampling.

### [3D Volume Mipmap Generation (Compute Shader)](19092-3d-volume-mipmap-generation-compute-shader.md)
This method generates a mipmap chain for a 3D voxel texture by applying a 2x2x2 box filter (averaging 8 adjacent texels) via a GPU compute shader. It solves the problem of high-frequency aliasing and performance bottlenecks in ray-marching or cone-tracing algorithms by providing pre-integrated lighting and density data at multiple resolutions. Unlike sibling methods like [Atlas Mipmapping](2639-atlas-mipmapping.md) which pack data into 2D atlases, or [GPU 3D Mip Chain Generation](5067-gpu-3d-mip-chain-generation.md) which may use built-in hardware blits, this approach is specifically designed for sparse 3D textures where hardware mipmap generation is unsupported or insufficient. It differs from [Voxel Mipmap Generation](12422-voxel-mipmap-generation.md) in its explicit reliance on a compute shader dispatch for the downsampling pass rather than a fixed-function pipeline.

### Multi-Frequency Texture Sampling with LOD
A technique to simulate high-frequency noise details using a small 3D texture by sampling it at different frequencies (Fractal Brownian Motion levels), reducing the number of texture lookups for distant objects [S3, unofficial]. It limits the number of frequency levels (LODs) sampled for far-away primary samples to minimize texture lookups, which are a bottleneck, and blends between different LODs to ensure smooth transitions in visual quality [S3, unofficial]. Typical texture resolution is $128 \times 128 \times 128$, which is small enough for fast web loading but large enough for 2-3 FBM levels [S3, unofficial].

### Volume Rendering with Mipmapping
Applies mipmapping to the retained texture to improve rendering performance [S4, unofficial]. The final 3D texture atlas and lookup tables are uploaded to the GPU, and the volume is rendered slice-by-slice by drawing a proxy polygon for each slice [S4, unofficial]. A fragment shader samples the correct texels from the packed texture using the lookup tables [S4, unofficial].

### WebGPU Volume Mipmap Generation
Automatic generation of mipmap chains for volume textures in WebGPU, performed after data upload and after rendering to slices [S5, unofficial]. The shader is created lazily on first use [S5, unofficial]. For unfilterable formats, it generates mips using a samplerless fallback that reads texels with `textureLoad` and computes the average of the previous mip level's texels [S5, unofficial]. The unfilterable path uses `textureLoad` (no sampler) while the filterable path uses standard `textureSample` [S5, unofficial]. They share a shader per dimension, selected by the `UNFILTERABLE` define [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Performance:** Mipmapping improves rendering speed by reducing aliasing artefacts and resulting in a smoother visual result [S4, unofficial].
*   **Strengths:** Supports various filtering modes including average and Halton sampling [S2, unofficial].
*   **Limitations:** Requires pre-computation time. Unfilterable formats (e.g., 32-bit float) require special handling and may introduce spatial bias if dimensions are odd [S5, unofficial].
*   **When to Use:** When rendering volumes at varying distances or scales, or when aliasing is a concern in ray-marching [S4, unofficial].
*   **When Not to Use:** Not given in the sources [G].

## Background
Mipmap generation for volume rendering was applied to retained textures to improve rendering performance by reducing aliasing artefacts and increasing speed when viewing volumes from a distance [S4, unofficial]. It is used in medical imaging pipelines [S4, unofficial], cloud rendering [S3, unofficial], and real-time volume visualization [S1, unofficial].

## Sources
[S1] latencyhiding/voxel_cone_tracing, https://github.com/latencyhiding/voxel_cone_tracing, fetched 2026-10-26 (unofficial)
[S2] Learning adaptive sampling and reconstruction for Volume Visualization, https://github.com/shamanDevel/AdaptiveSampling, fetched 2026-10-27 (unofficial)
[S3] Efficient volumetric clouds - Resources - three.js forum, https://discourse.threejs.org/t/efficient-volumetric-clouds/66067, fetched 2026-10-29 (unofficial)
[S4] A Hybrid CPU-GPU Approach for Memory-Efficient Volume ..., https://www.researchgate.net/publication/408581180_A_Hybrid_CPU-GPU_Approach_for_Memory-Efficient_Volume_Rendering_of_Medical_Image_Data, fetched 2026-10-26 (unofficial)
[S5] Render to the depth slices of volume textures, https://github.com/playcanvas/engine/pull/9697, fetched 2026-10-27 (unofficial)
