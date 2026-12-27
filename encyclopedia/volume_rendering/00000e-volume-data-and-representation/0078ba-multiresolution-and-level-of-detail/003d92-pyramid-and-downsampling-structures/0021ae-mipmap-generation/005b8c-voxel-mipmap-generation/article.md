# Voxel Mipmap Generation

Also called: Multi-Resolution Voxshot Generation, Voxel Cone Tracing Mipmap Generation and Clamping, Voxel Mipmap Pass, Voxel Mipmapping

## Overview
Voxel Mipmap Generation creates a hierarchy of downsampled voxel representations from a primary volume buffer to enable rendering at varying scales or distances [S1, unofficial]. It differs from standard texture downsampling by explicitly managing the transition from specific memory layouts (such as clipmap layers or display buffers) to a linear mipmap array, often requiring intermediate textures to avoid read-write conflicts [S2, unofficial]. Unlike [Adaptive Rendering](18776-adaptive-rendering.md) which uses coarse data for masking, or [JPEG-Clear for 3D voxmaps](20067-jpeg-clear-for-3d-voxmaps.md) which stores difference files, this method relies on fixed geometric downsampling across levels [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Primary volume buffer (display buffer or voxel volume) containing high-resolution voxel data [S1, unofficial].
*   **Output:** A series of downsampled voxel representations (mip levels) generated from the primary volume buffer [S1, unofficial].

**Data Structures:**
*   **Voxel Volume:** A 3D texture or structured buffer bound for reading and writing [S3, unofficial].
*   **Resolution Counters:** Variables tracking dimensions $(count[0], count[1], count[2])$ for the current level [S1, unofficial].

**Parameters:**
*   **Mipmap Levels ($N$):** Determined by the maximum resolution and minimum required detail [S1, unofficial]. For Earth-scale rendering, $2^{24}$ is cited as a reference for diameter [S5, unofficial].
*   **Work Group Division:** Compute shader dispatch divides the destination resolution by 4.0 and takes the ceiling [S3, unofficial].
*   **Clamping Limit:** Maximum value for color channels (e.g., 255 for 8-bit integer formats) [S1, unofficial].

**Algorithm Steps:**
1.  **Check Enable Flag:** If the setting `ContinousVoxelizationPass` is disabled, terminate the process [S3, unofficial].
2.  **Initialize Level 0:** Copy visible cylinder voxels from the display buffer to level 0 of the mipmap chain [S1, unofficial].
3.  **Iterate Levels:** For each subsequent level $m$ from 1 to $N-1$:
    a.  **Halve Dimensions:** Update resolution counts: $count[0] /= 2$, $count[1] /= 2$, $count[2] /= 2$ [S1, unofficial].
    b.  **Set Uniforms:** Set source mip level uniform to $m-1$ and destination mip resolution uniform to $dstMipRes$ [S3, unofficial].
    c.  **Bind Volume:** Bind the voxel volume for writing at mip level $m$ [S3, unofficial].
    d.  **Calculate Work Groups:** Compute $\lceil dstMipRes / 4.0 \rceil$ for X, Y, and Z dimensions [S3, unofficial].
    e.  **Dispatch Shader:** Dispatch the compute shader `VOXEL_MIPMAP_PASS_COMPUTE_SHADER` with the calculated work groups [S3, unofficial].
    f.  **Memory Barrier:** Insert a barrier to ensure texture fetches and shader image writes are complete [S3, unofficial].
    g.  **Update Resolution:** Halve $dstMipRes$ for the next iteration [S3, unofficial].
4.  **Final Barrier:** After the loop, insert a memory barrier to ensure all writing to the image is finished before subsequent reads [S3, unofficial].

**Compute Shader Logic (Per Voxel):**
For each voxel $(x, y, z)$ at level $m$:
1.  **Sample Block:** Sample the $2 \times 2 \times 2$ block of 8 voxels from level $m-1$ centered at $(x \cdot 2, y \cdot 2, z \cdot 2)$ [S1, unofficial].
2.  **Accumulate:** Sum the RGB components of the 8 samples [S1, unofficial].
    $$ R_{sum} = \sum_{i=0}^{1} \sum_{j=0}^{1} \sum_{k=0}^{1} R(x \cdot 2 + i, y \cdot 2 + j, z \cdot 2 + k) $$
    $$ G_{sum} = \sum_{i=0}^{1} \sum_{j=0}^{1} \sum_{k=0}^{1} G(x \cdot 2 + i, y \cdot 2 + j, z \cdot 2 + k) $$
    $$ B_{sum} = \sum_{i=0}^{1} \sum_{j=0}^{1} \sum_{k=0}^{1} B(x \cdot 2 + i, y \cdot 2 + j, z \cdot 2 + k) $$
3.  **Average:** Divide each channel sum by 3 [S1, unofficial]. The reference implementation uses `/3` per channel, which is noted as likely a typo for `/8` or specific to 3 channels, but must be replicated for compatibility [S1, unofficial].
    $$ R_{avg} = R_{sum} / 3 $$
    $$ G_{avg} = G_{sum} / 3 $$
    $$ B_{avg} = B_{sum} / 3 $$
4.  **Clamp:** Clamp each channel to the maximum value (e.g., 255) [S1, unofficial].
5.  **Write:** Write the resulting color to voxel $(x, y, z)$ at level $m$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_3d(tex, level, x, y, z):
    """Reads a texel from a 3D texture/array."""
    return tex[level][z][y][x]

def write_3d(tex, level, x, y, z, r, g, b, a):
    """Writes a texel to a 3D texture/array."""
    tex[level][z][y][x] = (r, g, b, a)

def insert_memory_barrier():
    """Ensures texture fetches and shader image writes are complete [S3, unofficial]."""
    pass

def copy_visible_voxels(src, dst, level):
    """Copy visible cylinder voxels from display buffer to level 0 [S1, unofficial]."""
    pass

def generate_voxel_mipmaps(src_volume, dst_volume, max_levels):
    # Step 1: Check Enable Flag
    # if not ContinousVoxelizationPass: return
    
    # Step 2: Initialize Level 0
    copy_visible_voxels(src_volume, dst_volume, 0)
    
    dst_mip_res = 128  # Initialized to 256 >> 1 [S3, unofficial]
    count = [dst_mip_res, dst_mip_res, dst_mip_res]
    
    for m in range(1, max_levels):
        # Step 3a: Halve Dimensions
        count[0] //= 2
        count[1] //= 2
        count[2] //= 2
        
        # Step 3b-3e: Dispatch compute shader
        # work_groups = [ceil(count[0]/4.0), ceil(count[1]/4.0), ceil(count[2]/4.0)]
        for z in range(count[2]):
            for y in range(count[1]):
                for x in range(count[0]):
                    r_sum, g_sum, b_sum = 0.0, 0.0, 0.0
                    # Step 1: Sample 2x2x2 block from level m-1
                    for i in range(2):
                        for j in range(2):
                            for k in range(2):
                                src_x = x * 2 + i
                                src_y = y * 2 + j
                                src_z = z * 2 + k
                                color = sample_3d(src_volume, m - 1, src_x, src_y, src_z)
                                r_sum += color[0]
                                g_sum += color[1]
                                b_sum += color[2]
                    # Step 3: Average by dividing by 3
                    r_avg = r_sum / 3.0
                    g_avg = g_sum / 3.0
                    b_avg = b_sum / 3.0
                    # Step 4: Clamp to 255
                    r_clamped = min(r_avg, 255.0)
                    g_clamped = min(g_avg, 255.0)
                    b_clamped = min(b_avg, 255.0)
                    # Step 5: Write to level m
                    write_3d(dst_volume, m, x, y, z, r_clamped, g_clamped, b_clamped, 1.0)
        
        # Step 3f: Memory Barrier
        insert_memory_barrier()
        # Step 3g: Halve resolution
        dst_mip_res //= 2
        
    # Step 4: Final memory barrier
    insert_memory_barrier()
```

**Edge Cases and Pitfalls:**
*   **Incorrect Mipmap Generation:** If mipmaps are not generated correctly, wider cone angles in voxel cone tracing produce wavy artifacts instead of smooth indirect lighting [S2, unofficial].
*   **Level Cap:** There must be a hard cap on the maximum mipmap level (`vlevel`) [S2, unofficial]. Without it, `textureLod` calls accessing levels above 1 may return black (`#000000`) [S2, unofficial].
*   **Division Error:** The use of `/3` instead of `/8` for averaging is a specific implementation quirk in the reference code [S1, unofficial].

## Subtopics

### [Voxel Mipmap Generation via Clipmap](13505-voxel-mipmap-generation-via-clipmap.md)
This method generates a voxel mipmap pyramid from a clipmap-based volume representation using GPU compute shaders. It solves the problem of efficiently downsampling high-resolution voxel data into lower-resolution levels for rendering or lighting calculations, specifically tailored for clipmap architectures where data is organized in layered structures. It differs from standard texture downsampling by explicitly managing the transition from the clipmap's specific memory layout (involving `LayoutSize` and `ClipMapCount`) to a linear mipmap array, requiring intermediate textures to avoid read-write conflicts. Unlike [Adaptive Rendering](18776-adaptive-rendering.md) or [JPEG-Clear for 3D voxmaps](20067-jpeg-clear-for-3d-voxmaps.md), it relies on fixed geometric downsampling across clipmap layers rather than content-aware or compression-based LOD selection.

### [Adaptive Rendering](18776-adaptive-rendering.md)
Adaptive rendering is a volume visualization technique that improves time efficiency by performing ray tracing on coarse-resolution data first, then incrementally refining the result by incorporating information from higher-resolution levels. It functions as an intelligent masking mechanism that accelerates rendering by skipping empty or non-useful voxels identified in the low-resolution domain before calculating new voxels from higher resolutions for the integration equation. Unlike octree-based methods, it avoids the extra memory cost of auxiliary tree structures by leveraging the compressed nature of the multiresolution pyramid itself.

### [JPEG-Clear for 3D voxmaps](20067-jpeg-clear-for-3d-voxmaps.md)
JPEG-Clear is a storage and retrieval method for volumetric data that replaces the original full-resolution dataset with a set of difference (diff) files derived from a multi-resolution pyramid, allowing visualization tools to access approximations without loading the full-resolution data. Unlike bottom-up approaches where pyramids are derived from primary data for progressive refinement, this top-down approach allows access to approximations without needing the full-resolution dataset at all. It builds on [Voxel Mipmap Generation](12422-voxel-mipmap-generation.md) by inverting the dependency: instead of generating lower resolutions from higher ones for caching, it stores the lowest resolution as the base and reconstructs higher resolutions via upsampling and difference addition [G].

### [Anisotropic Voxel Radiance Mipmap Generation](21110-anisotropic-voxel-radiance-mipmap-generation.md)
Anisotropic Voxel Radiance Mipmap Generation generates a hierarchy of anisotropic mipmaps for a voxel radiance texture using a two-phase compute shader approach: a leaf pass for the base level and an interior pass for subsequent levels. It builds on [Voxel Mipmap Generation](12422-voxel-mipmap-generation.md) by allocating multiple anisotropic mipmap textures and processing them through these two compute shader phases.

### 2D Mipmap Sub-tile Storage
This variant constructs a 2D mipmap for each tile emitted by an electron microscope (EM) [S4, unofficial]. Each mipmap level is subdivided into smaller sub-tiles, optionally compressed using JPEG at 2 bits per pixel (bpp) [S4, unofficial]. Each computed mipmap level of a data set is stored in a separate file, with sub-tiles stored in Morton order to preserve data locality and increase cache coherency [S4, unofficial]. The sub-tile size is typically $128 \times 128$ pixels [S4, unofficial].

### Variable-Per-Scene Mipmapping
A rendering technique to handle infinite view distances by adjusting voxel size/detail based on camera distance [S5, unofficial]. At zoom levels showing the whole world, voxels are rendered as much larger blocks or a simple textured sphere [S5, unofficial]. This is necessary for large-scale worlds (e.g., Earth diameter 12.8 million meters, nearest power of 2 is $2^{24} = 16.8$ million) to avoid the gargantuan branching cost of deep octrees [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Performance is heavily dependent on GPU memory bandwidth and the efficiency of the compute shader dispatch [S3, unofficial].
*   **Strengths:** Provides consistent LOD for rendering and lighting (e.g., voxel cone tracing) [S2, unofficial].
*   **Limitations:** Fixed downsampling may not be optimal for all content; requires careful handling of memory barriers and mip level caps; the `/3` averaging quirk may introduce artifacts if not accounted for [S1, unofficial].
*   **When to Use:** When rendering voxel-based scenes with varying distances or when generating lighting data for voxel cone tracing [S2, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
Voxel mipmap generation is a fundamental technique in voxel-based rendering, particularly for applications like voxel cone tracing where pre-filtered lighting data is required at multiple resolutions [S2, unofficial]. The specific implementation details, including the `cart_grab_voxshot` function and the `/3` averaging, originate from the Multivox project [S1, unofficial]. The GPU-based compute shader approach using `VOXEL_MIPMAP_PASS_COMPUTE_SHADER` is documented in the Voxel-Cone-Tracing repository [S3, unofficial]. Issues with incorrect mipmap generation leading to visual artifacts in cone tracing were highlighted in community discussions [S2, unofficial]. For large-scale worlds, variable-per-scene mipmapping is discussed as a necessity to handle infinite view distances [S5, unofficial]. In scientific visualization, 2D mipmap sub-tile storage is used for petascale microscopy data [S4, unofficial].

## Sources
[S1] Multivox: Volumetric Display, https://github.com/AncientJames/multivox, fetched 2026-10-26 (unofficial)
[S2] Strange Voxel Cone Tracing Results, https://stackoverflow.com/questions/51688914/strange-voxel-cone-tracing-results, fetched 2026-10-26 (unofficial)
[S3] maritim/Voxel-Cone-Tracing, https://github.com/maritim/Voxel-Cone-Tracing, fetched 2026-10-26 (unofficial)
[S4] Petascale Volume Visualization of Microscopy Data Streams, https://vcg.seas.harvard.edu/publications/20130101-exploring-the-connectome-petascale-volume-visualization-of-microscopy-data-streams/paper, fetched 2026-10-27 (unofficial)
[S5] What kind of hardware would be required to render an Earth sized minecraft like map?, https://gamedev.stackexchange.com/questions/21951, fetched 2026-10-28 (unofficial)
