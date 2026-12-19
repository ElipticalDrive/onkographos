# 3D Volume Mipmap Generation (Compute Shader)

Also called: 3D Box Filter Mipmap

## Overview
This method generates a mipmap chain for a 3D voxel texture by applying a 2x2x2 box filter (averaging 8 adjacent texels) via a GPU compute shader [S3, unofficial][S5, unofficial]. It solves the problem of high-frequency aliasing and performance bottlenecks in ray-marching or cone-tracing algorithms by providing pre-integrated lighting and density data at multiple resolutions [S1, unofficial][S5, unofficial][S6, unofficial]. Unlike sibling methods like [Atlas Mipmapping](2639-atlas-mipmapping.md) which pack data into 2D atlases, or [GPU 3D Mip Chain Generation](5067-gpu-3d-mip-chain-generation.md) which may use built-in hardware blits, this approach is specifically designed for sparse 3D textures where hardware mipmap generation is unsupported [S5, unofficial]. It differs from [Voxel Mipmap Generation](12422-voxel-mipmap-generation.md) in its explicit reliance on a compute shader dispatch for the downsampling pass rather than a fixed-function pipeline [S3, unofficial][S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A base-resolution 3D texture (`source_image`) containing voxel data (e.g., density, color, radiance) [S3, unofficial][S5, unofficial].
*   **Output:** A lower-resolution 3D texture (`mipmap_image`) representing the next level of the mipmap chain [S3, unofficial][S5, unofficial].
*   **Parameters:** `tex_size` (dimensions of the base texture) [S1, unofficial], `scene_size` (bounding box of the scene, used for coordinate normalization) [S1, unofficial], `voxelizationSparsity` (controls update frequency, default 1) [S4, unofficial].

**Data Structures:**
*   `source_image`: `image3D` buffer, `readonly`, binding 0. Supported formats: `rgba8`, `rgba32f`, `r32f` [S3, unofficial].
*   `mipmap_image`: `image3D` buffer, `writeonly`, binding 1. Same formats as source [S3, unofficial].
*   Both buffers use `restrict` layout qualifiers to prevent aliasing issues [S3, unofficial].

**Algorithm Steps:**
1.  **Dispatch:** Launch a compute shader with a workgroup size of $4 \times 4 \times 4$ (`local_size_x = 4`, `local_size_y = 4`, `local_size_z = 4`) [S3, unofficial].
2.  **Coordinate Mapping:** Each invocation identifies its output position $(x, y, z)$ using the global invocation ID, calculated as `global_id = (block_id * block_size) + local_id` [S3, unofficial][G].
3.  **Source Lookup:** Calculate the coordinates of the 8 neighboring texels in the source texture [S3, unofficial]. For an output voxel at $(x, y, z)$, the source coordinates are $(2x+i, 2y+j, 2z+k)$ for $i, j, k \in \{0, 1\}$ [S3, unofficial].
4.  **Filtering:** Load the 8 source texels, sum their values, and divide by 8 to compute the average [S3, unofficial][S5, unofficial].
5.  **Storage:** Store the averaged result into `mipmap_image` at `global_id` [S3, unofficial].

**Formulas:**
The output color/density $C_{out}$ at coordinates $(x, y, z)$ is defined as [S3, unofficial]:

$$
C_{out}(x,y,z) = \frac{1}{8} \sum_{i=0}^{1} \sum_{j=0}^{1} \sum_{k=0}^{1} C_{in}(2x+i, 2y+j, 2z+k)
$$

Where $C_{in}$ is the source texture value [S3, unofficial].

To determine which mipmap level to sample during ray traversal (e.g., for cone tracing), the Level of Detail (LOD) $v_{level}$ is calculated based on the cone diameter $d$ and the base texture size $tex_{size}$ [S1, unofficial]:

$$
v_{level} = \log_2 \left( \frac{diameter}{tex_{size}} \right)
$$

The world position $p$ is converted to texture space coordinates $pos_{texspace}$ using the scene bounding box size $scene_{size}$ [S1, unofficial]:

$$
pos_{texspace} = \frac{position}{scene_{size}} \times tex_{size}
$$

**Pseudocode:**
The following Python-like pseudocode implements the compute shader kernel for a single mipmap level generation, derived from the GLSL compute shader logic in the sources [S3, unofficial]:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_mipmap_level(source_image, mipmap_image, global_id):
    x, y, z = global_id
    # Boundary check for mipmap dimensions [G]
    if x >= mipmap_image.shape[0] or y >= mipmap_image.shape[1] or z >= mipmap_image.shape[2]:
        return
    base_x, base_y, base_z = x * 2, y * 2, z * 2
    # Load the 8 neighboring voxels from the source texture [S3, unofficial]
    c000 = source_image[base_x, base_y, base_z]
    c100 = source_image[base_x + 1, base_y, base_z]
    c010 = source_image[base_x, base_y + 1, base_z]
    c110 = source_image[base_x + 1, base_y + 1, base_z]
    c001 = source_image[base_x, base_y, base_z + 1]
    c101 = source_image[base_x + 1, base_y, base_z + 1]
    c011 = source_image[base_x, base_y + 1, base_z + 1]
    c111 = source_image[base_x + 1, base_y + 1, base_z + 1]
    # Average the 8 texels [S3, unofficial]
    averaged = (c000 + c100 + c010 + c110 + c001 + c101 + c011 + c111) / 8.0
    # Store the result in the lower-resolution mipmap image [S3, unofficial]
    mipmap_image[x, y, z] = averaged

def sample_voxel_cone(position, diameter, voxelMap, tex_size, scene_size):
    # Calculate LOD level based on cone aperture relative to texture size [S1, unofficial]
    v_level = math.log2(diameter / tex_size)
    # Convert world position to texture space coordinates [S1, unofficial]
    pos_texspace = (position / scene_size) * tex_size
    # Sample the mipmap at the calculated LOD using bilinear filtering [S1, unofficial]
    return sample_3d_texture(voxelMap, pos_texspace, v_level)

def sample_3d_texture(texture, coords, lod):
    # Standard 3D texture sampling with LOD selection and bilinear interpolation [G]
    # Returns the interpolated color/density value at the given coordinates and LOD level.
    pass
```

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The compute shader must handle boundary checks if the texture dimensions are not powers of two or if the dispatch size exceeds the texture bounds [G].
*   **Opaque Voxels:** Linear pre-filtering (box filter) does not preserve accurate transparency for highly opaque voxels [S2].
*   **Sparse Textures:** Generation of mipmapped textures is widely supported on modern GPUs, except for 3D textures. This means that to generate mipmaps for a sparse 3D texture it needs to be implemented using a compute shader [S5, unofficial].
*   **Performance:** Voxelization sparsity and frequent mipmap regeneration can cause unstable framerates, making it potentially unsuitable for interactive applications without optimization (e.g., lazy updates) [S4, unofficial].

## Subtopics

### [Cone Stepping and Mip Level Selection](3515-cone-stepping-and-mip-level-selection.md)
Cone Stepping and Mip Level Selection is the sampling strategy used in Voxel Pre-integration to determine which resolution level of a 3D mipmap to sample at each step along a ray. It solves the problem of aliasing and performance by ensuring that the spatial extent of the sample (the cone diameter) matches the resolution of the texture data, effectively averaging light over the area covered by the cone. It differs from sibling methods like Brick LOD Selection by calculating resolution bounds for individual sample positions based on cone geometry rather than determining LOD for entire brick volumes based on distance.

### Depth-of-field via Mipmap Level Selection
A cheap depth-of-field effect achieved by using blurred data during ray casting, where the mipmap level is determined by the projection size (circle of confusion) of points off the focal plane [S7]. During eye-ray traversal, the projection size is computed for each sample lookup, and the corresponding mipmap level is selected [S7]. This results in a plausible soft blur effect while accelerating rendering by sampling lower-resolution data [S7].

### Voxel Mipmap Pyramid
A storage structure where multiple 3D arrays (boxes) of decreasing sizes form a mipmap pyramid within a chunk [S8, unofficial]. A typical layout includes a base level of $32^3$, followed by $16^3$, $8^3$, and $4^3$ mip levels [S8, unofficial]. The downsampling algorithm guarantees that if a voxel at a certain mip level is "Air" (empty), all corresponding voxels in upper mip levels are also "Air" [S8, unofficial]. This structure is used for Level Of Detail (LOD) to render fewer triangles in the distance and for other optimizations, with negligible extra storage cost [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels in the output level [G]. Each output voxel requires 8 reads and 1 write, following directly from the 2x2x2 filter kernel [S3, unofficial]. The total work for a full mipmap chain is proportional to the volume of the base texture [G].
*   **Memory Complexity:** Storing the full mipmap chain results in roughly 33% extra memory consumption compared to the base texture alone [S5, unofficial].
*   **Performance:** Generation is highly parallelizable on GPUs via compute shaders. Generation of mipmapped textures is widely supported on modern GPUs, except for 3D textures. This means that to generate mipmaps for a sparse 3D texture it needs to be implemented using a compute shader [S5, unofficial].
*   **Strengths:** Reduces high-frequency aliasing in ray marching [S5, unofficial]; enables efficient cone tracing for indirect lighting [S6, unofficial]; supports depth-of-field effects [S7].
*   **Limitations:** Linear filtering loses microscopic self-shadowing and transparency accuracy for dense volumes [S2]; hardware support for 3D mipmaps is limited, necessitating compute shaders [S5, unofficial]; potential framerate instability if regeneration is not optimized [S4, unofficial].
*   **When to use:** Real-time global illumination via voxel cone tracing, depth-of-field effects, and LOD rendering for voxel terrains [S1, unofficial][S7][S8, unofficial].
*   **When not to use:** When accurate transparency and self-shadowing at all scales are critical without additional microflake models [S2]; on hardware with efficient 3D mipmap blit support if compute shader overhead is prohibitive [S5, unofficial].

## Background
The method originates from voxel cone tracing for real-time global illumination [S1, unofficial], where pre-integrated lighting via mipmaps approximates indirect diffuse and specular light [S1, unofficial][S6, unofficial]. It is also used in GigaVoxels for efficient ray-guided streaming [S7]. The specific use of a 2x2x2 box filter in a compute shader for sparse 3D textures addresses the lack of hardware support for 3D mipmap generation in many GPU architectures [S5, unofficial]. Variations and improvements, such as microflake models for accurate downsampling, have been proposed to address the inaccuracies of naive linear filtering in dense volumes [S2].

## Sources
[S1] Real-Time Global Illumination Using OpenGL And Voxel Cone Tracing, https://doi.org/10.48550/arxiv.2104.00618, fetched 2026-10-26 (unofficial)
[S2] A new microflake model with microscopic self-shadowing for accurate volume downsampling, https://doi.org/10.1111/cgf.13346, fetched 2026-10-26
[S3] blackears/godot_volume_layers, https://github.com/blackears/godot_volume_layers, fetched 2026-10-26 (unofficial)
[S4] kakashidinho/VoxelConeTracingMetal, https://github.com/kakashidinho/VoxelConeTracingMetal, fetched 2026-10-26 (unofficial)
[S5] PDF Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
[S6] Voxel Cone Tracing - GitHub, https://raw.githubusercontent.com/righier/gidemo/master/report.pdf, fetched 2026-10-27 (unofficial)
[S7] Beyond Triangles : GigaVoxels Effects In Video Games, https://doi.org/10.1145/1597990.1598068, fetched 2026-10-26
[S8] Voxel terrain: storage, https://zeux.io/2017/03/27/voxel-terrain-storage/, fetched 2026-10-29 (unofficial)
