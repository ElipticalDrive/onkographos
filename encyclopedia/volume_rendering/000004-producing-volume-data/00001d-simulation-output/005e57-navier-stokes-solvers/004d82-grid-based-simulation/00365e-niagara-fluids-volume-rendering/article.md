# Niagara Fluids Volume Rendering

Also called: Grid-based simulation rendering, Niagara Fluids Plugin, Niagara Fluids Plugin adaptation

## Overview
Niagara Fluids Volume Rendering is a technique for rendering large volumetric datasets in Unreal Engine 5 (UE5) by repurposing the engine's built-in grid-based physics simulation and rendering pipeline [S1, S2, S3, unofficial]. It ignores the physics simulation aspect ("do nothing" simulation) and utilizes the Niagara system's native volume texture sampling and material integration capabilities [S2, S3, unofficial]. Unlike custom ray-marching shaders or specialized plugins like TBRayMarcher, this method leverages UE5's native material system and requires a custom Niagara Module Script for volume sampling, offering flexibility via the material system [S2, S3, unofficial]. However, it is distinguished by its severe VRAM overhead due to the underlying simulation grid allocation, which limits the effective rendering resolution and makes it impractical for very large datasets compared to Sparse Volume Textures [S1, S2, unofficial].

## How it works
The method adapts the Niagara Fluids plugin to act as a volume renderer by treating the volume texture as a static field and using Niagara to drive the rendering material, bypassing the velocity and pressure calculations of the Navier-Stokes solver [S2, S3, unofficial].

### Inputs and Outputs
*   **Input**: A 3D Volume Texture containing scalar data (e.g., density, seismic intensity), typically imported via an external loader or generated from chunked data [S2, S4, unofficial].
*   **Output**: A rendered image of the volume, composited into the UE5 scene.

### Data Structures
The method repurposes a grid-based physics simulation system, allocating a structured 3D simulation grid that consumes VRAM even when simulation is disabled [S2, unofficial]. The actual data is stored in a 3D Volume Texture, sampled via a custom Niagara Module Script because no native module existed for volume texture sampling at the time of implementation [S2, S3, unofficial]. A 1D RGBA Transfer Function texture maps scalar values to color and alpha [S4, unofficial].

### Steps
1.  **Setup Niagara System**: Create a Niagara System and assign a material from the Volume material domain [S2, unofficial].
2.  **Custom Sampling Module**: Implement a custom Niagara Module Script to sample the Volume Texture, as standard modules do not support direct volume texture sampling [S2, S3, unofficial]. The script calculates UVW coordinates for the current voxel position, samples the density value from the Volume Texture, and passes this density value to the material's transfer function lookup [S4, unofficial].
3.  **Material Configuration**: Define a 1D RGBA Transfer Function texture in the material, sample the TF texture using the density value in the material's volume shader, and perform ray marching within the material [S4, unofficial].
4.  **Rendering**: The Niagara System renders the volume chunks, and if the dataset is too large for a single texture, it is chunked into multiple Niagara Systems [S2, S3, unofficial].

### Pseudocode
The core sampling logic, implemented in the custom Niagara Module Script or the Material Shader, is as follows:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_volume_ray_march(ray_origin, ray_direction, step_size, volume_texture, tf_texture, bounds_min, bounds_max, max_steps=1000):
    """
    Renders a volume by marching along a ray, sampling density and applying a transfer function.
    Args:
        ray_origin: tuple (x, y, z) in world or grid coordinates.
        ray_direction: tuple (dx, dy, dz), normalized.
        step_size: float, distance between samples.
        volume_texture: 3D texture resource with .sample(uvw, mip) method.
        tf_texture: 1D RGBA texture resource with .sample(uv, mip) method.
        bounds_min: tuple (x, y, z), minimum bounds of the volume in the same coordinate space as ray_origin.
        bounds_max: tuple (x, y, z), maximum bounds of the volume.
        max_steps: int, maximum samples per ray.
    Returns:
        tuple: (R, G, B, A) accumulated color and alpha.
    """
    acc_color = [0.0, 0.0, 0.0]
    acc_alpha = 0.0
    t = 0.0
    bounds_size = (bounds_max[0] - bounds_min[0], bounds_max[1] - bounds_min[1], bounds_max[2] - bounds_min[2])

    for _ in range(max_steps):
        # 1. Compute current sample position in world/grid space
        pos = (ray_origin[0] + t * ray_direction[0],
               ray_origin[1] + t * ray_direction[1],
               ray_origin[2] + t * ray_direction[2])

        # 2. Boundary check and normalization to [0, 1] texture space
        if pos[0] < bounds_min[0] or pos[0] > bounds_max[0] or \
           pos[1] < bounds_min[1] or pos[1] > bounds_max[1] or \
           pos[2] < bounds_min[2] or pos[2] > bounds_max[2]:
            break

        uvw = ((pos[0] - bounds_min[0]) / bounds_size[0],
               (pos[1] - bounds_min[1]) / bounds_size[1],
               (pos[2] - bounds_min[2]) / bounds_size[2])

        # 3. Sample density from volume texture
        densityValue = volume_texture.sample(uvw, 0).r

        # 4. Sample transfer function (density -> RGBA)
        colorValue = tf_texture.sample((densityValue, 0.0), 0)

        # 5. Accumulate color and alpha (standard front-to-back volume rendering equation) [G]
        weight = colorValue.a * (1.0 - acc_alpha)
        acc_color[0] += colorValue.r * weight
        acc_color[1] += colorValue.g * weight
        acc_color[2] += colorValue.b * weight
        acc_alpha += colorValue.a * (1.0 - acc_alpha)

        # 6. Advance ray
        t += step_size

        # 7. Early exit if fully opaque
        if acc_alpha >= 1.0:
            break

    return (acc_color[0], acc_color[1], acc_color[2], acc_alpha)
```

### Parameters
*   **Max Size**: Approximately 0.45 gigavoxels at low resolution [S1, unofficial].
*   **Internal Resolution**: Must be significantly smaller than the actual data resolution to avoid VRAM overflow, e.g., a per-chunk resolution of 384 for the largest dimension [S2, unofficial].
*   **Transfer Function**: Interactively authored in the Editor using built-in tools, but not at runtime [S3, unofficial].

### Edge Cases and Pitfalls
*   **VRAM Exhaustion**: The simulation grid is allocated on top of the texture data, causing heavy VRAM overhead that leads to out-of-VRAM crashes if the internal resolution is too high or too many chunks are rendered simultaneously [S2, unofficial].
*   **Lighting Artifacts**: Chunking the dataset into multiple Niagara Systems results in lighting artifacts at chunk borders, as each chunk's lighting is computed independently [S1, S2, S3, unofficial].
*   **Resolution Limits**: Due to VRAM constraints, the effective rendering resolution is low, limiting visual quality [S1, S2, unofficial].
*   **Runtime Limitations**: Transfer function authoring is restricted to Editor mode and does not officially support Game mode or NDisplay devices for large textures [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: Not explicitly defined, but performance is measured in frames per second at specific resolutions [S4, unofficial].
*   **Memory Complexity**: High, as the method allocates VRAM for both the volume texture and the simulation grid even when simulation is disabled [S2, unofficial].
*   **Performance**: On an RTX 3050, achieves 10-15 FPS on 512³ data [S4, unofficial]. On an RTX 5000, achieves 15-20 FPS [S4, unofficial]. Visual quality is limited by the low resolution [S4, unofficial].
*   **Strengths**: Native UE5 integration, flexibility via the material system, interactive transfer function authoring in the Editor (not at runtime) [S2, unofficial].
*   **Limitations**: Excessive VRAM consumption, low effective resolution, lighting artifacts at chunk borders, no runtime transfer function editing [S1, S2, S3, unofficial].
*   **When to Use**: Small to medium datasets where native UE5 integration is prioritized over resolution and VRAM efficiency.
*   **When Not to Use**: Large datasets (e.g., >0.45 GV) or scenarios requiring high resolution and seamless lighting across chunks; Sparse Volume Textures are preferred [S1, S2, unofficial].

## Background
The Niagara Fluids plugin is part of Unreal Engine 5's visual effects system and includes fluid simulation capabilities, but is not specifically designed for scientific visualization [S4, unofficial]. The adaptation for volume rendering was explored to render large scientific datasets (e.g., the Kolumbo seismic dataset) within UE5 [S1, S2, unofficial]. The approach was identified as a "do nothing" simulation, repurposing the rendering pipeline while ignoring the physics solver [S2, S3, unofficial]. It was found to be less suitable than Sparse Volume Textures for large-scale scientific visualization due to VRAM constraints and resolution limits [S1, S2, unofficial].

## Sources
[S1] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://www.emergentmind.com/papers/2504.07485, fetched 2026-10-26 (unofficial)
[S2] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://arxiv.org/abs/2504.07485, fetched 2026-10-27 (unofficial)
[S3] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://www.researchgate.net/publication/390671564_Rendering_Large_Volume_Datasets_in_Unreal_Engine_5_A_Survey, fetched 2026-10-28 (unofficial)
[S4] 在虚幻引擎5中渲染大型体积数据集：一项调查, https://www.alphaxiv.org/zh/abs/2504.07485, fetched 2026-10-30 (unofficial)
