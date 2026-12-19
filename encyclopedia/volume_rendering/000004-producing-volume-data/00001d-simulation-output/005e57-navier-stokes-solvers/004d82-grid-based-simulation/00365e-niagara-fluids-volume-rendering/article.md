# Niagara Fluids Volume Rendering

Also called: Grid-based simulation rendering, Niagara Fluids Plugin, Niagara Fluids Plugin adaptation

## Overview
Niagara Fluids Volume Rendering is a technique for rendering large volumetric datasets in Unreal Engine 5 (UE5) by repurposing the engine's built-in grid-based fluid simulation and rendering pipeline [S1, S2, S3, unofficial]. It ignores the physics simulation aspect ("do nothing" simulation) and utilizes the Niagara system's native volume texture sampling and material integration capabilities [S2, S3, unofficial]. Unlike custom ray-marching shaders or specialized plugins like TBRayMarcher, this method leverages UE5's native material system and Niagara modules, offering high flexibility and engine integration [S1, S2, unofficial]. However, it is distinguished by its severe VRAM overhead due to the underlying simulation grid allocation, which limits the effective rendering resolution and makes it impractical for very large datasets compared to Sparse Volume Textures [S1, S2, unofficial].

## How it works
The method adapts the Niagara Fluids plugin to act as a volume renderer. It treats the volume texture as a static field and uses Niagara to drive the rendering material, bypassing the velocity and pressure calculations of the Navier-Stokes solver.

### Inputs and Outputs
*   **Input**: A 3D Volume Texture containing scalar data (e.g., density, seismic intensity). The texture is typically imported via an external loader (e.g., MHD loader) or generated from chunked data [S2, S4, unofficial].
*   **Output**: A rendered image of the volume, composited into the UE5 scene.

### Data Structures
The method relies on UE5's internal data structures for Niagara Fluids, which are not directly exposed to the user but impose constraints:
1.  **Simulation Grid**: A structured 3D grid allocated for the simulation step. Even when simulation is disabled, this grid consumes VRAM [S2, unofficial].
2.  **Volume Texture**: The actual data texture. In this adaptation, it is sampled via a custom Niagara Module Script because no native module existed for volume texture sampling at the time of implementation [S2, S3, unofficial].
3.  **Transfer Function (TF)**: A 1D RGBA texture mapping scalar values to color and alpha [S4, unofficial].

### Steps
1.  **Setup Niagara System**: Create a Niagara System and assign a Volume Material. The material domain must be set to handle volume rendering [S2, unofficial].
2.  **Custom Sampling Module**: Implement a custom Niagara Module Script to sample the Volume Texture. Standard Niagara modules do not support direct volume texture sampling [S2, S3, unofficial].
    *   The script calculates the UVW coordinates for the current voxel position.
    *   It samples the density value from the Volume Texture.
    *   It passes this density value to the material's transfer function lookup.
3.  **Material Configuration**:
    *   Define a Transfer Function texture (1D RGBA) in the material.
    *   In the material's volume shader, sample the TF texture using the density value obtained from the Niagara module.
    *   Perform ray marching within the material. The Niagara system drives the visibility and potentially the ray origin/direction if dynamic interaction is required, but the core rendering logic resides in the material [S2, S4, unofficial].
4.  **Rendering**: The Niagara System renders the volume chunks. If the dataset is too large for a single texture, it is chunked into multiple Niagara Systems [S2, S3, unofficial].

### Pseudocode
The core sampling logic, implemented in the custom Niagara Module Script or the Material Shader, is as follows:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode for Volume Sampling and Transfer Function Lookup
# Executed per voxel or per ray step within the material/shader context

def sample_volume_and_apply_tf(volume_texture, tf_texture, uvw, mip_level):
    """
    Samples a scalar value from a 3D volume texture and maps it to color/alpha.
    
    Args:
        volume_texture: The 3D Volume Texture resource.
        tf_texture: The 1D RGBA Transfer Function texture.
        uvw: The 3D coordinate (x, y, z) in normalized [0, 1] range.
        mip_level: The mip level to sample from.
        
    Returns:
        float4: The resulting color (RGBA) for the voxel.
    """
    # 1. Sample the scalar value (e.g., density) from the volume texture
    # The 'r' channel typically holds the scalar data in single-channel formats
    density_value = volume_texture.SampleLevel(uvw, mip_level).r
    
    # 2. Sample the Transfer Function
    # Map the scalar density to the 1D TF texture.
    # The TF texture stores RGBA values. The x-coordinate is the density.
    # The y-coordinate is typically 0 for 1D lookup.
    tf_color = tf_texture.SampleLevel(float2(density_value, 0), 0)
    
    return tf_color
```

### Parameters
*   **Max Size**: Approximately 0.45 gigavoxels at low resolution [S1, unofficial].
*   **Internal Resolution**: Must be significantly smaller than the actual data resolution to avoid VRAM overflow. For example, a per-chunk resolution of 384 for the largest dimension was tested [S2, unofficial].
*   **Transfer Function**: Interactively authored in the Editor using built-in tools, but not at runtime [S3, unofficial].

### Edge Cases and Pitfalls
*   **VRAM Exhaustion**: The simulation grid is allocated on top of the texture data, causing heavy VRAM overhead. This leads to out-of-VRAM crashes if the internal resolution is too high or too many chunks are rendered simultaneously [S2, unofficial].
*   **Lighting Artifacts**: Chunking the dataset into multiple Niagara Systems results in lighting artifacts at chunk borders, as each chunk's lighting is computed independently [S1, S2, S3, unofficial].
*   **Resolution Limits**: Due to VRAM constraints, the effective rendering resolution is low, limiting visual quality [S1, S2, unofficial].
*   **Runtime Limitations**: Transfer function authoring is restricted to Editor mode and does not officially support Game mode or NDisplay devices for large textures [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: Not explicitly defined, but performance is limited by the low resolution required to fit within VRAM [S1, S2, unofficial].
*   **Memory Complexity**: High. The method allocates VRAM for both the volume texture and the simulation grid, even when simulation is disabled [S2, unofficial].
*   **Performance**:
    *   On an RTX 3050, achieves 10-15 FPS on 512³ data [S4, unofficial].
    *   On an RTX 5000, achieves 15-20 FPS [S4, unofficial].
    *   Visual quality is limited by the low resolution [S4, unofficial].
*   **Strengths**: Native UE5 integration, flexibility via the material system, interactive transfer function authoring in the Editor [S1, S2, unofficial].
*   **Limitations**: Excessive VRAM consumption, low effective resolution, lighting artifacts at chunk borders, no runtime transfer function editing [S1, S2, S3, unofficial].
*   **When to Use**: Small to medium datasets where native UE5 integration is prioritized over resolution and VRAM efficiency.
*   **When Not to Use**: Large datasets (e.g., >0.45 GV) or scenarios requiring high resolution and seamless lighting across chunks. Sparse Volume Textures (SVT) are preferred for large datasets [S1, S2, unofficial].

## Background
The Niagara Fluids plugin is part of Unreal Engine 5's visual effects system, originally designed for fluid simulation [S4, unofficial]. The adaptation for volume rendering was explored as part of efforts to render large scientific datasets (e.g., the Kolumbo seismic dataset) within UE5 [S1, S2, unofficial]. The approach was identified as a "do nothing" simulation, repurposing the rendering pipeline while ignoring the physics solver [S2, S3, unofficial]. It was found to be less suitable than Sparse Volume Textures (SVT) for large-scale scientific visualization due to VRAM constraints and resolution limits [S1, S2, unofficial].

## Sources
[S1] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://www.emergentmind.com/papers/2504.07485, fetched 2026-10-26 (unofficial)
[S2] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://arxiv.org/abs/2504.07485, fetched 2026-10-27 (unofficial)
[S3] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://www.researchgate.net/publication/390671564_Rendering_Large_Volume_Datasets_in_Unreal_Engine_5_A_Survey, fetched 2026-10-28 (unofficial)
[S4] 在虚幻引擎5中渲染大型体积数据集：一项调查, https://www.alphaxiv.org/zh/abs/2504.07485, fetched 2026-10-30 (unofficial)
