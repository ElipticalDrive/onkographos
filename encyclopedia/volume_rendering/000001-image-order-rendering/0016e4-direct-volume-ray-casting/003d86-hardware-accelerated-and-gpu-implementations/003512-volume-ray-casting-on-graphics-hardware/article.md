# Volume Ray-Casting on Graphics Hardware

Also called: Hardware-Based Volume Ray Casting (Regular Mesh), Ray Casting in Regular Meshes, Stream model for volumetric ray-casting, Westermann2003

## Overview
This method is a multi-pass hardware rendering technique for regular voxel grids that performs parallel ray casting and integration using fragment programs, addressing the high computational load and fragment processing overhead of texture-based volume rendering [S1, S2, unofficial]. Unlike texture-based volume rendering which emphasizes boundaries and selects material values, this method combines dynamic sampling and hardware acceleration to handle the full volume integral [S1, unofficial]. It exploits the intrinsic parallelism and efficient communication via a stream model on programmable graphics hardware [S2, unofficial].

## How it works
The method implements the emission-absorption optical model defined in [Direct volume ray casting](19-direct-volume-ray-casting.md) [G]. The core pipeline consists of ray generation, hardware-accelerated sampling, classification, and compositing [G]. The implementation relies on the Pixel Shader 2.0 API (DirectX9-level hardware) and features such as per-fragment texture fetches, texture render targets, and depth replace [S2, unofficial].

### Inputs and Outputs
*   **Inputs**: 3D texture containing the scalar volume data; camera parameters (view matrix, projection matrix); volume bounding box geometry; opacity threshold for early termination.
*   **Outputs**: 2D texture (RES) containing the accumulated color and opacity for each pixel, which is finally composited to the frame buffer.

### Data Structures
The method utilizes the following textures:
1.  **3D Texture**: Stores the scalar volume data. Used for trilinear interpolation lookups [S1, S2, unofficial].
2.  **2D Texture (DIR)**: Stores the ray direction vectors for each pixel. Computed in Pass 2 [S1, unofficial].
3.  **2D Texture (TEX0)**: Stores the local texture coordinates of the first intersection point (entry point) for each ray. Computed in Pass 1 [S1, unofficial].
4.  **2D Texture (RES)**: Stores the accumulated color ($C_{dst}$) and opacity ($\alpha_{dst}$) for each pixel. Read and written in every traversal pass [S1, S2, unofficial].

### Numbered Steps

**Pass 1: Entry Point Determination**
1.  Render the front faces of the volume's bounding box.
2.  Assign local texture coordinates as face colors.
3.  Issue raster position with each vertex using `texcoord0`.
4.  The fragment shader computes the 2D texture `TEX0`, storing the result in `TEX0`. The fragment color corresponds to the texture space coordinates of the first intersection [S1, unofficial].

**Pass 2: Ray Direction Determination**
1.  Render the back faces of the volume's bounding box.
2.  Assign local texture coordinates as face colors.
3.  Issue raster position with each vertex using `texcoord0`.
4.  The fragment shader computes the 2D texture `DIR`.
    *   Ray direction is computed as:
        $$ \vec{d} = \text{normalize}(\text{COL} - \text{TEX0}) $$
        where `COL` is the fragment color (back face intersection) and `TEX0` is the entry point from Pass 1. The result is stored in `DIR` (RGB) [S1, unofficial].
    *   The length of the ray segment is computed and stored as alpha [S1, unofficial].

**Pass 3 to N: Ray Integration (Traversal)**
This pass is repeated $N-2$ times. Each pass performs $M$ traversal steps.
1.  Read the accumulated color and opacity from the 2D texture `RES` [S1, S2, unofficial].
2.  Perform the inner loop for $M$ steps:
    *   Compute the current ray position $r$:
        $$ r = \text{texcoord1} + \text{cnt} \times \text{DIR}(\text{texcoord0}) $$
        where `texcoord1` is the local texture coordinate of the vertex, `cnt` is a global counter (passed as a constant color), and `DIR(texcoord0)` is the ray direction [S1, unofficial].
    *   Increment the ray position:
        $$ r = r + \text{delta} $$
        where `delta` is the ray increment (passed as a second constant color) [S1, unofficial].
    *   Lookup the scalar value at position $r$ from the 3D texture.
    *   Classify the voxel to determine source color $C_{src}$ and opacity $\alpha_{src}$ [G].
    *   Accumulate color and opacity in registers using the front-to-back compositing formula:
        $$ C_{dst} = C_{dst} + (1 - \alpha_{dst}) \alpha_{src} C_{src} $$
        $$ \alpha_{dst} = \alpha_{dst} + (1 - \alpha_{dst}) \alpha_{src} $$
3.  Render the front faces of the volume bounding box again.
4.  Issue raster position with each vertex (`texcoord0`).
5.  Use local texture coordinates (`texcoord1`), the global counter (`cnt`), and ray increment (`delta`) as constant colors.
6.  Store the updated $C_{dst}$ and $\alpha_{dst}$ back into the 2D texture `RES` [S1, unofficial].
7.  If the ray has already left the volume, write opacity to 1 [S1, unofficial].

**Intermediate Pass: Ray Termination Test**
Between main traversal passes, an additional pass is performed to test for early termination [S2, unofficial].
1.  Read the current opacity $\alpha_{dst}$ from `RES`.
2.  Test if $\alpha_{dst}$ exceeds a specified threshold or if an iso-surface is hit [S2, unofficial].
3.  If the test succeeds:
    *   Modify the z-value to the maximum value (using depth replace) [S2, unofficial].
4.  If the test fails:
    *   Set the z-value to zero [S2, unofficial].
5.  Set the depth test to GREATER. Consequently, if the z-value was set to the maximum, all consecutive main passes are discarded due to the early z-test [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global Constants
M = 16  # Steps per pass (example)
THRESHOLD = 0.95

# Pass 1: Entry Point
def pass_entry_point():
    render_front_faces_of_bounding_box()
    for each vertex v:
        v.texcoord0 = v.position # World/View space? Source says texcoord0 is used for raster position
        v.color = v.local_texcoord # Local texture coordinates
    # Fragment Shader:
    # TEX0[pixel] = color # Stores local texture coordinates of first intersection

# Pass 2: Ray Direction
def pass_ray_direction():
    render_back_faces_of_bounding_box()
    for each vertex v:
        v.texcoord0 = v.position
        v.color = v.local_texcoord
    # Fragment Shader:
    # entry = TEX0[pixel]
    # exit = color
    # DIR[pixel].rgb = normalize(exit - entry)
    # DIR[pixel].a = length(exit - entry) # Length of ray segment

# Pass 3 to N: Ray Integration
def pass_ray_integration(pass_index):
    # Setup textures
    RES = load_accumulated_data()
    DIR = load_ray_directions()
    TEX0 = load_entry_points()
    
    # Constants for shader
    cnt = pass_index # Global counter
    delta = ray_increment_vector # Precomputed
    
    render_front_faces_of_bounding_box()
    for each vertex v:
        v.texcoord0 = v.position
        v.texcoord1 = v.local_texcoord
        v.color = cnt # Global counter as constant color
        v.color2 = delta # Ray increment as second constant color
        
    # Fragment Shader:
    # r = texcoord1 + cnt * DIR(texcoord0)
    # for i in 0..M-1:
    #     r = r + delta
    #     scalar = sample_3d_texture(r)
    #     (C_src, alpha_src) = classify(scalar)
    #     C_dst = C_dst + (1 - alpha_dst) * alpha_src * C_src
    #     alpha_dst = alpha_dst + (1 - alpha_dst) * alpha_src
    #     if alpha_dst >= THRESHOLD:
    #         break
    # RES[pixel] = (C_dst, alpha_dst)
    # if ray_left_volume:
    #     RES[pixel].alpha = 1.0

# Intermediate Pass: Termination
def pass_termination():
    RES = load_accumulated_data()
    
    # Fragment Shader:
    # alpha = RES[pixel].alpha
    # if alpha >= THRESHOLD:
    #     gl_FragDepth = MAX_FLOAT # Depth replace
    # else:
    #     gl_FragDepth = 0.0
    
    # Depth Test: GREATER
    # If depth is MAX_FLOAT, fragment is discarded in subsequent passes
```

### Parameters
*   **Rendering Passes**: Pass 1 (Entry), Pass 2 (Direction), Pass 3 to N (Traversal), Additional pass for termination [S1, S2, unofficial].
*   **Hardware**: ATI 9700 graphics card (tested) [S2, unofficial].
*   **API**: Pixel Shader 2.0 API (DirectX9-level) [S2, unofficial].
*   **Threshold**: Opacity threshold for early termination (typically 0.95 or 1.0) [G].
*   **Steps per Pass (M)**: Fixed number of steps per pass [S1, unofficial].

### Edge Cases and Pitfalls
*   **Dynamic Loops**: The hardware does not support dynamic loops; the number of passes and steps per pass must be fixed [S1, unofficial].
*   **Fragment Operations**: Limited number of fragment operations available [S1, unofficial].
*   **Dependent Texture Fetches**: Limited number of dependent texture fetches can be performed on ATI hardware [S2, unofficial].
*   **Early Ray Termination**: Only fragment kill is supported, not real program abort. The early z-test is used to skip fragments [S1, S2, unofficial].
*   **Precision**: Floating point textures are available for negative values, ensuring precision for intermediate calculations [S2, unofficial].

## Subtopics

### Direct Volume Rendering
The general class of methods this technique belongs to, focusing on the optical model and classification. [Direct Volume Rendering](1184-direct-volume-rendering.md)

### Parallel Domain-Decomposed Ray Casting
An alternative parallelization strategy that decomposes the domain rather than the ray space. [Parallel Domain-Decomposed Ray Casting](3625-parallel-domain-decomposed-ray-casting.md)

### GPU-based Tiled Ray Casting with Depth Peeling
A method that uses tiling and depth peeling to handle occlusion, differing from the single-pass per-pixel accumulation of this method. [GPU-based Tiled Ray Casting with Depth Peeling](9631-gpu-based-tiled-ray-casting-with-depth-peeling.md)

### Hardware-assisted Volume Deformation
Focuses on deformable volumes, whereas this method assumes a regular mesh. [Hardware-assisted Volume Deformation](9864-hardware-assisted-volume-deformation.md)

### GPU Based Single-Pass Raycasting
Attempts to perform the entire ray march in a single pass, avoiding the multi-pass overhead of this method. [GPU Based Single-Pass Raycasting](10854-gpu-based-single-pass-raycasting.md)

## Operating characteristics
*   **Time Complexity**: $O(P \cdot N \cdot M)$, where $P$ is the number of pixels, $N$ is the number of passes, and $M$ is the steps per pass. The total steps $N \cdot M$ must cover the maximum ray length through the volume.
*   **Memory Complexity**: $O(P)$ for the 2D accumulation textures (RES, DIR, TEX0) plus $O(V)$ for the 3D volume texture, where $V$ is the number of voxels.
*   **Measured Performance**: Performance gains up to a factor of 3 for typical renditions of volumetric data sets on the ATI 9700 graphics card [S2, unofficial].
*   **Strengths**: Exploits intrinsic parallelism of fragment processors; efficient communication between passes via texture render targets; effective early ray termination via early z-test [S2, unofficial].
*   **Limitations**: Fixed number of rendering passes; constant number of steps per pass; limited dependent texture fetches; no dynamic loops; only fragment kill available [S1, S2, unofficial].
*   **When to use**: When hardware supports Pixel Shader 2.0+ and texture render targets; for regular voxel grids where dynamic loops are not available.
*   **When not to use**: For texture-based volume rendering which emphasizes boundaries; when dynamic step sizes or adaptive sampling are required [S1, unofficial].

## Background
The method was proposed by Thomas Westermann in 2003, titled "Ray Casting in Regular Meshes" [S1, S2, unofficial]. It was presented at the Eurographics/IEEE Symposium on Visualization (VIS) 2003. The work addresses the limitations of CPU-based volume rendering and early GPU techniques by leveraging the programmable fragment pipeline of DirectX9-level hardware (specifically the ATI 9700) [S2, unofficial]. It builds on the observation that fragment processors can be fed with data-parallel ray casting tasks [S2, unofficial].

## Sources
[S1] Hardware-Based Volume Ray Casting, https://doi.org/10.2312/egt.20031107, fetched 2026-10-26 (unofficial)
[S2] [PDF] Acceleration Techniques for GPU-based Volume Rendering, https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2003/Acceleration_Techniques_for_GPU-based_Volume_Rendering/vis03-rc.pdf, fetched 2026-10-26 (unofficial)
