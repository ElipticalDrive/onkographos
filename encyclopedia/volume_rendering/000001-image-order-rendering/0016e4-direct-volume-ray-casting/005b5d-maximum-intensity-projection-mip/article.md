# Maximum Intensity Projection (MIP)

Also called: Direct Volume Ray Casting with Max Intensity Projection, MIP Shader, Max Intensity Projection, Max intensity

## Overview
Maximum Intensity Projection (MIP) is a direct volume rendering technique that projects the maximum scalar intensity encountered along each viewing ray [S1, unofficial][S3, unofficial]. It provides a fast overview of regions with different intensities that might not be immediately apparent in alpha blending [S4, unofficial]. Unlike standard front-to-back alpha blending, which composites all samples, MIP performs a max reduction operation over the sampled voxels, allowing correct superimposition of multiple data sets [S4, unofficial][S5].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume texture $V$, camera parameters (origin $\mathbf{o}$, direction $\mathbf{d}$, near/far planes), and a fixed step size $\Delta t$ (or number of steps $N$) [S2, unofficial][S3, unofficial][S5].
*   **Output:** A 2D image where each pixel $(x, y)$ contains a single scalar value representing the maximum intensity found along the corresponding ray [S1, unofficial][S5].

**Data Structures:**
*   **Volume Texture:** A 3D texture storing scalar voxel values, typically bound to a texture unit (e.g., register t2) [S3, unofficial].
*   **Intersection Data:** The entry ($t_{near}$) and exit ($t_{far}$) points of the ray with the volume bounding box, often precomputed and stored in 2D textures (e.g., `txFrontFace`, `txBackFace`) indexed by screen coordinates [S3, unofficial].
*   **Accumulator:** A single scalar variable initialized to 0.0 for non-negative data [S3, unofficial].

**Algorithm Steps:**
1.  **Ray Setup:** For each pixel, retrieve the start point $\mathbf{p}_{start}$ and end point $\mathbf{p}_{end}$ from the precomputed intersection textures using normalized screen coordinates [S3, unofficial].
2.  **Direction Calculation:** Compute the ray direction $\mathbf{d} = \mathbf{p}_{end} - \mathbf{p}_{start}$ and its length $L = \|\mathbf{d}\|$. Normalize $\mathbf{d}$ and clip zero-length rays [S3, unofficial].
3.  **Initialization:** Initialize the maximum intensity accumulator $M = 0.0$ [S3, unofficial].
4.  **Ray Marching:** Iterate along the ray from $t=0$ to $t=L$ with a fixed step size $\Delta t$ (e.g., 0.0005 in normalized coordinates) [S3, unofficial]:
    a. Calculate sample position: $\mathbf{p}_i = \mathbf{p}_{start} + \mathbf{d} \cdot (i \cdot \Delta t)$ [S3, unofficial].
    b. Sample the volume: $v_i = V(\mathbf{p}_i)$ using hardware texture sampling [S3, unofficial].
    c. Update maximum: $M = \max(M, v_i)$ [S3, unofficial].
5.  **Output:** Write $M$ to the output buffer for the current pixel [S1, unofficial].

**Formulas:**
The output intensity $C(R)$ for a ray $R$ is defined as the maximum scalar value $A$ along the ray:
$$
C(R) = \max_{i} \{ V(\mathbf{p}_i) \}
$$
where $\mathbf{p}_i$ are the sample positions computed during marching [S1, unofficial][S5].

**Parameters:**
*   **Step Size ($\Delta t$):** Fixed step size for ray marching, typically 0.0005 in normalized object space [S3, unofficial]. Alternatively, the number of steps $N$ can be specified [S2, unofficial].
*   **Resolution:** Hardcoded screen resolution used for normalization, 1920×1080 [S3, unofficial].
*   **Intensity Threshold:** An optional parameter that overrides the max selection, returning the first voxel along the ray whose intensity exceeds a given threshold [S5].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def length(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def normalize(v):
    l = length(v)
    if l < 1e-6:
        return (0.0, 0.0, 0.0)
    return (v[0]/l, v[1]/l, v[2]/l)

def sample_volume(volume, pos):
    # Standard trilinear interpolation of the 3D scalar volume at pos [G].
    return volume.lookup(pos)

def render_mip(screen_width, screen_height, volume_texture, front_face_texture, back_face_texture, step_size):
    """
    Renders a Maximum Intensity Projection image.
    
    Args:
        screen_width (int): Width of the output image.
        screen_height (int): Height of the output image.
        volume_texture (Texture3D): 3D texture containing scalar volume data.
        front_face_texture (Texture2D): 2D texture storing entry points for each pixel.
        back_face_texture (Texture2D): 2D texture storing exit points for each pixel.
        step_size (float): Fixed step size for ray marching.
        
    Returns:
        list[list[float]]: The resulting MIP image as a 2D array.
    """
    output_image = [[0.0] * screen_width for _ in range(screen_height)]
    
    for y in range(screen_height):
        for x in range(screen_width):
            # 1. Get ray start and end points from precomputed intersection textures
            u = x / screen_width
            v = y / screen_height
            
            start_point = front_face_texture.sample(u, v)
            end_point = back_face_texture.sample(u, v)
            
            # 2. Compute ray direction and length
            ray_direction = (end_point[0] - start_point[0], end_point[1] - start_point[1], end_point[2] - start_point[2])
            ray_length = length(ray_direction)
            
            # Clip rays with zero length to avoid division by zero
            if ray_length < 1e-6:
                output_image[y][x] = 0.0
                continue
                
            ray_direction = normalize(ray_direction)
            
            # 3. Initialize maximum accumulator
            max_intensity = 0.0
            num_samples = int(ray_length / step_size) + 1
            
            # 4. Ray marching loop
            for i in range(num_samples):
                t = i * step_size
                sample_pos = (
                    start_point[0] + ray_direction[0] * t,
                    start_point[1] + ray_direction[1] * t,
                    start_point[2] + ray_direction[2] * t
                )
                
                # Sample volume value
                intensity = sample_volume(volume_texture, sample_pos)
                
                # Update maximum
                if intensity > max_intensity:
                    max_intensity = intensity
            
            # 5. Write result
            output_image[y][x] = max_intensity
            
    return output_image
```

**Edge Cases and Pitfalls:**
*   **Occlusion Loss:** MIP loses depth information and differentiation of front/behind relationships [S1, unofficial].
*   **Step Size:** If the step size is too large, small high-intensity structures may be missed [S1, unofficial].
*   **Ray-Boundary Intersection:** The start and end points are retrieved from precomputed 2D textures indexed by screen coordinates [S3, unofficial].

## Subtopics

### [Local Maximum Intensity Projection](6054-local-maximum-intensity-projection.md)
Selects the first local intensity maximum above a threshold, preserving spatial relationships better than global MIP.

### [DepthShaded Maximum Intensity Projection](11191-depthshaded-maximum-intensity-projection.md)
Modulates voxel intensities with depth information to provide spatial cues while retaining the global maximum.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** MIP provides a fast overview and is well-suited for real-time visualization on GPUs [S3, unofficial][S4, unofficial].
*   **Strengths:** Fast overview of intensity regions; allows correct superimposition of multiple data sets [S4, unofficial][S5].
*   **Limitations:** Loses differentiation of front/behind relationships [S1, unofficial].
*   **When to Use:** Quick overviews, or when high-intensity features are the primary interest [S4, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
MIP is a variation of ray casting that projects the maximum intensity along the ray [S1, unofficial]. It is widely used in medical imaging, particularly in CT angiography and bone visualization, due to its ability to highlight bright structures [S4, unofficial][S5]. The technique has been implemented in various visualization systems, including those using DirectX and OpenGL, often leveraging GPU shaders for real-time performance [S2, unofficial][S3, unofficial].

## Sources
[S1] Direct Volume Rendering Direct Volume Rendering. What is volume rendering?. Accumulate information along 1 dimension line through volume. Volume rendering vs. isosurfaces. No intermediate geometry No, https://www.slideserve.com/lenci/direct-volume-rendering, fetched 2026-10-25 (unofficial)
[S2] niklasgruener/volume_vis, https://github.com/niklasgruener/volume_vis, fetched 2026-10-26 (unofficial)
[S3] TanveerAsif/VisualizationEngine-DirectX11, https://github.com/TanveerAsif/VisualizationEngine-DirectX11, fetched 2026-10-26 (unofficial)
[S4] IEEE Visualization 2004 Contest: User Friendly Volume Data Set Exploration in the Cave, http://web.eng.ucsd.edu/~jschulze/projects/vis04-contest/, fetched 2026-10-28 (unofficial)
[S5] NEW PLATFORMS FOR HEALTH HYPERMEDIA, https://doi.org/10.48009/1_iis_2012_40-50, fetched 2026-10-29
