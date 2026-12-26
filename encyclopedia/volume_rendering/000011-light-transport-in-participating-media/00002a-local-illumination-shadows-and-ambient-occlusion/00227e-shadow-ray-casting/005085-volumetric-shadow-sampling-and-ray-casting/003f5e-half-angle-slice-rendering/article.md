# Half-Angle Slice Rendering

Also called: Half-Angle Shadowing, Half-Angle Slicing Volume Rendering, Half-Angle Slicing for Volumetric Shadows

## Overview
Half-Angle Slice Rendering is a technique for computing volumetric shadows and local illumination in participating media, specifically optimized for particle systems and voxel-based atmospheric data [S1][S2, unofficial]. It solves the problem of efficiently accumulating light attenuation (shadowing) and eye-directed radiance (inscattering) simultaneously by slicing the volume along a vector bisecting the view and light directions [S2, unofficial]. Unlike methods that require 3D textures or complex voxelization for shadow maps, this approach uses a single 2D shadow buffer (light buffer) and sorted particle rendering, making it fill-rate bound but highly efficient for real-time applications [S2, unofficial]. It sets itself apart from siblings like [Volumetric Soft Shadowing](4507-volumetric-soft-shadowing.md) by avoiding ray marching for shadow tests in favor of geometric slicing and blending [S2, unofficial].

## How it works
The method renders the volume as a series of 2D slices perpendicular to a "half-angle" vector [S2, unofficial]. This orientation ensures that the slices are roughly facing both the camera and the light source, allowing a single pass to update both the image buffer (eye view) and the light buffer (light view) [S2, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Particle positions $\mathbf{p}_i$ [S2, unofficial].
    *   View direction $\mathbf{v}$ and Light direction $\mathbf{l}$ [S2, unofficial].
    *   Number of slices $N_{slices}$ [S2, unofficial].
    *   Light buffer resolution $R_{light}$ (e.g., $256 \times 256$) [S2, unofficial].
*   **Outputs:**
    *   Image buffer (Eye buffer): Accumulated color and alpha for the final pixel [S1][S2, unofficial].
    *   Light buffer (2D texture): Accumulated transmittance/opacity for shadowing [S1][S2, unofficial].

### Data Structures
1.  **Particle List:** Array of particles with position $\mathbf{p}_i$ [S2, unofficial].
2.  **Sort Keys:** Array of floats $k_i = \text{dot}(\mathbf{h}, \mathbf{p}_i)$, where $\mathbf{h}$ is the half-angle vector [S2, unofficial].
3.  **Light Buffer:** 2D texture with an alpha channel [S2, unofficial]. The alpha channel stores accumulated opacity (transmittance attenuation) [S2, unofficial].
4.  **Image Buffer:** 2D render target with RGB and Alpha channels [S2, unofficial].

### Algorithm Steps

1.  **Calculate Half-Angle Vector:**
    Determine the direction $\mathbf{h}$ and rendering flip state based on the dot product of the view vector $\mathbf{v}$ and light vector $\mathbf{l}$ [S2, unofficial].
    $$
    \text{if } \mathbf{v} \cdot \mathbf{l} > 0:
    $$
    $$
    \mathbf{h} = \text{normalize}(\mathbf{v} + \mathbf{l})
    $$
    $$
    \text{flipped} = \text{false}
    $$
    $$
    \text{else}:
    $$
    $$
    \mathbf{h} = \text{normalize}(-\mathbf{v} + \mathbf{l})
    $$
    $$
    \text{flipped} = \text{true}
    $$
    *Note:* If the camera points towards the light ($\mathbf{v} \cdot \mathbf{l} < 0$), the view vector is negated to ensure correct front-to-back rendering from the light's perspective [S2, unofficial].

2.  **Sort Particles:**
    Compute sorting keys for all $N$ particles:
    $$
    k_i = \mathbf{h} \cdot \mathbf{p}_i
    $$
    Sort particles based on $k_i$ in ascending order (front-to-back relative to $\mathbf{h}$) [S2, unofficial].

3.  **Initialize Buffers:**
    Clear the `light_buffer` and `image_buffer` to zero [S2, unofficial].

4.  **Iterate Slices:**
    Divide the sorted particles into $N_{slices}$ batches [S2, unofficial]. Let $B = \lfloor N / N_{slices} \rfloor$ be the batch size [S2, unofficial].
    For each slice index $i$ from $0$ to $N_{slices} - 1$:
    
    a. **Render to Image Buffer (Eye View):**
       Draw the current batch of particles as point sprites to the `image_buffer` [S2, unofficial].
       *   **Blending:** Use the "under" blending operator: `src = one_minus_dest_alpha`, `dst = one` [S2, unofficial].
       *   **Pre-multiplication:** In the pixel shader, pre-multiply color by alpha: $\mathbf{c}_{out} = \mathbf{c}_{in} \cdot \alpha_{in}$ [S2, unofficial].
       *   **Shadowing:** Sample the `light_buffer` at the current pixel's projected light-space coordinate to retrieve accumulated shadowing from previous slices (light attenuation) [S2, unofficial]. Modulate the particle's contribution by this shadow factor [S2, unofficial].
       
    b. **Render to Light Buffer (Light View):**
       Draw the *same* batch of particles to the `light_buffer` [S2, unofficial].
       *   **Blending:** Use the "under" blending operator (`one_minus_dest_alpha`, `one`) for front-to-back accumulation [S2, unofficial].
       *   **Purpose:** The light buffer stores attenuation of light as it traverses the volume [S1]. This pass calculates the amount of light arriving at the current slice plane from the light source, accounting for occlusion by previous slices [S2, unofficial].

5.  **Post-Processing (Optional):**
    *   **Blur:** Blur the `light_buffer` after each pass or at the end to simulate light scattering and reduce shadow aliasing [S2, unofficial].
    *   **Composite:** If rendered at lower resolution, composite the `image_buffer` back to screen resolution using bilinear lookup [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def half_angle_slice_render(particles, view_dir, light_dir, num_slices, light_buffer_res):
    # 1. Calculate Half-Angle Vector
    dot_prod = dot(view_dir, light_dir)
    if dot_prod > 0:
        half_vec = normalize(view_dir + light_dir)
        flipped = False
    else:
        half_vec = normalize(-view_dir + light_dir)
        flipped = True

    # 2. Sort Particles
    sort_keys = [dot(half_vec, p.pos) for p in particles]
    # Sort particles based on sort_keys ascending
    sorted_particles = [p for _, p in sorted(zip(sort_keys, particles))]

    # 3. Initialize Buffers
    # light_buffer: 2D array of shape (light_buffer_res, light_buffer_res, 4) initialized to 0
    light_buffer = [[0.0, 0.0, 0.0, 0.0] for _ in range(light_buffer_res * light_buffer_res)]
    image_buffer = [[0.0, 0.0, 0.0, 0.0] for _ in range(light_buffer_res * light_buffer_res)]

    # 4. Iterate Slices
    num_particles = len(sorted_particles)
    batch_size = num_particles // num_slices

    for i in range(num_slices):
        start_idx = i * batch_size
        end_idx = start_idx + batch_size
        batch = sorted_particles[start_idx:end_idx]

        # Render Slice to Image Buffer (Eye View)
        for p in batch:
            screen_uv = project_to_screen(p.pos)
            light_uv = project_to_light_space(p.pos)
            shadow = light_buffer[light_uv][3]
            color = p.color * p.alpha
            dest_alpha = image_buffer[screen_uv][3]
            new_alpha = p.alpha + dest_alpha * (1.0 - p.alpha)
            image_buffer[screen_uv] = [
                color[0] * p.alpha + image_buffer[screen_uv][0] * dest_alpha * (1.0 - p.alpha),
                color[1] * p.alpha + image_buffer[screen_uv][1] * dest_alpha * (1.0 - p.alpha),
                color[2] * p.alpha + image_buffer[screen_uv][2] * dest_alpha * (1.0 - p.alpha),
                new_alpha
            ]

        # Render Slice to Light Buffer (Light View)
        for p in batch:
            light_uv = project_to_light_space(p.pos)
            dest_alpha = light_buffer[light_uv][3]
            new_alpha = p.alpha + dest_alpha * (1.0 - p.alpha)
            light_buffer[light_uv] = [
                light_buffer[light_uv][0],
                light_buffer[light_uv][1],
                light_buffer[light_uv][2],
                new_alpha
            ]

    return image_buffer
```

### Parameters
*   **numSlices:** Number of slices to divide the volume into. Typical value: 32 to 128 [S2, unofficial].
*   **light_buffer resolution:** Resolution of the 2D shadow texture. Typical value: $256 \times 256$ or less [S2, unofficial].
*   **Resolution Scaling:** The image buffer can be rendered at half or quarter resolution to improve performance [S2, unofficial].

### Edge Cases and Pitfalls
*   **Camera-Light Alignment:** When the camera points towards the light ($\mathbf{v} \cdot \mathbf{l} < 0$), the view vector must be negated before calculating the half-angle vector to ensure correct front-to-back rendering from the light's perspective [S2, unofficial].
*   **Blending Operator:** Front-to-back rendering requires the "under" blending operator (`one_minus_dest_alpha`, `one`) instead of the standard "over" operator. This requires a destination alpha channel in the render target [S2, unofficial].
*   **Solid Object Intersection:** If solid objects intersect the particle volume, the light buffer will not contain correct shadowing for those objects because it only stores light reaching the final slice of the particle system [S2, unofficial].
*   **Opacity Culling Artifacts:** Culling particles based on center-point opacity can cause popping artifacts because it does not account for visible edges of the particle sprite [S2, unofficial].
*   **Culling Limitations:** Opacity culling cannot be used when rendering back-to-front (when the camera points towards the light) [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Dominated by particle sorting ($O(N \log N)$) and rendering $N_{slices}$ batches [S2, unofficial].
*   **Memory Complexity:** Requires storage for particle data, sort keys, and a 2D light buffer ($R_{light}^2$) [S2, unofficial].
*   **Performance:** Fill-rate bound due to extensive frame buffer blending [S2, unofficial].
*   **Measured Performance:** 65,000 particles with CUDA sorting, 1280x1024 window (2x down-sampling), 256x256 light buffer, achieving >100 FPS on GeForce 9800 GTX+ [S2, unofficial].
*   **Strengths:** Simple implementation, single 2D shadow buffer, efficient for particle systems, supports real-time performance [S2, unofficial].
*   **Limitations:** Approximate shadows (diffuse), artifacts from opacity culling, incorrect shadowing for intersecting solid objects, fill-rate limited [S2, unofficial].
*   **When to Use:** Real-time volumetric shadows for particle systems (smoke, fire, clouds) where performance is critical and high-fidelity voxel-based shadowing is not required [S2, unofficial].
*   **When Not to Use:** Scenes with complex solid object intersections within the volume, or when precise hard shadows are required [S2, unofficial].

## Background
The technique was presented by NVIDIA as an extension of the volume shading technique by Joe Kniss in *GPU Gems 1* [S2, unofficial]. It was originally described in Kniss et al. [KPH* 03] and applied to atmospheric phenomena rendering by Riley et al. [S1]. It is particularly noted for its application in particle-based smoke rendering [S2, unofficial].

## Sources
[S1] Efficient Rendering of Atmospheric Phenomena, https://doi.org/10.2312/egwr/egsr04/375-386, fetched 2026-10-26
[S2] PDF Volumetric Particle Shadows - Nvidia, https://developer.download.nvidia.com/assets/cuda/files/smokeParticles.pdf, fetched 2026-10-30 (unofficial)
