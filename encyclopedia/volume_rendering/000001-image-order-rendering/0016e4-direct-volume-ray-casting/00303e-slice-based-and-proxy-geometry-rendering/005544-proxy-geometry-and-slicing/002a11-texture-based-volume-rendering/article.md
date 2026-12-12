# Texture-Based Volume Rendering

Also called: 3D Texture Map Methods, 3D Texture Proxy Geometry, 3D Texture-Based Volume Rendering, TBVR

## Overview
Texture-Based Volume Rendering (TBVR) is a hardware-accelerated image-order technique that approximates ray casting by storing volumetric data in 3D texture memory and rasterizing proxy geometry (parallel planes) to sample the volume [S1][S6, unofficial]. It sets itself apart from [View-Aligned Slicing](6530-view-aligned-slicing.md) by using fixed-axis or view-aligned planes mapped to textures rather than shear-warp factorization, and from [Interactive Volumetric Textures](24264-interactive-volumetric-textures.md) by relying on standard GPU texture units and alpha blending rather than specialized texture arrays or sparse voxel octrees [S1][S4, book]. It prioritizes GPU efficiency via hardware-accelerated texturing and blending, yielding interactive rates at the cost of minor approximations from slice discretization [S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A regular grid volume dataset (scalar field), a transfer function (mapping scalar values to color/opacity), and a camera view (position, orientation, projection).
*   **Output:** A 2D image composited in the frame buffer.

**Data Structures:**
1.  **Volume Texture:**
    *   **3D Texture (Preferred):** Stores the entire volume in a single `sampler3D` object. Format is typically `GL_RED` (or `GL_R8UI`/`GL_R8` for byte data) with `GL_LINEAR` filtering [S8, unofficial]. Dimensions match the volume grid $(W, H, D)$ [S8, unofficial].
    *   **2D Texture Stack (Legacy/Alternative):** Stores slices as a stack of `sampler2D` objects. Requires replication of data along principal axes for object-aligned slicing [S4, book][S13].
2.  **Transfer Function Texture:**
    *   A 1D texture (`sampler1D`) mapping scalar values to RGBA color/opacity [S4, book][S3, unofficial].
3.  **Proxy Geometry:**
    *   A set of polygons (typically quads or triangle fans) representing slices parallel to the image plane [S1][S3, unofficial].
    *   Vertices are defined by the intersection of slicing planes with the volume bounding box [S9, unofficial].
    *   Texture coordinates are assigned to vertices to map the proxy geometry onto the volume texture [S3, unofficial][S4, book].

**Numbered Steps:**

1.  **Initialize:**
    *   Load volume data into CPU memory. Process if necessary (e.g., compute gradients, downsample) [S4, book].
    *   Create the transfer function lookup table and upload it to a 1D texture [S4, book].
    *   Upload volume data to GPU memory as a 3D texture (or 2D stack) [S4, book][S12, unofficial].
    *   Compile fragment shaders for data sampling, transfer function lookup, and optional illumination [S4, book].

2.  **Update (Per Frame):**
    *   Compute proxy geometry: Define slicing planes parallel to the image plane that intersect the volume bounding box [S4, book][S9, unofficial].
    *   Sort vertices of each slice polygon in counter-clockwise order [S9, unofficial].
    *   Construct polygon primitives (e.g., triangle fan from centroid) [S9, unofficial].
    *   Calculate texture coordinates for each vertex. For a 3D texture, coordinates map the bounding box to $[0, 1]^3$ [S4, book][S8, unofficial].
    *   If using 2D textures and the view direction changes significantly, swap the active texture stack (x, y, or z aligned) [S3, unofficial].

3.  **Draw:**
    *   Set rendering state: Disable lighting, disable depth testing (or disable depth buffer writing if blending with opaque geometry), enable alpha blending [S4, book][S13].
    *   Bind the volume texture to a texture unit [S4, book].
    *   Bind the transfer function texture [S4, book].
    *   Draw slice polygons in **back-to-front** order (for Over operator) or **front-to-back** (for Under operator) [S3, unofficial][S4, book].
    *   For each slice, the fragment shader executes:
        1.  Interpolate texture coordinates from vertex attributes [S4, book].
        2.  Perform data texture lookup using interpolated coordinates to get scalar value $v$ [S3, unofficial][S4, book].
        3.  Use $v$ as texture coordinate for dependent lookup into transfer function texture to get color $C$ and opacity $\alpha$ [S4, book][S3, unofficial].
        4.  (Optional) Apply illumination (e.g., Phong shading using gradients estimated via finite differences) [S3, S8, unofficial].
        5.  Output color and alpha to the frame buffer [S4, book].
    *   Restore rendering state [S4, book].

**Formulas:**

*   **Texture Coordinate Mapping:**
    For a vertex at position $P = (x, y, z)$ in the volume bounding box with dimensions $D_x, D_y, D_z$:
    $$ u = \frac{x}{D_x}, \quad v = \frac{y}{D_y}, \quad w = \frac{z}{D_z} $$
    [S8, unofficial]

*   **Over Operator Blending (Back-to-Front):**
    $$ C_{out} = C_{src} + C_{dst} (1 - \alpha_{src}) $$
    $$ \alpha_{out} = \alpha_{src} + \alpha_{dst} (1 - \alpha_{src}) $$
    Hardware blending equation: Source = 1, Destination = 1 - Source Alpha [S3, unofficial].

*   **Under Operator Blending (Front-to-Back):**
    $$ C_{out} = C_{src} (1 - \alpha_{dst}) + C_{dst} $$
    $$ \alpha_{out} = \alpha_{src} (1 - \alpha_{dst}) + \alpha_{dst} $$
    Hardware blending equation: Source = 1 - Destination Alpha, Destination = 1 [S3, unofficial].

*   **Phong Illumination (Optional):**
    $$ C_{final} = C_{ambient} + C_{diffuse} + C_{specular} $$
    Where normals $N$ are estimated via central differences:
    $$ N \approx \frac{\partial V}{\partial x} + \frac{\partial V}{\partial y} + \frac{\partial V}{\partial z} $$
    [S3, S8, unofficial]

**Parameters:**
*   **Slice Spacing:** Determines the number of proxy polygons. Closer spacing improves quality but increases fill rate [S1][S6, unofficial].
*   **Interpolation:** Trilinear interpolation is used for 3D textures; bilinear for 2D slices [S5, book][S12, unofficial].
*   **Threshold:** A scalar value below which fragments are discarded (e.g., `u_thresh`) [S8, unofficial].
*   **Alpha Scale:** A multiplier for fragment alpha in transparent mode (`u_alphaScale`) [S8, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Vertex Shader
def vertex_shader(position, model_matrix, view_matrix, projection_matrix):
    # Compute world position for texture coordinate mapping
    world_pos = model_matrix * position
    # Compute view position for lighting if needed
    view_pos = view_matrix * world_pos
    # Project to clip space
    clip_pos = projection_matrix * view_pos
    return clip_pos, world_pos

# Fragment Shader
def fragment_shader(tex_coords, volume_texture, tf_texture, alpha_scale, threshold):
    # 1. Sample volume data
    # tex_coords are interpolated from vertex attributes
    scalar_value = texture(volume_texture, tex_coords).r
    
    # 2. Discard if below threshold
    if scalar_value < threshold:
        discard()
        
    # 3. Lookup transfer function
    # scalar_value is normalized [0,1] or mapped to TF range
    tf_color = texture(tf_texture, scalar_value)
    
    # 4. Apply optional illumination (Phong)
    # Estimate normal from volume gradients
    delta = 1.0 / 256.0 # Example step size
    grad_x = texture(volume_texture, tex_coords + vec3(delta, 0, 0)).r - \
             texture(volume_texture, tex_coords - vec3(delta, 0, 0)).r
    grad_y = texture(volume_texture, tex_coords + vec3(0, delta, 0)).r - \
             texture(volume_texture, tex_coords - vec3(0, delta, 0)).r
    grad_z = texture(volume_texture, tex_coords + vec3(0, 0, delta)).r - \
             texture(volume_texture, tex_coords - vec3(0, 0, delta)).r
    normal = normalize(vec3(grad_x, grad_y, grad_z))
    
    # Simple diffuse lighting
    light_dir = normalize(vec3(1.0, 1.0, 1.0))
    diffuse = max(dot(normal, light_dir), 0.0) * 0.6
    
    # Combine
    final_color = tf_color.rgb * (0.1 + diffuse) # Ambient + Diffuse
    final_alpha = tf_color.a * alpha_scale
    
    return vec4(final_color, final_alpha)

# Main Render Loop
def render(volume_texture, tf_texture, camera, volume_bounds):
    # 1. Setup State
    enable_alpha_blending()
    disable_depth_write()
    disable_lighting()
    bind_texture(volume_texture, unit=0)
    bind_texture(tf_texture, unit=1)
    
    # 2. Generate Proxy Geometry
    slices = generate_slices(camera, volume_bounds)
    sort_slices_back_to_front(slices)
    
    # 3. Draw Slices
    for slice in slices:
        draw_polygon(slice.vertices, slice.tex_coords)
```

## Subtopics

### 2D Slice Replication Approach
When data is stored as a set of 2D texture slices, proxy polygons are simply rectangles aligned with the slices [S13]. This approach is fast and simple but requires three times more memory because data slices need to be replicated along each principal direction (x, y, z) [S4, book][S13]. It suffers from image popping artifacts when switching texture stacks and intensity variations as the sampling distance changes with the viewpoint [S3, unofficial][S13]. To avoid artifacts, intermediate slices and trilinear interpolation can be used, or slices can be reconstructed on the fly at the expense of performance overhead [S4, book][S13].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of pixels and $S$ is the number of slices. Each pixel is shaded once per slice it intersects.
*   **Memory Complexity:** $O(V)$ for 3D textures, where $V$ is the volume size. $O(3V)$ for 2D replication approaches [S4, book][S13].
*   **Measured Performance:** Yields interactive frame rates on modern GPUs due to hardware-accelerated texturing and blending [S6, unofficial]. 3D textures are slightly slower than 2D bilinear interpolation but provide better quality [S12, unofficial].
*   **Scaling:** Performance degrades with large volumes if GPU texture memory is insufficient (e.g., 128 Mbit limits on older hardware) [S1]. Modern GPUs handle larger volumes but may require mipmapping or level-of-detail techniques.
*   **Strengths:** High performance on commodity hardware; simple implementation; easy integration with polygonal geometry [S1][S6, unofficial].
*   **Limitations:** No natural early ray termination; sampling artifacts (popping, intensity variation) with 2D textures; limited by GPU texture memory size for large datasets [S1][S3, unofficial][S13].
*   **When to use:** Exploratory visualization, interactive applications where speed is critical and moderate quality is acceptable [S6, unofficial].
*   **When not to use:** Offline high-fidelity rendering requiring accurate integration (use Ray Casting); very large datasets exceeding GPU memory [S1][S6, unofficial].

## Background
Texture-Based Volume Rendering was first introduced by Cullip & Neumann in 1994 [S5, book]. It emerged as a method to leverage the emerging 3D graphics hardware (GPUs) for volume visualization, moving away from CPU-based ray casting [S1][S5, book]. It is widely used in medical imaging and scientific visualization for real-time exploration [S8, unofficial]. The method evolved from 2D texture stacks (axis-aligned) to 3D textures (view-aligned) as GPU hardware gained support for 3D texture units and trilinear filtering [S2, S12, unofficial].

## Sources
[S1] Shear-image order ray casting volume rendering, https://doi.org/10.1145/641480.641510, fetched 2026-10-31
[S2] Direct Volume Rendering Data, https://www.scribd.com/document/1050958395/Direct-Volume-Rendering-Data, fetched 2026-10-25 (unofficial)
[S3] GPU volume rendering, http://www.slideserve.com/hilliard/volume-rendering-using-graphics-hardware, fetched 2026-10-26 (unofficial)
[S4] Chapter 39. Volume Rendering Techniques | NVIDIA Developer, https://developer.nvidia.com/gpugems/gpugems/part-vi-beyond-triangles/chapter-39-volume-rendering-techniques, fetched 2026-10-26 (book)
[S5] Visualization Methods for Numerical Astrophysics, https://doi.org/10.5772/32203, fetched 2026-10-26 (book)
[S6] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S7] Volume Visualization and Compositing on Large-Scale Displays Using Handheld Touchscreen Interaction, https://doi.org/10.25781/kaust-d5m7l, fetched 2026-10-26 (unofficial)
[S8] DoctorTone/MedicalViz, https://github.com/DoctorTone/MedicalViz, fetched 2026-10-27 (unofficial)
[S9] PDF CS 519: Scientific Visualization - University of Illinois Urbana-Champaign, https://courses.grainger.illinois.edu/cs519/fa2017/Lecture%2012%20-%20Volume%20Visualization.pdf, fetched 2026-10-27 (unofficial)
[S10] PDF A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S11] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
[S12] Volume Rendering Lecture Nov-30-2005 (Spanish), https://www.ciroduran.com/personal2/wp-content/uploads/2009/07/clase-volumerendering.pdf, fetched 2026-10-29 (unofficial)
[S13] GPU Gems ch39, Volume rendering techniques, https://developer.nvidia.com/sites/all/modules/custom/gpugems/books/GPUGems/gpugems_ch39.html, fetched 2026-10-29
