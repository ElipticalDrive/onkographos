# Combined Volumetric and Geometric Ambient Occlusion

Also called: Combined Occlusion Effects for Combined Volumes and Tubular Geometry, Combined Volumetric and Geometric Occlusion Shading, Combined surface and volumetric occlusion shading, DOS extension for tubes, DOS shading, Directional Occlusion Shading (DOS) with Volumetric and Geometric Occlusion, Extended DOS Method

## Overview
This method computes ambient occlusion for interactive direct volume rendering that combines scalar volumetric data with tube-shaped geometric primitives (e.g., streamlines, DTI fiber tracts) [S1]. It solves the problem of depth perception loss in mixed media by calculating mutual occlusion between the volume and geometry, including volume-to-volume, geometry-to-geometry, geometry-to-volume, and volume-to-geometry interactions [S1]. Unlike naive approaches that compute these effects independently, this method integrates shadows cast by geometry into the volume and volume onto the geometry, using Directional Occlusion Shading (DOS) for low-frequency effects and a screen-space vicinity term for high-frequency geometric details [S1].

## How it works
The algorithm extends the Directional Occlusion Shading (DOS) model [S1] to support geometric primitives within a slice-based volume rendering pipeline [S1]. It relies on incremental filtering to approximate integration for shading [S1].

### Inputs and Outputs
**Inputs:**
*   3D scalar volume data $V$ [S1].
*   Geometric primitives (tubes/streams) defined by vertices [S1].
*   Transfer function $TF(x, |\nabla x|) \rightarrow (\sigma_s, \sigma_t)$ mapping value and gradient magnitude to scattering and extinction coefficients [S1].
*   Parameters: $geometry\_opacity$ (high opacity value for geometric occlusion), $depth\_bias$ (offset for vicinity occlusion), $R_t$ (vicinity occlusion extent radius), $La$ (ambient light intensity), $background\_color$ [S1].

**Outputs:**
*   Final color buffer ($eye\_buffer$) containing the composited volume, geometry, and combined occlusion [S1].

### Data Structures
*   **G-Buffer:** A set of 2D images storing per-pixel data for geometric structures: color, view-space position, view-space normal, and view-space depth ($geom\_linear\_depth$) [S1].
*   **volume\_occl\_buf:** A 2D buffer storing the volumetric occlusion factor. It is double-buffered as $volume\_occl\_bufprev$ and $volume\_occl\_bufnext$ [S1].
*   **partial\_occl\_buffer:** A 2D buffer storing the shadows cast by the volume onto the geometry [S1].
*   **eye\_buffer:** The final color buffer [S1].
*   **Stencil Buffer:** Used to mask fragments covered by streamlines geometry to optimize partial occlusion buffer updates [S1].

### Algorithm Steps
1.  **Preprocessing (G-Buffer):** Render geometric structures to populate the G-Buffer [S1]. Store colors, positions, normals, and depth [S1]. Use the stencil buffer to mark pixels covered by geometry [S1].
2.  **Initialization:** Set $eye\_buffer$ to $background\_color$ [S1]. Initialize $volume\_occl\_bufprev$ and $volume\_occl\_bufnext$ to 1 [S1]. Initialize $partial\_occl\_buffer$ to 1 [S1].
3.  **Slice Traversal:** For each slice $s$ in the volume:
    a.  Call `UpdateEyeBuffer(s)` [S1].
    b.  Call `UpdatePartialOcclusionBuffer(s)` [S1].
    c.  Call `UpdateVolumetricOcclusionBuffer(s)` [S1].
4.  **Compositing:** Call `CompositeBuffers()` to combine the final occlusion terms with the G-Buffer and render the geometry [S1].
5.  **Vicinity Occlusion:** Compute the high-frequency geometric occlusion term using `VicinityOcclusion(geom_linear_depth)` [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def texture_sample(texture, coords):
    """Standard texture lookup operation."""
    return texture[coords]

def compute_dos(prev_occl_buf, sigma_t):
    # Not given in the sources. Reads and averages samples from prev_occl_buf
    # based on a cone defined by theta to compute integrated occlusion factor.
    pass

def composite_buffers(GBuffer, partial_occl_buffer, volume_occl_buf):
    # Not given in the sources. Combines G-Buffer geometry with partial_occl_buffer
    # and volume_occl_buf to render final geometry with combined shading.
    pass

def combined_occlusion_shading(volume, geometry, transfer_function, slices, slice_distance, 
                               geometry_opacity, depth_bias, R_t, La, background_color):
    # 1. Preprocessing: Render geometry to G-Buffer
    # Populates GBuffer.geom_linear_depth and updates stencil buffer to mask geometry pixels [S1]
    GBuffer = {"geom_linear_depth": texture_sample(geometry.depth_buffer, ...)}

    # 2. Initialization
    eye_buffer = background_color
    volume_occl_bufprev = 1.0
    volume_occl_bufnext = 1.0
    partial_occl_buffer = 1.0

    # 3. Slice Traversal
    for s in slices:
        update_eye_buffer(s, volume, transfer_function, volume_occl_bufprev, GBuffer["geom_linear_depth"], slice_distance, La)
        update_partial_occlusion_buffer(s, volume_occl_bufprev, volume_occl_bufnext, GBuffer["geom_linear_depth"], slice_distance)
        update_volumetric_occlusion_buffer(s, volume, transfer_function, volume_occl_bufprev, geometry.depth_buffer, geometry_opacity)

    # 4. Compositing
    composite_buffers(GBuffer, partial_occl_buffer, volume_occl_bufprev)

    # 5. Vicinity Occlusion
    vicinity_occl = vicinity_occlusion(GBuffer["geom_linear_depth"], depth_bias, R_t)

    return eye_buffer

def update_eye_buffer(s, volume, transfer_function, volume_occl_bufprev, geom_linear_depth, slice_distance, La):
    # Bind textures: volume_occl_bufprev, geom_linear_depth
    # Set render target: eye_buffer with geom_depth_stencil
    # Enable Depth Test: PassIfLess, DoNotWriteDepth
    # Enable Blending: OneMinusDestinationAlpha, One
    for f in s.fragments:
        x, grad_mag = texture_sample(volume, f.position), texture_sample(volume, f.position + [0,0,1]) # Simplified 3D sample
        sigma_s, sigma_t = texture_sample(transfer_function, (x, grad_mag))
        occlusion = texture_sample(volume_occl_bufprev, f.clip_coords)
        delta = abs(f.view_z - texture_sample(geom_linear_depth, f.clip_coords))
        sampling_distance = min(slice_distance, delta)
        alpha = 1.0 - math.exp(-sigma_t * sampling_distance)
        frame_buffer = (La * sigma_s * occlusion * alpha, alpha)

def update_volumetric_occlusion_buffer(s, volume, transfer_function, volume_occl_bufprev, geom_depth, geometry_opacity):
    # Bind textures: volume_occl_bufprev, geom_depth
    # Set render target: volume_occl_bufnext
    # Disable Blending
    for f in s.fragments:
        x, grad_mag = texture_sample(volume, f.position), texture_sample(volume, f.position + [0,0,1])
        sigma_t = texture_sample(transfer_function, (x, grad_mag))
        if f.depth < texture_sample(geom_depth, f.clip_coords):
            sigma_t = geometry_opacity
        occlusion = compute_dos(volume_occl_bufprev, sigma_t)
        frame_buffer = occlusion
    volume_occl_bufprev, volume_occl_bufnext = volume_occl_bufnext, volume_occl_bufprev

def update_partial_occlusion_buffer(s, volume_occl_bufprev, volume_occl_bufnext, geom_linear_depth, slice_distance):
    # Bind textures: volume_occl_bufprev, volume_occl_bufnext, geom_linear_depth
    # Set render target: partial_occl_buffer with geom_depth_stencil
    # Disable Blending
    # Enable Depth Test: PassIfLess, DoNotWriteDepth
    # Enable Stencil Test: StencilFunc(Equal, 1, ~0), StencilOp(Keep, Decrease, Keep)
    # Render previous slice s-1
    for f in (s - 1).fragments:
        z_surface = texture_sample(geom_linear_depth, f.clip_coords)
        z_slice = f.view_z
        z_delta = abs(z_surface - z_slice)
        z_ratio = min(z_delta, slice_distance) / slice_distance
        occl_prev = texture_sample(volume_occl_bufprev, f.clip_coords)
        occl_next = texture_sample(volume_occl_bufnext, f.clip_coords)
        partial_occl = occl_prev * (1.0 - z_ratio) + occl_next * z_ratio
        frame_buffer = partial_occl

def vicinity_occlusion(geom_linear_depth, depth_bias, R_t):
    occlusion_count = 0
    total_samples = 0
    # Render full screen quad
    for p_i in grid_samples(R_t):
        z_surface = texture_sample(geom_linear_depth, p_i)
        biased_depth = z_surface + depth_bias
        t_i = project_to_texture(p_i, z_surface)
        depth_sample = texture_sample(geom_linear_depth, t_i)
        if depth_sample > 0 and depth_sample < biased_depth:
            occlusion_count += 1
        total_samples += 1
    return 1.0 - (occlusion_count / total_samples)

def grid_samples(radius):
    """Yields sample coordinates within a circular extent of radius R_t."""
    samples = []
    for dy in range(-int(radius), int(radius) + 1):
        for dx in range(-int(radius), int(radius) + 1):
            if dx*dx + dy*dy <= radius*radius:
                samples.append((dx, dy))
    return samples

def project_to_texture(sample_point, z_surface):
    """Projects a 3D point into 2D texture space using the surface depth."""
    return sample_point # Simplified projection for pseudocode clarity
```

### Formulas
*   **Distance to Geometry:** $\Delta z = |z_{slice} - z_{surface}|$ [S1].
*   **Interpolation Ratio:** $z_{ratio} = \frac{\min(\Delta z, d)}{d}$, where $d$ is $slice\_distance$ [S1].
*   **Partial Occlusion:** $partial\_occl_n = volumetric\_occl_{n-1} \cdot (1 - z_{ratio}) + volumetric\_occl_n \cdot z_{ratio}$ [S1].
*   **Vicinity Occlusion:** $O_{vic} = 1 - \frac{N_{occluded}}{N_{samples}}$, where $N_{occluded}$ is the count of neighbors with depth $< z_{surface} + depth\_bias$ and $N_{samples}$ is the total number of samples in the vicinity extent [S1].

### Parameters
*   $geometry\_opacity$: User-specified high opacity value replacing transfer function opacity when a volume sample is behind geometry [S1].
*   $depth\_bias$: Offset added to surface depth to avoid self-occlusion in vicinity term [S1].
*   $R_t$: Vicinity occlusion extent radius [S1].

### Edge Cases and Pitfalls
*   **Partial Occlusion Buffer Update:** The current slice $s_n$ is discarded by the depth test because it is occluded by the surface. Therefore, the previous slice $s_{n-1}$ must be rendered to update the buffer for the surface located between $s_{n-1}$ and $s_n$ [S1].
*   **Clamping:** $\Delta z$ is clamped by $slice\_distance$ to handle cases where no surface exists between two subsequent slices [S1].
*   **Self-Occlusion:** Avoided in vicinity occlusion by applying $depth\_bias$ [S1].
*   **Performance Bottleneck:** The bottleneck is the incremental filtering of DOS, not the vicinity term. The vicinity term performs at interactive rates despite high sample counts [S1].

## Subtopics

### [Vicinity Occlusion](14394-vicinity-occlusion.md)
An approximate geometric ambient occlusion term for tubular structures, capturing high-frequency surface-to-surface occlusion. It is chosen when depth discrimination of geometric structures is required within a volume rendering pipeline, leveraging sparsity to minimize performance impact.

## Operating characteristics
*   **Time Complexity:** Dominated by the incremental filtering of the DOS method [S1].
*   **Memory Complexity:** Requires storage for G-Buffer, double-buffered volumetric occlusion buffer, and partial occlusion buffer [S1].
*   **Performance:** On an NVIDIA GeForce GTX 580, the method is ~25% slower than volumetric occlusion shading alone, ~86% slower than emission/absorption, and ~71% slower than combined Phong shading [S1].
*   **Strengths:** Captures mutual occlusion (volume-to-geometry and geometry-to-volume) which naive methods miss. Independent of volumetric gradient, avoiding artifacts in homogeneous/noisy regions [S1].
*   **Limitations:** The method is designed for tube-like geometry [S1].
*   **When to Use:** Interactive visualization of mixed volumetric and streamline/tractography data where depth perception is critical [S1].

## Background
The method extends the Directional Occlusion Shading (DOS) model [S1]. It builds on incremental filtering techniques used for volumetric scattering [S1]. It addresses limitations in screen-space ambient occlusion methods that approximate low-frequency occlusion with spheres or use summed area tables for global occlusion [S1].

## Sources
[S1] Ambient Occlusion Effects for Combined Volumes and Tubular Geometry, https://doi.org/10.1109/tvcg.2012.306, fetched 2026-11-08
