# Sliced Ray Casting with On-Demand Volume Reconstruction

Also called: On-Demand Density Sampling, Sliced Ray Casting

## Overview
Sliced Ray Casting with On-Demand Volume Reconstruction is a direct volume rendering technique that reconstructs particle density in screen space at viewport resolution and specific sampling depths, combining splatting, texture slicing, and ray casting to avoid aliasing artifacts and large memory footprints without pre-computation [S1, unofficial]. It sets itself apart from standard object-space volume ray casting by performing density reconstruction in image space, which moves perspective correction from the rendering phase to the data reconstruction phase, and from pure particle visualization by preserving global structure through volumetric integration [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Particle dataset (positions $\mathbf{p}_j$, masses $m_j$), camera parameters (eye position $\mathbf{e}$, viewing direction), volume sampling distance $\Delta\lambda$, minimal distance $\lambda_{min}$, maximum ray length $\lambda_{max}$, and number of iterations $\#s$ [S1, unofficial].
*   **Outputs:** Final composited image color and opacity.

**Data Structures:**
*   **Particle List:** Array of particles, each containing position $\mathbf{p}_j$ (3D vector) and mass $m_j$ (scalar) [S1, unofficial].
*   **Density Volume Slices:** A set of 2D textures or buffers representing density fields at specific depths $\lambda_i$ [S1, unofficial]. The resolution of these slices is initially the projection data resolution ($N^2$) or viewport resolution, depending on the variant [S2, unofficial].
*   **Ray Parameters:** Ray direction $\mathbf{v}$, start position (front face of bounding box), and maximum length $\lambda_{max}$ (back face of bounding box) [S1, unofficial].

**Method Steps:**
1.  **Volume Subdivision:** Subdivide the viewing volume in the viewing direction into concentric spherical shells centered at the eye $\mathbf{e}$ [S1, unofficial].
2.  **Shell Placement:** Place the shells equally separated by the volume sampling distance $\Delta\lambda$ [S1, unofficial].
3.  **Initial Slice Positioning:** Position the first slice at $\lambda_{min}$, the minimal distance between the eye $\mathbf{e}$ and the particle bounding box, to skip empty space in front of the camera [S1, unofficial].
4.  **Ray Setup:** Calculate ray direction $\mathbf{v}$, maximum ray length $\lambda_{max}$ based on the back-side of the particle bounding box, and start position at the front face of the bounding box [S1, unofficial].
5.  **Iterative Ray Casting Loop:** Execute an iterative loop for $\#s$ times [S1, unofficial]. Each iteration performs the following three inner steps:
    *   **Sampling Position Update:** Advance the sampling depth $\lambda$ by $\Delta\lambda$ [S1, unofficial].
    *   **Density Reconstruction:** Reconstruct the density field from particles via perspectively correct splatting of particle density footprints at the current sampling depth (slice) [S1, unofficial].
    *   **Volume Ray-Casting:** Perform volume ray casting on the reconstructed slice, including classification, shading, and compositing [S1, unofficial].

**Density Reconstruction Formula:**
The density $\bar{\rho}(\mathbf{p})$ at a point $\mathbf{p}$ is reconstructed using a radial symmetric kernel function $W \in C^2[0, h]$ with support radius $h$, particle positions $\mathbf{p}_j$, and particle masses $m_j$ [S1, unofficial]. The result is normalized so that the average density evaluates to 1 for easier iso-value evaluation:
$$
\bar{\rho}(\mathbf{p}) = \frac{\sum_j m_j W(\|\mathbf{p} - \mathbf{p}_j\|)}{\sum_j m_j}
$$
where $W$ is typically a symmetric polynomial density kernel function (the smooth step function) with finite support radius $h$, though any function with finite support could be used [S1, unofficial].

**Perspective Correction:**
Since density volume evaluation occurs in image space, the splatting of kernel functions must be perspectively correct [S1, unofficial]. This is achieved using the method of perspectively correct glyph raycasting [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sliced_ray_casting(particles, eye, view_direction, delta_lambda, lambda_min, lambda_max, num_iterations, width, height, fov_scale=1.0):
    """
    Performs sliced ray casting with on-demand volume reconstruction.
    """
    v = normalize(view_direction)
    ray_start = eye + v * lambda_min
    image_buffer = [[(0.0, 0.0, 0.0), 0.0] for _ in range(width * height)]
    current_lambda = lambda_min

    for _ in range(num_iterations):
        slice_depth = current_lambda
        density_slice = reconstruct_density_slice(particles, eye, v, slice_depth, width, height, fov_scale)
        render_slice(image_buffer, density_slice, ray_start, v, slice_depth, delta_lambda, width, height)
        current_lambda += delta_lambda
        if current_lambda > lambda_max:
            break

    return image_buffer

def reconstruct_density_slice(particles, eye, view_dir, slice_depth, width, height, fov_scale):
    density_buffer = [[0.0] * width for _ in range(height)]
    slice_plane_origin = eye + view_dir * slice_depth
    for particle in particles:
        vec_to_p = particle.pos - eye
        dist = dot(vec_to_p, view_dir)
        if abs(dist - slice_depth) < particle.support_radius:
            p_proj = particle.pos - dot(particle.pos - slice_plane_origin, view_dir) * view_dir
            screen_x, screen_y = project_to_screen(p_proj, eye, view_dir, width, height, fov_scale)
            if 0 <= screen_x < width and 0 <= screen_y < height:
                # Convert world-space support radius to screen-space pixels using perspective division [G]
                screen_radius = (particle.support_radius / dist) * fov_scale * width / 2.0
                splat_kernel(density_buffer, screen_x, screen_y, particle.mass, screen_radius, width, height)
    return normalize_density(density_buffer, width, height)

def project_to_screen(point, eye, view_dir, width, height, fov_scale):
    # Robust up vector calculation [G]
    if abs(dot(view_dir, vec3(0, 1, 0))) > 0.999:
        up = vec3(1, 0, 0)
    else:
        up = vec3(0, 1, 0)
    up = normalize(up - dot(up, view_dir) * view_dir)
    right = normalize(cross(view_dir, up))
    offset = point - eye
    # Perspective projection division [G]
    x = dot(offset, right) * fov_scale / dot(offset, view_dir) * width / 2.0 + width / 2.0
    y = dot(offset, up) * fov_scale / dot(offset, view_dir) * height / 2.0 + height / 2.0
    return int(x), int(y)

def splat_kernel(buffer, center_x, center_y, mass, support_radius, width, height):
    radius_pixels = int(support_radius)
    for y in range(max(0, int(center_y - radius_pixels)), min(height, int(center_y + radius_pixels))):
        for x in range(max(0, int(center_x - radius_pixels)), min(width, int(center_x + radius_pixels))):
            dist = sqrt((x - center_x)**2 + (y - center_y)**2)
            if dist < support_radius:
                w = smooth_step(dist / support_radius)
                buffer[y][x] += mass * w

def smooth_step(t):
    if t < 0: return 1.0
    if t > 1: return 0.0
    return 6 * t**5 - 15 * t**4 + 10 * t**3

def normalize_density(buffer, width, height):
    total_density = sum(sum(row) for row in buffer)
    count = width * height
    if count > 0:
        scale = total_density / count
        for y in range(height):
            for x in range(width):
                buffer[y][x] /= scale
    return buffer

def render_slice(image_buffer, density_slice, ray_start, ray_dir, slice_depth, delta_lambda, width, height):
    for y in range(height):
        for x in range(width):
            density = density_slice[y][x]
            # Simplified transfer function mapping density to opacity [G]
            alpha_sample = min(1.0, density * 2.0)
            color_sample = vec3(1.0, 0.0, 0.0) if alpha_sample > 0 else vec3(0.0, 0.0, 0.0)
            # Beer-Lambert opacity correction for step size [G]
            alpha_sample = 1.0 - exp(-alpha_sample * delta_lambda)
            idx = y * width + x
            acc_color, acc_alpha = image_buffer[idx]
            # Front-to-back compositing [G]
            new_color = acc_color + (1.0 - acc_alpha) * color_sample * alpha_sample
            new_alpha = acc_alpha + (1.0 - acc_alpha) * alpha_sample
            image_buffer[idx] = (new_color, new_alpha)
```

**Parameters:**
*   $\Delta\lambda$: Volume sampling distance that equally separates the concentric spherical shells [S1, unofficial].
*   $\lambda_{min}$: Minimal distance between the eye $\mathbf{e}$ and the bounding box of the particles; determines the first slice position [S1, unofficial].
*   $\lambda_{max}$: Maximum ray length, calculated based on the back-side of the particles bounding box [S1, unofficial].
*   $\#s$: Number of iterations for the inner loop that performs sampling position update, density reconstruction, and volume ray-casting [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Aliasing:** Standard volume rendering may suffer from aliasing. This method avoids aliasing artifacts by evaluating density in image space at viewport resolution [S1, unofficial].
*   **Memory Footprint:** Large memory footprints are avoided because volume data is only partially created on-demand [S1, unofficial].
*   **Performance Overhead:** Hardware occlusion queries are used to implement a novel termination method for ray casting [S1, unofficial]. Inter-frame coherency is exploited to compensate for the additional overhead and latencies introduced by these queries [S1, unofficial].
*   **Perspective Correction:** Handling perspective correction is moved from volume rendering to data reconstruction, performing density reconstruction in screen space at viewport resolution [S1, unofficial].

## Subtopics

### Viewport vs. Volume Resolution Optimization
A strategy to reconstruct density volume slices at the resolution of the projection data ($N^2 \rightarrow N^3$) and then upsample to viewport resolution, leveraging the Fourier Projection Slice Theorem [S2, unofficial]. It reconstructs density volume slices at the resolution of the projection data, upsamples the reconstructed slices to the viewport resolution using a decent interpolation filter, and performs classification and shading on the high-resolution grid [S2, unofficial]. This approach yields faster rendering speed because in-slice density upsampling is less expensive than density reconstruction on a finer grid [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The method involves an iterative loop for $\#s$ iterations [S1, unofficial]. Each iteration requires splatting particles to reconstruct density and then ray casting [S1, unofficial]. The upsampling variant [S2, unofficial] is faster than full fine-grid reconstruction.
*   **Memory Complexity:** Memory requirements are reduced because volume data is only partially created on-demand [S1, unofficial]. The density slices are reconstructed at viewport resolution or projection data resolution, avoiding the need for a full 3D volume texture [S1, unofficial].
*   **Measured Performance:** The method reaches comparative rendering performance to object-space volume ray casting while offering superior image quality due to image-space evaluation [S1, unofficial].
*   **Strengths:** Superior image quality, reduced memory requirements, no pre-computation required (suitable for time-dependent data sets), and avoidance of aliasing artifacts [S1, unofficial].
*   **Limitations:** Requires GPU implementation for efficient perspectively correct splatting and occlusion queries [S1, unofficial].
*   **When to Use:** Systems biology (cell signaling propagation), biochemistry (protein surface visualization), and molecular dynamics (laser ablation processes) [S1, unofficial].

## Background
The method was proposed by Falk, Grottel, and Ertl [S1, unofficial]. It combines ideas of texture slicing, ray casting, and splatting [S1, unofficial]. The reconstruction of the density field from particles is performed in screen space at viewport resolution and at the sampling depths used by the volume ray casting [S1, unofficial]. A novel method for termination of the ray casting based on inter-frame occlusion queries is employed to optimize the overall performance of the system [S1, unofficial]. The effectiveness of the approach is shown with examples from different fields of application, including propagation of the signaling front inside a cell in the context of systems biology, displaying relevant protein surfaces for biochemistry, as well as continuous material representations for data sets from molecular dynamics simulations of laser ablation processes [S1, unofficial].

## Sources
[S1] Interactive Image-Space Volume Visualization for Dynamic Particle Simulations, https://openalex.org/W2284871597, fetched 2026-10-30 (unofficial)
[S2] GPU-Accelerated D2VR, https://doi.org/10.2312/vg/vg06/023-030, fetched 2026-10-26 (unofficial)
