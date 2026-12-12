# Screen-Space Fluid Rendering Pipeline

Also called: Van der Laan et al. pipeline, vtkOpenGLFluidMapper pipeline

## Overview
The Screen-Space Fluid Rendering Pipeline is a real-time technique for visualizing particle-based fluid simulations (e.g., SPH) by converting discrete particle data into a continuous fluid volume appearance using depth and thickness buffers, thereby avoiding expensive ray tracing [S1, unofficial]. It distinguishes itself from ray-casting methods by operating entirely in screen space, allowing it to render millions of particles at interactive frame rates, though it sacrifices physical accuracy in refraction and reflection [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of particles $P_i$, typically provided as `vtkPolyData` [S1, unofficial]. Each particle $i$ carries position $\mathbf{p}_i$, radius $r_i$, and optional scalar color $\mathbf{c}_i$ [S1, unofficial].
*   **Output:** A final 2D image composed of depth, thickness, and color information [S1, unofficial].

**Data Structures:**
The pipeline utilizes several render targets (buffers):
1.  **Depth Buffer:** Stores the depth of the nearest particle surface [S1, unofficial].
2.  **Thickness Buffer:** Accumulates the integrated thickness of particles along the view ray [S1, unofficial].
3.  **Color Buffer (Optional):** Accumulates particle colors [S1, unofficial].
4.  **Filtered Depth/Normal Buffer:** Derived from the filtered depth buffer [S1, unofficial].
5.  **Filtered Thickness Buffer:** Derived from the filtered thickness buffer [S1, unofficial].

**Numbered Steps:**
1.  **Depth Pass:** Render all particles as spheres into the Depth Buffer [S1, unofficial]. Enable the depth test to ensure only the nearest surface of each particle is recorded [S1, unofficial]. This creates a "bumpy" surface representation of the fluid [S1, unofficial].
2.  **Thickness Pass:** Render all particles as spheres into the Thickness Buffer [S1, unofficial]. Disable the depth test and enable blending [S1, unofficial]. This accumulates the thickness of all particles along the view ray, regardless of occlusion [S1, unofficial].
3.  **Color Pass (Optional):** If particle colors are present, repeat the Thickness Pass logic into a Color Buffer to accumulate color intensity [S1, unofficial].
4.  **Filtering:** Apply filtering to the noisy raw buffers to produce smooth surfaces and volumes:
    *   **Thickness/Color Filtering:** Apply a separable Gaussian filter (1-D Gaussian filters in each dimension) to the Thickness and Color buffers [S1, unofficial].
    *   **Depth Filtering:** Apply a depth-aware filter to the Depth Buffer [S1, unofficial]. The goal is to smooth depth variations caused by grazing angles (discontinuity) while preserving edges between distinct surfaces close in texture coordinates but different in depth [S1, unofficial]. Two options are available:
        *   *Bilateral Gaussian Filter:* Simpler, lower computation, lower surface quality [S1, unofficial].
        *   *Narrow-Range Filter:* Default, higher quality, more complex [S1, unofficial].
5.  **Composition:** Combine the Filtered Depth (for normals), Filtered Thickness, and Color buffers to generate the final image [S1, unofficial].

**Formulas:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def screen_space_fluid_rendering(particles, resolution, view_proj_matrix):
    H, W = resolution
    # Initialize buffers
    depth_buffer = [[float('inf')] * W for _ in range(H)]
    thickness_buffer = [[0.0] * W for _ in range(H)]
    color_buffer = [[[0.0, 0.0, 0.0] for _ in range(W)] for _ in range(H)] if particles.has_color else None

    # Pass 1: Depth Buffer
    for p in particles:
        sx, sy, z = project_particle_to_screen(p.position, view_proj_matrix, resolution)
        if 0 <= sy < H and 0 <= sx < W:
            if z < depth_buffer[sy][sx]:  # Depth test enabled
                depth_buffer[sy][sx] = z

    # Pass 2: Thickness Buffer
    for p in particles:
        sx, sy, z = project_particle_to_screen(p.position, view_proj_matrix, resolution)
        if 0 <= sy < H and 0 <= sx < W:
            thickness_buffer[sy][sx] += p.radius  # Blending enabled, depth test disabled

    # Pass 3: Color Buffer (Optional)
    if color_buffer is not None:
        for p in particles:
            sx, sy, z = project_particle_to_screen(p.position, view_proj_matrix, resolution)
            if 0 <= sy < H and 0 <= sx < W:
                color_buffer[sy][sx][0] += p.color[0]
                color_buffer[sy][sx][1] += p.color[1]
                color_buffer[sy][sx][2] += p.color[2]

    # Filtering
    filtered_thickness = apply_separable_gaussian(thickness_buffer)
    filtered_color = apply_separable_gaussian(color_buffer) if color_buffer is not None else None
    filtered_depth = apply_narrow_range_filter(depth_buffer)  # Default filter

    # Composition
    final_image = [[[0.0, 0.0, 0.0] for _ in range(W)] for _ in range(H)]
    for y in range(H):
        for x in range(W):
            depth_val = filtered_depth[y][x]
            thickness_val = filtered_thickness[y][x]
            color_val = filtered_color[y][x] if filtered_color is not None else [0.5, 0.5, 0.5]
            normal = compute_normal_from_depth(filtered_depth, x, y)
            shade = compute_shading(normal, thickness_val)
            final_image[y][x] = [c * shade for c in color_val]
    return final_image

def project_particle_to_screen(position, view_proj_matrix, resolution):
    # Standard view-projection transformation [G]
    H, W = resolution
    pos = [position.x, position.y, position.z, 1.0]
    proj = [sum(view_proj_matrix[i][j] * pos[j] for j in range(4)) for i in range(4)]
    if proj[3] == 0: return 0, 0, 0
    sx = (proj[0] / proj[3] + 1) * 0.5 * W
    sy = (1 - proj[1] / proj[3]) * 0.5 * H
    z = proj[2] / proj[3]
    return sx, sy, z

def apply_separable_gaussian(buffer):
    # Apply 1D Gaussian horizontally, then vertically [S1, unofficial]
    h, w = len(buffer), len(buffer[0])
    temp = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            temp[y][x] = gaussian_1d(buffer[y], x)
    result = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            result[y][x] = gaussian_1d([row[x] for row in buffer], y)
    return result

def apply_narrow_range_filter(buffer):
    # Sources do not give the exact algorithm for the Narrow-Range Filter [S1, unofficial]
    # It preserves distinct surfaces while smoothing grazing-angle discontinuities [S1, unofficial]
    return buffer

def compute_normal_from_depth(depth_buf, x, y):
    # Approximate surface normal from depth gradients [G]
    dx = depth_buf[y][min(x+1, len(depth_buf[0])-1)] - depth_buf[y][max(x-1, 0)]
    dy = depth_buf[min(y+1, len(depth_buf)-1)][x] - depth_buf[max(y-1, 0)][x]
    return [dx, dy, 0.01]

def compute_shading(normal, thickness):
    return max(0.0, thickness)

def gaussian_1d(arr, idx):
    # Standard 1D Gaussian kernel evaluation [G]
    w = len(arr)
    if idx <= 0: return arr[0]
    if idx >= w-1: return arr[w-1]
    return 0.25 * arr[idx-1] + 0.5 * arr[idx] + 0.25 * arr[idx+1]
```

**Parameters:**
*   **Depth Filter Mode:** 'Bilateral Gaussian Filter' or 'Narrow-Range Filter' (default) [S1, unofficial].
*   **Thickness Filter:** Separable Gaussian (1-D in each dimension) [S1, unofficial].
*   **Particle Radius:** Determines the size of the sphere glyphs [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Grazing Angles:** Surfaces viewed at grazing angles may appear discontinuous or noisy due to lack of spatial information in the depth buffer [S1, unofficial].
*   **Occlusion:** The depth test in Pass 1 automatically discards fluid pixels occluded by static objects (e.g., a dragon) [S1, unofficial].
*   **Camera Motion:** Popping artifacts may occur during rapid camera movement [S1, unofficial].
*   **Refraction/Reflection:** These are non-physical, achieved by approximately sampling environment textures rather than ray tracing [S1, unofficial].

## Subtopics

### [Anisotropic Screen-Space Fluid Rendering](21463-anisotropic-screen-space-fluid-rendering.md)
Uses anisotropic transformations (elliptical sprites) to preserve sharp details and reduce over-smoothing compared to isotropic spheres.

## Operating characteristics
*   **Performance:** Renders more than 10 million particles in real-time [S1, unofficial].
*   **Hardware:** Benchmarked on Intel Core i7-8700K, 32GB RAM, NVIDIA 1080Ti GPU [S1, unofficial].
*   **Resolution:** 1920x1080 pixels [S1, unofficial].
*   **Timing:** Render time averages over 1000 frames with explicit GPU synchronization (`glFinish`) [S1, unofficial].
*   **Strengths:** High performance for large-scale simulations; real-time capability; simple implementation using standard rasterization [S1, unofficial].
*   **Limitations:** Non-physical refraction/reflection; artifacts at grazing angles; popping during camera motion; lack of spatial information in depth buffer [S1, unofficial].
*   **When to use:** Real-time visualization of large particle-based fluid simulations where performance is critical and physical accuracy of light transport is secondary [S1, unofficial].
*   **When not to use:** When physically accurate refraction, reflection, or high-quality surface continuity at grazing angles is required [S1, unofficial].

## Background
The pipeline is based on the screen-space fluid rendering method introduced by Van der Laan et al. [S1, unofficial]. It was implemented in the Visualization Toolkit (VTK) as the `vtkOpenGLFluidMapper` class to provide efficient real-time rendering of large-scale fluid simulations [S1, unofficial].

## Sources
[S1] Screen-Space Fluid Rendering in VTK - Kitware, https://www.kitware.com/screen-space-fluid-rendering-vtk/, fetched 2026-10-27 (unofficial)
