# Multi-view Lenticular Volume Rendering

Also called: Dynamic Resolution Multiview Volume Rendering, GPU-accelerated volume rendering to 3D lenticular displays

## Overview
Multi-view Lenticular Volume Rendering is a two-pass, GPU-accelerated method for generating multiview autostereoscopic images of volumetric datasets for display on lenticular screens [S1][S2, unofficial]. It solves the high computational cost of multiview rendering by decoupling the resolution of individual volume-rendered views from the native LCD grid resolution, allowing dynamic adjustment to maintain interactive frame rates [S1]. Unlike previous GPU-based approaches that rendered directly at native LCD resolution, this method buffers individual views in an intermediate texture and composites them in a second pass, leveraging the static nature of subpixel view assignment [S1][S2, unofficial].

## How it works
The method consists of two main passes: rendering individual views to an intermediate texture, and compositing these views into the final output signal for the lenticular display [S1][S2, unofficial].

### Inputs and Outputs
*   **Input:** Volumetric dataset (scalar field), lenticular display parameters (number of views $\tilde{N}$, focal distance $f$, distance between view cameras $d$), and camera orientation [S1][S2, unofficial].
*   **Output:** A single bitmap image mapped to the LCD grid, where each subpixel (R, G, B) displays a different view to create the autostereoscopic effect [S1][S2, unofficial].

### Data Structures
1.  **Volumetric Bricks:** The input dataset is divided into "bricks" to fit within the graphics card's texture memory and suit its memory architecture [S1][S2, unofficial].
2.  **Texture0 (Static View Map):** A texture map storing the pre-calculated view number for each subpixel (R, G, B components) of the output image. This is static because the view assignment per subpixel does not change over time [S1][S2, unofficial].
3.  **Texture1 (Intermediate Views):** A single wide rectangular texture storing the rendered individual views [S1][S2, unofficial].
    *   **Layout:** Views are placed next to each other. Sources disagree on orientation: [S1] specifies horizontal placement, while [S2, unofficial] specifies vertical placement [S1][S2, unofficial].
    *   **Resolution:** The resolution of individual views is adjustable. Optimal resolution is determined by analyzing the lattice of the output signal in the Fourier domain [S1].

### Numbered Steps
1.  **Precomputation:** Calculate the view number for each subpixel (R, G, B) based on the lenticular lens geometry and store this mapping in `Texture0` [S1][S2, unofficial].
2.  **Pass 1: Individual View Rendering:** For each view $n$ (where $n \in [-(\tilde{N}-1)/2, (\tilde{N}-1)/2]$):
    *   Define an **asymmetric frustum** perspective projection because viewing directions are not parallel to the screen normal except for the centered view [S1][S2, unofficial].
    *   Project world coordinates $(x, y, z)$ to viewport coordinates $v(x, y)$ using:
        $$v(x, y) = \left( \frac{(x - n \cdot d) \cdot f}{f - z} + n \cdot d, \frac{y \cdot f}{f - z} \right)$$
        where $f$ is focal distance, $d$ is distance between view cameras, and the origin is the center of the viewport [S1][S2, unofficial].
    *   Render the volume using **Direct Volume Rendering (DVR)**.
    *   DVR traverses rays in back-to-front order using the over operator for compositing:
        $$C_{n+1} = \alpha_n \cdot c_n + (1 - \alpha_n) \cdot C_n$$
        where $C_n$ is the intermediate value, $\alpha_n$ is opacity, and $c_n$ is color at sample $n$ [S1][S2, unofficial].
    *   Use standard alpha blending (via DirectX or OpenGL) to blend textured slices containing volumetric data back-to-front, writing intermediate results $C_n$ to the frame buffer [S2, unofficial].
    *   Store the resulting image for view $n$ in `Texture1`.
    *   Determine the normalized texture coordinate $\vec{t}$ for a pixel $\vec{p}$ within view $n$ in `Texture1`:
        $$\vec{t} = \left( \frac{1}{2} + \frac{n}{\tilde{N}} + \frac{2p_x - 1}{2\tilde{N}}, p_y \right)$$
        where $\tilde{N}$ is total number of views, and $\vec{p}$ is normalized pixel coordinate within the view [S1].
3.  **Pass 2: Compositing:** For each pixel in the final output image:
    *   Sample `Texture0` to retrieve the view numbers for the Red, Green, and Blue components [S1][S2, unofficial].
    *   Sample `Texture1` at the corresponding locations for each view to retrieve the rendered color values [S1][S2, unofficial].
    *   Assemble the final pixel color from the sampled R, G, B values [S1][S2, unofficial].

### Parameters
*   $f$: Focal distance (same metric as $d$, e.g., millimeters) [S1][S2, unofficial].
*   $d$: Distance between view cameras (same metric as $f$) [S1][S2, unofficial].
*   $n$: View number, range $[-(\tilde{N}-1)/2, (\tilde{N}-1)/2]$ [S1].
*   $\tilde{N}$: Total number of views. Typical implementation uses 9 views, but the method is applicable to any number [S2, unofficial].
*   Resolution: Adjustable on-the-fly depending on available processing resources to maintain interactive refresh rates [S1].

### Edge Cases and Pitfalls
*   **Asymmetric Frustums:** Viewing directions are not parallel to the screen normal except for the centered view, requiring an asymmetric projection matrix [S1][S2, unofficial].
*   **Texture Memory Limits:** Large datasets exceeding available texture memory must be divided into bricks [S1][S2, unofficial].
*   **Resolution Trade-off:** Lowering view resolution increases frame rate but may reduce image quality. The optimal resolution is determined by Fourier domain analysis of the output signal lattice [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_lenticular_volume(dataset_bricks, num_views, focal_distance, camera_spacing, view_resolution, output_resolution, lens_pitch, subpixel_width):
    # Pass 1: Precompute view map
    texture0 = precompute_view_map(output_resolution.width, output_resolution.height, lens_pitch, subpixel_width)
    
    # Initialize Texture1 (single wide texture for all views)
    texture1_width = num_views * view_resolution.width
    texture1_height = view_resolution.height
    texture1 = create_empty_texture(texture1_width, texture1_height)
    
    # Render each view
    for n in range(-(num_views - 1) // 2, (num_views - 1) // 2 + 1):
        view_image = render_single_view(n, num_views, dataset_bricks, focal_distance, camera_spacing, view_resolution)
        # Place view_image into texture1 at correct offset
        offset_x = n * view_resolution.width
        for y in range(view_resolution.height):
            for x in range(view_resolution.width):
                texture1[y][offset_x + x] = view_image[y][x]
                
    # Pass 2: Composite
    final_image = composite_views(texture0, texture1, output_resolution, num_views, layout='horizontal')
    return final_image

def precompute_view_map(output_width, output_height, lens_pitch, subpixel_width):
    """
    Pre-calculate the view number for each subpixel (R, G, B) based on lenticular geometry.
    Returns a 3D array (H, W, 3) of view indices.
    """
    texture0 = [[[0, 0, 0] for _ in range(output_width)] for _ in range(output_height)]
    # View assignment is static and determined by lens geometry [S1][S2, unofficial]
    for y in range(output_height):
        for x in range(output_width):
            subpixel_idx = (x % lens_pitch) // subpixel_width
            view_idx = subpixel_idx % 3  # Mapping logic depends on exact lens layout [G]
            texture0[y][x] = [view_idx, view_idx, view_idx]
    return texture0

def render_single_view(view_index, num_views, dataset_bricks, focal_distance, camera_spacing, view_resolution):
    """
    Render a single view using Direct Volume Rendering with asymmetric frustum.
    Returns an image buffer (view_height, view_width, 3).
    """
    image = [[[0.0, 0.0, 0.0] for _ in range(view_resolution.width)] for _ in range(view_resolution.height)]
    # Asymmetric frustum projection matrix is established using the formula [S1][S2, unofficial]
    # v(x, y) = ((x - n*d)*f / (f-z) + n*d, y*f / (f-z))
    
    for py in range(view_resolution.height):
        for px in range(view_resolution.width):
            # Initialize intermediate color C_0
            C = [0.0, 0.0, 0.0]
            # Traverse rays back-to-front through visible bricks [S1][S2, unofficial]
            for brick in dataset_bricks:
                for sample in brick.samples_back_to_front(px, py):
                    alpha = sample.opacity
                    color = sample.color
                    # Over operator: C_{n+1} = alpha_n * c_n + (1 - alpha_n) * C_n [S1][S2, unofficial]
                    C[0] = alpha * color[0] + (1 - alpha) * C[0]
                    C[1] = alpha * color[1] + (1 - alpha) * C[1]
                    C[2] = alpha * color[2] + (1 - alpha) * C[2]
                    # Early ray termination optimization [G]
                    if C[0] > 0.99:
                        break
            image[py][px] = C
    return image

def composite_views(texture0, texture1, output_resolution, num_views, layout='horizontal'):
    """
    Composite the final image by sampling individual views from Texture1
    based on view indices in Texture0.
    """
    final_image = [[[0.0, 0.0, 0.0] for _ in range(output_resolution.width)] for _ in range(output_resolution.height)]
    
    for y in range(output_resolution.height):
        for x in range(output_resolution.width):
            view_r, view_g, view_b = texture0[y][x]
            
            # Calculate normalized texture coordinates in Texture1 for each view
            # Using formula (2) from [S1] for horizontal layout
            coord_r = texture_coordinate(view_r, x, y, num_views, layout)
            coord_g = texture_coordinate(view_g, x, y, num_views, layout)
            coord_b = texture_coordinate(view_b, x, y, num_views, layout)
            
            # Sample colors from Texture1
            color_r = texture1.sample(coord_r)
            color_g = texture1.sample(coord_g)
            color_b = texture1.sample(coord_b)
            
            final_image[y][x] = [color_r, color_g, color_b]
    return final_image

def texture_coordinate(view_index, pixel_x, pixel_y, num_views, layout):
    """
    Calculate normalized texture coordinate in Texture1 for a specific view.
    pixel_x and pixel_y must be normalized to [0, 1] within the view's resolution.
    """
    px = pixel_x / 1.0  # Normalization step [G]
    py = pixel_y / 1.0  # Normalization step [G]
    
    if layout == 'horizontal':
        tx = 0.5 + view_index / num_views + (2 * px - 1) / (2 * num_views)
        ty = py
    else:  # Vertical layout as per [S2, unofficial]
        tx = px
        ty = 0.5 + view_index / num_views + (2 * py - 1) / (2 * num_views)
    return (tx, ty)
```

## Subtopics

### [Lenticular Sheet](22655-lenticular-sheet.md)
A lenticular sheet is a refractive optical component consisting of a linear array of thick plano-convex cylindrical lenses, known as lenticules, used in multiview autostereoscopic displays to direct light from a 2D screen into distinct viewing zones. It generates multi-view stereoscopic images without glasses as a transparent, high-efficiency alternative to parallax barriers, though it trades off per-view resolution (1/N for N views) and requires strict alignment.

## Operating characteristics
*   **Time Complexity:** The method requires rendering $N$ views, where $N$ is the number of views. Each view requires a full volume rendering pass. The compositing pass is linear with respect to the output resolution [S1][S2, unofficial].
*   **Memory Complexity:** Requires texture memory for the volumetric dataset (divided into bricks if necessary) and two additional textures (`Texture0` and `Texture1`). `Texture1` size scales with $N \times$ view resolution [S1][S2, unofficial].
*   **Measured Performance:** Up to 15 frames per second for a $256^3$ voxel dataset on a nine-view lenticular display [S2, unofficial].
*   **Strengths:** Decouples render resolution from native LCD resolution, allowing dynamic adjustment for interactive frame rates [S1]. Leverages GPU parallelism for both rendering and compositing [S1][S2, unofficial]. Precomputing view assignment reduces compositing overhead [S1].
*   **Limitations:** Requires asymmetric frustum projections, which are more complex than standard perspective projections [S1][S2, unofficial]. Per-view resolution is reduced by a factor of $1/N$ in the horizontal direction (for horizontal layout) or vertical (for vertical layout), potentially impacting image quality [S2, unofficial]. Strict alignment between the LCD and lenticular sheet is required [S1].
*   **When to Use:** Interactive visualization of large volumetric datasets (e.g., medical imaging) on autostereoscopic lenticular displays where real-time manipulation is required [S1][S2, unofficial].
*   **When Not to Use:** When high per-view resolution is critical and frame rate is less important, or when the display does not use a lenticular sheet (e.g., parallax barrier displays) [S1][S2, unofficial].

## Background
The method was proposed by Daniel Ruijters from Philips Medical Systems in 2008/2009 [S1][S2, unofficial]. It was developed to address the computational demands of rendering multiview stereoscopic images of large volume-rendered medical data sets for intraoperative use on lenticular displays [S1]. The approach builds on previous GPU-based volume rendering techniques but introduces the decoupling of render resolution from LCD resolution to achieve interactivity [S1]. It is used in clinical interventions to reduce X-ray radiation by allowing physicians to visualize 3D data from optimal angles without additional radiation [S1].

## Sources
[S1] Dynamic Resolution in GPU-Accelerated Volume Rendering to Autostereoscopic Multiview Lenticular Displays, https://doi.org/10.1155/2009/843753, fetched 2026-10-26
[S2] GPU-accelerated volume rendering to 3D lenticular displays, https://lirias.kuleuven.be/bitstream/123456789/235668/1/GPU_Volume_Rendering_to_Lenticular_Display7.pdf, fetched 2026-10-27 (unofficial)
