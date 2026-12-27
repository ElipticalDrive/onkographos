# Back-to-Front Splat Rendering

Also called: Back-to-Front Splat Blending, Basic Splatting, Composite-Only Splatting, Insertion Sort Splat Rendering, Sort-and-Blend Splat Rendering, Splat Composition, Splat Painter's Algorithm

## Overview
Back-to-Front Splat Rendering is an object-order volume rendering technique that reconstructs the image by virtually projecting voxels or points onto the image plane, where each element leaves a footprint representing its contribution [S1, unofficial][S4]. It solves the problem of efficiently rendering volumetric data by traversing elements in depth order, assigning them color and opacity, and compositing them into screen buffers [S2, unofficial]. It uses a different projection method than ray casting, compositing splats in back-to-front order to create the final image [S4]. It is distinguished from its siblings by its strict adherence to a single global depth sort followed by immediate alpha blending, without intermediate buffering or sheet-based optimizations [S2, unofficial][S5, book].

## How it works
**Inputs:** A set of volumetric elements (voxels or points) with 3D positions, opacity attributes, and color values; camera parameters (position, projection matrix); and transfer functions or lookup tables for color/opacity assignment [G].
**Outputs:** A final 2D image buffer containing the composited color and opacity for each pixel [G].

**Data Structures:**
1.  **Splat List:** An array of splats, where each splat contains:
    *   `mean`: 3D vector $(X, Y, Z)$ in global space.
    *   `opacity`: Scalar attribute $\alpha$.
    *   `color`: 3D vector $(c_r, c_g, c_b)$.
    *   `depth`: Scalar distance from camera to `mean`.
2.  **Image Buffer:** A 2D array of pixels. For correct implementation, this should be a floating-point format to avoid range clamping of intermediate results [S6]. If normalized buffers are used, they must store alpha-premultiplied color values $(c_i \alpha_i)$ [S6].

**Steps:**

1.  **Determine Traversal Order:**
    Calculate the depth for each splat as the distance between the camera position and the splat's mean vector in global space [S1, unofficial][S6]. Sort the splats in back-to-front order based on this depth value [S6]. Common sorting algorithms include radix sort for performance or insertion sort for small datasets [S3, unofficial][S6].
    *   *Note:* Correct sorting is crucial because alpha blending is order-dependent [S6].

2.  **Assign Color and Opacity:**
    For each splat, determine its base color and opacity using user-defined lookup tables or transfer functions, potentially modified by gradient information [S1, unofficial][S5, book].
    *   *Constraint:* Negative color values $c_i$ MUST be clamped to zero unless specified otherwise by extensions [S6].

3.  **Project and Compute Footprint:**
    Project each splat into image space [S1, unofficial]. The contribution of a splat to a pixel is determined by a reconstruction kernel (e.g., a round Gaussian for orthographic projection) [S1, unofficial].
    *   The kernel size is adjusted according to the relative sizes of the volume and image plane to ensure the volume fills the image [S1, unofficial].
    *   The center of the kernel is placed at the center of the voxel's projection in image space [S1, unofficial].
    *   The opacity $\alpha_i$ at a specific pixel location $x$ (pixel center) is calculated as:
        $$ \alpha_i = \alpha \cdot G(x) $$
        Where $\alpha$ is the splat's opacity attribute and $G(x)$ is the value of the projected 2D Gaussian's probability density function evaluated at $x$ [S6].

4.  **Composite (Splat and Blend):**
    Iterate through the sorted splats. For each splat, update the pixels within its footprint [S1, unofficial][S2, unofficial]. The final color $C$ for a pixel is computed by alpha blending the set of contributing splats $\mathscr{N}$ in sorted order (back-to-front):
    $$ C = \sum_{i \in \mathscr{N}} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    Where:
    *   $C$ is the final color of the pixel [S6].
    *   $\mathscr{N}$ is the set of splats contributing to the pixel [S6].
    *   $c_i$ is the color of the $i$-th splat [S6].
    *   $\alpha_i$ is the opacity of the $i$-th splat at the pixel location [S6].
    *   $\prod_{j=1}^{i-1} (1 - \alpha_j)$ is the accumulated transmittance from all previous (further) splats [S6].

    *Implementation Note:* In rasterizer implementations, transmittance is often handled by GPU blending hardware [S6]. If using normalized color buffers, pass $c_i \alpha_i$ to the blending unit with a source blend factor of one [S6].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def back_to_front_splat_rendering(splats, camera_pos, image_width, image_height, kernel_scale=1.0):
    """
    Renders the scene using back-to-front splat rendering.
    
    Args:
        splats: List of dicts with keys 'mean' (list of 3 floats), 'opacity' (float), 'color' (list of 3 floats).
        camera_pos: List of 3 floats representing camera position in global space.
        image_width: int
        image_height: int
        kernel_scale: float, adjusts footprint radius based on volume/image plane relative sizes [S1, unofficial].
        
    Returns:
        image: 2D list of shape (image_height, image_width) with final RGB tuples.
    """
    # Step 1: Calculate depth and sort back-to-front
    for splat in splats:
        dx = splat['mean'][0] - camera_pos[0]
        dy = splat['mean'][1] - camera_pos[1]
        dz = splat['mean'][2] - camera_pos[2]
        splat['depth'] = math.sqrt(dx*dx + dy*dy + dz*dz)
    
    # Sort descending by depth (back-to-front)
    splats.sort(key=lambda s: s['depth'], reverse=True)
    
    # Initialize image buffer with zeros
    image = [[(0.0, 0.0, 0.0) for _ in range(image_width)] for _ in range(image_height)]
    
    # Step 2 & 3 & 4: Project, compute footprint, and composite
    for splat in splats:
        # Project 3D mean to 2D screen coordinates using camera projection matrix [G]
        screen_x, screen_y = splat['mean'][0], splat['mean'][1]
        
        # Determine kernel footprint bounds based on volume/image plane relative sizes [S1, unofficial]
        sigma = kernel_scale
        radius = int(3 * sigma)
        
        x_min = max(0, int(screen_x - radius))
        x_max = min(image_width, int(screen_x + radius))
        y_min = max(0, int(screen_y - radius))
        y_max = min(image_height, int(screen_y + radius))
        
        # Clamp negative color values to zero [S6]
        base_color = tuple(max(c, 0.0) for c in splat['color'])
        alpha_attr = splat['opacity']
        
        # Iterate over pixels in footprint
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                dx_px = x - screen_x
                dy_px = y - screen_y
                dist_sq = dx_px*dx_px + dy_px*dy_px
                
                # G(x) is the 2D Gaussian PDF value [S6]
                g_val = math.exp(-0.5 * dist_sq / (sigma * sigma))
                
                # Calculate opacity at this pixel
                alpha_i = alpha_attr * g_val
                
                # Skip negligible contributions
                if alpha_i < 1e-6:
                    continue
                
                # Alpha blending (sequential update equivalent to the summation formula for back-to-front order)
                r, g, b = image[y][x]
                new_r = r * (1.0 - alpha_i) + base_color[0] * alpha_i
                new_g = g * (1.0 - alpha_i) + base_color[1] * alpha_i
                new_b = b * (1.0 - alpha_i) + base_color[2] * alpha_i
                image[y][x] = (new_r, new_g, new_b)
                
    return image
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** Renders significantly faster than ray casting [S4]. However, it is less accurate [S4].
*   **Strengths:** High performance, simple implementation, suitable for real-time applications.
*   **Limitations:** Less accurate than ray casting [S4]; prone to color bleeding and sparkling artifacts in animated viewing due to pre-integration of the basis kernel [S2, unofficial][S5, book]; requires correct depth sorting [S6].
*   **When to use:** Not given in the sources. [G]
*   **When not to use:** Not given in the sources. [G]

## Background
Back-to-Front Splat Rendering is an object-order technique that reconstructs the image by virtually "throwing" voxels onto the image plane [S1, unofficial]. It was proposed as one of the first composite-only splatting methods [S2, unofficial][S5, book]. The method works more quickly than ray casting but renders less accurately [S4]. It uses a different projection method than ray casting, compositing splats in back-to-front order to create the final image [S4]. The technique relies on the principle that correct alpha blending is order-dependent, necessitating a depth sort based on the distance between the camera and the splat's mean vector [S1, unofficial][S6].

## Sources
[S1] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S2] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S3] notlasandu/spirulae-splat, https://github.com/notlasandu/spirulae-splat, fetched 2026-10-27 (unofficial)
[S4] More on Volume Rendering, https://www.heavy.ai/technical-glossary/volume-rendering, fetched 2026-10-28
[S5] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S6] KHR_gaussian_splatting, https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_gaussian_splatting, fetched 2026-10-30
