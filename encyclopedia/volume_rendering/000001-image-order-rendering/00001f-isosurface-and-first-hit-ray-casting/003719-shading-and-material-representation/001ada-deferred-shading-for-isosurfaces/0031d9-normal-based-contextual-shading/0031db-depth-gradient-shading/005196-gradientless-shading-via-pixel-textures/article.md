# Gradientless Shading via Pixel Textures

Also called: Forward Difference Shading, Forward Difference Shading using Pixel Textures, Frame Buffer Arithmetic Shading, Gradientless Shading, Gradientless Shading for Iso-surfaces, Gradientless Shading via Pixel Textures and Frame Buffer Arithmetic

## Overview
Gradientless Shading via Pixel Textures is an image-based technique that approximates diffuse lighting for isosurfaces by computing forward differences of scalar material values directly in the frame buffer, avoiding the storage of explicit gradient textures [S1, unofficial][S2, unofficial]. Unlike [Depth-Gradient Shading](6618-depth-gradient-shading.md), which calculates surface normals from depth buffer differences, this method exploits OpenGL blending and pixel texturing to subtract material values at shifted positions from original positions, yielding the directional derivative toward the light source [S1, unofficial][S2, unofficial]. It trades visual accuracy for reduced memory usage, requiring only one-fourth the memory of gradient-based shading while incurring similar rendering times [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Scalar volume data, isosurface geometry (vertices with texture coordinates), light direction $\vec{L}$, step size $\Delta$, viewport dimensions [S1, unofficial][S2, unofficial].
*   **Output:** Final image with approximated diffuse shading [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Frame Buffer:** Stores interpolated texture coordinates (surface positions) during the initial pass, then scalar material values during the shading passes [S1, unofficial][S2, unofficial].
*   **Texture Lookup Table (LUT):** Maps texture samples to RGB values; temporarily set to $1.0$ to disable modulation, then reset to scalar values [S1, unofficial][S2, unofficial].
*   **Vertices:** Each vertex carries a texture coordinate $(u, v, w)$ and a color value [S1, unofficial][S2, unofficial].

**Parameters:**
*   $\Delta$: Step size for the forward difference approximation. The evidence states it cannot be easily varied per-point or adapted to local gradient changes in this approach [S1, unofficial][S2, unofficial].
*   $\vec{L}$: Light direction vector [S1, unofficial][S2, unofficial].

**Formula:**
The diffuse intensity is approximated by the forward difference: $I_d \approx \frac{\partial X}{\partial L} = X(\vec{p}_0) - X(\vec{p}_0 + \Delta \cdot \vec{L})$, where $X$ is the scalar material value, $\vec{p}_0$ is the surface point, $\vec{L}$ is the light direction, and $\Delta$ is the step size [S1, unofficial][S2, unofficial].

**Steps:**
1.  **Assign Texture Coordinates as Colors:** For each vertex of the isosurface, assign the computed 3D texture coordinates $(u, v, w)$ to the vertex's RGB color value. These coordinates are in the range $[0, 1]$ [S1, unofficial][S2, unofficial].
2.  **Disable Modulation:** Temporarily set all RGB entries in the RGB$\alpha$ lookup table to $1.0$. This prevents the interpolated color values (which represent texture space coordinates) from being modulated by texture samples during rasterization [S1, unofficial][S2, unofficial].
3.  **Render Surface Positions:** Render the isosurface. During rasterization, the color values are interpolated, effectively storing the texture space coordinates (positions of surface points on the slicing plane) in the frame buffer [S1, unofficial][S2, unofficial].
4.  **Reset LUT for Material Values:** Reset the RGB entries of the texture lookup table to map texture samples to the original scalar material values [S1, unofficial][S2, unofficial].
5.  **Read Pixel Data:** Read the pixel data from the frame buffer into main memory [S1, unofficial][S2, unofficial].
6.  **First Pass (Original):** Draw the pixel data back into the frame buffer with pixel texturing enabled. This pass renders the original surface points with their scalar material values [S1, unofficial][S2, unofficial].
7.  **Second Pass (Shifted):** Draw the pixel data again with pixel texturing enabled. Apply an OpenGL pixel bias (or texture coordinate offset) to shift the pixel values towards the light source direction $\vec{L}$ by the step size $\Delta$ [S1, unofficial][S2, unofficial].
8.  **Blend for Difference:** Change the OpenGL blending equation to subtract the second pass values from the first pass values already in the frame buffer. This computes the forward difference $X(\vec{p}_0) - X(\vec{p}_0 + \Delta \cdot \vec{L})$ [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gradientless_shading(vertices, light_direction, step_size, viewport_width, viewport_height, volume_data):
    # Step 1: Assign texture coordinates (u, v, w) to vertex RGB colors
    for v in vertices:
        v.color = v.texture_coords  # (u, v, w) in [0, 1]

    # Step 2: Temporarily set RGB lookup table entries to 1.0 to prevent modulation
    lookup_table_rgb = [1.0] * 256

    # Step 3: Render isosurface. Frame buffer stores interpolated texture coordinates (positions)
    frame_buffer = [0.0] * (viewport_width * viewport_height * 3)
    for v in vertices:
        # [G] Standard rasterization: interpolate vertex colors across covered pixels
        for pixel in v.covered_pixels:
            frame_buffer[pixel] = v.color

    # Step 4: Reset lookup table to map texture samples to original scalar material values
    lookup_table_rgb = [scalar_to_rgb(volume_data[u, v, w]) for w in range(256)]

    # Step 5: Read pixel data from frame buffer to main memory
    pixel_data = list(frame_buffer)

    # Step 6: Enable pixel texturing and draw original surface points
    for i in range(len(pixel_data)):
        frame_buffer[i] = pixel_data[i]  # [G] Standard draw: copy pixel data to frame buffer

    # Step 7: Draw shifted surface points using pixel bias
    bias = light_direction * step_size
    for i in range(len(pixel_data)):
        # [G] Standard pixel texturing: sample texture at shifted coordinates
        shifted_u = min(1.0, max(0.0, pixel_data[i].u + bias.x))
        shifted_v = min(1.0, max(0.0, pixel_data[i].v + bias.y))
        shifted_val = scalar_to_rgb(volume_data[shifted_u, shifted_v, pixel_data[i].w])
        frame_buffer[i] = shifted_val  # [G] Standard draw with bias

    # Step 8: Blend to compute forward difference
    for i in range(len(frame_buffer)):
        # [G] Standard blending: subtract second pass from first pass
        frame_buffer[i] = frame_buffer[i] - pixel_data[i]

    return frame_buffer
```

**Edge Cases and Pitfalls:**
*   **High Gradient Variation:** The method produces low contrast and incorrect results in regions where the gradient magnitude varies significantly across the surface [S1, unofficial][S2, unofficial].
*   **Fixed Step Size:** The step size $\Delta$ cannot be easily varied per-point or adapted to local gradient changes, which limits accuracy [S1, unofficial][S2, unofficial].
*   **Orthogonality Assumption:** The method assumes the surface is locally orthogonal to the surface normal and that the normal and light source direction are orthonormal vectors [S2, unofficial].

## Operating characteristics
*   **Memory Complexity:** Uses one-fourth the memory of gradient shading techniques because it does not store gradient textures [S1, unofficial][S2, unofficial].
*   **Time Complexity:** Rendering time differs insignificantly from gradient shading. The overhead depends on the viewport size, not the data resolution [S1, unofficial][S2, unofficial].
*   **Performance:** Requires reading and writing pixel data twice with pixel texturing enabled, whereas gradient shading copies the frame buffer once [S1, unofficial][S2, unofficial].
*   **Strengths:** Reduced memory footprint; suitable for hardware with limited texture memory [S1, unofficial][S2, unofficial].
*   **Limitations:** Lower visual quality in areas of high gradient variation; inability to adapt step size locally; reliance on specific OpenGL features (pixel texturing, blending) [S1, unofficial][S2, unofficial].
*   **When to Use:** When memory is constrained and approximate diffuse shading is acceptable [S1, unofficial][S2, unofficial].
*   **When Not to Use:** When high visual fidelity is required, especially in regions with complex material variations [S1, unofficial][S2, unofficial].

## Background
Gradientless Shading via Pixel Textures was introduced as an alternative to gradient shading for isosurface rendering in volume visualization [S1, unofficial][S2, unofficial]. It leverages OpenGL's pixel texturing and frame buffer arithmetic capabilities to compute lighting without explicit normal calculation [S1, unofficial][S2, unofficial]. The technique is described in tutorials and papers on volume visualization and rendering techniques as an image-space shading method for isosurfaces [S1, unofficial][S2, unofficial].

## Sources
[S1] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
