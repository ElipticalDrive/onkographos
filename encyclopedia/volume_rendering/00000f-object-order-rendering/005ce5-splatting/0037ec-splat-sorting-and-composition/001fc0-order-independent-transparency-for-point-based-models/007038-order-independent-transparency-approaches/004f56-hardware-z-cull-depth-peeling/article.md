# Hardware-Z Cull Depth Peeling

Also called: Modified depth peeling with z-buffer culling, OIT approach with hardware depth test

## Overview
Hardware-Z Cull Depth Peeling is an Order-Independent Transparency (OIT) technique designed to render semi-transparent layers on animated volumetric surfaces [S1]. It solves the problem of expensive shader-based culling and high wave divergence found in standard depth peeling by utilizing the hardware z-buffer for fragment culling, thereby reducing unnecessary fragment shader invocations [S1]. Unlike standard depth peeling, which re-renders all geometry and performs conditional discards in the shader, this method separates depth finding from shading and uses full-screen passes to update the depth buffer, ensuring that lighting computations are performed only for visible pixels [S1].

## How it works
The method renders transparent layers sequentially, one per pass, until the final layer is reached or a user-defined maximum number of layers is exceeded [S1]. Each pass consists of four distinct steps [S1]. The algorithm assumes an encoded surface texture where semi-transparent parts are represented, requiring intersection checks to determine valid fragments [S1].

### Inputs and Outputs
*   **Inputs:** Previous layer's depth buffer (read-only), current layer geometry, encoded surface texture, and parameters `max_layers` and `opacity_threshold` [S1].
*   **Outputs:** Updated frame buffer with the new layer composited via hardware alpha-blending, and updated hardware z-buffer containing the nearest depth and culling flags [S1].

### Data Structures
*   **Z-Buffer:** Hardware depth buffer storing depth values $z$. A special value $z_{max}$ (far culling plane) marks fragments and all subsequent layers behind them as invisible [S1].
*   **Layer Depth Texture:** Render target storing the nearest depth found for the current layer during Step 1 [S1].
*   **Accumulated Opacity:** Per-pixel value tracking total opacity to trigger early culling [S1].

### Parameters
*   `max_layers`: Maximum number of transparency layers to render in the pass loop [S1]. Typical value: 4 [S1].
*   `opacity_threshold`: Accumulated opacity threshold above which subsequent layers are treated as invisible [S1]. Typical value: 0.95 [S1].

### Steps
1.  **Layer Depth Finding:** Set the z-buffer to read-only mode, initialized with the depth of the previous layer [S1]. Render the current layer's geometry [S1]. For each fragment, search for intersection with the encoded surface; if no intersection exists, discard the fragment [S1]. Write the nearest depth of the intersection to the output color using a `min` blending function [S1].
2.  **Depth Conversion #1:** Perform a full-screen pass using the output color from Step 1 as input [S1]. Convert the found depth into the hardware z-buffer; due to hardware restrictions, this requires a fragment shader to write the depth value rather than a direct texture copy [S1]. Compare the new layer's depth $z_{new}$ with the previous scene's depth $z_{prev}$ stored in the z-buffer [S1]. If $z_{new} > z_{prev}$, the fragment is culled and $z_{max}$ is written into the z-buffer, indicating all layers behind this point are invisible [S1].
3.  **Layer Shading:** Render the current layer's geometry again for shading [S1]. Set the z-function to `equal` to ensure lighting computations are performed only for visible pixels without overdraw [S1]. Use hardware alpha-blending to blend the shaded color of the new layer with the previously rendered layers in the frame buffer [S1].
4.  **Depth Conversion #2:** Perform another full-screen pass similar to Step 2 [S1]. Check the accumulated opaqueness of the current pixel [S1]. If the accumulated opacity $A_{acc} > opacity\_threshold$, write $z_{max}$ into the z-buffer to cull all subsequent layers as invisible for this pixel [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global parameters
MAX_LAYERS = 4
OPACITY_THRESHOLD = 0.95
Z_MAX = 1.0  # Far culling plane value
BACKGROUND_DEPTH = 0.0

# Initialization
screen_width = 1920
screen_height = 1080
num_pixels = screen_width * screen_height
z_buffer = [BACKGROUND_DEPTH] * num_pixels
frame_buffer = [(0.0, 0.0, 0.0, 0.0)] * num_pixels
accumulated_opacity = [0.0] * num_pixels
layer_depth_texture = [0.0] * num_pixels

def intersect_encoded_surface(pixel_idx):
    """Standard operation: trace ray against encoded surface texture."""
    return True  # [G]

def get_intersection_depth(pixel_idx):
    """Standard operation: return ray-hit depth from intersection test."""
    return 0.5  # [G]

def shade_pixel(geometry_idx, pixel_idx):
    """Standard operation: compute lighting for the fragment."""
    return ((0.8, 0.8, 0.8), 0.5)  # [G]

def blend_colors(existing, new_color, new_alpha):
    """Standard operation: hardware alpha blending."""
    return (
        existing[0] * (1.0 - new_alpha) + new_color[0] * new_alpha,
        existing[1] * (1.0 - new_alpha) + new_color[1] * new_alpha,
        existing[2] * (1.0 - new_alpha) + new_color[2] * new_alpha,
        existing[3] + new_alpha * (1.0 - existing[3])
    )

for layer_index in range(MAX_LAYERS):
    # Step 1: Layer Depth Finding
    for i in range(num_pixels):
        if intersect_encoded_surface(i):
            layer_depth_texture[i] = min(z_buffer[i], get_intersection_depth(i))
        else:
            layer_depth_texture[i] = z_buffer[i]

    # Step 2: Depth Conversion #1
    for i in range(num_pixels):
        z_new = layer_depth_texture[i]
        z_prev = z_buffer[i]
        if z_new > z_prev:
            z_buffer[i] = Z_MAX
        else:
            z_buffer[i] = z_new

    # Step 3: Layer Shading
    for i in range(num_pixels):
        if z_buffer[i] == Z_MAX:
            continue
        color, alpha = shade_pixel(layer_index, i)
        frame_buffer[i] = blend_colors(frame_buffer[i], color, alpha)
        accumulated_opacity[i] += alpha

    # Step 4: Depth Conversion #2
    for i in range(num_pixels):
        if accumulated_opacity[i] > OPACITY_THRESHOLD:
            z_buffer[i] = Z_MAX

    if all(a >= 1.0 for a in accumulated_opacity):
        break
```

### Edge Cases and Pitfalls
*   **Wave Divergence:** Standard depth peeling suffers from high wave divergence because lighting and depth finding are combined, leading to shader discards [S1]. This method avoids this by separating depth finding (Step 1) from shading (Step 3) [S1].
*   **Surface Intersection Check:** In Step 1, it is critical to search for intersection with the encoded surface [S1]. Without this, transparent parts would occupy each layer, requiring significantly more passes for a correct image [S1].
*   **Hardware Restrictions:** The z-buffer cannot be directly copied from a texture; a full-screen pass with fragment shader depth writing is required (Steps 2 and 4) [S1].

## Operating characteristics
*   **Time Complexity:** The method requires $L$ passes, where $L$ is the number of layers (up to `max_layers`) [S1]. Each pass consists of four steps: two geometry rendering steps and two full-screen depth conversion steps [S1]. Empirical results show that 3-4 passes are often sufficient, with minimal change after the second pass [S1].
*   **Memory Complexity:** Requires storage for the frame buffer, z-buffer, and intermediate depth textures [S1]. Each pass adds a constant cost for the full-screen depth resolving passes [S1].
*   **Performance:** Tested on an NVIDIA GeForce RTX 2080 GPU at resolutions 800x800 and 2560x1600 [S1]. The method outperforms basic shell mapping at larger texture sizes due to better cache utilization, while basic methods are faster at smaller sizes [S1].
*   **Strengths:** Reduces GPU work by culling invisible pixels using hardware z-buffer tests [S1]. Minimizes wave divergence [S1].
*   **Limitations:** Requires a user-defined maximum number of layers [S1]. Visual artifacts (darkening, color altering) may occur if the number of layers is insufficient to capture all semi-transparent parts, especially where surface normals are perpendicular to the view [S1].
*   **When to use:** Suitable for real-time rendering of animated volumetric structures where OIT is needed but linked-list or stochastic methods are inappropriate due to the need for stable, high-quality results from the first $K$ layers [S1].

## Background
The method was introduced in the paper "Real-time Rendering of Small-scale Volumetric Structure on Animated Surfaces" [S1]. It addresses the limitations of standard depth peeling, which performs culling within shaders using discard operations dependent on texture reads, making each pass expensive and requiring re-rendering of all geometry [S1]. The technique is particularly relevant for rendering semi-transparent parts on the edges of surfaces encoded in textures, where sorting tetrahedrons is too expensive [S1].

## Sources
[S1] Real-time Rendering of Small-scale Volumetric Structure on Animated Surfaces, https://doi.org/10.20948/graphicon-2021-3027-64-73, fetched 2026-10-26
