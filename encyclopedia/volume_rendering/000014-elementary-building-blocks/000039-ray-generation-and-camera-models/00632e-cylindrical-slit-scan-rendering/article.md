# Cylindrical Slit-Scan Rendering

Also called: Cylindrical Panorama Rendering, Slit-Scan Rendering

## Overview
Cylindrical Slit-Scan Rendering generates a cylindrical environment map by performing a series of narrow vertical rendering passes, each capturing a single column of the final panorama [S1]. This method eliminates horizontal perspective distortion, since the optical axis of the camera is always perpendicular to the projection plane [S1]. It maintains a consistent horizontal horizon by fixing the up-vector to $[0, 1, 0]$ for every pass [S1].

## How it works
**Inputs and Outputs**
- **Input**: A 3D scene, target width $w$, target height $h$, and vertical field of view ($FoV_Y$) [S1].
- **Output**: A cylindrical perspective map of dimensions $w \times h$ [S1].

**Data Structures**
- **Cylindrical Map**: A 2D image buffer of size $w \times h$ [S1].
- **Rendering Strip**: A temporary buffer of size $16 \times h$ used for intermediate rasterization [S1].

**Parameters**
- **Vertical Field of View ($FoV_Y$)**: $120^\circ$ [S1].
- **Strip Width**: 16 pixels [S1].
- **Up Vector**: $[0, 1, 0]$ [S1].

**Steps**
1. **Scene Alignment**: Align the scene's vertical axis to the up-vector $[0, 1, 0]$ [S1].
2. **Camera Positioning**: Position a virtual camera at the center of the scene [S1].
3. **Iterative Rendering**: For each column index $i$ from $0$ to $w-1$:
   a. Calculate the horizontal angle $\theta_i = \frac{2\pi \cdot i}{w} + \pi$ [S1].
   b. Set the camera view direction $\mathbf{d} = [\sin(\theta_i), 0, \cos(\theta_i)]$ [S1].
   c. Set the camera up vector to $[0, 1, 0]$ to maintain a consistent horizontal horizon [S1].
   d. Render a narrow vertical strip of 16 pixels width for the current angle [S1].
   e. Extract the central column of pixels from the rendered strip [S1].
4. **Assembly**: Concatenate the extracted columns in order of $i$ to form the final $w \times h$ Cylindrical Perspective Map [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cylindrical_slit_scan_render(scene, w, h, fov_y_degrees=120):
    """Generates a cylindrical panorama using slit-scan rendering."""
    # Initialize output buffer
    cylindrical_map = [[0.0] * h for _ in range(w)]
    
    # Camera setup
    camera_origin = [0.0, 0.0, 0.0]
    up_vector = [0.0, 1.0, 0.0]
    fov_y_rad = math.radians(fov_y_degrees)
    strip_width = 16

    # Render each column
    for i in range(w):
        # Calculate horizontal angle
        theta_i = 2.0 * math.pi * i / w + math.pi
        
        # Calculate view direction
        view_direction = [math.sin(theta_i), 0.0, math.cos(theta_i)]
        
        # Render a narrow vertical strip of 16 pixels width centered on column i
        # [G] Actual rasterization logic is handled by the renderer's API
        strip_buffer = render_scene(scene, camera_origin, view_direction, up_vector, fov_y_rad, strip_width, h)
        
        # Extract the central column of pixels from the rendered strip
        center_col_index = strip_width // 2
        central_column = [strip_buffer[y][center_col_index] for y in range(h)]
        
        # Place the column in the final map
        for y in range(h):
            cylindrical_map[i][y] = central_column[y]
            
    return cylindrical_map

def render_scene(scene, origin, direction, up, fov_y, strip_width, height):
    """Renders a narrow vertical strip to a buffer.
    In practice, this invokes the rasterizer with the specified camera parameters."""
    # Returns a 2D buffer of shape (strip_width, height)
    return [[0.0] * height for _ in range(strip_width)]
```

**Edge Cases and Pitfalls**
- **Polar Regions**: The fixed $120^\circ$ vertical field of view leaves the zenith and nadir uncovered, resulting in empty polar regions in the cylindrical map [S1].
- **Horizontal Boundaries**: The method naturally wraps around due to the periodic sine/cosine functions, but the scene must be centered at the camera origin to avoid misalignment [S1].

## Subtopics

### Equirectangular Projection and Inpainting
This variant extends the cylindrical map to a full spherical equirectangular projection [S1]. For each pixel $(x', y')$ in the target equirectangular image, the source vertical coordinate $v_{source}$ in the cylindrical map is calculated as $v_{source} = \tan(\phi) / \tan(FoV_Y / 2)$, where $\phi$ is the vertical angle corresponding to $y'$ and $FoV_Y$ is $120^\circ$ [S1]. The polar regions, which are empty due to the limited vertical FoV, are filled using generative inpainting (e.g., Stable Diffusion via the Krita Generative AI plugin) with the prompt "realistic sky" [S1]. To avoid seams at the horizontal boundaries, an offset is applied and a second inpainting pass is performed [S1]. Additionally, regions containing extra elongated Gaussians in the foreground (which cover the bottom part of the map) are painted black to be filled by the inpainting process [S1]. The result is a seamless panoramic image suitable for spherical visualization [S1].

## Operating characteristics
- **Time Complexity**: Not given in the sources. The method requires $w$ sequential rendering passes, one for each column [S1].
- **Memory Complexity**: Not given in the sources. It requires $O(w \cdot h)$ for the final cylindrical map and $O(16 \cdot h)$ for the temporary strip buffer [S1].
- **Strengths**: Eliminates horizontal perspective distortion, since the optical axis of the camera is always perpendicular to the projection plane [S1]. Maintains a consistent horizontal horizon [S1].
- **Limitations**: Does not cover the full sphere, as polar regions are empty due to the $120^\circ$ vertical FoV limit [S1]. Requires multiple rendering passes, which increases computational cost compared to single-pass methods [S1].
- **When to Use**: When generating environment maps for outdoor Gaussian reconstruction or when horizontal perspective accuracy is required for centered scenes [S1].
- **When Not to Use**: When full spherical coverage is required without post-processing, or when computational efficiency is critical and horizontal distortion is acceptable [S1].

## Background
The method was introduced by D. Pintani et al. in the paper "EnvMap-GS: two-stage outdoor Gaussian reconstruction with background-to-environment map baking" [S1]. It was developed to facilitate the integration of cylindrical environment maps into existing renderers for outdoor Gaussian reconstruction tasks, where background elements like sky and distant buildings need to be accurately represented [S1]. The approach leverages cylindrical projections to eliminate horizontal perspective distortion, making them suitable for visualization and reconstruction pipelines [S1].

## Sources
[S1] EnvMap-GS: two-stage outdoor Gaussian reconstruction with background-to-environment map baking, https://doi.org/10.1007/s00371-026-04593-w, fetched 2026-10-29
