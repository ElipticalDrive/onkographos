# Wall Surface Projection & Texture Mapping

Also called: Axis-aligned Texture Projection, Planar Mapping, renderBlockSurfaces

## Overview
Wall Surface Projection projects 3D block faces to 2D screen coordinates, handles X/Y clipping, calculates UV mapping with perspective-correct interpolation, applies per-face shading, and draws pixels [S1, unofficial]. It differs from general 2D texture mapping approaches by explicitly managing axis-aligned clipping and discrete texture indexing for block faces rather than relying on generic vertex shaders [S1, unofficial].

## How it works
**Inputs:** A 3D voxel block face with projected screen coordinates, a 2D texture map (RGB data), screen dimensions ($SCR\_WIDTH$, $SCR\_HEIGHT$), camera/player position, and UV scaling factors ($uvU$, $uvV$) [S1, unofficial].
**Outputs:** Screen pixels with color and depth information [S1, unofficial].

**Data Structures:**
*   `Texture`: Contains `width`, `height`, and `textureMap` (array of integers, 3 channels per pixel) [S1, unofficial].
*   `BlockFace`: Defined by projected screen coordinates for vertical edges ($x_{pos1}$, $x_{pos2}$, $bottomPos1$, $topPos1$, $distBottom$, $distTop$, $originalX1$) [S1, unofficial].

**Steps:**
1.  **Visibility Check:** Determine if a block face is visible by checking if adjacent blocks are inactive [S1, unofficial].
2.  **Clipping:** Clip the face's vertical edges against the near plane ($y < 1$) to ensure the face is in front of the camera and prevent division by zero [S1, unofficial].
3.  **Horizontal Projection:** Calculate the horizontal span $distX = \max(1, x_{pos2} - x_{pos1})$ [S1, unofficial]. Compute horizontal step $horizontalStep = \frac{texture.width \times uvU}{distX}$ [S1, unofficial]. Clamp $x_{pos1}$ and $x_{pos2}$ to $[0, SCR\_WIDTH]$ and adjust $horizontalStart$ accordingly [S1, unofficial].
4.  **Vertical Interpolation:** For each horizontal pixel $x$, calculate top and bottom screen Y coordinates $y_1 = bottomPos1 + distBottom \times \frac{x - originalX_1 + 0.5}{distX}$ and $y_2 = topPos1 + distTop \times \frac{x - originalX_1 + 0.5}{distX}$ [S1, unofficial]. Compute vertical step $verticalStep = \frac{texture.height \times uvV}{y_2 - y_1}$ [S1, unofficial]. Clamp $y_1$ and $y_2$ to $[0, SCR\_HEIGHT]$ and adjust $verticalStart$ accordingly [S1, unofficial].
5.  **Texture Sampling & Shading:** For each pixel $(x, y)$ within the clipped bounds, calculate texture index $p$ using modulo wrapping on width and height to handle texture tiling [S1, unofficial]. Apply shading: $color = \max(textureMap[p] - \frac{shade}{2}, 0)$ [S1, unofficial]. Draw the pixel with the calculated color and depth [S1, unofficial]. Increment $verticalStart$ and $horizontalStart$ for the next iteration [S1, unofficial].

**Pitfalls:**
*   **Division by Zero:** If $x_{pos2} - x_{pos1} = 0$, the horizontal step is undefined. This is handled by forcing $distX = 1$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_wall_surface(x_pos1, x_pos2, bottom_pos1, top_pos1, dist_bottom, dist_top, original_x1, texture, shade, screen_width, screen_height, uv_u, uv_v, distance_to_player):
    # Define local helpers to satisfy self-contained requirement
    class RgbColor:
        def __init__(self, r, g, b):
            self.r, self.g, self.b = r, g, b
    def draw_pixel(x, y, color, dist):
        pass  # Implementation depends on target graphics API

    # 1. Horizontal Projection
    dist_x = max(1, x_pos2 - x_pos1)
    horizontal_step = (texture.width * uv_u) / dist_x

    # Clamp x coordinates and adjust horizontal start
    x_start = max(0, min(screen_width, x_pos1))
    x_end = max(0, min(screen_width, x_pos2))
    horizontal_start = horizontal_step * (x_start - x_pos1)

    for x in range(int(x_start), int(x_end) + 1):
        # 2. Vertical Interpolation
        y1 = bottom_pos1 + dist_bottom * ((x - original_x1 + 0.5) / dist_x)
        y2 = top_pos1 + dist_top * ((x - original_x1 + 0.5) / dist_x)

        # Clamp y coordinates and adjust vertical start
        y_start = max(0, min(screen_height, y1))
        y_end = max(0, min(screen_height, y2))

        if y_start >= y_end:
            horizontal_start += horizontal_step
            continue

        vertical_step = (texture.height * uv_v) / (y2 - y1)
        vertical_start = vertical_step * (y_start - y1)

        # 3. Texture Sampling & Shading
        for y in range(int(y_start), int(y_end) + 1):
            # Calculate texture index with modulo wrapping (row-major, 3 channels) [G]
            tex_u = int(horizontal_start) % texture.width
            adjusted_v = texture.height - (int(vertical_start) % texture.height) - 1
            p = (adjusted_v * 3 * texture.width) + (tex_u * 3)

            # Apply shading
            r = max(texture.textureMap[p + 0] - shade / 2, 0)
            g = max(texture.textureMap[p + 1] - shade / 2, 0)
            b = max(texture.textureMap[p + 2] - shade / 2, 0)

            draw_pixel(x, y, RgbColor(r, g, b), distance_to_player)
            vertical_start += vertical_step

        horizontal_start += horizontal_step
```

## Subtopics

### Face Transform
A function that maps a whole face by returning an SVG matrix that maps the unit square $[0,1]^2$ onto the face's projected quad, allowing gradients or patterns defined in 0–1 space to follow the face [S2, unofficial]. It covers radial gradients, diagonal axes, and patterns which endpoint projection cannot handle [S2, unofficial]. The mapping uses the quad's corners 0, 1, and 3 as origin, +U, and +V respectively to perform an affine (parallelogram) fit [S2, unofficial]. To float content off the surface, pass a second argument representing a 3D lift vector (e.g., face normal times a distance) before projecting [S2, unofficial]. Under perspective projection, the affine fit is only a close approximation, not exact [S2, unofficial].

### Real-time Space-filling Models via Texture Mapping
A method to render high-quality CPK space-filling models (spheres) with low geometric complexity by mapping a pre-rendered sphere image onto a square polygon [S3]. Each atom is represented by a square polygon, and an image of a perfectly rendered sphere is mapped onto it [S3]. Areas of the square not covered by the sphere image are drawn fully transparent [S3]. A special feature allows correct, hidden line removal on a per-pixel basis to handle sphere intersections [S3]. This reduces geometric complexity to one squared polygon per atom, resulting in performance at least two orders of magnitude better than traditional tessellated spheres [S3]. An example renders 13,767 spheres of a hydrated phospholipid bilayer (DLPE) rotated in real time [S3].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of visible pixels on the projected faces [S1, unofficial].
*   **Memory Complexity:** Linear with respect to the number of visible faces and texture size [S1, unofficial].
*   **Strengths:** High performance for voxel-based rendering due to simple clipping and interpolation [S1, unofficial].
*   **Limitations:** Perspective-correct interpolation is approximated in some implementations; affine fits under perspective projection are not exact [S2, unofficial].
*   **When to use:** Real-time voxel rendering where axis-aligned faces dominate; molecular visualization requiring high-performance sphere rendering [S1, unofficial][S3].
*   **When not to use:** Non-axis-aligned surfaces requiring complex UV mapping; high-precision perspective-correct texturing where affine approximation is insufficient [S2, unofficial].

## Background
The method is implemented in the Voxel1993 engine for efficient wall surface projection of voxel chunks [S1, unofficial]. It has been adapted in SVG-based rendering (Heerich) for face transforms [S2, unofficial] and in molecular graphics for space-filling models (Texture mapping: A new tool for molecular graphics) [S3].

## Sources
[S1] VidFurlan/Voxel1993, https://github.com/VidFurlan/Voxel1993, fetched 2026-10-27 (unofficial)
[S2] meodai/heerich, https://github.com/meodai/heerich, fetched 2026-10-26 (unofficial)
[S3] Texture mapping: A new tool for molecular graphics, https://mikro.naprvyraz.sk/docs/Coding/2/TEXTMAP.TXT, fetched 2026-10-30
