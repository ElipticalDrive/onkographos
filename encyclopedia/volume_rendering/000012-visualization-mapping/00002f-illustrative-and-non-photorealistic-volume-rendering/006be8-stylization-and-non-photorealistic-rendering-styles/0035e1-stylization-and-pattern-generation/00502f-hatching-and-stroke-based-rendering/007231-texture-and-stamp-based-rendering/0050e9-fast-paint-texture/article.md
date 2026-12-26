# Fast Paint Texture

Also called: Fast Paint Texturing, Hertzmann’s fast paint texture, Real-Time Hatching with Art Maps

## Overview
Fast Paint Texture is a technique to simulate 3D paint undulations and overlap shadows on 2D strokes by generating a height field from stroke height maps and overlap counts, rendered via Phong shading, avoiding 3D mesh generation [S2]. It is distinct from standard hatching methods by explicitly modeling the physical thickness and layering of paint to create realistic shadows and highlights, while remaining efficient enough for real-time rendering by leveraging standard 2D graphics hardware passes rather than complex 3D geometry [S2]. It builds on [Texture and Stamp-Based Rendering](22463-texture-and-stamp-based-rendering.md).

## How it works
**Inputs and Outputs:**
*   **Input:** A list of strokes, where each stroke has an associated color, opacity ($\alpha$), orientation, and two 2D textures: an *opacity map* (footprint) and a *height map* (bristle texture/shape) [S2].
*   **Output:** A final RGB image with simulated paint depth and lighting [S2].

**Data Structures:**
The method requires three render targets (buffers) initialized to specific values:
1.  **Color Buffer:** Stores the RGB color of the strokes. Initialized to $(0, 0, 0, 1)$ (black background with full opacity) [S2].
2.  **Overlap Weight Buffer:** Stores the count of overlapping strokes. Implemented by saving only the Red component of the Color Buffer during the second pass [S2].
3.  **Height Buffer:** Stores the height field values. Implemented by saving only the Red component of the Color Buffer during the third pass [S2].

**Parameters:**
*   $\alpha$: Transparency value used in blending. Range: $0 < \alpha \le 1$ [S2].

**Numbered Steps:**
The algorithm renders the stroke list three times, collecting different information in each pass [S2].

1.  **Color Pass:** Draw each stroke colored (source color $C_s = (1, 1, 1, \alpha)$) and textured with its opacity map [S2]. Save the RGB components in the Color Buffer [S2].
2.  **Overlap Pass:** Draw each stroke white ($C_s = (1, 1, 1, \alpha)$) and textured with the same opacity maps used in the Color Pass [S2]. Alpha blend with transparency $\alpha$ to count overlapping strokes [S2]. Save the Red component of the Color Buffer into the Overlap Weight Buffer [S2]. The value $R_{i,k}$ (Red component of pixel $p_i$ after $k$ strokes) compactly defines the count of overlapping strokes using the recurrence:
    $$
    R_{i,k} = \begin{cases} 
    0 & \text{if } k = 0 \\
    \alpha + R_{i,k-1}(1 - \alpha) & \text{if } k > 0
    \end{cases}
    $$
    Where $R_{i,k-1}$ is the previous value [S2]. This works because the standard alpha blending equation for white source $(1,1,1,\alpha)$ and destination $(R_d, G_d, B_d, 1)$ results in $R_s = 1\cdot\alpha + R_d(1-\alpha)$ [S2].
3.  **Height Pass:** Draw each stroke white and textured with the height map paired with the opacity map [S2]. Each pixel $p_i$ in the resulting color buffer contains the grey value (height value) of the last stroke drawn at $p_i$ [S2]. Save the Red component of the Color Buffer into the Height Buffer [S2].
4.  **Height Field Calculation:** For each pixel $p_i$, compute the final height value $h(p_i)$ as the sum of the stroke’s height map value at $p_i$ (from the Height Buffer) plus a weight representing the number of strokes overlapping at $p_i$ (from the Overlap Weight Buffer) [S2]. Calculate per-pixel normals using directional derivatives of this height field [S2].
5.  **Final Rendering:** For each pixel $p_i$, combine the stroke’s diffuse color components (from the Color Buffer) and the surface normal (calculated in Step 4) using the Phong shading model to obtain the final RGB color value [S2]. The Phong diffuse component for the red channel is:
    $$
    C_i^R = I_a R_k^a O_i^R d_R + f_{att} I_p^R O_i^R d_R (N_i \cdot L) + \dots
    $$
    Where $I_a$ is ambient light, $k^a$ is ambient coefficient, $O_i^R$ is object color, $d_R$ is diffuse reflectance, $f_{att}$ is attenuation factor, $I_p^R$ is light intensity, $N_i$ is the normal, and $L$ is the light direction [S2]. Similar equations apply for Green and Blue channels [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fast_paint_texture(strokes, alpha, light_direction, ambient_color, diffuse_color, width, height):
    # Initialize buffers
    color_buffer = [[(0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]
    overlap_buffer = [[0.0 for _ in range(width)] for _ in range(height)]
    height_buffer = [[0.0 for _ in range(width)] for _ in range(height)]

    # Pass 1: Color Pass
    for stroke in strokes:
        for y in range(height):
            for x in range(width):
                if stroke.opacity_map[y][x] > 0:
                    r_d, g_d, b_d = color_buffer[y][x]
                    color_buffer[y][x] = (
                        1.0 * alpha + r_d * (1 - alpha),
                        1.0 * alpha + g_d * (1 - alpha),
                        1.0 * alpha + b_d * (1 - alpha)
                    )

    # Pass 2: Overlap Pass
    for stroke in strokes:
        for y in range(height):
            for x in range(width):
                if stroke.opacity_map[y][x] > 0:
                    r_d = overlap_buffer[y][x]
                    overlap_buffer[y][x] = alpha + r_d * (1 - alpha)

    # Pass 3: Height Pass
    for stroke in strokes:
        for y in range(height):
            for x in range(width):
                if stroke.opacity_map[y][x] > 0:
                    height_buffer[y][x] = stroke.height_map[y][x]

    # Height Field Calculation
    height_field = [[height_buffer[y][x] + overlap_buffer[y][x] for x in range(width)] for y in range(height)]
    # Calculate per-pixel normals using directional derivatives of height_field [G]
    normals = [[compute_normal(height_field, y, x) for x in range(width)] for y in range(height)]

    # Final Rendering
    final_image = [[(0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]
    for y in range(height):
        for x in range(width):
            base_color = color_buffer[y][x]
            normal = normals[y][x]
            dot_product = max(0.0, normal[0]*light_direction[0] + normal[1]*light_direction[1] + normal[2]*light_direction[2])
            final_image[y][x] = (
                ambient_color[0] + diffuse_color[0] * dot_product,
                ambient_color[1] + diffuse_color[1] * dot_product,
                ambient_color[2] + diffuse_color[2] * dot_product
            )
    return final_image

def compute_normal(height_field, y, x):
    dy = height_field[y+1][x] - height_field[y-1][x] if 0 < y < len(height_field)-1 else 0.0
    dx = height_field[y][x+1] - height_field[y][x-1] if 0 < x < len(height_field[0])-1 else 0.0
    length = (dx**2 + dy**2 + 1.0)**0.5
    return (-dx/length, -dy/length, 1.0/length) if length > 0 else (0.0, 0.0, 1.0)
```

**Edge Cases and Pitfalls:**
*   **Stroke Orientation Approximation:** Bézier curves approximate, not interpolate, control points. The curve may not pass through intermediate control points but is pulled in their direction. Curved strokes are only drawn where the underlying data attribute mapped to orientation varies rapidly [S2].
*   **Precision:** The overlap count relies on the specific alpha blending arithmetic. The method assumes $0 < \alpha \le 1$ [S2].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of strokes, as it requires three passes over the stroke list [S2]. Each pass is a standard rasterization operation [S2].
*   **Memory Complexity:** Requires storage for the stroke list, their associated textures (opacity and height maps), and three render buffers (Color, Overlap, Height) [S2]. The buffers are typically resolution-dependent, not stroke-dependent [S2].
*   **Measured Performance:** Designed for real-time or near-real-time performance by avoiding expensive 3D mesh generation for each stroke [S2]. It leverages standard multi-texturing hardware capabilities [S1].
*   **Strengths:** Produces realistic shadows and undulations that simulate physical paint thickness without the computational cost of 3D geometry [S2]. Efficient use of 2D graphics hardware [S1].
*   **Limitations:** The height field is an approximation; it does not capture complex occlusion between strokes that are not strictly layered in the draw order (though the overlap count helps) [S2]. The visual result depends heavily on the quality of the pre-computed height and opacity maps [S2].
*   **When to use:** When realistic paint-like appearance is desired for stroke-based visualization (e.g., flow visualization, artistic rendering) and real-time performance is required [S2].
*   **When not to use:** When exact geometric accuracy of stroke thickness is required, or when the scene contains extremely complex overlapping structures that break the simple additive height model [S2].

## Background
Fast Paint Texture was introduced by Hertzmann in 2002 [S2]. It is part of a broader effort in Non-Photorealistic Rendering (NPR) to simulate traditional media like painting and hatching [S1]. The technique builds on earlier work in hatching, such as Winkenbach and Salesin's prioritized stroke textures [WS94] and Praun et al.'s real-time hatching using art maps [PHWF01] [S1]. While Praun et al. focused on tone and orientation, Hertzmann extended the approach to include physical depth simulation via a height field, allowing for dynamic lighting and shadows on 2D strokes [S1, S2]. It has been applied in visualization contexts, such as flow from simulated supernova collapse and historical weather conditions [S2].

## Sources
[S1] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
[S2] Engaging viewers through nonphotorealistic visualizations, https://doi.org/10.1145/1274871.1274886, fetched 2026-10-28
