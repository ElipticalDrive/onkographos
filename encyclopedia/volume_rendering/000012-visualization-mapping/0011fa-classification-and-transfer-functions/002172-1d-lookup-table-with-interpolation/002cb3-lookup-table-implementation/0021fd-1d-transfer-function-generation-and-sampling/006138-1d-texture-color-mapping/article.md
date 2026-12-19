# 1D Texture Color Mapping

Also called: Color coding via 1D texture mapping, Colorbar Texture Interpolation, Scalar field visualization on surfaces, Slice Color Mapping, Texture-based color interpolation

## Overview
1D Texture Color Mapping visualizes scalar fields on surfaces by mapping scalar values to texture coordinates in a 1D color ramp and sampling the resulting color at the pixel level [S1, S2]. It solves the problem of color interpolation artifacts that occur when standard hardware linearly interpolates RGB vertex colors across sparsely tessellated geometry, which causes high-contrast or non-linear color transitions to appear blurred or incorrect [S2]. It is distinguished from older color cube interpolation by using a 1D texture map for pixel-accurate coloring [S1], and from standard hardware RGB interpolation by evaluating the color from the full texture data at every pixel rather than linearly interpolating vertex colors [S2].

## How it works
**Inputs:**
- A 3D surface mesh consisting of vertices and polygons (typically triangles) [S2].
- A scalar property value $s$ associated with each vertex $v_i$ [S2].
- A 1D color map (texture) $T$ of width $W$, where each texel stores a color value from a color ramp [S1, S2].

**Outputs:**
- A rendered image where each pixel is colored according to the scalar value at that point on the surface, sampled from $T$ [S1, S2].

**Data Structures:**
- **Texture Map $T$**: A 1D array of size $W$ storing color values indexed by normalized scalar values [S1, S2]. Bit packing and exact memory layout are not given in the sources [G].
- **Vertex Data**: Each vertex $v_i$ stores a scalar value $s_i$ [S2].
- **Texture Coordinates**: Each vertex $v_i$ is assigned a texture coordinate $t_i$ derived from $s_i$ [S2].

**Steps:**

1. **Generate the 1D Texture Map**: Create a 1D texture $T$ of width $W$ representing the color bar [S1]. The texture is filled such that $T[u]$ contains the color corresponding to the normalized value $u \in [0, 1]$ [S1]. Colors are interpolated linearly between transfer function key positions $p_j$ and their associated colors $c_j$ [G].
   $$ T[u] = c_j + (c_{j+1} - c_j) \frac{u - p_j}{p_{j+1} - p_j} \quad \text{for } p_j \le u < p_{j+1} $$
2. **Assign Texture Coordinates**: For each vertex $v_i$ with scalar value $s_i$, compute the normalized texture coordinate $t_i$ by mapping the scalar range $[s_{min}, s_{max}]$ to $[0, 1]$ [S2].
   $$ t_i = \frac{s_i - s_{min}}{s_{max} - s_{min}} $$
   Clamp $t_i$ to $[0, 1]$ if $s_i$ falls outside the defined range [G].
3. **Rasterize and Interpolate**: During rendering, interpolate the texture coordinate $t$ across the polygon surface to determine the texel index for each pixel [S2]. For a triangle with vertex texture coordinates $t_1, t_2, t_3$, the pixel coordinate is computed via barycentric interpolation [G]:
   $$ t_{\text{pixel}} = \alpha t_1 + \beta t_2 + \gamma t_3 $$
   where $\alpha, \beta, \gamma$ are the barycentric coordinates of the pixel within the triangle [G].
4. **Sample the Texture**: Sample the 1D texture $T$ at the interpolated coordinate $t_{\text{pixel}}$ to retrieve the final pixel color [S2].
   $$ C_{\text{pixel}} = T[\text{clamp}(t_{\text{pixel}} \cdot (W - 1), 0, W - 1)] $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode derived from method steps; sources do not provide explicit algorithmic code [G].
def map_scalar_to_color(vertices, scalars, color_ramp_keys, color_ramp_colors, texture_width):
    # 1. Generate 1D texture map from color ramp keys and colors [G]
    texture = [interpolate_color(u, color_ramp_keys, color_ramp_colors) for u in normalized_range(texture_width)]

    # 2. Assign texture coordinates to vertices [S2]
    s_min = min(scalars)
    s_max = max(scalars)
    tex_coords = []
    for s in scalars:
        t = (s - s_min) / (s_max - s_min)
        tex_coords.append(clamp(t, 0.0, 1.0))

    # 3. Rasterize polygons and interpolate texture coordinates [S2]
    rendered_pixels = []
    for polygon in vertices:
        t1, t2, t3 = tex_coords[polygon[0]], tex_coords[polygon[1]], tex_coords[polygon[2]]
        for pixel in rasterize_polygon(polygon):
            alpha, beta, gamma = barycentric_coords(pixel, polygon)
            t_pixel = alpha * t1 + beta * t2 + gamma * t3
            # 4. Sample texture for final color [S2]
            texel_index = clamp(int(t_pixel * (texture_width - 1)), 0, texture_width - 1)
            rendered_pixels.append(texture[texel_index])
    return rendered_pixels

def interpolate_color(u, keys, colors):
    # Linear interpolation between key-value pairs [G]
    for i in range(len(keys) - 1):
        if keys[i] <= u < keys[i+1]:
            return colors[i] + (colors[i+1] - colors[i]) * (u - keys[i]) / (keys[i+1] - keys[i])
    return colors[-1]
```

**Parameters:**
- **Texture Width $W$**: Not given in the sources [G].
- **Scalar Range**: $[s_{min}, s_{max}]$. Not given in the sources [G].

**Edge Cases and Pitfalls:**
- **Non-linear Color Ramps**: Standard hardware RGB interpolation fails to capture non-linear color transitions because it interpolates R, G, and B channels independently [S2]. Texture mapping avoids this by interpolating the texture coordinate $t$ and then sampling the full color from $T$, ensuring sharp transitions are preserved [S2].
- **Multi-dimensional Overload**: Extending the texture to 2D or 3D to visualize multiple properties can overload the surface with information [S2]. Care must be taken to ensure the additional dimensions provide meaningful insight [S2].
- **Precision**: The method provides pixel-accurate coloring, meaning the color is accurate to the pixel, unlike the former color cube interpolation method which was less precise [S1].

## Operating characteristics
- **Time Complexity**: Not given in the sources [G].
- **Memory Complexity**: Not given in the sources [G].
- **Performance**: Hardware-accelerated texture sampling is efficient, and the method allows for real-time changes to the color mapping by updating the texture or texture coordinates [S2].
- **Strengths**: Provides crisp, sharp, and accurate coloring, especially for high-contrast or non-linear color ramps on sparsely tessellated surfaces [S1, S2]. It avoids the blurring artifacts of linear RGB interpolation [S2].
- **Limitations**: Extending the texture to 2D or 3D to visualize multiple properties can overload the surface with information [S2].
- **When to Use**: When visualizing scalar fields on surfaces (e.g., molecular surfaces, slice plots) where color accuracy and sharp transitions are critical, and the geometry may be sparsely tessellated [S1, S2].
- **When Not to Use**: Not given in the sources [G].

## Background
The method was introduced as an improvement over color cube interpolation for visualizing data in slice, boundary, and PLOT3D files in Fire Dynamics Simulation (FDS) data visualization tools like Smokeview [S1]. It was also independently developed for molecular graphics to address the problem of high-contrast color variation on sparsely tessellated molecular surfaces, such as the solvent-accessible surface of Gramicidine A and ethanol [S2]. The technique leverages the independence of texture space and object space to allow real-time modifications to the color mapping [S2].

## Sources
[S1] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume I : User’s Guide, https://doi.org/10.6028/nist.sp.1017-1, fetched 2026-10-26
[S2] Texture mapping: A new tool for molecular graphics, https://mikro.naprvyraz.sk/docs/Coding/2/TEXTMAP.TXT, fetched 2026-10-30
