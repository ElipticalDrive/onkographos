# Regular Texcell Slicing with Non-Linear Pre-filtering

Also called: Regular texcells, Slices parallel to ground

## Overview
Regular Texcell Slicing is a vegetation-specific volume rendering method that represents forest coverage using a stack of 2D textures (texcells) extruded vertically from a ground-plane triangle [S1]. It solves the problem of efficiently rendering large numbers of trees by avoiding CPU-side polygon generation for slice geometry and bypassing the blurring artifacts associated with isotropic 3D texture MIP-mapping at grazing angles [S1]. It sets itself apart from its parent, Vegetation-Specific Slicing, by using ground-parallel slices and non-linear pre-filtering to manage levels of detail, and from its sibling, Fiber Surface Texturing, by using volumetric alpha-blending rather than surface geometry [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D polygonal representation of forest geometry (trees/leaves) [S1].
*   **Output:** A Level of Detail (LOD) pyramid of 2D alpha-premultiplied textures, and a rendering pipeline that slices these textures based on view distance and angle [S1].

**Data Structures:**
The method uses a pyramid of texture sets $S_i$, where $i$ ranges from $0$ (coarsest) to $N$ (finest) [S1].
*   **Level $S_N$ (Finest):** Contains $n = 2^N$ slices [S1]. Each slice is a 2D texture of size $L \times L$ [S1].
*   **Level $S_i$ (Coarser):** Contains $2^i$ slices [S1]. Each slice is a 2D texture of size $L \cdot 2^{N-i} \times L \cdot 2^{N-i}$ [S1].
*   **Texture Format:** Alpha-premultiplied color [S1]. The color component $C \in \{R, G, B\}$ stores $C \times A$ [S1]. Denoted as $\bar{C}$ [S1].
*   **MIP-mapping:** Each 2D texture in every level is MIP-mapped to handle filtering within the slice plane [S1].

**Numbered Steps:**

1.  **Generate Finest Level ($S_N$):**
    Render $n = 2^N$ slices of the original 3D volume geometry using an orthographic camera looking down (parallel to the vertical axis $\vec{z}$) [S1].
    *   For each slice location, set the near and far clipping planes at distance $\delta/2$ above and below the slice center, where $\delta$ is the vertical spacing between slices [S1].
    *   Render the geometry into an $L \times L$ texture [S1].
    *   Store these $n$ textures as level $S_N$ [S1].

2.  **Generate Coarser Levels ($S_i$ for $i < N$):**
    Construct level $S_i$ from level $S_{i+1}$ by blending pairs of adjacent slices [S1].
    *   For each $j$ from $0$ to $2^i - 1$:
        *   Retrieve slice $S_{i+1}[2j]$ (front) and $S_{i+1}[2j+1]$ (back) [S1].
        *   Blend them using the standard alpha-compositing equation for premultiplied colors:
            $$ \bar{C}_{result} = \bar{C}_{front} + (1 - A_{front}) \cdot \bar{C}_{back} $$
        *   The resulting texture becomes $S_i[j]$ [S1].
    *   Apply MIP-mapping to each resulting 2D texture in level $S_i$ [S1].

3.  **Rendering Setup (Vertex Shader):**
    Define a base triangle on the ground with vertices $P_1, P_2, P_3$ [S1]. Extrude this vertically to form a prism [S1].
    *   Calculate the opacity multiply factor $\pi_A$ for each vertex to correct for grazing angles:
        $$ \pi_A = sz \cdot \frac{\vec{N} \cdot \vec{z}}{|\vec{N} \cdot \vec{V}|} $$
        Where:
        *   $sz$ is the vertical scaling factor (ratio of mapped forest height to original sample height) [S1].
        *   $\vec{N}$ is the terrain normal [S1].
        *   $\vec{z}$ is the vertical vector $(0, 1, 0)$ [S1].
        *   $\vec{V}$ is the view direction [S1].
    *   Interpolate $\pi_A$ across the face during rasterization [S1].

4.  **Rendering Execution:**
    *   Determine the number of slices to use based on distance to observer and incidence angle [S1].
    *   Select the appropriate LOD level $S_i$ such that the slice spacing matches the desired sampling rate [S1].
    *   Render the base triangle with the selected texture set [S1].
    *   Modulate the texture color by the interpolated $\pi_A$ factor [S1].
    *   Use hardware anisotropic filtering for best quality if available [S1].

**Parameters:**
*   **$N$:** Logarithm of the number of finest slices. $n = 2^N$ [S1].
*   **$L$:** Base texture resolution (e.g., 256, 512) [S1].
*   **$\delta$:** Vertical distance between slices in the finest level [S1].
*   **Pattern Count:** At least 8 aperiodic patterns are required for tiling to avoid repetitiveness and handle precomputed shading/shadows without rotation [S1].

**Edge Cases and Pitfalls:**
*   **Grazing Angles:** At grazing angles, the distance between slices along a ray ($\delta_v$) increases, but the same number of slices are traversed [S1]. This leads to incorrect total opacity (under-sampling) if not scaled [S1]. The opacity adjustment formula $A(dl) \approx \frac{dl}{\delta} A(\delta)$ must be used, clamping values $> 1$ [S1].
*   **3D Texture MIP-mapping:** Standard 3D texture MIP-mapping is isotropic and blurs volume data in the slicing direction at grazing angles [S1]. This method avoids 3D textures for regular texcells by using 2D textures and non-linear pre-filtering [S1].
*   **Clipping Planes:** When generating slices, objects outside the clip volume must still cast shadows if shadows are enabled [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Texture:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        # Each pixel stores (r, g, b, a) as floats in [0, 1]
        self.data = [[(0.0, 0.0, 0.0, 0.0) for _ in range(height)] for _ in range(width)]

def render_orthographic_slice(geometry, slice_y, delta):
    """Simulates GPU rasterization of geometry into a texture with clipping planes at slice_y ± delta/2."""
    # In practice, this is handled by the graphics pipeline.
    # Returns an L x L Texture.
    return Texture(256, 256)

def calculate_lod_index(distance, view_direction, terrain_normal):
    """Simplified heuristic to select LOD level based on distance and incidence angle."""
    # Real implementation uses specific distance/angle thresholds defined by the renderer.
    return 0

def render_triangle_with_volumetric_textures(base_triangle_vertices, texture_set, pi_A):
    """Simulates GPU rendering of the base triangle with texture modulation."""
    # In practice, the vertex shader interpolates pi_A and fragment shader modulates texture.
    pass

def empty_texture(width, height):
    """Creates a new texture initialized to zero."""
    return Texture(width, height)

def generate_mipmaps(tex):
    """Generates standard MIP-map levels for a 2D texture using box filtering."""
    mipmaps = [tex]
    current = tex
    while current.width > 1 and current.height > 1:
        next_tex = empty_texture(current.width // 2, current.height // 2)
        for x in range(next_tex.width):
            for y in range(next_tex.height):
                r, g, b, a = 0.0, 0.0, 0.0, 0.0
                count = 0
                for dx in range(2):
                    for dy in range(2):
                        px, py = x * 2 + dx, y * 2 + dy
                        if px < current.width and py < current.height:
                            r1, g1, b1, a1 = current.data[px][py]
                            r += r1; g += g1; b += b1; a += a1
                            count += 1
                if count > 0:
                    next_tex.data[x][y] = (r/count, g/count, b/count, a/count)
        mipmaps.append(next_tex)
        current = next_tex
    return mipmaps

def regular_texcell_slicing(geometry, N, L, delta, vertical_scaling, terrain_normal, view_direction):
    # Step 1: Generate Finest Level SN
    SN = []
    for j in range(2**N):
        slice_y = j * delta
        tex = render_orthographic_slice(geometry, slice_y, delta)
        SN.append(tex)

    # Step 2: Generate Coarser Levels
    LOD_Pyramid = [SN]
    current_level = SN

    for i in range(N - 1, -1, -1):
        next_level = current_level
        current_level = []
        num_slices = 2**i
        for j in range(num_slices):
            front_tex = next_level[2 * j]
            back_tex = next_level[2 * j + 1]
            
            # Blend using alpha compositing for premultiplied colors
            result = empty_texture(front_tex.width, front_tex.height)
            for x in range(front_tex.width):
                for y in range(front_tex.height):
                    r1, g1, b1, a1 = front_tex.data[x][y]
                    r2, g2, b2, a2 = back_tex.data[x][y]
                    # Formula: C_bar_result = C_bar_front + (1 - A_front) * C_bar_back
                    r_res = r1 + (1.0 - a1) * r2
                    g_res = g1 + (1.0 - a1) * g2
                    b_res = b1 + (1.0 - a1) * b2
                    a_res = a1 + (1.0 - a1) * a2
                    result.data[x][y] = (r_res, g_res, b_res, a_res)
            
            mipmapped = generate_mipmaps(result)
            current_level.append(mipmapped)
        
        LOD_Pyramid.append(current_level)

    # Step 3 & 4: Rendering Setup and Execution
    # Calculate opacity multiply factor pi_A
    N_dot_z = terrain_normal[0]*0 + terrain_normal[1]*1 + terrain_normal[2]*0
    N_dot_V = terrain_normal[0]*view_direction[0] + terrain_normal[1]*view_direction[1] + terrain_normal[2]*view_direction[2]
    abs_N_dot_V = abs(N_dot_V)

    if abs_N_dot_V < 1e-6:
        pi_A = 1.0
    else:
        pi_A = vertical_scaling * (N_dot_z / abs_N_dot_V)
        pi_A = min(pi_A, 1.0) # Clamp > 1

    # Select LOD level based on distance/angle
    i = calculate_lod_index(distance=10.0, view_direction=view_direction, terrain_normal=terrain_normal)
    texture_set = LOD_Pyramid[i]
    num_slices = len(texture_set)

    # Render base triangle with texture_set, modulating by pi_A
    render_triangle_with_volumetric_textures(base_triangle_vertices=[(0,0,0), (1,0,0), (0,1,0)], texture_set=texture_set, pi_A=pi_A)
    
    return LOD_Pyramid, pi_A, texture_set
```

## Subtopics

### Silhouette Texcell Slicing
A variant for landscape silhouettes (grazing angles) where slices are nearly facing the viewer [S1]. It uses a tilted base triangle offset to generate slices on the GPU, avoiding CPU polygon generation [S1]. It differs from regular texcells by using 3D textures with adapted MIP-map levels to mitigate isotropic blurring, though 3D texture MIP-mapping has known implementation bugs [S1]. The base triangle is tilted to face the camera by calculating offsets $k_i = -\frac{\overline{GP_i} \cdot \overline{V}}{\overline{z} \cdot \overline{V}}$, and slices are generated by offsetting this tilted base [S1]. To prevent infinite slant at extreme grazing angles, a user-defined maximum slant $k_M$ limits the slope adjustment, with the implementation using $k_M = 2h$ [S1].

## Operating characteristics
*   **Time Complexity:** Preprocessing is $O(n \cdot L^2)$ for generating the finest level, and $O(n \cdot L^2)$ for generating coarser levels (blending) [G]. Rendering is $O(1)$ per triangle, independent of the number of trees, as the complexity is in the texture generation, not the draw call [G].
*   **Memory Complexity:** $O(n \cdot L^2)$ for the finest level, with geometric series reduction for coarser levels. Total memory is roughly $1.33 \times$ the finest level size [G].
*   **Performance:** High performance for real-time rendering of thousands of trees [S1]. Avoids CPU-GPU transfer bottlenecks by generating slice geometry on the GPU (vertex shader) or using pre-generated 2D textures [S1].
*   **Strengths:** Efficient LOD management via non-linear pre-filtering [S1]. No CPU-side polygon generation for slices [S1]. Good quality at normal incidence angles [S1].
*   **Limitations:** Parallax error and visibility of slice boundaries at grazing angles [S1]. Requires careful opacity adjustment [S1]. 3D texture MIP-mapping bugs in hardware may affect the silhouette variant [S1].
*   **When to Use:** Real-time forest rendering where performance is critical and view angles are mostly not grazing [S1].
*   **When Not to Use:** Scenes with extreme grazing angles (use Silhouette Texcell Slicing instead) or when isotropic 3D texture MIP-mapping artifacts are unacceptable without the silhouette variant [S1].

## Background
Originated in the paper "Rendering Forest Scenes in Real-Time" (2004) by Magnenat et al. [S1]. The method was developed to address the limitations of existing volume rendering techniques for real-time forest visualization, specifically the high cost of polygonal rendering and the quality issues of 3D texture MIP-mapping [S1]. It builds on earlier work in volumetric textures [MN98, LPFH01] and alpha-premultiplied color blending [PD84] [S1]. The term "texcell" was coined to distinguish from "texel" (texture element) and avoid confusion with texture pixels [S1].

## Sources
[S1] Rendering Forest Scenes in Real-Time, https://doi.org/10.2312/egwr/egsr04/093-102, fetched 2026-10-26
