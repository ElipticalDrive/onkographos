# Multi-pass shaded isosurfaces

Also called: Shaded Isosurfaces via Multi-Pass, Westermann and Ertl

## Overview
Multi-pass shaded isosurfaces is a fast rendering technique for displaying shaded isosurfaces by exploiting rasterization hardware [S1, unofficial][S2, book]. Introduced by Westermann and Ertl, it contrasts with single-pass approaches that combine 3D texture hardware interpolation with software shading and classification [S1, unofficial][S2, book]. The method uses multiple rendering passes to correctly blend front and back face contributions for efficient hardware-accelerated smooth shading [S3].

## How it works
The method operates on tetrahedral cells, processing each tetrahedron through a two-pass sequence to generate the final pixel color [S3].

**Inputs and Outputs:**
*   **Input:** Scalar field values at tetrahedron vertices ($s_0, s_1, s_2, s_3$), the isovalue ($s_{iso}$), and vertex colors or normals for shading [S3].
*   **Output:** Final shaded image of the isosurface [S3].

**Data Structures:**
*   **Texture Map:** A 2D texture map is generated for the front face triangle [S3]. The map encodes opacity weights $\alpha$ [S3]. Black corresponds to opacity 1 (opaque), white to opacity 0 (transparent) [S3]. The texture map depends on $s_{iso}$ [S3].

**Steps:**
1.  **Identify Faces:** Determine the front and back face triangles of the projected tetrahedron relative to the view direction [S3]. Identify the vertices with scalar values $s_f$ (front) and $s_b$ (back) that straddle the isovalue $s_{iso}$ [S3].
2.  **Pass 1 (Back Face):** Render the shaded back face triangle [S3]. This pass is restricted to the isosurface silhouette [S3]. The back face is rendered as opaque [S3].
3.  **Calculate Weight:** Compute the blending weight $\alpha$ for the front face modulation [S3]:
    $$ \alpha = \frac{s_{iso} - s_b}{s_f - s_b} $$
    where $s_f$ and $s_b$ are the scalar values (texture coordinates) at the front and back faces, and $s_{iso}$ is the isovalue [S3].
4.  **Pass 2 (Front Face):** Render the shaded front face triangle [S3]. Modulate the front face with the texture map containing the calculated weight $\alpha$ [S3].
5.  **Blend:** Blend the modulated front face triangle onto the back face triangle rendered in Pass 1 [S3]. This generates the correct weighted sum of both triangles [S3].

**Parameters:**
*   **Isovalue ($s_{iso}$):** A constant parameter for a specific isosurface extraction pass [S3]. Example value: $s_{iso} = 0.3$ [S3].

**Pitfalls:**
*   **Hanging Nodes/Inserted Vertices:** Vertices inserted during the decomposition of projected tetrahedra can cause artifacts similar to those induced by hanging nodes [S3].
*   **Color Interpolation:** To ensure continuity, the color of an inserted vertex must be interpolated by the graphics hardware between the colors of the two original mesh vertices [S3]. If this is not handled correctly, visual discontinuities will appear [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_tetrahedron(vertices, scalars, isovalue, view_direction):
    # 1. Identify front and back face triangles relative to view direction
    front_face = [vertices[i] for i in front_face_indices]
    back_face = [vertices[i] for i in back_face_indices]

    # 2. Identify scalar values at vertices straddling the isovalue
    s_f = scalars[front_face_vertex_index]
    s_b = scalars[back_face_vertex_index]

    # 3. Pass 1: Render shaded back face triangle, restricted to isosurface silhouette
    back_colors = [compute_shading(v, scalars) for v in back_face]
    # Hardware rasterization: draw back_face with back_colors, opaque, depth test restricted to silhouette
    rasterize(back_face, back_colors, opaque=True)

    # 4. Calculate blending weight alpha for front face modulation
    alpha = (isovalue - s_b) / (s_f - s_b)

    # 5. Generate 2D texture map for front face modulation
    # Black corresponds to opacity 1, white to opacity 0
    texture_map = create_modulation_texture(alpha)

    # 6. Pass 2: Render shaded front face triangle modulated by texture map
    front_colors = [compute_shading(v, scalars) for v in front_face]
    # Hardware rasterization: draw front_face with front_colors, modulated by texture_map, blending enabled
    rasterize(front_face, front_colors, texture_map=texture_map, blend_mode='BLEND')

    # 7. Handle inserted vertices from tetrahedron decomposition
    if has_inserted_vertices(vertices):
        # Hardware setting: enable fragment shader interpolation for vertex colors
        enable_hardware_color_interpolation()

def compute_shading(vertex, scalars):
    # Compute lighting using vertex normal and scalar gradient [G]
    return standard_lighting_model(vertex, scalars)

def rasterize(triangle, colors, opaque=False, texture_map=None, blend_mode=None):
    # Standard GPU rasterization pipeline [G]
    pass

def create_modulation_texture(alpha):
    # Create 2D texture encoding opacity weight alpha [G]
    return texture_2d(value=alpha)

def has_inserted_vertices(vertices):
    # Check for vertices created during projected tetrahedron decomposition [G]
    return any(v.is_inserted for v in vertices)

def enable_hardware_color_interpolation():
    # Enable GPU fragment shader interpolation for vertex colors [G]
    pass
```

## Subtopics

### Smooth Shaded Isosurface Rendering via Two-Pass Blending
A two-pass rendering technique for each tetrahedron to generate smoothly shaded isosurfaces using hardware-accelerated texture mapping and blending [S3]. It differs from other multi-pass methods by explicitly using a 2D texture map to modulate the front face opacity based on the relative distance to the isosurface [S3]. Choose this method when smooth shading across tetrahedral boundaries is required and hardware blending is available [S3]. The weight $\alpha = \frac{s_{iso} - s_b}{s_f - s_b}$ determines the opacity [S3]. Care must be taken with inserted vertices to avoid artifacts [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Fast, leveraging rasterization hardware [S1, unofficial][S2, book].
*   **Strengths:** Efficient hardware acceleration, smooth shading [S3].
*   **Limitations:** Artifacts can occur with inserted vertices if not handled correctly [S3].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method was introduced by Westermann and Ertl as a fast multi-pass approach to display shaded isosurfaces [S1, unofficial][S2, book]. It emerged in the context of the revolution in PC graphics hardware, which made texture-mapped volume rendering accessible to a broader community [S1, unofficial][S2, book]. The technique is part of the family of hardware-accelerated volume and isosurface rendering methods [S3].

## Sources
[S1] Overview of Volume Rendering, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S3] PDF Hardware-Accelerated Volume And Isosurface Rendering Based On Cell ..., https://www.sci.utah.edu/~jmk/papers/hardware-accelerated-volume-and.pdf, fetched 2026-10-27
