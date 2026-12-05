# Point Gaussian Representation

Also called: 2D Image Sprite Rendering, Point Sprite, Sprite-based Splatting

## Overview
The Point Gaussian representation renders a dataset by drawing a 2D image sprite with potential transparency at each data point, rather than constructing 3D geometry [S1, S2]. It is distinguished from its sibling [3D Glyphs](3d-glyphs.md) by replacing 3D geometry with 2D image sprites [S1, S2].

## How it works
**Inputs and Outputs**
*   **Input:** A dataset containing points with associated data arrays [S1, S2].
*   **Output:** A 2D image where each point is rendered as a sprite [S1, S2].

**Data Structures**
Not given in the sources.

**Steps**
1.  Iterate over each point in the input dataset [S1, S2].
2.  Select a sprite shape from the predefined types or a custom definition [S1, S2].
3.  Render the selected sprite at the point's projected screen location with transparency [S1, S2].
4.  Color the sprite using a single color or pseudocoloring based on a data array associated with the point [S1, S2].

**Parameters**
*   **Sprite Type:** Defines the visual shape of the sprite [S1, S2]. Available predefined options include: Gaussian Blur, Sphere, Black-edged circle, Plain circle, Triangle, Square outline, or a custom sprite defined with custom GLSL shader code [S1, S2].
*   **Coloring:** Can be set to a single color or mapped from a scalar/vector data array (pseudocoloring) [S1, S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_point_gaussian(dataset, sprite_type, color_map):
    for point in dataset:
        screen_pos = project_to_screen(point.position)
        color = color_map(point.data_value)
        draw_sprite(screen_pos, sprite_type, color)

def project_to_screen(position):
    # Standard perspective projection to 2D screen coordinates
    return (position.x, position.y)

def draw_sprite(screen_pos, sprite_type, color):
    # Standard 2D rasterization with alpha blending for transparency
    pass
```

**Edge Cases and Pitfalls**
Not given in the sources.

## Subtopics

### [Gsplat Split and Combine](8494-gsplat-split-and-combine.md)
Handles the adaptive refinement and coarsening of point clouds [G]. Choose when dynamic resolution adjustment is needed [G].

### [Runtime Style/Shape Transformation via MLP Encoders](11469-runtime-style-shape-transformation-via-mlp-encoders.md)
Uses neural networks to define sprite shapes [G]. Choose when complex, data-driven sprite geometries are required [G].

## Operating characteristics
Not given in the sources.

## Background
The Point Gaussian representation is a visualization technique available in ParaView for displaying point-based data [S1, S2]. It was introduced as an alternative to 3D Glyphs, which draw 3D geometry (e.g., arrows, cones) at data points [S1, S2]. It is part of ParaView's suite of display representations for volume and point data [S1, S2].

## Sources
[S1] 4. Displaying data — ParaView Documentation 5.8.1 documentation, https://docs.paraview.org/en/v5.9.1/UsersGuide/displayingData.html, fetched 2026-10-29
[S2] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
