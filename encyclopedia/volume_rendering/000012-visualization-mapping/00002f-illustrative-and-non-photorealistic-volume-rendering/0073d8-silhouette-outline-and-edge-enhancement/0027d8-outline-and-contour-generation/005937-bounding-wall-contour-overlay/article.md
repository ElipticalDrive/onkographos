# Bounding Wall Contour Overlay

Also called: Overlay Reference Field as Contours on Bounding Walls, Reference Field Contours on Bounding Walls, X13 --overlay

## Overview
Bounding Wall Contour Overlay is a non-photorealistic visualization technique that renders line contours of a reference scalar field on the vertical bounding walls of a 3D volume [S1, unofficial]. It provides spatial context for deformed interfaces or primary data panels without occluding the main subject [S1, unofficial]. Unlike sibling methods that render edges in image space or on object surfaces, this method places annotations on the scene's geometric boundaries, ensuring the reference data is perceived as context rather than competing volumetric data [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input:** A 3D scalar field (the reference field, e.g., $b$) and the bounding box geometry of the volume.
- **Output:** A 2D rendering of contour lines mapped onto the vertical planes of the bounding box.

**Data Structures**
- The reference field is sampled on a 3D grid.
- The bounding box is defined by its six faces; specifically, the two vertical walls (left and right, or front and back depending on orientation) are selected for rendering.

**Steps**
1. **Select Reference Field:** Identify the scalar field to serve as context (e.g., a background variable like $b$) [S1, unofficial].
2. **Compute Contours:** Calculate the isosurfaces or contour lines of the reference field [S1, unofficial].
3. **Clip to Walls:** Restrict the contour geometry to the two vertical bounding walls of the volume [S1, unofficial].
4. **Render Lines:** Render the clipped contours as line primitives on the vertical walls [S1, unofficial].
5. **Apply Transformation:** Use the rendering engine's transformation mechanism to map the 2D contour recipe onto the 3D plane of the bounding wall [S1, unofficial].

**Parameters**
- **Alpha/Transparency:** Not used for occlusion control. In GLMakie, alpha values are ignored on volume contours, resulting in byte-identical renders regardless of alpha setting (e.g., 0.05 vs 1.0) [S1, unofficial].
- **Style:** The default style is line contours on walls. An alternative `--overlay-style iso` exists for isosurfaces but is not recommended [S1, unofficial].

**Pitfalls and Edge Cases**
- **Isosurfaces in Volume:** Rendering isosurfaces of the reference field inside the box is discouraged. If the field's midpoint color matches the primary data's neutral color (e.g., grey for a balance field), the result appears as washed-out, muddy data rather than context [S1, unofficial].
- **Occlusion:** Saturated isosurfaces occlude the primary data. Transparency cannot fix this because the rendering engine ignores alpha on volume contours [S1, unofficial].
- **Filled Surfaces:** Rendering the reference field as a filled surface on bounding walls can cause misinterpretation. If the colormap bottoms out at black, the floor may appear solid black, which users may mistake for a rendering fault [S1, unofficial]. Additionally, if the field is uniform in the vertical direction (e.g., $b$ at fixed $z$), the floor carries no information [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_bounding_wall_contours(volume, reference_field, bounding_box):
    """
    Renders line contours of the reference field on the vertical walls of the bounding box.
    """
    # 1. Identify the two vertical walls of the bounding box
    # Assuming bounding_box has faces: left, right, front, back, top, bottom
    # Vertical walls are typically left and right (or front/back depending on convention)
    vertical_walls = [bounding_box.left_wall, bounding_box.right_wall]
    
    # 2. Compute contour lines for the reference field
    # This generates a set of line segments representing the isosurfaces
    contour_lines = compute_contours(reference_field)
    
    # 3. Clip contour lines to the vertical walls
    # Only keep segments that intersect or lie on the vertical walls
    clipped_contours = []
    for wall in vertical_walls:
        wall_contours = clip_to_plane(contour_lines, wall.plane_equation)
        clipped_contours.extend(wall_contours)
        
    # 4. Render the clipped contours as lines
    # Use the transformation mechanism to map 2D recipe to 3D plane
    for wall, contours in zip(vertical_walls, [clipped_contours[:len(clipped_contours)//2], clipped_contours[len(clipped_contours)//2:]]):
        # Apply transformation to place 2D contour data on the 3D wall plane
        transform = get_transformation(wall)
        render_lines(contours, transform=transform, alpha=1.0) # Alpha is ignored in GLMakie
        
    return rendered_image
```

## Operating characteristics
- **Strengths:** Lines are perceived as annotation rather than competing surface data, ensuring the primary deformed interface remains legible behind the contours [S1, unofficial]. It avoids occlusion issues inherent in volumetric isosurfaces [S1, unofficial].
- **Limitations:** Requires a rendering engine that supports mapping 2D recipes to 3D planes (e.g., Makie's `transformation`) [S1, unofficial]. Not suitable if the reference field carries no information in the vertical direction [S1, unofficial].
- **Performance:** Minimal computational overhead as it only renders lines on 2D planes rather than full 3D volumes.

## Background
This technique was developed as part of the "X13" batch render job for 3D isosurface figures, specifically to address visualization challenges in displaying reference fields alongside deformed interfaces [S1, unofficial]. It emerged from practical failures with isosurfaces and filled surfaces, leading to the adoption of line contours on bounding walls as the optimal solution [S1, unofficial].

## Sources
[S1] 3D isosurface figures: X13, a batch render job, and a subsetter, https://github.com/tomchor/CoarseGrainedKHAPE/pull/78, fetched 2026-10-28 (unofficial)
