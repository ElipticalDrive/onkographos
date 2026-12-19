# Silk Cursor

## Overview
The Silk Cursor is a 3D interaction technique for volumetric displays that enhances spatial awareness by lining a rectangular cursor with semi-transparent surfaces [S1, unofficial]. It solves the ambiguity of target depth relative to the cursor by creating a partial occlusion effect, allowing users to distinguish if a target is in front of, inside, or behind the cursor [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** 2D cursor position from an input device [G].
*   **Output:** A 3D rectangular cursor rendered within the volumetric scene [G].
**Data Structures:**
*   **Cursor Geometry:** A rectangular prism defined by its center position and dimensions [G].
*   **Rendering Attributes:** The faces of the prism are rendered with semi-transparency to create a partial occlusion effect [S1, unofficial].
**Steps:**
1. **Map Input:** Convert the 2D input device coordinates into a 3D position within the volumetric display's coordinate space [G].
2. **Define Cursor:** Instantiate a rectangular box at the mapped 3D position [G].
3. **Render Lining:** Render the six faces of the box using semi-transparent materials [S1, unofficial].
4. **Depth Perception:** The semi-transparent lining creates visual cues for depth ordering, allowing users to determine if a target is in front, inside, or behind the cursor [S1, unofficial].
**Parameters:**
*   **Transparency Level:** Not specified in the sources [G].
*   **Dimensions:** The width, height, and depth of the rectangular box. Not specified in the sources [G].
**Edge Cases and Pitfalls:**
*   **Display Modes:** The technique is beneficial in both monoscopic and stereoscopic displays [S1, unofficial].
*   **Boundaries:** The cursor is not constrained to the volume boundary [G].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_silk_cursor(center, size, alpha):
    # center: (cx, cy, cz), size: (w, h, d), alpha: transparency [0.0, 1.0] [G]
    hw, hh, hd = size[0] / 2, size[1] / 2, size[2] / 2
    cx, cy, cz = center
    # Define 8 vertices of the rectangular prism
    verts = [
        (cx - hw, cy - hh, cz - hd), (cx + hw, cy - hh, cz - hd),
        (cx + hw, cy + hh, cz - hd), (cx - hw, cy + hh, cz - hd),
        (cx - hw, cy - hh, cz + hd), (cx + hw, cy - hh, cz + hd),
        (cx + hw, cy + hh, cz + hd), (cx - hw, cy + hh, cz + hd)
    ]
    # Define 6 faces as indices into verts (counter-clockwise winding)
    faces = [
        (0, 1, 2, 3), (5, 4, 7, 6), (1, 5, 6, 2),
        (4, 0, 3, 7), (3, 7, 6, 2), (4, 5, 1, 0)
    ]
    # Render each face with semi-transparency to create partial occlusion [S1, unofficial]
    for face in faces:
        # Standard graphics pipeline rasterization with alpha blending [G]
        pass
```

## Subtopics

### Plane-constrained Cursor
A variant where the cursor is constrained to move along a specific plane within the 3D scene [S2]. The plane can be specified via a secondary device or the orientation of the input plane itself [S2]. This resembles 2D cursor interaction on conventional displays but adapted for volumetric displays [S2]. For non-planar enclosures such as domes, casting a ray straight down from the 2D cursor into the 3D scene and ending on the ground plane may be effective [S2].

## Operating characteristics
*   **Time Complexity:** Not specified in the sources [G].
*   **Memory Complexity:** Not specified in the sources [G].
*   **Performance:** Controlled experiments found the silk cursor beneficial in both monoscopic and stereoscopic displays [S1, unofficial].
*   **Strengths:** Not specified in the sources [G].
*   **Limitations:** Not specified in the sources [G].

## Background
The technique builds on the concept of increasing the effective activation area of a potential target, similar to 2D area cursors, by using a rectangular shape with semi-transparent lining [S1, unofficial].

## Sources
[S1] Interaction with volumetric displays, http://hdl.handle.net/1807/16733, fetched 2026-10-26 (unofficial)
[S2] User interfaces for volumetric displays, https://doi.org/10.1109/2.910892, fetched 2026-10-26
