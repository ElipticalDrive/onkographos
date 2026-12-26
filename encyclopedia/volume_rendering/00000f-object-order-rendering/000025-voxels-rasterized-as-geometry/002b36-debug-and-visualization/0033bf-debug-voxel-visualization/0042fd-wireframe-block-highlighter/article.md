# Wireframe Block Highlighter

Also called: Voxel Block Wireframe Outline

## Overview
The Wireframe Block Highlighter draws a wireframe outline around a target voxel block using 12 LineRenderer components [S1, unofficial]. It identifies specific block coordinates in a dense voxel grid by drawing a wireframe box slightly larger than the block itself [G]. It differs from [Matplotlib 3D Voxel Rendering with Internal Faces](15315-matplotlib-3d-voxel-rendering-with-internal-faces.md) and [Cascaded Voxel Cone Tracing Debug Visualization](19404-cascaded-voxel-cone-tracing-debug-visualization.md) by enclosing the entire volume of the block rather than marking internal faces or tracing cones, making it suitable for general selection or debugging where the block's position is the primary concern rather than its orientation [G]. It builds on [Debug Voxel Visualization](7095-debug-voxel-visualization.md).

## How it works
**Inputs:**
- Target block position $(x, y, z)$ in voxel space [S1, unofficial].
- Outline padding value [S1, unofficial].

**Outputs:**
- 12 line segments defining the cube edges [S1, unofficial].

**Data Structures:**
- **Edges Array**: A static array of 12 pairs of corner indices [S1, unofficial]. Each pair defines a line segment between two vertices of the unit cube [G]. The indices correspond to the 8 corners of the cube, indexed 0–7 [G].
  - Layout: `[{0,1}, {1,2}, {2,3}, {3,0}, {4,5}, {5,6}, {6,7}, {7,4}, {0,4}, {1,5}, {2,6}, {3,7}]` [S1, unofficial].
  - Corner mapping (standard unit cube):
    - 0: $(0,0,0)$
    - 1: $(1,0,0)$
    - 2: $(1,1,0)$
    - 3: $(0,1,0)$
    - 4: $(0,0,1)$
    - 5: $(1,0,1)$
    - 6: $(1,1,1)$
    - 7: $(0,1,1)$ [G].

**Parameters:**
- Line width: $0.025$ [S1, unofficial].
- Outline padding: $0.01$ [S1, unofficial].
- Outline color: `Color.black` [S1, unofficial].

**Steps:**
1. **Calculate Block Bounds**:
   - Define the block's local bounds in voxel space: $\text{min} = (x, y, z)$ and $\text{max} = \text{min} + (1, 1, 1)$ [S1, unofficial].
   - Apply padding to create the wireframe bounds: $\text{min} \leftarrow \text{min} - (\text{padding}, \text{padding}, \text{padding})$ and $\text{max} \leftarrow \text{max} + (\text{padding}, \text{padding}, \text{padding})$ [S1, unofficial].
2. **Compute Corner Vertices**:
   - Generate the 8 vertices of the padded cube using the updated $\text{min}$ and $\text{max}$ [G]. Let $V_i$ be the vertex corresponding to corner index $i$ [G].
3. **Assign Line Endpoints**:
   - Iterate through the 12 edge pairs in the Edges array [S1, unofficial].
   - For each pair $\{i, j\}$, assign the line endpoints to vertices $V_i$ and $V_j$ [G].
4. **Render**:
   - Draw the 12 segments using LineRenderer components with the fixed line width and color [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_wireframe_highlight(block_pos, padding=0.01):
    # 1. Calculate block bounds
    min_bound = (block_pos[0], block_pos[1], block_pos[2])
    max_bound = (min_bound[0] + 1.0, min_bound[1] + 1.0, min_bound[2] + 1.0)
    
    # Apply padding
    min_wire = (min_bound[0] - padding, min_bound[1] - padding, min_bound[2] - padding)
    max_wire = (max_bound[0] + padding, max_bound[1] + padding, max_bound[2] + padding)

    # 2. Compute 8 corners from min/max
    corners = [
        (min_wire[0], min_wire[1], min_wire[2]), # 0
        (max_wire[0], min_wire[1], min_wire[2]), # 1
        (max_wire[0], max_wire[1], min_wire[2]), # 2
        (min_wire[0], max_wire[1], min_wire[2]), # 3
        (min_wire[0], min_wire[1], max_wire[2]), # 4
        (max_wire[0], min_wire[1], max_wire[2]), # 5
        (max_wire[0], max_wire[1], max_wire[2]), # 6
        (min_wire[0], max_wire[1], max_wire[2])  # 7
    ]

    # 3. Assign line endpoints using Edges array indices
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    # 4. Render using 12 LineRenderer components with fixed parameters
    line_width = 0.025
    color = "black"
    lines = []
    for i, j in edges:
        lines.append((corners[i], corners[j], line_width, color))
    return lines
```

**Pitfalls:**
- Precision and boundary handling: The padding offset must be applied symmetrically to avoid visual misalignment with the voxel grid [G].
- Degenerate input: If the block position is not aligned to integer coordinates, the wireframe will not snap to the voxel grid [G].

## Subtopics

### Voxel Face Highlight Placement
This variant adjusts a highlight mesh to align with a specific voxel face based on surface normals [S2, unofficial]. It is chosen when identifying the surface normal or the specific side of a block being targeted is required [G]. It differs from the Wireframe Block Highlighter by dynamically positioning and rotating the highlight mesh to match face orientation [S2, unofficial].
- **Steps**:
  1. Convert global voxel coordinates to local coordinates using the world's coordinate system [S2, unofficial].
  2. Calculate the distance $d$ from the camera to the highlight position [S2, unofficial].
  3. Iterate over the 3 axes ($i = 0, 1, 2$). For each axis:
     - If the normal component $n_i$ is $0$, add $0.5$ to the position to center the highlight on the face: $pos_i \leftarrow pos_i + 0.5$ [S2, unofficial].
     - If $n_i \neq 0$, add an offset based on the normal direction: $pos_i \leftarrow pos_i + (1 + \text{slop})$ if $n_i > 0$, else $pos_i \leftarrow pos_i - \text{slop}$ [S2, unofficial].
  4. Apply the calculated position to the highlight mesh [S2, unofficial].
  5. Set rotation based on the normal axes: if $n_y \neq 0$, set $rotation.x = \pi/2$; if $n_x \neq 0$, set $rotation.y = \pi/2$ [S2, unofficial].
- **Parameters**:
  - `slop`: Z-fighting avoidance offset, calculated as $0.001 + 0.001 \times d$ [S2, unofficial].
- **Pitfalls**:
  - Z-fighting is avoided by the distance-dependent `slop` offset [S2, unofficial].
  - The rotation logic assumes axis-aligned faces; it sets X or Y rotation to $90^\circ$ based on normal components, which fails for non-axis-aligned geometry [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The Wireframe Block Highlighter is a common technique in voxel-based game development and debugging tools [G]. It draws a wireframe outline around a target voxel block using 12 LineRenderer components [S1, unofficial]. The method is often paired with raycasting to determine the target block and then rendered as a debug overlay [G].

## Sources
[S1] philip2012/voxel-forge, https://github.com/philip2012/voxel-forge, fetched 2026-10-27 (unofficial)
[S2] fenomas/noa, https://github.com/fenomas/noa, fetched 2026-10-26 (unofficial)
