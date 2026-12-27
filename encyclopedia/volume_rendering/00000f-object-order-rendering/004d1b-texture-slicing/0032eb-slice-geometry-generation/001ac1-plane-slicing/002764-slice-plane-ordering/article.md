# Slice Plane Ordering

Also called: Back-to-Front Alpha Blending, Slice Sorting

## Overview
Slice Plane Ordering is a rendering technique for slice-based volume rendering that dictates the draw order of geometric slices to ensure correct alpha blending of transparent data [S1, S2, unofficial]. It solves the problem of visual artifacts where transparent objects appear blended in front of obscured objects when rendered in arbitrary order [S1, unofficial]. Unlike view-oriented techniques that adapt slice geometry to the camera [1781-view-oriented-planes-technique.md], this method relies on sorting pre-generated planar slices along the viewing axis [S2, unofficial].

## How it works
**Inputs:**
*   `count`: Total number of slices [S2, unofficial].
*   `SIZE`: The physical extent of the volume along the slicing axis [S2, unofficial].
*   `position.z`: The camera's position along the slicing axis [S2, unofficial].

**Outputs:**
*   An ordered list of slices ready for GPU upload, ensuring back-to-front rendering relative to the camera [S2, unofficial].

**Data Structures:**
*   `ordered_slices`: A list storing tuples of `(world_position, slice_index)` [S2, unofficial].

**Parameters:**
*   **Alpha Test Threshold**: Fragments with alpha below this value are discarded [S2, unofficial]. Default example value is 0.1 [S2, unofficial].
*   **Depth Test**: Optional for occlusion handling; recommended if not using back-to-front sorting, or used in conjunction with it for optimization [S2, unofficial].
*   **Back-face Culling**: Must be disabled to ensure slices facing away from the camera are rendered, as volumes are often viewed from oblique angles [S2, unofficial].

**Steps:**
1. Initialize an empty list `ordered_slices` [S2, unofficial].
2. Iterate through slice indices $i$ from $0$ to $count-1$ [S2, unofficial]. Calculate world position: $pos = -SIZE/2 + SIZE \times i / (count-1)$ [S2, unofficial]. If $pos \ge position.z$, break the loop [S2, unofficial]. Append $(pos, i)$ to a temporary front list [S2, unofficial].
3. Iterate through slice indices $i$ from $count-1$ down to $0$ [S2, unofficial]. Calculate world position using the same formula [S2, unofficial]. If $pos < position.z$, break the loop [S2, unofficial]. Append $(pos, i)$ to a temporary back list [S2, unofficial].
4. Concatenate the back list followed by the front list to form `ordered_slices`, ensuring back-to-front rendering order [S2, unofficial].
5. Upload `ordered_slices` to the GPU buffer [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def order_slices(count, size, camera_z):
    if count < 2:
        return []  # Guard for degenerate input [G]
    ordered_slices = []
    front_slices = []
    back_slices = []
    
    # Collect slices in front of the camera (front-to-back traversal)
    for i in range(count):
        pos = -size / 2.0 + size * i / (count - 1)
        if pos >= camera_z:
            break
        front_slices.append((pos, i))
        
    # Collect slices behind the camera (back-to-front traversal)
    for i in range(count - 1, -1, -1):
        pos = -size / 2.0 + size * i / (count - 1)
        if pos < camera_z:
            break
        back_slices.append((pos, i))
        
    # Combine to ensure back-to-front rendering order
    ordered_slices = back_slices + front_slices
    return ordered_slices
```

**Edge Cases and Pitfalls:**
*   **Degenerate Input**: If $count=1$, the division $(count-1)$ causes a divide-by-zero error; a guard must check for this [G].
*   **Incorrect Order**: If depth testing is enabled but slices are not sorted back-to-front, or if back-face culling is enabled, parts of the volume may disappear or render incorrectly [S2, unofficial]. Specifically, slices facing away from the camera are culled if back-face culling is on [S2, unofficial].
*   **Alpha Blending**: If depth testing is disabled, the depth of slices does not occlude one another [S2, unofficial]. If slices are not sorted back-to-front, front slices may obscure back slices incorrectly, or if sorted front-to-back, back slices may overwrite front slices depending on the blending state [S2, unofficial].

## Subtopics

### Object Order for Transparency
A generalization of slice ordering for multiple distinct objects (e.g., skin, bones, organs) [S3, unofficial]. It ensures opaque objects are rendered first, followed by translucent objects in reverse order of desired transparency, and interleaved objects in an in-to-out order [S3, unofficial]. Incorrect order (e.g., rendering translucent skin before translucent bones) causes visual artifacts where objects rendered first are seen through later objects even if they should be occluded [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: Linear in the number of slices, as each slice is visited once during the sorting phase [S2, unofficial].
*   **Performance**: Sorting is performed on the CPU each frame or when the camera moves significantly [S2, unofficial].
*   **Strengths**: Ensures correct alpha blending for transparent volumes [S2, unofficial].
*   **Limitations**: Not necessary if all slices have the same color (only opacity varies), such as in 3D smoke visualization, but is critical for multi-color scenes like smoke and fire or elaborate lighting [S1, unofficial].
*   **When to use**: When rendering partially transparent volume data with varying colors or lighting [S1, S2, unofficial].
*   **When not to use**: When all slices have the same color and only opacity varies [S1, unofficial].

## Background
The concept originates from general computer graphics principles for handling transparency, where opaque objects are drawn first, followed by transparent objects back-to-front [S1, unofficial]. In the context of volume rendering, it was specifically applied to slice-based rendering in OpenGL to prevent inconsistent drawing of transparent slices [S1, S2, unofficial]. The technique is documented in technical references for fire dynamics visualization tools like Smokeview [S1, unofficial] and in community discussions on OpenGL volume rendering [S2, unofficial]. It is also related to broader object-order transparency handling in medical imaging illustrations [S3, unofficial].

## Sources
[S1] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume II : Technical Reference Guide, https://doi.org/10.6028/nist.sp.1017-2, fetched 2026-10-26 (unofficial)
[S2] Volume Rendering in OpenGL using 2D textures, https://stackoverflow.com/questions/44370174/volume-rendering-in-opengl-using-2d-textures, fetched 2026-10-27 (unofficial)
[S3] GMS | GMS Current Topics in Computer and Robot Assisted Surgery | Expressive anatomical illustrations based on scanned patien..., https://www.egms.de/static/de/journals/curac/2006-1/curac000009.shtml, fetched 2026-10-30 (unofficial)
