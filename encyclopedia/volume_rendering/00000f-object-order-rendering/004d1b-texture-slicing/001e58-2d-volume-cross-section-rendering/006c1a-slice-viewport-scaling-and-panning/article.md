# Slice Viewport Scaling and Panning

Also called: Slice Panning, Viewport Scaling

## Overview
Slice Viewport Scaling and Panning maps physical voxel spacing to screen pixels to maintain correct aspect ratio during zoom and pan operations in 2D volume cross-section rendering [S1, unofficial]. It ensures the rendered slice preserves physical proportions regardless of the display widget's dimensions, preventing distortion during interactive navigation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Widget dimensions (`width`, `height`), slice pixel dimensions (`pix.width()`, `pix.height()`), physical voxel spacing (`su`, `sv`, `sz`), slice axis identifier, current zoom factor (`zoom`), and pan offsets (`pan.x()`, `pan.y()`) [S1, unofficial].
*   **Outputs:** A target rectangle (`target`) defining the position and size of the rendered slice within the widget [S1, unofficial].

**Data Structures:**
*   `pan`: A 2D vector or struct containing `x` and `y` float offsets representing the translation of the view center relative to the widget center [G].
*   `target`: A rectangle struct with fields `x`, `y`, `width`, `height` [G].

**Steps:**
1.  **Determine Physical Dimensions:** If axis is 2 (axial), use spacing $(su, sv)$. If axis is 1 (coronal), use $(su, sz)$. If axis is 0 (sagittal), use $(sv, sz)$ [S1, unofficial]. Compute physical width $pw = pix.width() \times su$ and height $ph = pix.height() \times sv$ [S1, unofficial].
2.  **Calculate Scale Factor:** $scale = \min\left(\frac{width - 44}{pw}, \frac{height - 44}{ph}\right) \times zoom$ [S1, unofficial]. The constant 44 represents a fixed margin in pixels [S1, unofficial].
3.  **Calculate Target Rectangle:** Dimensions are $w = pw \times scale$ and $h = ph \times scale$ [S1, unofficial]. Position is centered on the widget with pan offset: $target.x = \frac{width - w}{2} + pan.x()$ and $target.y = \frac{height - h}{2} + pan.y()$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_slice_viewport(widget_width, widget_height, pix_width, pix_height, spacing, axis, zoom, pan_x, pan_y):
    sx, sy, sz = spacing
    
    if axis == 2:  # Axial
        su, sv = sx, sy
    elif axis == 1:  # Coronal
        su, sv = sx, sz
    elif axis == 0:  # Sagittal
        su, sv = sy, sz
    else:
        raise ValueError("Invalid axis")

    pw = pix_width * su
    ph = pix_height * sv

    margin = 44
    scale_x = (widget_width - margin) / pw
    scale_y = (widget_height - margin) / ph
    
    base_scale = min(scale_x, scale_y)
    scale = base_scale * zoom

    w = pw * scale
    h = ph * scale
    
    target_x = (widget_width - w) / 2 + pan_x
    target_y = (widget_height - h) / 2 + pan_y
    
    return {'x': target_x, 'y': target_y, 'width': w, 'height': h}
```

**Edge Cases and Pitfalls:**
*   **Negative Dimensions:** If `zoom` is negative or `pw`/`ph` are zero, the scale calculation produces invalid results; implementations should clamp `zoom > 0` and ensure spacing is non-zero [G].
*   **Margin Constraints:** If widget width or height is $\le 44$, the scale calculation yields negative or zero values; implementations should clamp or handle this case [G].
*   **Precision:** Floating-point precision issues may arise with very large physical dimensions or very small zoom factors; double precision is recommended for intermediate calculations [G].

## Subtopics

### Z Dimension Scaling Modes
A set of three modes for setting the z-component (height) of the view volume to prevent the image from appearing 2-D due to extreme vertical compression in large view volumes [S2, unofficial].

*   **Mode 1 (Equal Spacing):** Sets the minimum z value to a predefined environment value and the maximum z value to the minimum z value plus the view volume radius, forcing uniform scaling in all three directions [S2, unofficial]. This mode may position the view volume below many items of interest when the radius is small, or position all items in the bottom of the display volume when the radius is very large (100,000 to 500,000 meters) [S2, unofficial].
*   **Mode 2 (Constant Z Scaling):** Sets a constant defined maximum and minimum z value, keeping objects above the bottom of the volume regardless of radius and maintaining height position independence from radius [S2, unofficial].
*   **Mode 3 (Manual Control):** Allows the user to manually set the minimum and maximum z values of the view volume [S2, unofficial].

*   Modes with non-equal spacing in x/y compared to z lead to difficulties noticeable when the icon is rotated by the SIMNET rotation matrix [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per frame for viewport calculation, as it involves a fixed number of arithmetic operations [G].
*   **Memory Complexity:** $O(1)$, requiring only a few scalar variables for state (pan, zoom, dimensions) [G].
*   **Strengths:** Maintains physical aspect ratio, preventing distortion [S1, unofficial]. Simple to implement [G].
*   **Limitations:** The fixed margin (44 pixels) may not be suitable for all UI designs [S1, unofficial]. Does not handle 3D depth scaling automatically, requiring separate Z-mode handling [S2, unofficial].
*   **When to use:** Interactive 2D slice viewing where physical accuracy is important [G].
*   **When not to use:** When strict pixel-perfect mapping without margins is required, or when 3D depth perception is critical without additional Z-scaling logic [G].

## Background
This method originates from implementations in medical imaging and 3D visualization software [S1, S2, unofficial]. It addresses the challenge of mapping physical voxel data to screen pixels while allowing interactive navigation (zoom/pan) without distorting the anatomical or spatial relationships in the volume [S1, unofficial].

## Sources
[S1] kadmielp/MRI3D, https://github.com/kadmielp/MRI3D, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA258995: A User Interface to a True 3-D Display Device, https://archive.org/details/DTIC_ADA258995, fetched 2026-10-26 (unofficial)
