# Automated Classification Widget Placement

Also called: Automated Widget Placement

## Overview
Automated Classification Widget Placement is an interaction technique that automatically positions and sizes classification widgets within a multi-dimensional transfer function (TF) domain based on feedback from data probes and reprojected voxel distributions [S1, book][S2]. While classification widgets are usually set by hand, this method ties widget geometry to the distribution of reprojected voxels determined by the data probe location, reducing the difficulty of creating effective higher-dimensional transfer functions [S1, book][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A multi-dimensional transfer function domain (typically 2D, e.g., data value vs. gradient magnitude), a data probe location (defined by a tip position in the TF domain and a slider value), and the set of reprojected voxel locations corresponding to the probe's influence [G].
*   **Output:** The geometric parameters (center, width, height) for a classification widget (rectangular or triangular) placed in the TF domain [G].

**Data Structures:**
*   **Data Probe:** Provides a tip coordinate in the TF domain and a slider value that influences widget sizing [S1, book][S2].
*   **Reprojected Voxels:** A set of points $\{\mathbf{v}_i\}$ in the TF domain representing the transfer function values of voxels near the probe location [S1, book][S2].

**Steps:**
1.  **Identify Reprojected Voxels:** Determine the set of voxels whose data values fall within the range influenced by the data probe [S1, book][S2].
2.  **Calculate Statistics:** Compute the horizontal and vertical variance of the reprojected voxel locations in the TF domain [S1, book][S2]. Let $\sigma_h^2$ be the horizontal variance and $\sigma_v^2$ be the vertical variance [G].
3.  **Place Rectangular Widget:**
    *   **Center:** Set the center of the rectangle to the transfer function values interpolated at the data probe’s tip, $\mathbf{p}_{tip}$ [S1, book][S2].
    *   **Size:** Control the width and height of the rectangle using the data probe’s slider value [S1, book][S2].
4.  **Place Triangular Widget:**
    *   **Horizontal Location:** Set the horizontal position (e.g., x-coordinate) of the triangle to the data value queried by the probe [S1, book][S2].
    *   **Dimensions:** Set the width and height of the triangle based on the horizontal and vertical variance ($\sigma_h, \sigma_v$) of the reprojected voxel locations [S1, book][S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def place_widget(probe_tip, probe_slider, reprojected_voxels, widget_type):
    """
    Places a classification widget in the transfer function domain.
    
    Args:
        probe_tip: Tuple (x, y) representing the tip of the data probe in TF domain.
        probe_slider: Float representing the slider value controlling widget size.
        reprojected_voxels: List of tuples [(x1, y1), (x2, y2), ...] representing 
                            the TF values of voxels near the probe.
        widget_type: String, either 'rectangular' or 'triangular'.
        
    Returns:
        Widget parameters: Dictionary with keys 'center', 'width', 'height', etc.
    """
    if not reprojected_voxels:
        return {"error": "No reprojected voxels"}

    # Calculate horizontal and vertical variance of reprojected voxels
    xs = [v[0] for v in reprojected_voxels]
    ys = [v[1] for v in reprojected_voxels]
    
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    
    sigma_h2 = sum((x - mean_x)**2 for x in xs) / len(xs)
    sigma_v2 = sum((y - mean_y)**2 for y in ys) / len(ys)
    
    if widget_type == 'rectangular':
        # Center at probe tip
        center = probe_tip
        # Size controlled by slider; exact mapping not specified in sources
        return {
            "type": "rectangular",
            "center": center,
            "width": probe_slider,
            "height": probe_slider
        }
    elif widget_type == 'triangular':
        # Horizontal location at probe data value
        x_pos = probe_tip[0]
        # Width and height determined by variance; exact mapping not specified in sources
        return {
            "type": "triangular",
            "x_position": x_pos,
            "width": sigma_h2,
            "height": sigma_v2
        }
    else:
        return {"error": "Unknown widget type"}
```

**Parameters:**
*   **Slider Value:** Controls the size of the rectangular widget [S1, book][S2].
*   **Variance:** Determines the dimensions of the triangular widget [S1, book][S2].
*   **Typical Values:** Not given in the sources. [G]

**Edge Cases:**
*   **No Reprojected Voxels:** If no voxels are reprojected to the probe location, the widget cannot be placed meaningfully [G].
*   **Zero Variance:** If all reprojected voxels have identical TF values, variance is zero, resulting in a degenerate widget [G].

## Subtopics

### Rectangular Widget Placement
Centers the widget at the probe tip and scales it via a slider [S1, book][S2].

### Triangular Widget Placement
Positions the widget horizontally at the probe value and scales it by data variance [S1, book][S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Reduces the difficulty of creating effective higher-dimensional transfer functions [S1, book][S2].
*   **Limitations:** Not given in the sources. [G]
*   **When to Use:** Not given in the sources. [G]
*   **When Not to Use:** Not given in the sources. [G]

## Background
This method was introduced in the context of multi-dimensional transfer functions for volume rendering [S1, book][S2]. It addresses the complexity of manually defining widgets in higher-dimensional spaces by automating placement based on data feedback [S1, book][S2].

## Sources
[S1] PDF 9 Multi-Dimensional Transfer Functions for Volume Rendering, https://people.cs.uchicago.edu/~glk/pubs/pdf/Kniss-MultidimensionalTransferFunctions-VH-2005.pdf, fetched 2026-10-27 (book)
[S2] PDF Interactive Volume Rendering Using Multi-Dimensional Transfer Functions ..., https://collections.lib.utah.edu/dl_files/d4/e4/d4e47bfc09e54eee9f532e4f22b17e9214f4c755.pdf, fetched 2026-10-27
