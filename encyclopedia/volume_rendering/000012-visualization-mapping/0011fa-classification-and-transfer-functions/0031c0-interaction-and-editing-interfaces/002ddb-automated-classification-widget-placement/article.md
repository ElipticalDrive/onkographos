# Automated Classification Widget Placement

Also called: Automated Widget Placement

## Overview
Automated Classification Widget Placement is an interaction technique that automatically positions and sizes classification widgets within a multi-dimensional transfer function (TF) domain based on feedback from a data probe and the distribution of reprojected voxels [S1, book][S2]. It reduces the difficulty of manually configuring effective higher-dimensional transfer functions by tying widget geometry directly to the local data structure identified by the probe [S1, book][S2].

## How it works
**Inputs and Outputs**
*   **Input:** A data probe location in the TF domain, the probe's slider state (for rectangular widgets), and the set of voxels reprojected to the TF domain based on the probe's location [S1, book][S2].
*   **Output:** The position and dimensions of a classification widget (rectangular or triangular) in the TF domain [S1, book][S2].

**Data Structures**
*   **Data Probe:** A UI element that selects a point in the TF domain and provides interpolated TF values at its tip along with a slider value [S1, book][S2].
*   **Reprojected Voxels:** A set of points in the TF domain corresponding to volume voxels, whose distribution determines the widget's size [S1, book][S2].

**Steps**
1.  **Identify Probe Location:** Determine the data value queried by the data probe, denoted as $v_{\text{probe}}$ [S1, book][S2].
2.  **Retrieve Reprojected Voxels:** Identify the set of voxels $\mathcal{V}$ reprojected to the TF domain based on the current probe location [S1, book][S2].
3.  **Calculate Variance:** Compute the horizontal variance ($\sigma_h^2$) and vertical variance ($\sigma_v^2$) of the reprojected voxel locations in $\mathcal{V}$ [S1, book][S2].
4.  **Place Widget:**
    *   **Rectangular Widget:** Center the widget at the transfer function values interpolated at the data probe's tip, and set its size based on the data probe's slider value [S1, book][S2].
    *   **Triangular Widget:** Locate the widget horizontally at $v_{\text{probe}}$, and set its width and height based on $\sigma_h^2$ and $\sigma_v^2$ respectively [S1, book][S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def place_widget(probe, reprojected_voxels, widget_type):
    """
    Places a classification widget based on probe feedback and voxel distribution.
    Args:
        probe: Object with get_tip_tf_values(), get_slider_value(), and get_data_value().
        reprojected_voxels: List of (x, y) coordinates in TF domain.
        widget_type: 'rectangular' or 'triangular'.
    Returns:
        Dict with widget configuration.
    """
    if widget_type == 'rectangular':
        center_x, center_y = probe.get_tip_tf_values()
        slider_val = probe.get_slider_value()
        # Slider value maps to widget size; exact mapping unspecified [G]
        width = slider_val
        height = slider_val
        return {'type': 'rectangular', 'center': (center_x, center_y), 'size': (width, height)}
    elif widget_type == 'triangular':
        base_x = probe.get_data_value()
        if not reprojected_voxels:
            return {'type': 'triangular', 'base_x': base_x, 'width': 0, 'height': 0}
        x_coords = [v[0] for v in reprojected_voxels]
        y_coords = [v[1] for v in reprojected_voxels]
        mean_x = sum(x_coords) / len(x_coords)
        mean_y = sum(y_coords) / len(y_coords)
        var_h = sum((x - mean_x) ** 2 for x in x_coords) / len(x_coords)
        var_v = sum((y - mean_y) ** 2 for y in y_coords) / len(y_coords)
        # Width and height determined by horizontal and vertical variance [S1, book][S2]
        return {'type': 'triangular', 'base_x': base_x, 'width': var_h, 'height': var_v}
```

**Parameters**
*   **Slider Value:** Controls the rectangular widget size [S1, book][S2]. Typical values depend on the UI implementation [G].
*   **Variance Scaling:** Maps computed variance to widget dimensions. The sources state dimensions are "determined by" the variance but do not specify a scaling factor or whether standard deviation is used [G].

**Edge Cases and Pitfalls**
*   **Empty Voxels:** If no voxels are reprojected, variance is undefined. The implementation must handle this, e.g., by defaulting to zero size [G].
*   **Precision:** Variance calculations may suffer from numerical instability if voxel coordinates are large. Not given in the sources [G].
*   **Boundary Conditions:** Widgets may extend beyond the TF domain bounds. Clamping may be required. Not given in the sources [G].

## Subtopics

### Rectangular Widget Placement
A classification widget whose position is fixed to the probe tip and whose size is controlled by a slider [S1, book][S2]. It differs from triangular placement by relying on direct user input rather than statistical data variance [G]. Choose it when uniform scaling around a specific TF point is desired [G]. Link: Not provided in sources.

### Triangular Widget Placement
A classification widget positioned at the probe's data value with dimensions derived from reprojected voxel variance [S1, book][S2]. It differs from rectangular placement by adapting to local data spread rather than a fixed slider [G]. Choose it when the widget should reflect the statistical distribution of features in the TF domain [G]. Link: Not provided in sources.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of reprojected voxels, due to variance calculation [G].
*   **Memory Complexity:** $O(N)$ to store reprojected voxel coordinates [G].
*   **Strengths:** Reduces manual effort in creating higher-dimensional transfer functions by automating widget placement based on data feedback [S1, book][S2].
*   **Limitations:** Relies on accurate reprojected voxel distributions; may be sensitive to noise in the data probe location [G].
*   **When to Use:** When the user wants to quickly define a region of interest in the TF domain based on current probe feedback without manual adjustment [G].
*   **When Not to Use:** When precise, manual control over widget boundaries is required [G].

## Background
This method was described in the context of multi-dimensional transfer functions for volume rendering [S1, book][S2]. It is part of a broader effort to simplify the interaction with high-dimensional TFs by leveraging data probe feedback [S1, book][S2]. The technique was presented in works by Kniss et al. [S1, book][S2].

## Sources
[S1] Multi-Dimensional Transfer Functions for Volume Rendering, https://people.cs.uchicago.edu/~glk/pubs/pdf/Kniss-MultidimensionalTransferFunctions-VH-2005.pdf, fetched 2026-10-27 (book)
[S2] Interactive Volume Rendering Using Multi-Dimensional Transfer Functions, https://collections.lib.utah.edu/dl_files/d4/e4/d4e47bfc09e54eee9f532e4f22b17e9214f4c755.pdf, fetched 2026-10-27
