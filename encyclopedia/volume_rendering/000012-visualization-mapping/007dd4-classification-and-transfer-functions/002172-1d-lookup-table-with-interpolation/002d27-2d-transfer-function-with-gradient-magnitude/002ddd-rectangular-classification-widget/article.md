# Rectangular Classification Widget

Also called: General Transfer Function Widget

## Overview
The Rectangular Classification Widget is an interactive tool for defining general transfer functions for scalar data that lacks clear material boundaries [S1, S2]. It operates in the two visible dimensions of data value and gradient magnitude, allowing users to define regions of interest via a resizable rectangle [S1, S2]. Unlike triangular widgets which emphasize surfaces, this widget supports flexible opacity falloffs (ellipsoidal, linear ramps, tents, or pyramids) while maintaining constant color within the defined region [S1, S2].

## How it works
### Inputs and Outputs
*   **Input:** A 2D transfer function domain defined by scalar data value ($v$) and gradient magnitude ($g$) [S1, S2].
*   **Output:** A transfer function mapping $(v, g)$ to color ($C$) and opacity ($\alpha$) [S1, S2].

### Data Structures
The widget is defined by a rectangular region in the $(v, g)$ plane [S1, S2].
*   **Rectangle:** Defined by minimum and maximum bounds for value ($v_{min}, v_{max}$) and gradient magnitude ($g_{min}, g_{max}$) [S1, S2].
*   **Top Bar:** A control element associated with the rectangle, used for translation [S1, S2].
*   **Resize Handles:** Two "balls" (control points) located at the top-right and bottom-left corners of the rectangle, used for resizing [S1, S2].

### Steps
1.  **Define Region:** The user positions a rectangle in the 2D transfer function domain spanning specific ranges of data values and gradient magnitudes [S1, S2].
2.  **Translate:** The entire widget is moved freely in the two visible dimensions by dragging the top bar [S1, S2].
3.  **Resize:** The dimensions of the rectangular region are adjusted using the balls at the top-right and bottom-left corners [S1, S2].
4.  **Assign Color:** Color is assigned as a constant value for all points within the rectangular region [S1, S2].
5.  **Assign Opacity:** Opacity is determined based on the position within the rectangle, using one of the following falloff modes [S1, S2]:
    *   **Constant:** Opacity remains uniform across the rectangle [S1, S2].
    *   **Quadratic (Ellipsoid):** Opacity falls off quadratically, forming an ellipsoid shape where the axes correspond to the rectangle’s aspect ratio [S1, S2].
    *   **Linear (Ramp, Tent, Pyramid):** Opacity falls off linearly from the center or edges [S1, S2].

### Formulas
The sources describe the opacity behavior textually but do not provide explicit mathematical formulas for the falloffs [S1, S2]. Not given in the sources.

### Parameters
*   **$\alpha_{max}$:** Maximum opacity (typically 1.0) [G].
*   **Color:** Constant value assigned to the region [S1, S2].

### Edge Cases and Pitfalls
*   **Third Dimension:** The widget operates in the two visible dimensions of data value and gradient magnitude [S1, S2]. Using the third dimension of the transfer function domain (the second derivative of the scalar data) requires additional controls not provided by the widget itself [S1, S2].
*   **Boundary Definition:** The rectangular region defines where opacity and color are applied [S1, S2].

## Subtopics

### Sheared Triangular Classification Widget
A classification widget based on Levoy's iso-contour function but with added degrees of freedom, specifically shearing along the data value axis to emphasize higher values at higher gradients [S3]. It is used to accurately follow the center of boundaries between materials with narrow value distributions (e.g., soft tissue) and wide value distributions (e.g., bone) [S3].

## Operating characteristics
Not given in the sources.

## Background
The Rectangular Classification Widget was introduced in the context of interactive volume rendering using multi-dimensional transfer functions [S1, S2]. It was developed to address the limitation of triangular widgets, which are effective for visualizing surfaces but less suitable for data without clear boundaries [S1, S2]. The research focused on visualizing boundaries between material regions, often using the second derivative to emphasize regions where the second derivative magnitude is small or zero [S1, S2].

## Sources
[S1] PDF Interactive Volume Rendering Using Multi-Dimensional Transfer Functions ..., https://publications.sci.utah.edu/publications/jmk01/simian-paper.pdf, fetched 2026-10-27
[S2] PDF Interactive Volume Rendering Using Multi-Dimensional Transfer Functions ..., https://collections.lib.utah.edu/dl_files/d4/e4/d4e47bfc09e54eee9f532e4f22b17e9214f4c755.pdf, fetched 2026-10-27
[S3] Multidimensional Transfer Functions for Interactive Volume ..., https://www.academia.edu/5403340/Multidimensional_Transfer_Functions_for_Interactive_Volume_Rendering, fetched 2026-11-01
