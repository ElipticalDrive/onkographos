# Multi-Variable Color Encoding

Also called: Four data channel rendering, Multi-channel Volume Rendering, RGB Channel Mapping

## Overview
Multi-variable color encoding is a technique for visualizing up to three independent scalar variables simultaneously by mapping each variable to a distinct color channel (Red, Green, Blue) within a single image, with support for a fourth variable rendered separately [S1, S2, unofficial]. It differs from [Classified Volume Rendering](3590-classified-volume-rendering.md) and [Levoy Classification](8317-levoy-classification.md), which discretize data into classes [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A multi-component volume dataset containing up to four scalar fields per voxel. The data must be merged into a single file structure where each component is accessible [S1, S2, unofficial].
*   **Output:** A 2D image where pixel colors represent the values of the input variables [S1, S2, unofficial].

**Data Structures:**
The source data is merged into a single file format using a preprocessing tool such as `VConv` from the Virvo software suite [S1, S2, unofficial]. Not given in the sources how the channels are laid out internally [G].

**Steps:**
1.  **Data Preparation:** Merge multiple scalar datasets into a single multi-channel data file using a preprocessing tool (e.g., `VConv`) [S1, S2, unofficial].
2.  **Channel Mapping:** Map the first variable to the Red channel, the second to the Green channel, and the third to the Blue channel [S1, S2, unofficial].
3.  **Fourth Channel Handling (Optional):** If a fourth variable is present, its color is set independently using three control dials, effectively allowing the user to define a specific color vector for this channel [S1, S2, unofficial].
4.  **Intensity Adjustment:** Apply gamma correction to each color channel independently to adjust intensity [S1, S2, unofficial].
5.  **Rendering:** Render the volume using either alpha blending or Maximum Intensity Projection (MIP) [S1, S2, unofficial].

**Formulas:**
Not given in the sources. The technique maps scalar values to color channels and modulates intensity via gamma dials [S1, S2, unofficial].

**Parameters:**
*   **Number of variables:** Up to three variables are mapped directly to RGB [S2, unofficial]. A fourth variable is supported but requires separate color setting [S1, unofficial].
*   **Gamma Dials:** Interactive controls for adjusting intensity per channel [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Modal Overlap:** If values from different modalities overlap significantly in the same voxels, it becomes difficult to distinguish which intensity corresponds to which variable [S1, unofficial].
*   **Precision:** The method relies on the user's ability to interpret mixed colors; precision in separation is limited by human color perception rather than data precision [S1, S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_multi_variable_volume(volume_data, gamma_r, gamma_g, gamma_b, fourth_channel_color, mode):
    """
    volume_data: 3D list of shape (X, Y, Z) where each element is a tuple (v1, v2, v3) or (v1, v2, v3, v4)
    gamma_r, gamma_g, gamma_b: float intensity multipliers per channel
    fourth_channel_color: tuple (r, g, b) for the 4th variable
    mode: 'alpha_blend' or 'mip'
    """
    X, Y, Z = len(volume_data), len(volume_data[0]), len(volume_data[0][0])
    output_image = [[None for _ in range(Y)] for _ in range(X)]

    for x in range(X):
        for y in range(Y):
            r_acc, g_acc, b_acc = 0.0, 0.0, 0.0
            alpha_acc = 0.0

            for z in range(Z):
                v = volume_data[x][y][z]
                r_val, g_val, b_val = v[0], v[1], v[2]

                # Apply gamma intensity adjustment per channel
                r_out = r_val * gamma_r
                g_out = g_val * gamma_g
                b_out = b_val * gamma_b

                # [G] Standard front-to-back compositing from parent article
                if mode == 'mip':
                    r_acc = max(r_acc, r_out)
                    g_acc = max(g_acc, g_out)
                    b_acc = max(b_acc, b_out)
                else:
                    opacity = 1.0  # [G] Constant opacity as source does not specify transfer function
                    r_acc = r_acc + (1.0 - alpha_acc) * r_out * opacity
                    g_acc = g_acc + (1.0 - alpha_acc) * g_out * opacity
                    b_acc = b_acc + (1.0 - alpha_acc) * b_out * opacity
                    alpha_acc += (1.0 - alpha_acc) * opacity

            if mode == 'mip':
                output_image[x][y] = (r_acc, g_acc, b_acc)
            else:
                output_image[x][y] = (r_acc, g_acc, b_acc)
    return output_image
```

## Operating characteristics
*   **Time Complexity:** Real-time interaction is supported due to the use of pixel shaders for gamma adjustments and rendering [S1, S2, unofficial].
*   **Memory Complexity:** Requires storing all channels in memory [S1, unofficial]. Generating animations for large datasets (e.g., 128x128x100 with 48 time steps) is constrained by available hardware memory [S1, unofficial].
*   **Strengths:** Allows simultaneous visualization of multiple variables; interactive intensity control per channel; real-time performance [S1, S2, unofficial].
*   **Limitations:** Ambiguity when modalities overlap; requires user experience to interpret mixed colors; limited to four variables [S1, S2, unofficial].
*   **When to use:** When visualizing multi-modal data (e.g., ice, rain, snow) where distinct variables need to be seen simultaneously [S1, S2, unofficial].
*   **When not to use:** When variables have significant spatial overlap and precise separation is required [S1, S2, unofficial].

## Background
This technique was developed for the Brown University's Cave immersive virtual environment and presented in the IEEE Visualization 2004 Contest [S1, S2, unofficial]. It was designed to allow users to explore volume data like hurricane datasets with real-time interaction and head-tracked stereo viewing [S1, unofficial]. The software utilized pixel shaders to enable immediate visual feedback for changes in color mapping and opacity [S1, S2, unofficial].

## Sources
[S1] IEEE Visualization 2004 Contest: User Friendly Volume Data Set Exploration in the Cave, http://vis.computer.org/vis2004contest/brown/, fetched 2026-10-28 (unofficial)
[S2] IEEE Visualization 2004 Contest: User Friendly Volume Data Set Exploration in the Cave, http://web.eng.ucsd.edu/~jschulze/projects/vis04-contest/, fetched 2026-10-28 (unofficial)
