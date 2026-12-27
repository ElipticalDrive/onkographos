# Incremental Bubble-Sort A-Buffer Blending

Also called: A-Buffer algorithm, incremental bubble-sort

## Overview
Incremental Bubble-Sort A-Buffer Blending is an alternative blending technique for stroke-based splatting that simulates tint blending by applying alpha blending to rendered patches with stronger influence for topmost fragments [S2]. It differs from standard A-Buffer implementations by dividing the sorting and blending execution across multiple frames to maintain interactivity, whereas standard A-Buffer has high complexity that compromises real-time performance [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Fragments (brush strokes) generated from point cloud data, defined by position, Gaussian parameters ($\sigma_x, \sigma_y$), amplitude, and color [S2].
*   **Output:** A final composited image where high-frequency noise is removed and boundary regions between colors are blended smoothly [S2].

**Data Structures:**
The method utilizes texture memory on the graphics card to implement the A-Buffer [S2]. The A-Buffer stores fragments that are sorted by depth during the bubble-sort process [S2]. Not given in the sources.

**Parameters:**
*   **Amplitude, $\sigma_x$, $\sigma_y$:** Values of the Gaussians that control the transparency component of the generated brush strokes [S2].
*   **Preset Iterations:** A threshold value determining the minimum number of bubble-sort iterations performed before the sorted data is used for final blending [S2].

**Algorithm Steps:**
1.  **Initialization:** Prepare the A-Buffer in texture memory [S2]. Initialize the system to perform Gaussian blur blending with Z-buffer occlusion as an interim step [S2].
2.  **Incremental Sorting:** Divide the execution of the bubble-sort algorithm across frames [S2].
3.  **Per-Frame Iteration:**
    a.  Perform one iteration of the bubble-sort algorithm, which orders exactly one new fragment [S2].
    b.  Identify the newly sorted fragment.
    c.  Calculate the alpha-blended color using this new fragment and the previously accumulated color [S2].
    d.  Store the result in the last position of the fragment array [S2].
4.  **Simplification:** By storing the blended result in the last position, subsequent frames simplify the color calculation operation to a simple mixing of two colors [S2].
5.  **Interim Rendering:** While the sorting is not yet complete, perform Gaussian blur blending with Z-buffer occlusion to provide a visually acceptable result [S2].
6.  **Final Blending:** Only use the fully sorted data after a preset amount of iterations has elapsed, ensuring a minimum amount of fragments are available to calculate a blended color of neighboring patches [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_frame(fragment_array, current_blended_color, iteration_count, preset_iterations):
    # Interim rendering: Gaussian blur blending with Z-buffer occlusion [S2]
    # [G] Standard rasterization step not detailed in sources
    interim_image = None

    # Incremental sorting: each iteration orders one new fragment [S2]
    bubble_sort_pass(fragment_array)

    # Use the newly sorted fragment to calculate alpha-blended color [S2]
    # Store result in the last position of the fragment array [S2]
    new_fragment = fragment_array[-1]
    current_blended_color = new_fragment.color * new_fragment.alpha + current_blended_color * (1.0 - new_fragment.alpha)

    # Simplify subsequent color calculation to mixing two colors [S2]
    iteration_count += 1
    if iteration_count >= preset_iterations:
        final_image = current_blended_color
    else:
        final_image = interim_image

    return final_image, current_blended_color, iteration_count

def bubble_sort_pass(fragments):
    # Standard bubble sort pass to order one fragment [S2]
    n = len(fragments)
    for i in range(n - 1):
        if fragments[i].depth > fragments[i + 1].depth:
            fragments[i], fragments[i + 1] = fragments[i + 1], fragments[i]
```

**Edge Cases and Pitfalls:**
*   **High-Frequency Noise:** High-frequency noise is removed even with high amplitude values and low sigma values (opaque brush) because the falloff of the Gaussian function is not instantaneous due to its continuity [S2].
*   **Interactivity vs. Complexity:** Standard A-Buffer has high complexity which compromises interactivity. The incremental approach mitigates this but requires careful tuning of the `preset_iterations` to balance quality and speed [S2].

## Operating characteristics
*   **Time Complexity:** The standard A-Buffer algorithm has high complexity [S2]. The incremental bubble-sort approach reduces the per-frame cost by dividing the sorting work across frames, with each frame performing only one iteration of bubble sort, which orders one new fragment [S2].
*   **Memory Complexity:** Relies on texture memory on the graphics card to implement the A-Buffer [S2]. Not given in the sources.
*   **Performance:** Designed to maintain interactivity during camera navigation or when applied to moving objects [S2].
*   **Strengths:** Simulates tint blending closely; removes high-frequency noise effectively; maintains interactivity through incremental processing [S2].
*   **Limitations:** Requires a preset number of iterations before final sorted data is used, potentially causing visual artifacts during rapid changes if the threshold is not met [S2].

## Background
This technique was developed as an alternative blending method for stroke-based splatting, a multi-resolution point cloud visualization technique [S2]. It was implemented to improve visualization quality, particularly for boundary regions between colors, by simulating the process of tint blending [S2]. The method was introduced in the paper "Stroke-based splatting: an efficient multi-resolution point cloud visualization technique" [S2]. The underlying A-Buffer concept adds an alpha channel to the Z-buffer to signify surface opacity and determines overlapping surface results by summing opacity values [S1, unofficial].

## Sources
[S1] DTIC ADA259586: Scientific Visualization of Volumetric Radar Cross Section Data, https://archive.org/details/DTIC_ADA259586, fetched 2026-10-26 (unofficial)
[S2] Stroke-based splatting: an efficient multi-resolution point cloud visualization technique, https://doi.org/10.1007/s00371-017-1420-7, fetched 2026-10-26
