# Example-Based Volume Illustration

Also called: Color Transfer for Illustration, Example-Based Illustrative Visualization, Example-Based Rendering, Volume Illustration Using Wang Cubes

## Overview
Example-Based Volume Illustration is a non-photorealistic rendering technique that generates multiple illustrative styles (e.g., pen and ink, watercolor) by combining 3D pattern textures with color transfer from example images [S1][S2, unofficial]. It automates style transfer under the assumption of similar object distributions between the source example and target volume, simplifying user interaction compared to manual style definition [S2, unofficial].

## How it works
**Inputs:**
1. Target volume dataset $V$ (scalar field) [S2, unofficial].
2. Source example image $I_{src}$ (illustrative style reference) [S2, unofficial].
3. Optional segmentation mask $M$ (object IDs) or opacity thresholding [S1][S2, unofficial].

**Outputs:**
Rendered image with illustrative style applied to volume data [S1][S2, unofficial].

**Data Structures:**
*   **Wang Cubes:** 3D texture cubes indexed by a non-periodic index to share one cube tiling [S1].
*   **Cube Sets:** A collection of Wang Cube sets, where one set corresponds to a specific illustrative style or object [S1][S2, unofficial].
*   **Color Statistics:** Mean and standard deviation of color channels for the source image and target volume regions [S2, unofficial].

**Steps:**
1.  **Sampling:** The user selects a source example image $I_{src}$ representing the desired artistic style and samples the target volume $V$ to extract color/opacity statistics [S2, unofficial].
2.  **Color Transfer:** Apply a color transfer algorithm to map the color statistics of $I_{src}$ to the target volume data [S2, unofficial].
3.  **Texture Assignment:** Assign Wang Cube sets to the volume based on segmentation or opacity [S1][S2, unofficial].
    *   **Segmented Data:** If object IDs are available, assign one cube set per object ID [S2, unofficial].
    *   **Un-segmented Data:** If only opacity is available, assign cube sets based on opacity ranges [S2, unofficial].
    *   The cubes are tiled across the volume using the non-periodic index to avoid visible seams [S1].
4.  **Synthesis:** Render the volume using the transferred colors and the assigned Wang Cube textures [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def example_based_volume_illustration(volume_data, source_image, segmentation=None):
    # Step 1: Sampling
    src_mean, src_std = compute_color_statistics(source_image)
    initial_colors = map_volume_to_colors(volume_data)
    tgt_mean, tgt_std = compute_color_statistics(initial_colors)
    
    # Step 2: Color Transfer
    transferred_colors = transfer_color(initial_colors, src_mean, src_std, tgt_mean, tgt_std)
    
    # Step 3: Texture Assignment
    cube_assignment = assign_wang_cube_sets(volume_data, segmentation)
    
    # Step 4: Synthesis
    rendered_image = render_volume(transferred_colors, cube_assignment)
    return rendered_image

def compute_color_statistics(image):
    """Compute mean and standard deviation of color channels."""
    channels = [[], [], []]
    for pixel in image:
        for c in range(3):
            channels[c].append(pixel[c])
    mean = [sum(ch) / len(ch) for ch in channels]
    std = [(sum((x - m)**2 for x in ch) / len(ch))**0.5 for ch, m in zip(channels, mean)]
    return mean, std

def map_volume_to_colors(volume_data):
    """Map scalar volume values to initial RGB colors (e.g., grayscale)."""
    v_min, v_max = min(volume_data), max(volume_data)
    colors = []
    for v in volume_data:
        val = (v - v_min) / (v_max - v_min) if v_max != v_min else 0.0
        colors.append([val, val, val])
    return colors

def transfer_color(target_colors, src_mean, src_std, tgt_mean, tgt_std):
    """Transfer color statistics from source to target using standard normalization."""
    transferred = []
    for pixel in target_colors:
        new_pixel = []
        for c in range(3):
            normalized = (pixel[c] - tgt_mean[c]) / tgt_std[c] if tgt_std[c] != 0 else 0.0
            new_val = normalized * src_std[c] + src_mean[c]
            new_pixel.append(max(0.0, min(1.0, new_val)))
        transferred.append(new_pixel)
    return transferred

def assign_wang_cube_sets(volume_data, segmentation):
    """Assign Wang Cube sets based on segmentation or opacity ranges."""
    assignment = []
    if segmentation is not None:
        unique_ids = sorted(set(segmentation))
        for v_id in segmentation:
            assignment.append(unique_ids.index(v_id))
    else:
        v_min, v_max = min(volume_data), max(volume_data)
        num_sets = 4
        for v in volume_data:
            norm = (v - v_min) / (v_max - v_min) if v_max != v_min else 0.0
            assignment.append(int(norm * num_sets) % num_sets)
    return assignment

def render_volume(colors, cube_assignment):
    """Render volume using transferred colors and Wang Cube textures."""
    # Standard texture-based volume rendering or raycasting loop [G]
    # For each ray, accumulate color and opacity modulated by Wang Cube textures
    # Return 2D image array
    return [[0.0, 0.0, 0.0] for _ in range(100)]
```

**Parameters:**
*   **Wang Cube Size:** Not given in the sources.
*   **Color Space:** RGB or Lab space for color transfer [G].
*   **User Interaction:** Limited to sampling the source image and selecting illustration examples [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Assumption of Similar Object Distributions:** The method assumes that the source example and target volume have similar object distributions; if this assumption fails, automatic transfer may produce unnatural results [S2, unofficial].
*   **Segmentation Dependency:** For segmented data, accurate segmentation is required to assign cube sets correctly; for un-segmented data, opacity thresholds must be carefully chosen [S2, unofficial].
*   **Seamless Tiling:** The non-periodic index of Wang Cubes must be correctly implemented to avoid visible seams in the texture tiling [S1].

## Operating characteristics
*   **Time Complexity:** Rendering time depends on the volume resolution and the complexity of the Wang Cube texture lookup [G]. Color transfer is a one-time pre-processing step with complexity proportional to the number of pixels in the source image and volume data [S2, unofficial].
*   **Memory Complexity:** Storage for Wang Cube sets is required [G]. The method aims for less storage compared to storing multiple full-resolution illustrative volumes [S1].
*   **Strengths:** Simplifies user interaction by automating style transfer; supports multiple illustrative styles with minimal storage [S1][S2, unofficial].
*   **Limitations:** Relies on the assumption of similar object distributions between source and target; may not handle complex structural variations well [S2, unofficial].
*   **When to Use:** Suitable for medical illustration and scientific visualization where multiple illustrative styles are desired with minimal manual effort [S1][S2, unofficial].
*   **When Not to Use:** When the target volume has significantly different object distributions than the source example, automatic transfer may fail [S2, unofficial].

## Background
The method was developed in the context of interactive volume illustration systems for medicine and flows [S1]. It builds on previous work in color transfer between images (Reinhard et al. 2001) and transferring color to greyscale images (Wels et al. 2002) [S2, unofficial]. The use of Wang Cubes for texture-based volume rendering was introduced to enable multiple styles with less storage [S1]. The approach has been applied to medical anatomy, such as the hand and abdomen, and is part of a broader toolbox for illustrative visualization [S1][S2, unofficial].

## Sources
[S1] Volume illustration for medicine and flows, https://doi.org/10.1145/1185657.1185694, fetched 2026-10-28
[S2] Illustrative Visualization for Medicine and Science, https://doi.org/10.2312/egt.20061068, fetched 2026-10-26 (unofficial)
