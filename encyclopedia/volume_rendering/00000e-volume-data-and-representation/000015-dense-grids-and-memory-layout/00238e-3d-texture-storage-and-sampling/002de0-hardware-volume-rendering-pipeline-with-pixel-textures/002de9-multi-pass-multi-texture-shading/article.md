# Multi-Pass/Multi-Texture Shading

Also called: Hardware-accelerated Parallel Rendering Using Textures, Multi-Pass Shading, Multi-Texture Shading

## Overview
Multi-Pass/Multi-Texture Shading is a hardware-accelerated volume rendering method that utilizes multi-texturing capabilities to combine several volumetric textures (scalar data, gradient magnitude, gradient direction) with color palettes [S1, unofficial][S2]. It solves the problem of adding interactive shading to the hardware volume rendering pipeline by decoupling lighting and silhouette calculations from base opacity [S1, unofficial][S2]. Unlike standard photorealistic rendering, it distinguishes itself by employing two rendering passes per view-aligned polygon to handle tone shading and specular/silhouette contributions separately [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A volume dataset encoded in separate textures (VGH, Quantized Normals), view parameters, and light parameters.
*   **Outputs:** A final composited image with tone shading, silhouettes, and specular highlights.

**Data Structures:**
The method relies on specific 3D texture layouts defined by the hardware pipeline [S2]:
1.  **VGH Texture:** Encodes Data Value (V), Gradient Magnitude (G), and Second Derivative (H) in color components. Each quantity uses 8 bits [S2].
2.  **Quantized Normal (QN) Texture:** Encodes normal direction as a 16-bit unsigned short in two 8-bit color components [S2].
3.  **Dependent Textures:** VG Dependent Texture and H Dependent Texture used for classification [S2].
4.  **Normal Texture:** Used for shading [S2].

**Steps:**
1.  **Preparation:** Update the shade volume (Quantized Normals) after the volume has been rotated [S2].
2.  **First Pass (Tone Shading):**
    *   Execute a rendering pass using four texture units [S1, unofficial].
    *   The textures used are: VGH, VG Dependent Texture, H Dependent Texture, and the Normal texture [S2].
    *   Utilize the register combiner stage in the central box of the pipeline [S2].
    *   Render the tone-shaded volume [S1, unofficial].
3.  **Second Pass (Silhouette and Specular):**
    *   Re-render the volume once the shade volume is updated [S2].
    *   Execute a second pass to render silhouette and specular contributions [S1, unofficial].
    *   Combine results with the first pass [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_pass_shading(volume_data, view_params, light_params):
    # Step 1: Update shade volume after rotation
    # The shade volume (Quantized Normals) must be updated based on the new view orientation
    quantized_normals = compute_quantized_normals(volume_data, view_params)
    
    # Step 2: First Pass - Tone Shading
    # Use four texture units: VGH, VG Dependent, H Dependent, Normal
    # Utilize register combiner stage
    tone_shaded_image = render_pass(
        textures=[volume_data.vgh, volume_data.vg_dependent, 
                  volume_data.h_dependent, quantized_normals],
        stage="register_combiner",
        pass_type="tone_shading"
    )
    
    # Step 3: Second Pass - Silhouette and Specular
    # Re-render with updated shade volume
    silhouette_specular_image = render_pass(
        textures=[volume_data.vgh, volume_data.vg_dependent, 
                  volume_data.h_dependent, quantized_normals],
        stage="register_combiner",
        pass_type="silhouette_specular"
    )
    
    # Composite results
    final_image = composite(tone_shaded_image, silhouette_specular_image)
    return final_image
```

**Edge Cases and Pitfalls:**
*   **Normal Interpolation:** There is no efficient way to interpolate normals in hardware that avoids redundancy and truncation in the encoding [S2]. Therefore, nearest-neighbor interpolation is used for the pixel texture lookup of quantized normals [S2].
*   **Blend Stage:** The "Blend VG&H Color" stage is not usually executed since color is rarely varied along the second derivative axis [S2].
*   **Alpha Composition:** The "Multiply VG&H Alpha" stage is required because the 3D transfer function must be composed separately as a 2D x 1D transfer function [S2].

## Subtopics

### [Hardware-Accelerated Non-Photorealistic Volume Rendering](5847-hardware-accelerated-non-photorealistic-volume-rendering.md)
Hardware-Accelerated Non-Photorealistic (NPR) Volume Rendering is a parallel technique for the interactive visualization of scalar volume data, utilizing multi-texturing and paletted textures to apply tone shading, silhouettes, gradient-based enhancement, and depth cueing. It distinguishes itself from standard photorealistic hardware rendering by employing two rendering passes per view-aligned polygon to decouple lighting and silhouette calculations from base opacity, using paletted textures to map gradient directions to colors via hardware interpolation. Unlike pixel textures which filter prior to lookup, paletted textures filter after color lookup in RGBA space, enabling non-linear palette mappings with trilinear interpolation.

## Operating characteristics
*   **Time Complexity:** Two rendering passes are required per view, increasing rendering cost slightly but allowing for interactive shading [S2].
*   **Memory Complexity:** Requires storage for multiple volumetric textures (VGH, VG Dependent, H Dependent, Normal) [S1, unofficial][S2].
*   **Strengths:** Allows for complex non-photorealistic techniques and interactive shading using modern graphics card multi-texturing capabilities [S1, unofficial].
*   **Limitations:** Requires specific hardware support for multi-texturing and register combiners [S1, unofficial][S2]. Normal interpolation limitations require nearest-neighbor sampling [S2].
*   **When to use:** When interactive shading and non-photorealistic effects are needed on hardware that supports multi-texturing [S1, unofficial][S2].
*   **When not to use:** When simple photorealistic rendering is sufficient and hardware resources are limited [S2].

## Background
The method was proposed in [7] (cited in [S1, unofficial]) as a hardware-based volume renderer making extensive use of multi-texturing capabilities. It is described in detail in [S2] as a modification to the traditional hardware volume rendering pipeline to add interactive shading. The approach leverages the GeForce3 pipeline's four-way multi-texturing capability [S2].

## Sources
[S1] [PDF] Non-Photorealistic Volume Visualization, https://www.cg.tuwien.ac.at/courses/Seminar/SS2003/Ergebnisse/LangerCarolineArtnerMartin_NPVR.pdf, fetched 2026-10-26 (unofficial)
[S2] PDF Interactive Volume Rendering Using Multi-Dimensional Transfer Functions ..., https://collections.lib.utah.edu/dl_files/d4/e4/d4e47bfc09e54eee9f532e4f22b17e9214f4c755.pdf, fetched 2026-10-27
