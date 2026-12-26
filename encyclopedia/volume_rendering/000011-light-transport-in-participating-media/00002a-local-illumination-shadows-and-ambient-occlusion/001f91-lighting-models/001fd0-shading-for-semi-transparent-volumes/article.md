# Shading for Semi-Transparent Volumes

Also called: Local diffuse illumination for semi-transparent volumes, Semi-transparent volume shading with local diffuse illumination, Shaded semi-transparent volume rendering

## Overview
This method enables local diffuse illumination for semi-transparent volume rendering by utilizing multi-stage rasterization hardware (specifically register combiners) to compute lighting in a single pass [S1, unofficial][S2]. It solves the problem of achieving interactive frame rates for shaded volumes on early PC hardware by offloading the dot product calculation to fixed-function units [S1, unofficial][S2]. It differs from isosurface shading by using alpha blending instead of alpha testing, and from methods requiring 3D textures or multi-pass techniques by sacrificing real trilinear interpolation to fit gradient and color data into separate 2D textures [S1, unofficial][S2].

## How it works
### Inputs and Outputs
**Inputs:**
1. **Gradient Texture (Texture 0):** An RGB texture storing the voxel gradient vectors $\nabla V$ [S1, unofficial][S2].
2. **Color/Opacity Texture (Texture 1):** An RGBA or paletted texture storing per-voxel ambient color $C_{ambient}$ in RGB and opacity $\alpha$ in the Alpha channel [S1, unofficial][S2].
3. **Light Direction:** A uniform vector $\mathbf{l}$ representing the direction to the light source [S1, unofficial][S2].
4. **Diffuse Color:** A uniform color $C_{diffuse}$ [S1, unofficial][S2].

**Outputs:**
* A rendered image with semi-transparent shading, where each fragment's color includes ambient and diffuse contributions based on the local gradient [S2].

### Data Structures
The method requires two distinct texture units bound to 2D textures to bypass the hardware limit of two simultaneous input textures [S1, unofficial][S2].

* **Texture 0 (Gradient):**
    * Format: RGB.
    * Content: $\nabla V_x, \nabla V_y, \nabla V_z$.
    * Interpolation: Hardware trilinear interpolation is not performed jointly with color data because the gradient must be sampled separately from the color/opacity texture [S1, unofficial][S2].
* **Texture 1 (Color/Opacity):**
    * Format: RGBA or paletted RGB + Alpha.
    * Content: $C_{ambient}$ (RGB), $\alpha$ (Alpha).
    * Note: If paletted, the RGB channels act as indices into a color lookup table, allowing per-voxel ambient color specification without consuming extra texture memory bandwidth [S1, unofficial][S2].

### Numbered Steps
1. **Texture Binding:** Bind the gradient data to Texture Unit 0 and the color/opacity data to Texture Unit 1 [S1, unofficial][S2].
2. **Combiner Stage 0 (Dot Product):** Configure the first register combiner stage to compute the dot product between the light direction and the gradient [S2].
    * Input A: Texture 0 (Gradient $\nabla V$) [S1, unofficial].
    * Input B: Light Direction $\mathbf{l}$ [S1, unofficial].
    * Input C: Zero [S1, unofficial].
    * Operation: $P = \nabla V \cdot \mathbf{l}$ [S1, unofficial][S2].
    * Output: $P$ is passed to the next stage [S1, unofficial].
3. **Final Combiner (Shading):** Configure the final combiner to mix the ambient color and the diffuse contribution [S1, unofficial].
    * Input A: Dot Product $P$ from Stage 0 [S1, unofficial].
    * Input B: Diffuse Color $C_{diffuse}$ [S1, unofficial].
    * Input C: Zero [S1, unofficial].
    * Input D: Texture 1 (Ambient Color $C_{ambient}$) [S1, unofficial].
    * Operation: $C_{final} = P \cdot C_{diffuse} + C_{ambient}$ [S1, unofficial][S2].
4. **Alpha Blending:** Enable alpha blending using the $\alpha$ channel from Texture 1 to composite fragments into the frame buffer [S1, unofficial][S2].
5. **Rendering:** Render the volume slices or ray-casted fragments through the configured pipeline [S1, unofficial][S2].

### Formulas
* Dot product: $P = \nabla V \cdot \mathbf{l}$ [S1, unofficial][S2].
* Hardware combiner equation: $C_{out} = A \cdot B + (1 - A) \cdot C + D$ [S1, unofficial].
* Mapped to this method: $A = P$, $B = C_{diffuse}$, $C = \mathbf{0}$, $D = C_{ambient}$ [S1, unofficial].
* Resulting color: $C_{final} = P \cdot C_{diffuse} + C_{ambient}$ [S1, unofficial][S2].

### Parameters and Typical Values
* **Light Direction $\mathbf{l}$:** Normalized direction vector [S1, unofficial].
* **Diffuse Color $C_{diffuse}$:** Typically white $(1,1,1)$ or the light source color [S1, unofficial].
* **Ambient Color $C_{ambient}$:** Per-voxel, stored in Texture 1 RGB [S1, unofficial].
* **Opacity $\alpha$:** Per-voxel, stored in Texture 1 Alpha channel [S1, unofficial].

### Edge Cases and Pitfalls
1. **Loss of Trilinear Interpolation:** The primary limitation is that real trilinear interpolation of the volume data is not possible because the gradient and color/opacity data must reside in separate textures, and the hardware only supports two input textures at a time [S1, unofficial][S2]. This results in limited image quality compared to methods using 3D textures or multi-pass techniques [S1, unofficial][S2].
2. **No Per-Voxel Ambient Color with Trilinear Interpolation:** If one attempts to keep trilinear interpolation, the RGB channels are used for the gradient vector and the Alpha channel for opacity [S2]. This leaves no channel for per-voxel ambient color, forcing the use of a globally defined ambient color [S2].
3. **Hardware Limits on Signed Vectors:** Early hardware required workarounds for signed vector components (gradients) [S2]. This method leverages hardware support for signed vectors, avoiding large-scale workarounds [S2].
4. **Limited Lighting:** The described single-pass setup supports one diffuse light source efficiently [S1, unofficial]. A second colored light source can be computed using unused registers C and D of the first combiner stage, but this requires sacrificing either trilinear interpolation or separate ambient/diffuse color specification [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot_product(v1, v2):
    """Computes the scalar dot product of two 3D vectors."""
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def combine_rgb(A, B, C, D):
    """Simulates the hardware combiner formula: A*B + (1-A)*C + D.
    A is a scalar (dot product), B and D are RGB tuples, C is zero."""
    return tuple(A*B[i] + D[i] for i in range(3))

def render_volume_slice(gradient_texture, color_opacity_texture, light_direction, diffuse_color):
    # 1. Bind textures to hardware units (simulated by direct sampling)
    gradient = gradient_texture.sample()
    ambient_color = color_opacity_texture.sample_rgb()
    alpha = color_opacity_texture.sample_alpha()
    
    # 2. Combiner Stage 0: Dot product
    # Input A = gradient, Input B = light_direction, Input C = (0,0,0)
    dot = dot_product(gradient, light_direction)
    
    # 3. Final Combiner: Shading
    # Input A = dot, Input B = diffuse_color, Input C = (0,0,0), Input D = ambient_color
    final_color = combine_rgb(dot, diffuse_color, (0.0, 0.0, 0.0), ambient_color)
    
    # 4. Alpha blending is handled by the hardware pipeline using the sampled alpha
    return final_color, alpha
```

## Operating characteristics
* **Time Complexity:** Single-pass rendering [S1, unofficial][S2]. The dot product is computed in hardware, avoiding CPU-side calculations for lighting [S1, unofficial][S2].
* **Memory Complexity:** Requires two texture units [S1, unofficial][S2]. Memory requirements are similar to isosurface algorithms if paletted textures are used for color [S1, unofficial][S2].
* **Measured Performance:** On a GeForce 256 with a 600×600 viewport: 128×128×64 → 22.5 fps, 256×256×128 → 4.1 fps, 256×256×256 → 2.0 fps [S1, unofficial].
* **Strengths:** Interactive frame rates achieved via single-pass rendering; hardware-supported dot products; no large-scale workarounds for signed vectors [S1, unofficial][S2].
* **Limitations:** Limited image quality due to missing real trilinear interpolation; limited to one primary diffuse light source in the basic configuration; hardware-dependent (relies on register combiners) [S1, unofficial][S2].
* **When to Use:** When interactive performance is required on hardware with register combiners and limited texture units, and high-fidelity interpolation is secondary [S1, unofficial][S2].
* **When Not to Use:** When high-quality trilinear interpolation is critical, or when multiple complex light sources are needed without multi-pass rendering [S1, unofficial][S2].

## Background
This technique was developed for interactive volume rendering on standard PC graphics hardware in the early 2000s [S1, unofficial][S2]. It builds on the fast algorithm for displaying isosurfaces, adapting it for semi-transparent volumes by replacing alpha testing with alpha blending [S1, unofficial][S2]. The method was proposed as an alternative to implementations that required multi-pass rendering or complex workarounds for signed vectors [S1, unofficial][S2]. It anticipates future hardware improvements such as higher numbers of texturing units or native 3D-texturing capabilities [S1, unofficial][S2].

## Sources
[S1] Interactive Volume Rendering On PC Hardware (PDF), http://gd.tuwien.ac.at/visual/OpenQVis/Publ.2000.5.pdf, fetched 2026-10-27 (unofficial)
[S2] Interactive Volume Rendering on Standard PC Graphics ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/VolVisforPCHardware.pdf, fetched 2026-10-28
