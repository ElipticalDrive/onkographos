# Saliency-based Opacity Modulation

Also called: Opacity Modulation via Spatial Importance, Saliency-guided Enhancement

## Overview
Saliency-based Opacity Modulation is a technique within the Importance-Driven Visualization Model that enhances volume visualization by dynamically adjusting voxel opacity based on computed spatial importance values [S1][S2, unofficial]. It solves the problem of visual clutter and occlusion by de-emphasizing less significant regions (making them transparent) and emphasizing salient features (boundaries and details) [S1][S2, unofficial]. It differs from [Voxel Saliency](7973-voxel-saliency.md) by focusing specifically on the modulation of opacity via spatial importance maps derived from intensity filtering, rather than viewpoint-dependent obscurance [S1][S2, unofficial].

## How it works
**Inputs:**
1.  Original volume dataset $V$ [S1][S2, unofficial].
2.  Original transfer function providing base opacity $A(z)$ and color $I(z)$ for each voxel $z$ [S1][S2, unofficial].
3.  Spatial Importance Map $\Delta D$, computed as the difference between the original volume and a low-pass filtered version (unsharp masking) [S2, unofficial].
4.  Parameters:
    *   $t_l$: Low threshold for absolute spatial importance [S2, unofficial].
    *   $t_h$: High threshold for absolute spatial importance [S2, unofficial].
    *   $k_l$: Modulation factor for importance $< t_l$ [S2, unofficial].
    *   $k_h$: Modulation factor for importance $> t_h$ [S2, unofficial].
    *   $\lambda$: Color modulation factor [S2, unofficial].

**Outputs:**
1.  Modulated opacity $A'(z)$ [S2, unofficial].
2.  Modulated color $I'(z)$ [S2, unofficial].

**Data Structures:**
*   **Spatial Importance Map:** A 3D scalar field of the same dimensions as the input volume, containing raw values or absolute values $|\Delta D(z)|$ normalized to $[0, 1]$ [S2, unofficial].

**Steps:**

1.  **Compute Spatial Importance:** Calculate the spatial importance map $\Delta D(z)$ for each voxel $z$ by subtracting a blurred version of the volume from the original [S2, unofficial].
2.  **Modulate Opacity:** Compute the new opacity $A'(z)$ using the absolute spatial importance $|\Delta D(z)|$ and the thresholds/factors [S2, unofficial]:
    $$
    A'(z) = \begin{cases} 
    A(z) \cdot k_l \cdot |\Delta D(z)| & \text{if } |\Delta D(z)| < t_l \\
    A(z) \cdot k_h \cdot |\Delta D(z)| & \text{if } |\Delta D(z)| > t_h \\
    A(z) & \text{otherwise}
    \end{cases}
    $$
    If $t_l = t_h$, the "otherwise" case is empty and all voxels are modulated [S2, unofficial].
3.  **Alternative Opacity Modulation (Thresholding):** Voxels with saliency below a threshold (e.g., 0.2) are set to zero opacity (transparent), while those above are preserved or doubled [S1].
4.  **Modulate Color (Optional):** Compute the new color $I'(z)$ using raw or absolute importance values [S2, unofficial]:
    *   Using raw values: $I'(z) = I(z) + \Delta D(z) \cdot \lambda$ [S2, unofficial].
    *   Using absolute values: $I'(z) = I(z) + |\Delta D(z)| \cdot \lambda$ [S2, unofficial].
5.  **Composite:** Render the volume using the modulated opacity $A'(z)$ and color $I'(z)$ [S1][S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def modulate_opacity_and_color(importance_map, base_opacity, base_color, 
                               t_l, t_h, k_l, k_h, lambda_factor, use_absolute_color=True):
    """
    Modulates opacity and color based on spatial importance.
    Assumes importance_map, base_opacity, and base_color are 3D lists of floats.
    """
    dx, dy, dz = len(importance_map), len(importance_map[0]), len(importance_map[0][0])
    modulated_opacity = [[[0.0 for _ in range(dz)] for _ in range(dy)] for _ in range(dx)]
    modulated_color = [[[0.0 for _ in range(dz)] for _ in range(dy)] for _ in range(dx)]

    for x in range(dx):
        for y in range(dy):
            for z in range(dz):
                raw_val = importance_map[x][y][z]
                abs_val = abs(raw_val)
                # Source [S2, unofficial] states |ΔD(z)| is normalized in [0, 1].
                # Implementation assumes the input importance_map is already normalized.
                # If not, normalization would be: abs_val = abs_val / max(abs(v) for row in importance_map for cell in row for v in cell)

                # Opacity Modulation
                if abs_val < t_l:
                    modulated_opacity[x][y][z] = base_opacity[x][y][z] * k_l * abs_val
                elif abs_val > t_h:
                    modulated_opacity[x][y][z] = base_opacity[x][y][z] * k_h * abs_val
                else:
                    modulated_opacity[x][y][z] = base_opacity[x][y][z]

                # Color Modulation
                delta = abs_val if use_absolute_color else raw_val
                modulated_color[x][y][z] = base_color[x][y][z] + delta * lambda_factor

    return modulated_opacity, modulated_color
```

**Parameters:**
*   $t_l, t_h$: Typical values depend on normalization. In [S2, unofficial], $t_l=1, t_h=1$ were used, though the formula assumes normalized $[0,1]$ for $|\Delta D(z)|$ [S2, unofficial].
*   $k_l, k_h$: Factors regulating modulation. In [S2, unofficial], $k_l$ varied from 0.5 to 5, and $k_h=1$ [S2, unofficial].
*   $\lambda$: Typical values for raw importance: -10, 0, 10, 20. For absolute importance: -5, 0, 5, 10 [S2, unofficial].
*   Threshold (alternative method): 0.2 [S1].

**Edge Cases and Pitfalls:**
*   **Color Darkening:** When using raw importance values with a positive $\lambda$, the image becomes darker because most importance values are negative [S2, unofficial].
*   **Reversed Effects:** When using absolute importance values, the darkening/brightening effects of $\lambda$ are reversed compared to raw values because all values are positive [S2, unofficial].
*   **Threshold Equality:** If $t_l = t_h$, the "otherwise" case in the opacity formula is empty, meaning all voxels are modulated [S2, unofficial].

## Subtopics

### [Radial Opacity Change](7140-radial-opacity-change.md)
Radial Opacity Change is an illustrative volume rendering technique that modulates voxel opacity based on radial distance from a reference point to create a focus+context effect during user interaction. It reveals inner structures by making peripheral voxels more transparent, inspired by the physics of viscous rotation.

### [Spatial Importance Map via Unsharp Masking](7928-spatial-importance-map-via-unsharp-masking.md)
This method computes a 3D spatial importance map by subtracting the original volume intensity values from a low-pass filtered (blurred) version of itself, effectively creating an unsharp mask. It captures salient boundary and separability information to modulate color and opacity in illustrative volume rendering, distinguishing itself from radiance-based saliency methods by relying solely on input intensity, which allows it to be computed as a preprocessing step independent of lighting and transfer functions.

### [Sparseness-based Color and Opacity Modulation](7932-sparseness-based-color-and-opacity-modulation.md)
Sparseness-based Color and Opacity Modulation is a technique in importance-driven volume rendering that enhances visual prominence by simultaneously adjusting color saturation and opacity based on a computed sparseness factor. Unlike methods that modify only opacity, this approach reduces the saturation of sparse objects toward gray while increasing their transparency, thereby revealing underlying data without causing misinterpretations due to inconsistent visual cues.

### [Smart Visibility](8437-smart-visibility.md)
Smart Visibility is a category of illustrative visualization techniques that extends traditional light-propagation-based visibility by incorporating high-level abstractions of human cognition, such as object relevance and viewer pre-knowledge. Unlike standard volume rendering which relies solely on optical depth and occlusion, Smart Visibility explicitly handles semantic importance to ensure relevant data remains visible even when geometrically occluded by less important structures.

### Saliency-based Color Modulation
Modulation of voxel color based on the spatial importance map to emphasize boundaries, using either raw importance values or absolute importance values [S2, unofficial]. The formula is $I' = I + \Delta D \cdot \lambda$ for raw values or $I' = I + |\Delta D| \cdot \lambda$ for absolute values, where $I$ is the original color, $\Delta D$ is the spatial importance, and $\lambda$ is a modulation factor [S2, unofficial]. Typical $\lambda$ values are -10, 0, 10, 20 for raw and -5, 0, 5, 10 for absolute values [S2, unofficial]. A pitfall is that with raw values and positive $\lambda$, the image becomes darker because most importance values are negative; with absolute values, darkening and brightening effects are reversed [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Effectively guides viewer attention to salient boundaries and details [S1][S2, unofficial]. It is viewpoint-independent when using spatial importance [S2, unofficial], but viewpoint-dependent when using obscurance-based saliency [S1].
*   **Limitations:** The quality depends heavily on the computation of the spatial importance map [S2, unofficial]. Raw importance values can lead to unintuitive color changes (darkening) if not handled correctly [S2, unofficial].
*   **When to use:** When highlighting structural boundaries and internal details is desired, either via viewpoint-dependent saliency [S1] or intensity-based spatial importance maps independent of lighting and transfer functions [S2, unofficial].

## Background
The method originates from the field of illustrative volume rendering and importance-driven visualization [S1][S2, unofficial]. It was developed as part of a framework to enhance volume visualization by emphasizing salient voxels and de-emphasizing less salient ones [S1][S2, unofficial]. The concept of using spatial importance maps derived from intensity filtering (unsharp masking) for color and opacity modulation was introduced in works such as "Interactive Volume Illustration Using Intensity Filtering" [S2, unofficial]. The broader context of obscurance-based rendering and viewpoint saliency was explored in "Obscurance-based Volume Rendering Framework" [S1].

## Sources
[S1] Obscurance-based Volume Rendering Framework, https://doi.org/10.2312/vg/vg-pbg08/113-120, fetched 2026-10-26
[S2] Interactive Volume Illustration Using Intensity Filtering, https://doi.org/10.2312/compaesth/compaesth10/051-058, fetched 2026-10-26 (unofficial)
