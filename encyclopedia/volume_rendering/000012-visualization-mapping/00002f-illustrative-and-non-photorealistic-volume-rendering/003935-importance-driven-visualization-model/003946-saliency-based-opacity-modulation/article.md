# Saliency-based Opacity Modulation

Also called: Opacity Modulation via Spatial Importance, Saliency-guided Enhancement

## Overview
Saliency-based Opacity Modulation is an illustrative volume rendering technique that enhances visualization by modifying voxel opacity based on computed saliency values to guide viewer attention toward salient features [S1]. It sets itself apart from standard opacity transfer by dynamically scaling opacity using spatial importance maps, often employing thresholds to suppress background noise and amplify boundaries [S1][S2, unofficial]. It builds on [Illustrative and non-photorealistic volume rendering](40-illustrative-and-non-photorealistic-volume-rendering.md) [G].

## How it works
**Inputs and Outputs:**
- **Inputs:** Volume dataset $V$ with intensity values [S1][S2, unofficial]. Pre-computed spatial importance map $D$ (or saliency map $S$), where each voxel $z$ has a value $\Delta D(z)$ or $S(z)$ [S1][S2, unofficial]. Original transfer function defining base opacity $A(z)$ and color $I(z)$ [S1][S2, unofficial].
- **Outputs:** Modulated opacity $A'(z)$ and optionally modulated color $I'(z)$ for rendering [S1][S2, unofficial].

**Data Structures:**
- **Spatial Importance Map:** A 3D grid aligned with the volume data [S2, unofficial]. Values are typically normalized to $[0, 1]$ for absolute importance $|\Delta D(z)|$ [S2, unofficial].
- **Saliency Map:** A 3D grid of scalar values $S(p)$ representing voxel saliency [S1].

**Parameters:**
- **Saliency Threshold ($t_{saliency}$):** A scalar value below which voxels are made transparent. Typical value: $0.2$ [S1].
- **Low Threshold ($t_l$):** Threshold for low importance regions in absolute spatial importance [S2, unofficial].
- **High Threshold ($t_h$):** Threshold for high importance regions in absolute spatial importance [S2, unofficial].
- **Low Modulation Factor ($k_l$):** Factor applied to opacity for voxels with importance $< t_l$ [S2, unofficial].
- **High Modulation Factor ($k_h$):** Factor applied to opacity for voxels with importance $> t_h$ [S2, unofficial].
- **Color Modulation Factor ($\lambda$):** Factor for color modulation [S2, unofficial].

**Numbered Steps and Formulas:**
1. **Compute/Retrieve Saliency/Importance:** Obtain the saliency value $S(z)$ or absolute spatial importance $|\Delta D(z)|$ for each voxel $z$ [S1][S2, unofficial]. If using the method from [S1], saliency $S(p)$ is computed per viewpoint or pre-computed [S1]. If using [S2, unofficial], $|\Delta D(z)|$ is derived from an unsharp mask of the intensity data [S2, unofficial].
2. **Modulate Opacity:** Calculate the new opacity $A'(z)$ based on the chosen strategy [S1][S2, unofficial].
   - *Strategy A: Thresholding and Scaling (from [S1])*
     - If $S(z) < t_{saliency}$ (e.g., $0.2$), set $A'(z) = 0$ [S1].
     - If $S(z) \ge t_{saliency}$, set $A'(z) = A(z) \cdot S(z)$ or $A'(z) = A(z) \cdot 2 \cdot S(z)$ (if doubling is desired for most salient voxels) [S1].
   - *Strategy B: Piecewise Modulation with Absolute Importance (from [S2, unofficial])*
     - Let $|\Delta D(z)|$ be the normalized absolute spatial importance in $[0, 1]$ [S2, unofficial].
     - If $|\Delta D(z)| < t_l$: $A'(z) = A(z) \cdot k_l \cdot |\Delta D(z)|$ [S2, unofficial].
     - If $|\Delta D(z)| > t_h$: $A'(z) = A(z) \cdot k_h \cdot |\Delta D(z)|$ [S2, unofficial].
     - Otherwise: $A'(z) = A(z)$ [S2, unofficial].
3. **Modulate Color (Optional):** Calculate the new color $I'(z)$ using the spatial importance map [S2, unofficial].
   - *Raw Values:* $I'(z) = I(z) + \Delta D(z) \cdot \lambda$ [S2, unofficial].
   - *Absolute Values:* $I'(z) = I(z) + |\Delta D(z)| \cdot \lambda$ [S2, unofficial].
   - Typical $\lambda$ values: $-10, 0, 10, 20$ for raw values; $-5, 0, 5, 10$ for absolute values [S2, unofficial].
4. **Render:** Composite the volume using the modulated $A'(z)$ and $I'(z)$ [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def modulate_opacity_and_color(volume_data, importance_map, base_opacity_func, base_color_func, 
                               strategy='threshold', tl=1.0, th=1.0, kl=1.0, kh=1.0, 
                               saliency_threshold=0.2, lambda_factor=10.0):
    """
    Modulates opacity and color based on saliency/importance.
    """
    # Initialize output arrays with zeros
    modulated_opacity = [[[0.0 for _ in range(len(volume_data[0][0]))] for _ in range(len(volume_data[0]))] for _ in range(len(volume_data))]
    modulated_color = [[[0.0 for _ in range(len(volume_data[0][0]))] for _ in range(len(volume_data[0]))] for _ in range(len(volume_data))]
    
    for d in range(len(volume_data)):
        for h in range(len(volume_data[0])):
            for w in range(len(volume_data[0][0])):
                z = (d, h, w)
                base_a = base_opacity_func(z)
                base_i = base_color_func(z)
                
                if strategy == 'threshold':
                    saliency = importance_map[d][h][w]
                    if saliency < saliency_threshold:
                        modulated_opacity[d][h][w] = 0.0
                    else:
                        modulated_opacity[d][h][w] = base_a * saliency
                    modulated_color[d][h][w] = base_i
                        
                elif strategy == 'piecewise':
                    abs_importance = importance_map[d][h][w]
                    if abs_importance < tl:
                        modulated_opacity[d][h][w] = base_a * kl * abs_importance
                    elif abs_importance > th:
                        modulated_opacity[d][h][w] = base_a * kh * abs_importance
                    else:
                        modulated_opacity[d][h][w] = base_a
                    modulated_color[d][h][w] = base_i + abs_importance * lambda_factor
                    
    return modulated_opacity, modulated_color
```

**Edge Cases and Pitfalls:**
- **Precision:** Normalization of importance values to $[0, 1]$ is critical for the piecewise strategy [S2, unofficial].
- **Threshold Selection:** Choosing $t_{saliency}$ too high may remove important but less salient structures; too low may leave noise [S1].
- **Color Darkening:** When using raw importance values with positive $\lambda$, the image may become darker because most importance values are negative [S2, unofficial]. Using absolute values reverses this effect [S2, unofficial].

## Subtopics

### [Radial Opacity Change](7140-radial-opacity-change.md)
Modulates opacity based on radial distance from a reference point for focus+context.

### [Spatial Importance Map via Unsharp Masking](7928-spatial-importance-map-via-unsharp-masking.md)
Computes importance by subtracting a blurred volume from the original, capturing boundaries.

### [Sparseness-based Color and Opacity Modulation](7932-sparseness-based-color-and-opacity-modulation.md)
Adjusts both color saturation and opacity based on sparseness.

### [Smart Visibility](8437-smart-visibility.md)
Incorporates semantic importance and viewer pre-knowledge to handle occlusion.

### Saliency-based Color Modulation
Modulates voxel color based on the spatial importance map to emphasize boundaries [S2, unofficial]. It uses either raw importance values $\Delta D$ or absolute values $|\Delta D|$ [S2, unofficial]. The formula is $I' = I + \Delta D \cdot \lambda$ for raw values or $I' = I + |\Delta D| \cdot \lambda$ for absolute values, where $I$ is the original color and $\lambda$ is a modulation factor [S2, unofficial]. Typical $\lambda$ values are $-10, 0, 10, 20$ for raw values and $-5, 0, 5, 10$ for absolute values [S2, unofficial]. A pitfall is that with raw values and positive $\lambda$, the image becomes darker because most importance values are negative; with absolute values, darkening and brightening effects are reversed [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Depends on the computation of the saliency/importance map [S1][S2, unofficial].
- **Memory Complexity:** Requires storage for the volume data, the importance/saliency map, and the modulated transfer function parameters [S1][S2, unofficial].
- **Performance:** Enhances perceptibility of salient features by reducing occlusion from less important structures [S1].
- **Strengths:** Automated attention guidance; effective for emphasizing boundaries and internal structures [S1][S2, unofficial].
- **Limitations:** Requires a reliable saliency/importance computation method; threshold selection can be sensitive [S1][S2, unofficial].
- **When to use:** When the goal is to highlight specific features (e.g., boundaries, tumors) and suppress background noise [S1][S2, unofficial].

## Background
The method originates from work on obscurance-based volume rendering and interactive volume illustration [S1][S2, unofficial]. [S1] introduced the concept of using saliency to modulate opacity, analyzing obscurance functions and viewing directions [S1]. [S2, unofficial] extended this by introducing spatial importance maps derived from intensity filtering (unsharp masking) and detailed opacity and color modulation strategies using thresholds and factors [S2, unofficial]. It is used in medical visualization and scientific data exploration to improve the interpretability of complex volumetric data [S1][S2, unofficial].

## Sources
[S1] Obscurance-based Volume Rendering Framework, https://doi.org/10.2312/vg/vg-pbg08/113-120, fetched 2026-10-26
[S2] Interactive Volume Illustration Using Intensity Filtering, https://doi.org/10.2312/compaesth/compaesth10/051-058, fetched 2026-10-26 (unofficial)
