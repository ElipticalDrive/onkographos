# RGB Cube AVIP

Also called: AVIPRGB

## Overview
RGB Cube AVIP is a direct volume ray casting technique that maps the 3D spatial coordinates of the current voxel directly to the RGB color channels during the accumulation process, providing a qualitative visualization of spatial and spectral coordinates [S1]. It sets itself apart from standard transfer functions by eliminating the need for a scalar-to-color mapping; instead, the geometry of the volume dictates the color, allowing the viewer to perceive the 3D structure and position of data within the volume through color alone [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The spatial location of the current voxel along the ray ($loc = (x, y, z)$), the scalar voxel value ($val$), the accumulated fragment state ($tempFrag$), and a weighting factor ($k$) [S1].
*   **Output:** The updated accumulated fragment ($tempFrag$) containing the blended color and opacity [S1].

**Data Structures:**
*   $tempFrag$: A structure or vector containing color components ($r, g, b$) and an alpha component ($a$).
*   $loc$: A 3D coordinate vector $(x, y, z)$ representing the current position in the volume.
*   $val$: The scalar value of the voxel at $loc$.
*   $k$: An arbitrary weighting factor controlling opacity contribution [S1].
*   $minVal$: An arbitrary small value greater than 0, used to prevent division by zero or numerical instability [S1].

**Parameters:**
*   $k$: Weighting factor. Value not specified in sources [G].
*   $minVal$: Small positive constant. Value not specified in sources [G].
*   Termination threshold: 0.99. If accumulated alpha exceeds this, the ray is terminated [S1].

**Algorithm Steps:**
1.  **Color Mapping:** Map the spatial coordinates to the color channels:
    *   $color.r \leftarrow loc.z$
    *   $color.g \leftarrow loc.y$
    *   $color.b \leftarrow loc.x$
    [S1]
2.  **Alpha Calculation:**
    *   Retrieve the current accumulated alpha: $\alpha_1 \leftarrow tempFrag.a$ [S1].
    *   Calculate the new alpha contribution: $\alpha_2 \leftarrow val \times k \times (1 - \alpha_1)$ [S1].
    *   Calculate the new total alpha: $\alpha \leftarrow \max(\alpha_1 + \alpha_2, minVal)$ [S1].
3.  **Color Blending:** Update the color component of $tempFrag$ by blending the previous color with the new voxel color, weighted by their respective alpha contributions relative to the new total alpha:
    $$ tempFrag \leftarrow tempFrag \times \frac{\alpha_1}{\alpha} + colour \times \frac{\alpha_2}{\alpha} $$
    [S1]
4.  **Alpha Update:** Update the alpha channel of the fragment:
    $$ tempFrag.a \leftarrow \alpha $$
    [S1]
5.  **Termination Check:** If $\alpha > 0.99$, set the ray iteration flag $i$ to $N$ (indicating the end of the ray) and return $tempFrag$ [S1].
6.  **Return:** If the ray is not terminated, return $tempFrag$ to continue accumulation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rgb_cube_avip(ray_origin, ray_direction, volume_min, volume_max, volume_data, step_size, k, min_val):
    # Initialize accumulated fragment to black/zero
    temp_frag = {'r': 0.0, 'g': 0.0, 'b': 0.0, 'a': 0.0}
    t = 0.0
    while temp_frag['a'] <= 0.99:
        # Current location along ray
        loc = (ray_origin[0] + t * ray_direction[0],
               ray_origin[1] + t * ray_direction[1],
               ray_origin[2] + t * ray_direction[2])
        
        # Check if loc is inside volume bounds
        if not (volume_min[0] <= loc[0] <= volume_max[0] and
                volume_min[1] <= loc[1] <= volume_max[1] and
                volume_min[2] <= loc[2] <= volume_max[2]):
            t += step_size
            continue
            
        # Sample voxel value (nearest-neighbor indexing)
        idx = (int(loc[0] - volume_min[0]), int(loc[1] - volume_min[1]), int(loc[2] - volume_min[2]))
        val = volume_data[idx[0]][idx[1]][idx[2]]
        
        # 1. Map spatial coordinates to RGB color
        # Normalize loc to [0, 1] for RGB mapping [G]
        norm_loc = ((loc[0] - volume_min[0]) / (volume_max[0] - volume_min[0]),
                    (loc[1] - volume_min[1]) / (volume_max[1] - volume_min[1]),
                    (loc[2] - volume_min[2]) / (volume_max[2] - volume_min[2]))
        color_r = norm_loc[2]
        color_g = norm_loc[1]
        color_b = norm_loc[0]
        
        # 2. Alpha calculation
        alpha1 = temp_frag['a']
        alpha2 = val * k * (1.0 - alpha1)
        alpha = max(alpha1 + alpha2, min_val)
        
        # 3. Color blending
        temp_frag['r'] = temp_frag['r'] * (alpha1 / alpha) + color_r * (alpha2 / alpha)
        temp_frag['g'] = temp_frag['g'] * (alpha1 / alpha) + color_g * (alpha2 / alpha)
        temp_frag['b'] = temp_frag['b'] * (alpha1 / alpha) + color_b * (alpha2 / alpha)
        
        # 4. Update alpha
        temp_frag['a'] = alpha
        
        # 5. Termination check
        if alpha > 0.99:
            break
            
        t += step_size
    return temp_frag
```

**Edge Cases and Pitfalls:**
*   **Precision:** The use of $minVal$ prevents division by zero in the blending step if both $\alpha_1$ and $\alpha_2$ are zero or extremely small [S1].
*   **Boundaries:** The method assumes $loc$ coordinates are normalized to $[0, 1]$ to fit within the RGB color space; raw world or voxel coordinates must be scaled by volume bounds before mapping [G].
*   **Qualitative Nature:** This method provides no quantitative color mapping (no color bar); it is purely for structural visualization [S1].

## Subtopics

### First moment-inspired AVIP
A variant of AVIP0 where the color is determined by the spatial coordinate (specifically $z$) of the voxel, while the weighting for opacity and blending uses the voxel intensity ($val$) [S1]. It is chosen when one wishes to visualize the variation along a single spatial axis (e.g., depth or redshift) while maintaining opacity based on data density or intensity [S1]. Unlike RGB Cube AVIP, it maps only a single spatial dimension to color, making it easier to evaluate specific coordinate values but less informative about full 3D structure [S1].

## Operating characteristics
*   **Strengths:** Provides immediate visual feedback on the 3D spatial distribution of the data without requiring a transfer function lookup [S1]. It is interactive and suitable for in-situ visualization on GPUs [S1].
*   **Limitations:** It is a purely qualitative visualization; users cannot easily determine the scalar value of a voxel from its color [S1]. Evaluating exact spatial coordinates of a pixel in the final image can be difficult because the color is a composite of the blending process, not a direct mapping of a single voxel's position [S1].
*   **Hardware Constraints:** In-core access to data within GPU memory introduces a limit on the number of voxels that can be volume rendered; for a typical commodity GPU with 2 GB VRAM, this supports up to a $1024^3$-voxel spectral cube [S1].

## Background
RGB Cube AVIP was introduced as a generalization of MIP1 and AVIP1 transfer functions, which mapped a single spatial coordinate (like velocity or redshift) to color [S1]. The RGB Cube approach exploits the 3D nature of the RGB color space to assign a unique color to every 3D coordinate of a spectral cube, thereby providing information about both spatial and spectral coordinates simultaneously [S1]. It is used in the context of real-time coloring and filtering with graphics shaders, particularly for in-situ visualization of spectral cube data loaded into GPU memory [S1].

## Sources
[S1] Real-time colouring and filtering with graphics shaders, https://doi.org/10.1093/mnras/stx1676, fetched 2026-10-26
