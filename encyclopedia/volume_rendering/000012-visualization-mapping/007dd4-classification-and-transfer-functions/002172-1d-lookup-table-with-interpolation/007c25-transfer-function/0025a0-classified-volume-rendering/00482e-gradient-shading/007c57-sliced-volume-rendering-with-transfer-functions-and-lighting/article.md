# Sliced Volume Rendering with Transfer Functions and Lighting

Also called: IF_LUMINANCE volume rendering, Visualization Library volume rendering

## Overview
Sliced Volume Rendering with Transfer Functions and Lighting is a fragment-based volume rendering technique designed for `IF_LUMINANCE` image volumes [S1, unofficial]. It maps sampled luminance values to a 1D transfer function to determine color and opacity, then applies Blinn-Phong lighting using either precomputed or on-the-fly gradients [S1, unofficial]. It distinguishes itself from sibling methods by integrating lighting calculations directly into the fragment shader with a visibility threshold optimization, avoiding the overhead of full ray-casting for every fragment while maintaining per-pixel shading accuracy [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   **Volume Texture (`volume_texunit`):** A 3D texture (`sampler3D`) containing luminance values. The shader samples the red channel (`.r`) as the scalar value [S1, unofficial].
*   **Gradient Texture (`gradient_texunit`):** A 3D texture (`sampler3D`) containing precomputed gradient vectors, used when `precomputed_gradient` is true [S1, unofficial].
*   **Transfer Function Texture (`trfunc_texunit`):** A 1D texture (`sampler1D`) mapping scalar values to RGBA color [S1, unofficial].
*   **Vertex Shader Outputs:**
    *   `frag_position`: The vertex position in object space (`vec3`) [S1, unofficial].
    *   `tex_coord`: The texture coordinate (`vec4`) passed from the vertex shader [S1, unofficial].
*   **Uniforms:**
    *   `val_threshold`: `float`. Fragments with sampled values below this are discarded [S1, unofficial].
    *   `trfunc_delta`: `float`. Margin for clamping transfer function samples to prevent boundary artifacts [S1, unofficial].
    *   `gradient_delta`: `vec3`. Step sizes for on-the-fly gradient computation [S1, unofficial].
    *   `precomputed_gradient`: `bool`. Flag to select between precomputed and on-the-fly gradients [S1, unofficial].
    *   `light_position[4]`: `vec3` array. Positions of up to 4 lights in object space [S1, unofficial].
    *   `light_enable[4]`: `bool` array. Flags to enable/disable each light [S1, unofficial].
    *   `eye_position`: `vec3`. Camera position in object space [S1, unofficial].
    *   `light_ambient[4]`, `light_diffuse[4]`, `light_specular[4]`: `vec3` arrays. Light properties corresponding to `gl_LightSource[light]` in the reference implementation [S1, unofficial].

**Outputs:**
*   **Fragment Color:** `vec4` containing the final RGB color and the alpha value from the transfer function [S1, unofficial].

### Data Structures
The method uses standard GLSL shader data types (`vec3`, `vec4`, arrays) and uniform bindings for textures and parameters [S1, unofficial].

### Steps
1.  **Sample Volume:** Sample the luminance value from `volume_texunit` at `tex_coord.xyz`. Store in `val` [S1, unofficial].
2.  **Threshold Check:** If `val < val_threshold`, discard the fragment [S1, unofficial].
3.  **Clamp for Transfer Function:** Clamp `val` to the range `[trfunc_delta, 1.0 - trfunc_delta]` using linear interpolation to avoid boundary artifacts [S1, unofficial]:
    $$ \text{clamped\_val} = \text{trfunc\_delta} + (1.0 - 2.0 \times \text{trfunc\_delta}) \times \text{val} $$
4.  **Sample Transfer Function:** Sample `trfunc_texunit` at `clamped_val` to get `color` (RGBA) [S1, unofficial].
5.  **Lighting Decision:** If `color.a > LIGHTING_ALPHA_THRESHOLD` (0.02), compute lighting. Otherwise, set output color to `color.rgb` with zero alpha contribution to lighting [S1, unofficial].
6.  **Compute Normal (N):**
    *   **Precomputed:** If `precomputed_gradient` is true, sample `gradient_texunit` at `tex_coord.xyz`. Subtract `0.5`, scale by `2.0`, and normalize [S1, unofficial]:
        $$ N = \text{normalize}((\text{sample} - 0.5) \times 2.0) $$
    *   **On-the-fly:** If `precomputed_gradient` is false, compute gradients using central differences with `gradient_delta` [S1, unofficial].
7.  **Compute View Vector (V):** Normalize the difference between `eye_position` and `frag_position` [S1, unofficial]:
    $$ V = \text{normalize}(\text{eye\_position} - \text{frag\_position}) $$
8.  **Lighting Loop:** Initialize `color_tmp` to `(0,0,0)`. Iterate over 4 lights. If `light_enable[i]` is true:
    *   Compute light vector $L = \text{normalize}(\text{light\_position}[i] - \text{frag\_position})$.
    *   Compute Blinn-Phong lighting result.
    *   Add `color.rgb * result` to `color_tmp.rgb` [S1, unofficial].
9.  **Output:** Return `vec4(color_tmp, color.a)` [S1, unofficial].

### Formulas

**Blinn-Phong Lighting Model:**
$$ C = K_a A + K_d D \max(L \cdot N, 0) + K_s S \max(H \cdot N, 0)^p $$
Where:
*   $K_a, K_d, K_s$: Ambient, diffuse, and specular material coefficients (default `vec3(1.0)` in source) [S1, unofficial].
*   $A, D, S$: Ambient, diffuse, and specular light components from the active light source [S1, unofficial].
*   $L$: Normalized light vector [S1, unofficial].
*   $N$: Normalized gradient vector [S1, unofficial].
*   $V$: Normalized view vector [S1, unofficial].
*   $H$: Normalized half-vector, $H = \text{normalize}(L + V)$ [S1, unofficial].
*   $p$: Shininess exponent (default 50.0) [S1, unofficial].
*   **Constraint:** If $\max(L \cdot N, 0) \le 0.0$, then $S = 0.0$ to prevent specular artifacts [S1, unofficial].

**On-the-fly Gradient Computation:**
The normal $N$ is computed as the normalized difference between negative and positive offset samples:
$$ N = \text{normalize}(S_{-} - S_{+}) $$
Where $S_{-}$ and $S_{+}$ are vectors containing the sampled luminance values at offsets $-\text{gradient\_delta}$ and $+\text{gradient\_delta}$ in x, y, and z directions respectively [S1, unofficial].

### Parameters
*   `LIGHTING_ALPHA_THRESHOLD`: `0.02`. Threshold for deciding whether to compute lighting [S1, unofficial].
*   `shininess`: `50.0`. Hardcoded in the source [S1, unofficial].
*   `Ka`, `Kd`, `Ks`: `vec3(1.0)`. Hardcoded material properties in the source [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sliced_volume_rendering(volume_samples, gradient_samples, transfer_function_samples,
                            val_threshold, trfunc_delta, gradient_delta,
                            precomputed_gradient, light_positions, light_enables,
                            light_ambients, light_diffuses, light_speculars,
                            eye_position, frag_position, tex_coord):
    # 1. Sample Volume
    val = volume_samples(tex_coord.xyz).r

    # 2. Threshold Check
    if val < val_threshold:
        return None  # Discard fragment

    # 3. Clamp for Transfer Function
    clamped_val = trfunc_delta + (1.0 - 2.0 * trfunc_delta) * val

    # 4. Sample Transfer Function
    color = transfer_function_samples(clamped_val)

    # 5. Lighting Decision
    if color.a > 0.02:  # LIGHTING_ALPHA_THRESHOLD
        # 6. Compute Normal
        if precomputed_gradient:
            grad_sample = gradient_samples(tex_coord.xyz).xyz
            N = normalize((grad_sample - vec3(0.5)) * 2.0)
        else:
            # On-the-fly gradient
            sample1 = vec3(
                volume_samples(tex_coord.xyz - vec3(gradient_delta.x, 0.0, 0.0)).r,
                volume_samples(tex_coord.xyz - vec3(0.0, gradient_delta.y, 0.0)).r,
                volume_samples(tex_coord.xyz - vec3(0.0, 0.0, gradient_delta.z)).r
            )
            sample2 = vec3(
                volume_samples(tex_coord.xyz + vec3(gradient_delta.x, 0.0, 0.0)).r,
                volume_samples(tex_coord.xyz + vec3(0.0, gradient_delta.y, 0.0)).r,
                volume_samples(tex_coord.xyz + vec3(0.0, 0.0, gradient_delta.z)).r
            )
            N = normalize(sample1 - sample2)

        # 7. Compute View Vector
        V = normalize(eye_position - frag_position)

        # 8. Lighting Loop
        color_tmp = vec3(0.0)
        for i in range(4):
            if light_enables[i]:
                L = normalize(light_positions[i] - frag_position)
                light_result = blinn_phong(N, V, L, i, light_ambients, light_diffuses, light_speculars)
                color_tmp += color.rgb * light_result
    else:
        color_tmp = color.rgb

    # 9. Output
    return vec4(color_tmp, color.a)

def blinn_phong(N, V, L, light_index, light_ambients, light_diffuses, light_speculars):
    Ka = vec3(1.0)
    Kd = vec3(1.0)
    Ks = vec3(1.0)
    shininess = 50.0

    diff_coeff = max(dot(L, N), 0.0)
    H = normalize(L + V)
    spec_coeff = pow(max(dot(H, N), 0.0), shininess)

    if diff_coeff <= 0.0:
        spec_coeff = 0.0

    ambient = light_ambients[light_index]
    diffuse = light_diffuses[light_index]
    specular = light_speculars[light_index]

    return Ka * ambient + Kd * diffuse * diff_coeff + Ks * specular * spec_coeff
```

### Edge Cases and Pitfalls
*   **Specular Artifacts:** Specular lighting is explicitly disabled if the diffuse coefficient is zero or negative to prevent visual artifacts [S1, unofficial].
*   **Boundary Artifacts:** Transfer function sampling is clamped using `trfunc_delta` to prevent sampling outside the valid texture range [S1, unofficial].
*   **Performance:** On-the-fly gradient computation is slower than precomputed gradients but requires less memory [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
*   **Time Complexity:** $O(1)$ per fragment, with a high constant factor due to multiple texture lookups and lighting calculations [S1, unofficial].
*   **Memory Complexity:** $O(1)$ additional memory per fragment. Precomputed gradients require an additional 3D texture storage [S1, unofficial].

### Measured Performance
*   Not given in the sources.

### Scaling
*   Not given in the sources.

### Strengths and Limitations
*   **Strengths:** Integrates lighting directly into the fragment shader, allowing for per-pixel shading without ray-casting overhead [S1, unofficial]. Optimizes lighting computation by skipping it for transparent fragments [S1, unofficial].
*   **Limitations:** On-the-fly gradient computation is slow [S1, unofficial]. Relies on fixed material properties (hardcoded in source) [S1, unofficial]. Limited to 4 lights [S1, unofficial].

### When to Use
*   Use when rendering `IF_LUMINANCE` volumes with `IF_LUMINANCE` image data [S1, unofficial].
*   Use when memory is constrained and precomputed gradients are not feasible (use on-the-fly) [S1, unofficial].
*   Use when lighting effects are desired but full ray-casting is too expensive [S1, unofficial].

### When Not to Use
*   Do not use if high performance is critical and precomputed gradients are not available (use precomputed gradients instead) [S1, unofficial].
*   Do not use if more than 4 lights are required [S1, unofficial].

## Background

### Origin
The method is part of the Visualization Library (VL) 2.1.0, developed by Michele Bosi [S1, unofficial]. It is documented in the VL tutorial for sliced volume rendering [S1, unofficial].

### History
The method is part of the Visualization Library, which is released under the Simplified BSD License [S1, unofficial]. The documentation was updated on Wed Mar 10 2021 [S1, unofficial].

### Usage
Used in the Visualization Library for volume rendering with lighting and transfer functions [S1, unofficial].

## Sources

[S1] Sliced Volume Rendering with Transfer Functions and Lighting Tutorial, https://visualizationlibrary.org/docs/2.1/html/pag_guide_sliced_volume.html, fetched 2026-11-07 (unofficial)
