# Preintegration LUT Generation

Also called: 2D Preintegration LUT, Pre-integration of transfer functions, Preintegration Table Generation, pre-integrated TF

## Overview
Preintegration LUT Generation is a technique to improve the quality of post-interpolative classification by pre-computing the integral of the transfer function over all possible pairs of scalar values ($S_f, S_b$) across a slab [S3, unofficial]. It solves the problem where discrete data is interpolated before classification, causing artifacts when small transfer function windows are traversed by rays with large step sizes [S3, unofficial]. Unlike standard discrete sampling which requires high sampling rates to converge to correct results for non-linear transfer functions [S2, unofficial], preintegration allows rendering with significantly fewer samples (e.g., 128 slabs) to achieve quality comparable to much higher sampling rates (e.g., 284 slices) without pre-integration [S3, unofficial]. It builds on [Shading Lookup Table Computation](3589-shading-lookup-table-computation.md) by providing the specific analytical solution and table indexing strategy for linear profiles [S1, unofficial].

## How it works
**Inputs:**
- Transfer function definitions: `medium_colors` (vec4), `particle_colors` (vec4), `opacities` (float) [S1, unofficial]
- LUT dimensions: `size` (integer, dimension of the 2D square LUT) [S1, unofficial]
- Integration path length: `step_length` (float, total path length integrated over in the LUT generation) [S1, unofficial]
- Mode flag: `is_medium_table` (boolean, true for Beer-Lambert/average color, false for standard front-to-back blending) [S1, unofficial]

**Outputs:**
- A 2D lookup table `data` of size `size x size`, where each entry is a vec4 `{r, g, b, a}` [S1, unofficial]

**Data Structures:**
- `tf_colors`: Array of `size` vec4 entries, storing the sampled color transfer function values [S1, unofficial]
- `tf_opacities`: Array of `size` float entries, storing the sampled opacity transfer function values [S1, unofficial]
- `data`: 2D array of `size * size` vec4 entries, storing the pre-integrated color and alpha values [S1, unofficial]

**Steps:**

1.  **Initialize 1D Lookup Tables:**
    Create `tf_colors` and `tf_opacities` arrays of length `size` [S1, unofficial].

2.  **Populate 1D Tables:**
    For each index `i` from 0 to `size - 1`:
    -   Compute normalized parameter $t = i / (\text{size} - 1)$ [S1, unofficial].
    -   If `is_medium_table` is true:
        -   `tf_colors[i]` = `sample_curve(t, medium_colors)` [G]
    -   Else:
        -   `tf_colors[i]` = `sample_curve(t, particle_colors)` [G]
    -   `tf_opacities[i]` = `sample_curve(t, opacities)` [G]

3.  **Generate 2D LUT:**
    Initialize `data` array of size `size x size` [S1, unofficial].
    For `y` from 0 to `size - 1`:
        For `x` from 0 to `size - 1`:
            -   Compute front scalar value $S_f = y / (\text{size} - 1)$ [S1, unofficial].
            -   Compute back scalar value $S_b = x / (\text{size} - 1)$ [S1, unofficial].
            -   Initialize accumulators: `accum_color` = vec3(0.0), `accum_alpha` = 0.0, `accum_density` = 0.0 [S1, unofficial].
            -   Set number of integration steps `steps` = 32 [S1, unofficial].
            -   Compute step size $ds = \text{step\_length} / \text{steps}$ [S1, unofficial].
            -   For `k` from 0 to `steps - 1`:
                -   Compute interpolation weight $w = (k + 0.5) / \text{steps}$ [S1, unofficial].
                -   Compute interpolated scalar value $d = S_f \cdot (1.0 - w) + S_b \cdot w$ [S1, unofficial].
                -   Compute index $idx = \lfloor d \cdot (\text{size} - 1) \rfloor$ [S1, unofficial].
                -   Retrieve `color` = `tf_colors[idx]` and `opacity` = `tf_opacities[idx]` [S1, unofficial].
                -   **Accumulate based on mode:**
                    -   If `is_medium_table` is true:
                        -   `accum_color` += `color.rgb` * `opacity` [S1, unofficial]
                        -   `accum_density` += `opacity` [S1, unofficial]
                    -   Else (particle mode):
                        -   Compute extinction $\tau = \text{opacity} \cdot 100.0$ [S1, unofficial]
                        -   Compute sample alpha $\alpha_{sample} = 1 - e^{-\tau \cdot ds}$ [S1, unofficial]
                        -   Compute transmittance $T = 1.0 - \text{accum\_alpha}$ [G]
                        -   `accum_color` += `color.rgb` * $T$ * $\alpha_{sample}$ [G]
                        -   `accum_alpha` += $(1.0 - \text{accum\_alpha}) \cdot \alpha_{sample}$ [G]
            -   **Finalize LUT entry:**
                -   If `is_medium_table` is true:
                    -   If `accum_density` > 0.0001:
                        -   `final_color` = `accum_color` / `accum_density` [S1, unofficial]
                    -   Else:
                        -   `final_color` = vec3(1.0) [S1, unofficial]
                    -   Compute total extinction $\tau_{total} = \text{accum\_density} \cdot ds \cdot 100.0$ [S1, unofficial]
                    -   `final_alpha` = $1 - e^{-\tau_{total}}$ [S1, unofficial]
                    -   `data[y * size + x]` = `{final_color.r, final_color.g, final_color.b, final_alpha}` [S1, unofficial]
                -   Else:
                    -   `data[y * size + x]` = `{accum_color.r, accum_color.g, accum_color.b, accum_alpha}` [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_preintegration_lut(size, step_length, is_medium_table, medium_colors, particle_colors, opacities):
    tf_colors = [None] * size
    tf_opacities = [None] * size
    for i in range(size):
        t = i / (size - 1)
        if is_medium_table:
            tf_colors[i] = sample_curve(t, medium_colors)  # [G]
        else:
            tf_colors[i] = sample_curve(t, particle_colors)  # [G]
        tf_opacities[i] = sample_curve(t, opacities)  # [G]
    data = [[None] * size for _ in range(size)]
    steps = 32  # [S1, unofficial]
    ds = step_length / steps
    for y in range(size):
        for x in range(size):
            s_front = y / (size - 1)
            s_back = x / (size - 1)
            accum_color = vec3(0.0)
            accum_alpha = 0.0
            accum_density = 0.0
            for k in range(steps):
                w = (k + 0.5) / steps
                d = s_front * (1.0 - w) + s_back * w
                idx = int(d * (size - 1))
                color = tf_colors[idx]
                opacity = tf_opacities[idx]
                if is_medium_table:
                    accum_color += color.rgb * opacity
                    accum_density += opacity
                else:
                    extinction = opacity * 100.0
                    sample_alpha = 1.0 - math.exp(-extinction * ds)
                    transmittance = 1.0 - accum_alpha
                    accum_color += color.rgb * transmittance * sample_alpha
                    accum_alpha += (1.0 - accum_alpha) * sample_alpha
            if is_medium_table:
                if accum_density > 0.0001:
                    final_color = accum_color / accum_density
                else:
                    final_color = vec3(1.0)
                total_extinction = accum_density * ds * 100.0
                final_alpha = 1.0 - math.exp(-total_extinction)
                data[y][x] = (final_color.r, final_color.g, final_color.b, final_alpha)
            else:
                data[y][x] = (accum_color.r, accum_color.g, accum_color.b, accum_alpha)
    return data
```

**Parameters:**
-   `size`: Integer dimension of the 2D LUT. The LUT stores `size*size` entries.
-   `step_length`: Float representing the total path length integrated over in the LUT generation.
-   `is_medium_table`: Boolean flag. If true, uses medium rendering mode (average color, Beer-Lambert alpha) [S1, unofficial]. If false, uses particle rendering mode (standard accumulation) [S1, unofficial].

**Formulas:**
-   Particle mode sample alpha: $\alpha_{sample} = 1 - e^{-\text{opacity} \cdot 100.0 \cdot ds}$, where $ds$ is the step length within the LUT integration path [S1, unofficial].
-   Medium mode final alpha: $\alpha_{final} = 1 - e^{-\text{accum\_density} \cdot ds \cdot 100.0}$, where `accum_density` is the sum of opacities along the path [S1, unofficial].

**Edge Cases and Pitfalls:**
-   Precision: The index calculation $idx = \lfloor d \cdot (\text{size} - 1) \rfloor$ assumes linear interpolation of the scalar field. High frequencies in the scalar field or non-linear effects of tri-linear interpolation and shading may still cause artifacts, requiring decreased sample distance (over-sampling) [S2, unofficial].
-   Degenerate Input: If `accum_density` is near zero in medium mode, the average color is undefined; the method defaults to white (1.0) [S1, unofficial].

## Subtopics

### [Piecewise Linear Ray Integration with Pre-integrated Lookup Table](23700-piecewise-linear-ray-integration-with-pre-integrated-lookup-.md)
This method evaluates the volume rendering integral for a single cell by assuming piecewise linear variation of luminance and attenuation coefficients across the cell depth. It solves the rendering equation analytically for linear profiles, allowing the result to be computed via a pre-computed 2D lookup table indexed by the products of attenuation coefficients and cell depth. This approach reduces computational cost compared to previous approaches while maintaining higher accuracy than piecewise constant approximations. It builds on [Preintegration LUT Generation](3895-preintegration-lut-generation.md) by providing the specific analytical solution and table indexing strategy for linear profiles.

### LUT Cache Hashing Fix for In-Place Edits
Fixes stale transmittance and multiscattering LUT caches after in-place medium edits [S5, unofficial]. Previously, the cache hashed the medium's handle, which an in-place asset edit keeps, so the LUTs went stale until a periodic rebuild every 240 frames, while sky-view and aerial LUTs already read the new medium (causing a washed-out sky for up to 4 s) [S5, unofficial]. It hashes the prepared GPU medium's textures instead of the medium's handle, ensuring that re-preparation replaces the textures and invalidates the cache correctly [S5, unofficial]. Parameters include `ATMOSPHERE_SECOND_SUN` (elevation and azimuth for a second sun), `ATMOSPHERE_SUN_AZ_DEG` (azimuth of the sun in degrees), `ATMOSPHERE_SUN_SCALE` (scale factor for the sun), `ATMOSPHERE_AEROSOL` (aerosol type, e.g., 'urban'), and `ATMOSPHERE_AEROSOL_EDIT_SECS` (time in seconds for aerosol edit) [S5, unofficial].

### 1D Pre-integration Table Approximation
An approximation technique to reduce the dimensionality of the pre-integration lookup table from two dimensions to one, reducing texture memory size and update time [S6]. It modifies the geometric average of transparency into an arithmetic average [S6]. The approximation rewrites the transparency calculation as:
$$1 - \alpha_s \approx \frac{1}{s_b - s_f} \sum_{s=s_f}^{s_h} \exp(-\tau(s)) = \langle S(s_b) - S(s_{f-1}) \rangle / \langle s_b - s_f \rangle \quad (2)$$
where $S(x) = \sum_{i=0}^x \exp(-\tau(s))$ and $S(-1) = 0$ [S6]. This allows storing only a 1D texture $S(x)$, requiring only 4096 entries compared to $4096^2$ for a 2D table, reducing memory from 64MB to 16KB (assuming 4 bytes per entry) [S6].

### Arithmetic Mean Opacity Approximation
Uses the arithmetic mean instead of the geometric mean in the integral computation to improve lookup table generation speed [S7]. This is a specific implementation detail of the 1D approximation or general pre-integration speedup [S7].

### Adaptive Preintegration Table Generation
Computes preintegration tables for opacity, shading, and material properties using the incremental subrange preintegration algorithm [S8, unofficial]. It only computes tables for lengths $l_{max}, l_{max}/2, ..., l_{min}$, where $l_{max}$ and $l_{min}$ are parameters bounding the length of an interval [S8, unofficial]. It improves incremental subrange preintegration by explicitly controlling accuracy via supersampling intervals to control the maximal step size of numerical integration [S8, unofficial]. If an interval is clipped against bounding geometry, it computes the integral for a length not in any table by carefully combining values from different tables [S8, unofficial]. Pitfall: Computing table of length $l_k$ from $l_k/2$ using incremental preintegration is difficult to control for errors; direct computation with controlled step size is preferred [S8, unofficial]. Memory footprint is approximately 72MB for $512^2$ resolution tables, with computation time up to 10 seconds on the CPU [S8, unofficial].

### Optimized Lookup Table Computation
An efficient algorithm for computing the lookup tables required for pre-integrated volume rendering with and without lighting, reducing complexity from $O(n^3)$ to $O(n^2)$ without approximation or hardware acceleration [S9]. It computes the front-weighted table by subtracting the back-weighted table from the full pre-integrated lookup table as an optimization [S9]. Large table sizes are desirable because interpolating adjacent entries results in interpolation error; larger tables reduce this error [S9]. Performance for $n \times n$ table: $n=32$ (0.00078s), $n=64$ (0.0033s), $n=128$ (0.015s), $n=256$ (0.057s), $n=512$ (0.22s), $n=1024$ (0.88s), $n=2048$ (3.70s) [S9].

## Operating characteristics
**Time and Memory Complexity:**
-   Standard generation is $O(size^2 \cdot steps)$ with `steps=32` [S1, unofficial].
-   Optimized computation reduces table generation from $O(n^3)$ to $O(n^2)$ [S9].
-   Memory for a $512^2$ table is ~1MB, though adaptive schemes may use multiple tables totaling ~72MB [S8, unofficial].

**Measured Performance:**
-   Pre-integration allows rendering with 128 slabs to achieve quality comparable to 284 slices without pre-integration [S3, unofficial].
-   Table computation times for $O(n^2)$ method: 0.00078s for $n=32$, 3.70s for $n=2048$ [S9].

**Scaling:**
-   Larger table sizes reduce interpolation error but increase memory and generation time [S9].
-   Adaptive preintegration scales with the number of required interval lengths ($l_{max}, l_{max}/2, ...$) [S8, unofficial].

**Strengths and Limitations:**
-   Strengths: Significantly reduces aliasing artifacts from small transfer function features; enables real-time rendering with fewer samples; supports lighting integration [S2, unofficial][S9].
-   Limitations: Artifacts may still occur from high frequencies in the scalar field and non-linear interpolation effects, requiring over-sampling [S2, unofficial]. 1D approximations introduce arithmetic mean errors compared to geometric means [S6].

**When to Use:**
-   Use when high-quality volume rendering is required with limited sampling rates or when transfer functions have sharp, narrow peaks [S3, unofficial].
-   Use when lighting integration is needed [S9].

**When Not to Use:**
-   Use when memory is extremely constrained and 1D approximation is insufficient [S6].

## Background
Pre-integration was introduced by Roettger et al. [S2, unofficial]. It was developed to address the limitations of discrete volume rendering, where high sampling rates are needed to correctly represent non-linear transfer functions [S2, unofficial]. The technique pre-computes the integral of the transfer function over all possible pairs of scalar values, allowing the renderer to look up pre-integrated values during ray traversal [S2, unofficial]. It has been extended to include lighting (ambient, diffuse, specular) [S2, unofficial][S9], 1D approximations for memory efficiency [S6], and adaptive schemes for variable step sizes [S8, unofficial]. It is widely used in real-time volume rendering systems [S9].

## Sources
[S1] GitThirteen/vis-magnus-2018, https://github.com/GitThirteen/vis-magnus-2018, fetched 2026-10-26 (unofficial)
[S2] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S3] PDF Volume Rendering - Isenberg, https://tobias.isenberg.cc/graphics/uploads/Class/07-volume-rendering.pdf, fetched 2026-10-28 (unofficial)
[S4] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S5] WIP: Nubis-based volumetric clouds, https://github.com/mate-h/bevy/pull/26, fetched 2026-10-27 (unofficial)
[S6] Efficient Interactive Pre-integrated Volume Rendering, https://doi.org/10.1007/11428862_118, fetched 2026-10-26
[S7] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S8] Volume MLS Ray Casting, https://miriah.github.io/publications/volume_mls.pdf, fetched 2026-10-29 (unofficial)
[S9] PDF High-Quality Lighting and Efficient Pre-Integration for Volume Rendering, https://www.cs.ucdavis.edu/~ma/papers/vissym04a.pdf, fetched 2026-10-29
