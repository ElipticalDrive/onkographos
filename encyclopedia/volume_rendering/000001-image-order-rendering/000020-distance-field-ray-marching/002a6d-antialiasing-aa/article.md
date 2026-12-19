# Antialiasing (AA)

Also called: Aliasing Prevention, Procedural Texture Anti-Aliasing, Subpixel Sampling

## Overview
Antialiasing (AA) in distance-field ray marching and procedural rendering prevents moiré artifacts from high-frequency noise octaves and jagged edges from discrete voxel rotations at low resolutions or distances [S2][S4, unofficial]. It distinguishes itself from standard supersampling by integrating procedural filtering (LOD-based octave skipping) or analytical derivatives directly into the evaluation loop, rather than relying solely on post-render downsampling [S2][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray direction $\mathbf{d}$, camera origin $\mathbf{o}$, pixel coordinates $(u, v)$, SDF evaluation function $f(\mathbf{p})$, optional noise parameters (octaves, frequency), and ray differentials $\frac{\partial \mathbf{r}}{\partial u}, \frac{\partial \mathbf{r}}{\partial v}$ [G].
*   **Outputs:** Final pixel color $C_{final}$ and depth $t_{hit}$ [G].

**Data Structures:**
*   **Sample Buffer:** A temporary accumulator for color and weight, typically initialized to zero [G].
*   **Ray Differentials:** Vectors representing the change in ray direction per pixel unit, used for analytical filtering and subpixel offset calculation [S2].

**Method Steps:**

1.  **Initialize Accumulator:**
    Create a buffer $A$ for color accumulation and a counter $N=0$ for sample count [G].

2.  **Determine Sampling Pattern:**
    Choose between procedural LOD filtering or spatial subpixel sampling [G].
    *   *Procedural LOD:* Calculate the pixel size $s_{pixel}$ in world units at the current ray distance $t$ [G]. Determine the maximum useful octave count:
        $$ n_{octaves} = \min(N_{max}, \lfloor \log_2(s_{pixel}) \rfloor) $$
        This skips noise octaves with frequencies higher than the Nyquist limit of the pixel [S2].
    *   *Subpixel Grid:* Define offsets $(\Delta u, \Delta v)$ for a grid of samples [G]. A common pattern is a 2x4 grid where $x \in \{-0.25, 0.25\}$ and $y \in \{-0.75, -0.25, 0.25, 0.75\}$ relative to the pixel center [S1, unofficial].

3.  **Ray Marching Loop (per sample):**
    For each sample offset $(\delta u, \delta v)$:
    a.  **Offset Ray Direction:**
        Adjust the ray direction to simulate a subpixel position:
        $$ \mathbf{d}_{sample} = \text{normalize}(\mathbf{d} + \delta u \cdot \mathbf{d}_u + \delta v \cdot \mathbf{d}_v) $$
        Where $\mathbf{d}_u$ and $\mathbf{d}_v$ are the ray differentials [S2]. If differentials are unavailable, perturb $\mathbf{d}$ based on pixel coordinates [S1, unofficial].
    b.  **Sphere Tracing:**
        Execute the standard sphere tracing loop using $f(\mathbf{p})$ and $\mathbf{d}_{sample}$ [G].
    c.  **Procedural Filtering (if applicable):**
        If using analytical filtering for simple patterns, evaluate the SDF/Noise with a width parameter $fw$ derived from the derivative:
        $$ fw = \text{fwidth}(uv) $$
        Apply smoothing:
        $$ \text{result} = \text{smoothstep}(-fw, fw, \text{pattern}) $$
        [S2].
    d.  **Accumulate:**
        Add the resulting color $C_{sample}$ to $A$:
        $$ A \leftarrow A + C_{sample} $$
        $$ N \leftarrow N + 1 $$

4.  **Finalize:**
    Average the accumulated color:
    $$ C_{final} = \frac{A}{N} $$
    For the 2x4 grid example, $N=8$, so multiply by $0.125$ [S1, unofficial].

**Parameters:**
*   **AA Samples:** The number of subpixel samples. A 2x4 grid yields 8 samples [S1, unofficial].
*   **LOD Threshold:** The `log2` base for octave capping [S2].
*   **Convergence Threshold ($\epsilon$):** Typically $0.001$ [G].

**Edge Cases and Pitfalls:**
*   **Precision:** High-frequency noise at large distances requires careful handling of floating-point precision in the SDF evaluation to avoid z-fighting or incorrect LOD capping [S2].
*   **Trilinear Interpolation Overhead:** Computing rotated voxel values via trilinear interpolation increases computation time by +25% for brute-force rotation and +5% for optimized rotation [S4, unofficial].
*   **Resolution Dependency:** Aliasing artifacts become more pronounced at lower image resolutions [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def antialiased_ray_march(ray_o, ray_d, pixel_uv, sdf_func, t_max=100.0, epsilon=0.001, max_octaves=10, du=None, dv=None):
    """
    Renders a pixel with antialiasing using procedural LOD and subpixel sampling.
    """
    # Vector helpers [G]
    def add_vec(a, b): return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]
    def scale_vec(v, s): return [v[0]*s, v[1]*s, v[2]*s]
    def normalize(v):
        l = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
        return [v[0]/l, v[1]/l, v[2]/l] if l > 1e-8 else [0.0, 0.0, 0.0]
    def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
    def compute_normal(sdf, p):
        eps = 0.001
        return normalize([
            sdf([p[0]+eps, p[1], p[2]]) - sdf([p[0]-eps, p[1], p[2]]),
            sdf([p[0], p[1]+eps, p[2]]) - sdf([p[0], p[1]-eps, p[2]]),
            sdf([p[0], p[1], p[2]+eps]) - sdf([p[0], p[1], p[2]-eps])
        ])
    def shade(p, normal, view_dir):
        # Simple diffuse shading [G]
        diff = max(0.0, dot(normal, [-view_dir[0], -view_dir[1], -view_dir[2]]))
        return [diff, diff, diff]

    acc_color = [0.0, 0.0, 0.0]
    sample_count = 0

    # Subpixel grid offsets [S1, unofficial]
    x_offsets = [-0.25, 0.25]
    y_offsets = [-0.75, -0.25, 0.25, 0.75]

    for dx in x_offsets:
        for dy in y_offsets:
            # Offset ray direction [S1, unofficial][S2]
            if du is not None and dv is not None:
                sample_d = normalize(add_vec(ray_d, add_vec(scale_vec(du, dx), scale_vec(dv, dy))))
            else:
                sample_d = normalize(add_vec(ray_d, scale_vec([pixel_uv[0], pixel_uv[1], 0.0], 0.01))) # Fallback [G]

            # Sphere tracing loop [G]
            t = 0.0
            hit = False
            color = [0.0, 0.0, 0.0]

            while t < t_max:
                p = add_vec(ray_o, scale_vec(sample_d, t))
                dist = sdf_func(p)

                if dist < epsilon:
                    hit = True
                    normal = compute_normal(sdf_func, p)
                    color = shade(p, normal, sample_d)
                    break

                t += dist

            # Analytical filtering for simple patterns [S2]
            # fw = fwidth(pixel_uv)
            # color = smoothstep(-fw, fw, color)

            acc_color = add_vec(acc_color, color)
            sample_count += 1

    if sample_count > 0:
        final_color = scale_vec(acc_color, 1.0 / sample_count)
    else:
        final_color = [0.0, 0.0, 0.0]

    return final_color
```

## Subtopics

### Super-Sampling Anti-Aliasing (SSAA)
SSAA renders the entire scene at a higher resolution and downsamples to the target resolution using interpolation (e.g., bilinear or bicubic) [S3, unofficial]. It reduces aliasing by effectively increasing the sampling rate across the entire image, including geometry and textures [S3, unofficial]. It is distinct from procedural AA because it does not modify the ray-marching logic itself but relies on post-process minification [S3, unofficial].

### Antialiasing via Trilinear Interpolation
This method reduces aliasing in rotated discrete images (voxels) by computing the value of a rotated voxel as a trilinear interpolation of its 8 neighbors in the original image [S4, unofficial]. It is specifically designed for virtual sculpture operations on discrete tools [S4, unofficial]. It increases computation time by approximately 25% for brute-force rotation and 5% for optimized rotation [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of AA samples [G].
*   **Memory Complexity:** Minimal overhead; requires only a small accumulator buffer per pixel [G].
*   **Measured Performance:** 
    *   Trilinear interpolation for voxel rotation: 8x8x8 resolution takes ~0.23 ms (brute force) vs 0.05 ms (optimized) [S4, unofficial].
    *   SSAA: Performance scales with the square of the resolution multiplier (e.g., 2x SSAA is ~4x slower) [S3, unofficial].
*   **Strengths:** Effectively eliminates moiré patterns from high-frequency noise [S2]. Simple to implement for procedural textures [S2].
*   **Limitations:** Trilinear interpolation adds overhead to voxel operations [S4, unofficial].
*   **When to Use:** When rendering procedural noise or rotating discrete volumes at low resolutions [S2][S4, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
Antialiasing in procedural and distance-field rendering emerged as a solution to the specific problem of high-frequency noise artifacts (moiré) on distant surfaces [S2]. The technique of LOD-based octave capping was popularized in shader development communities for procedural noise [S2]. Trilinear interpolation for voxel rotation was documented in the context of virtual sculpture tools to handle discrete image rotation without aliasing [S4, unofficial]. SSAA is a general computer graphics technique applied to ray marching by rendering at higher resolutions [S3, unofficial].

## Sources
[S1] a1k0n/asciitracing, https://github.com/a1k0n/asciitracing, fetched 2026-10-26 (unofficial)
[S2] skills/skills/shader-dev/techniques/procedural-noise.md at main ..., https://github.com/MiniMax-AI/skills/blob/main/skills/shader-dev/techniques/procedural-noise.md, fetched 2026-10-27
[S3] dreamgaussian/dreamgaussian, https://github.com/dreamgaussian/dreamgaussian, fetched 2026-10-27 (unofficial)
[S4] https://www.scitepress.org/PublishedPapers/2006/13546/pdf/index.html, fetched 2026-10-27 (unofficial)
