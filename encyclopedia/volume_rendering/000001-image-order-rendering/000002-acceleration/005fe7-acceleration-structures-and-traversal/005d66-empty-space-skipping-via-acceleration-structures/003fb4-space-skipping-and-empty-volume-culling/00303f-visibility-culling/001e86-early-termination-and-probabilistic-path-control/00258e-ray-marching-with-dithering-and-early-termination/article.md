# Ray Marching with Dithering and Early Termination

Also called: Raymarching with Transmittance-based Early Ray Termination

## Overview
Ray marching with dithering and early termination is a GPU-based volume rendering technique that iterates along rays through a volume texture, accumulating color and transmittance while applying shading, to produce a final image with reduced aliasing and improved performance [S1, unofficial][S2, unofficial]. It distinguishes itself from sibling methods like [Empty-space skipping](1002-empty-space-skipping.md) by relying on fixed-step traversal with threshold-based stopping rather than acceleration structures, and from [Russian Roulette](1371-russian-roulette.md) by using deterministic transmittance thresholds rather than unbiased probabilistic continuation [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Volume texture (density/intensity), transfer function texture (color mapping), camera position (`ro`), ray direction (`rd`), light positions, light colors, step size parameters, and shading mode flags [S1, unofficial][S2, unofficial].
*   **Outputs:** Final accumulated color and opacity per pixel [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Volume Texture:** 3D texture storing density or intensity values, accessed via normalized coordinates [S2, unofficial].
*   **Transfer Function Texture:** 1D or 2D texture mapping sampled intensity to RGBA color [S1, unofficial].
*   **Uniforms:** Camera position (`uCamPos`), light positions (`uLightP`), light colors (`uLightC`), volume texture (`uTex`), volume dimensions (`uTexDim`), offset (`uOffset`), transmittance coefficients (`uTMK`, `uTMK2`), shininess (`uShininess`), crust/shading parameters (`uCrust`, `uShin2`, `uR`, `uG`, `uB`, `uPhi`) [S2, unofficial].

**Parameters:**
*   `MAX_STEPS`: Maximum number of march steps [S2, unofficial].
*   `gStepSize`: Step size, calculated as $\sqrt{3} / \text{MAX\_STEPS}$ to traverse the diagonal of the unit cube [S2, unofficial].
*   `SHADING_THRES`: Threshold for applying shading, typically $0.10$ [S1, unofficial].
*   `DELTA`: Gradient calculation delta, typically $0.005$ [S1, unofficial].
*   `TM_MIN`: Transmittance threshold for early termination [S2, unofficial].
*   Early termination opacity threshold: $0.95$ [S1, unofficial].

**Steps:**
1.  **Ray Setup:** Calculate ray direction and length from camera to volume bounds or target point. Normalize direction. Calculate step vector $\delta = \text{direction} \times \text{stepsize}$ [S1, unofficial].
2.  **Dithering:** Offset the starting position along the ray by a random fraction of the step size to hide staircase aliasing: $\text{pos} = \text{start} + \delta \times \text{rand}()$ [S1, unofficial].
3.  **Initialization:** Initialize accumulated color $C_{acc} = 0$, accumulated opacity $\alpha_{acc} = 0$, accumulated transmittance $T = 1.0$, and current position $\text{pos} = \text{start}$ [S1, unofficial][S2, unofficial].
4.  **Marching Loop:** Iterate up to `MAX_STEPS`:
    a.  Sample volume density/intensity $v$ at $\text{pos}$ [S1, unofficial][S2, unofficial].
    b.  **Surface Hit Check:** If $v > 0.0$, break loop (surface hit) [S2, unofficial].
    c.  **Advance:** $\text{pos} = \text{pos} + \delta$ [S1, unofficial][S2, unofficial].
    d.  **Boundary Check:** If $\text{pos}$ is outside the volume bounds (e.g., $[0,1]^3$), break loop [S2, unofficial].
    e.  **Early Termination (Transmittance):** If $T < \text{TM\_MIN}$, break loop [S2, unofficial].
    f.  **Early Termination (Opacity):** If $\alpha_{acc} > 0.95$, break loop [S1, unofficial].
    g.  **Shading (Conditional):** If $v > \text{SHADING\_THRES}$ and shading is enabled:
        i.  Compute normal $N$ using central differences on the volume texture with delta $\text{DELTA}$ [S1, unofficial][S2, unofficial].
        ii. Transform $N$ to world space and normalize [S1, unofficial].
        iii. Compute light vector $L$ and view vector $V$ [S1, unofficial][S2, unofficial].
        iv. Compute shading model (e.g., Blinn-Phong, Toon) [S1, unofficial].
    h.  **Compositing:** Map intensity to color via transfer function. Update $C_{acc}$ and $\alpha_{acc}$ using front-to-back compositing:
        $$ C_{acc} = C_{acc} + C_{sample} \cdot \alpha_{sample} \cdot (1 - \alpha_{acc}) $$
        $$ \alpha_{acc} = \alpha_{acc} + \alpha_{sample} \cdot (1 - \alpha_{acc}) $$
        Update transmittance: $T = 1 - \alpha_{acc}$ [G].
5.  **Return:** Final accumulated color [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def raymarch_with_dithering_and_early_termination(ro, rd, vol_tex, tf_tex, max_steps, step_size, shading_thres, delta, tm_min, bounds_min, bounds_max):
    """
    ro: ray origin (vec3)
    rd: ray direction (vec3)
    vol_tex: 3D texture for density
    tf_tex: 1D/2D texture for color mapping
    max_steps: int
    step_size: float
    shading_thres: float
    delta: float
    tm_min: float
    bounds_min, bounds_max: vec3 defining volume AABB
    """
    # 1. Setup
    direction = rd / length(rd)
    step_delta = direction * step_size
    
    # 2. Dithering
    pos = ro + step_delta * (random() % 1.0)
    
    # 3. Initialization
    acc_color = vec3(0.0)
    acc_alpha = 0.0
    transmittance = 1.0
    
    # 4. Marching Loop
    for i in range(max_steps):
        # Sample volume
        v = texture_sample(vol_tex, pos)
        
        # Surface hit check
        if v > 0.0:
            break
            
        # Advance
        pos += step_delta
        
        # Boundary check
        if not (bounds_min.x <= pos.x <= bounds_max.x and 
                bounds_min.y <= pos.y <= bounds_max.y and 
                bounds_min.z <= pos.z <= bounds_max.z):
            break
            
        # Early Termination: Transmittance
        if transmittance < tm_min:
            break
            
        # Early Termination: Opacity
        if acc_alpha > 0.95:
            break
            
        # Shading Calculation (if density is significant)
        if v > shading_thres:
            # Compute normal via central differences
            normal = vec3(
                texture_sample(vol_tex, pos + vec3(delta, 0, 0)) - texture_sample(vol_tex, pos - vec3(delta, 0, 0)),
                texture_sample(vol_tex, pos + vec3(0, delta, 0)) - texture_sample(vol_tex, pos - vec3(0, delta, 0)),
                texture_sample(vol_tex, pos + vec3(0, 0, delta)) - texture_sample(vol_tex, pos - vec3(0, 0, delta))
            )
            normal = normal / length(normal)
            
            # Compute lighting vectors (using example light pos from S2)
            light_pos = vec3(1.0, 1.0, -1.0)
            light_vec = normalize(light_pos - pos)
            view_vec = normalize(ro - pos)
            half_vec = normalize(light_vec + view_vec)
            
            # Blinn-Phong shading
            shading = pow(max(dot(normal, half_vec), 0.0), 9.0)
        else:
            shading = 0.0
            
        # Transfer Function
        color_sample = texture_sample(tf_tex, v)
        alpha_sample = color_sample.a
        
        # Compositing (Front-to-Back)
        color_contrib = color_sample.rgb * alpha_sample * transmittance
        acc_color += color_contrib
        acc_alpha += alpha_sample * transmittance
        transmittance = 1.0 - acc_alpha
        
    return acc_color, acc_alpha

def texture_sample(tex, coord):
    """Standard 3D texture lookup returning a vec4 (RGBA) or float depending on tex type."""
    # Implementation depends on graphics API; returns sampled value at coord.
    pass
```

## Subtopics

### [Dynamic Volume Raycasting with Accumulated Shading](3570-dynamic-volume-raycasting-with-accumulated-shading.md)
A GPU-based variant that supports dynamic volumes by updating density via compute shaders and performing ray accumulation in a single fragment shader pass, extending static methods with dynamic branching.

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray, where $N$ is the number of steps [G]. Early termination reduces the average number of steps, especially in sparse volumes or when opacity accumulates quickly [S2, unofficial].
*   **Memory Complexity:** $O(1)$ per ray (excluding texture storage) [G].
*   **Performance:** Dithering reduces aliasing artifacts from undersampling but does not eliminate transfer function or shading aliasing [S1, unofficial]. Early termination significantly speeds up rendering in transparent or sparse regions [S2, unofficial].
*   **Strengths:** Simple implementation, no need for complex acceleration structures, effective for dense volumes or when combined with other culling techniques [G].
*   **Limitations:** Fixed step size can lead to aliasing or missed thin structures if not carefully chosen. Dithering is a visual fix, not a true anti-aliasing method for high-frequency features [S1, unofficial]. Deterministic early termination introduces bias [G].
*   **When to Use:** Real-time volume rendering on GPUs where simplicity and speed are prioritized over perfect accuracy [G]. Suitable for dense volumes or when combined with other acceleration methods [G].
*   **When Not to Use:** When unbiased results are required (use Russian Roulette instead of deterministic termination) [G]. When thin structures must be captured reliably (use adaptive step sizes or acceleration structures) [G].

## Background
This method is commonly implemented in real-time volume rendering applications, particularly in WebGL and OpenGL contexts, leveraging fragment shaders for parallel ray marching [S1, unofficial][S2, unofficial]. It builds on standard front-to-back compositing and incorporates dithering techniques from computer graphics to mitigate aliasing, and early termination strategies from ray tracing to optimize performance [G].

## Sources
[S1] fargiolas/qvrc, https://github.com/fargiolas/qvrc, fetched 2026-10-26 (unofficial)
[S2] rbaravalle/webgl-volumetric, https://github.com/rbaravalle/webgl-volumetric, fetched 2026-10-27 (unofficial)
