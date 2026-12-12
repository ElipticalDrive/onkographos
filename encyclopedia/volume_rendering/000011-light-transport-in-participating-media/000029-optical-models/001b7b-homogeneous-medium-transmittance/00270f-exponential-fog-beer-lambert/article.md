# Exponential Fog (Beer-Lambert)

Also called: Classic Fog, Depth Fog, Distance Fog, Power Fog, Single Scattering Approximation with Fog, Traditional Volume Rendering, Zero-Scatter Term with Attenuation

## Overview
Exponential Fog (Beer-Lambert) blends object colors with a background (sky) color based on the viewer's distance from the object, using an exponential decay function derived from the Beer-Lambert law [S1, S2, S3, S4, S5, S6, S7, S8, unofficial]. It solves the problem of visualizing depth and hiding distant clipping artifacts by creating a smooth fade to the horizon [S1, S3, S6, unofficial]. Unlike [Linear Distance Fog](4409-linear-distance-fog.md), which uses a linear approximation for performance, Exponential Fog models physical light absorption via exponential decay, providing a natural falloff where fog density increases with distance [S1, S2, S3, S5, S6, unofficial]. It differs from [Height-based Fog with Directional In-scatter](4400-height-based-fog-with-directional-in-scatter.md) by ignoring volumetric scattering (in-scatter) and relying solely on attenuation (extinction) of the direct light path [S7, unofficial].

## How it works
**Inputs:**
*   `col`: The color of the object hit by the ray (vec3) [S5, unofficial].
*   `fogColor`: The color of the fog or sky (vec3) [S1, S2, S5, unofficial].
*   `viewDist` (or `d`): The Euclidean distance from the camera origin to the hit point (float) [S1, S3, S5, unofficial].
*   `FOG_DENSITY` (or `k`, `α`): The extinction coefficient controlling the rate of fog accumulation (float) [S1, S2, S3, S5, unofficial].
*   `FOG_START` (optional): The distance from the camera where fog begins to appear (float) [S1, unofficial].

**Outputs:**
*   `finalColor`: The blended color of the object and the fog (vec3) [S1, S2, S3, S5, unofficial].

**Data Structures:**
No complex data structures are required; the method operates on scalar distances and vector colors [G].

**Steps:**
1.  **Calculate Distance:** Determine the distance `viewDist` from the camera origin to the surface point. If the ray does not hit a surface, use the maximum render distance limit `tLimit` [S1, unofficial].
2.  **Compute Raw Fog Factor:** Calculate the unclamped fog factor `fogRaw` using the Beer-Lambert exponential decay formula. If `FOG_START` is defined, the distance is offset by this start point; otherwise, the full distance is used [S1, unofficial]:
    $$ \text{fogRaw} = 1 - e^{-\text{FOG\_DENSITY} \cdot \max(0.0, \text{viewDist} - \text{FOG\_START})} $$
    Some implementations use a squared distance term for sharper falloff:
    $$ \text{fogRaw} = 1 - e^{-k \cdot d^2} $$
    where $k$ is a small constant (e.g., $0.000002$ or $0.00007$) and $d$ is the distance [S2, S3, S8, unofficial].
3.  **Clamp Fog Factor:** Clamp `fogRaw` to a range slightly below $1.0$ (e.g., $[0.0, 0.97]$) to prevent the fog from completely obscuring the scene, ensuring the object remains faintly visible [S1, unofficial].
4.  **Blend Colors:** Mix the object color `col` with the fog color `fogColor` using the clamped fog factor:
    $$ \text{finalColor} = \text{mix}(\text{col}, \text{fogColor}, \text{fogFact}) $$
    This is equivalent to:
    $$ \text{finalColor} = \text{col} \cdot (1 - \text{fogFact}) + \text{fogColor} \cdot \text{fogFact} $$
    [S1, S2, S3, S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List

def exponential_fog(col: List[float], fog_color: List[float], view_dist: float, 
                    fog_density: float, fog_start: float = 0.0) -> List[float]:
    """
    Applies exponential fog blending based on Beer-Lambert law.
    
    Args:
        col: Object color at the hit point [r, g, b].
        fog_color: Background/sky color [r, g, b].
        view_dist: Distance from camera to hit point.
        fog_density: Extinction coefficient (alpha).
        fog_start: Distance from camera where fog begins.
        
    Returns:
        Blended final color [r, g, b].
    """
    # Step 1 & 2: Calculate raw fog factor
    effective_dist = max(0.0, view_dist - fog_start)
    fog_raw = 1.0 - math.exp(-fog_density * effective_dist)
    
    # Step 3: Clamp to prevent full occlusion
    fog_fact = min(0.97, max(0.0, fog_raw))
    
    # Step 4: Blend colors
    final_color = [
        fog_color[0] * fog_fact + col[0] * (1.0 - fog_fact),
        fog_color[1] * fog_fact + col[1] * (1.0 - fog_fact),
        fog_color[2] * fog_fact + col[2] * (1.0 - fog_fact)
    ]
    
    return final_color
```

**Parameters with Typical Values:**
*   `FOG_DENSITY` / `k`: $0.00007$ [S3, unofficial], $0.02$ [S2, unofficial], $0.000002$ [S8, unofficial].
*   `fogColor`: Often a dark blue-grey, e.g., `vec3(0.03, 0.04, 0.06)` [S2, unofficial], or derived from sky color [S1, unofficial].
*   `FOG_START`: Often $0.0$ or a small positive value to avoid fog at the immediate camera position [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Complete Occlusion:** If the fog factor reaches $1.0$, the object becomes invisible. Clamping the factor to $< 1.0$ (e.g., $0.97$) is recommended to maintain visibility of distant geometry [S1, unofficial].
*   **Squared vs. Linear Exponent:** Using $d^2$ in the exponent (as in [S2, S3, S8, unofficial]) creates a much sharper falloff than linear $d$ [S1, S5, unofficial]. Choose based on desired visual density.

## Subtopics

### [Fog Blending with Clouds](4123-fog-blending-with-clouds.md)
This method renders a cloud layer by mixing a fixed cloud color with the background (sky) color using distance-based exponential fog, outputting a semi-transparent result. It sets itself apart from siblings like [Height-based Fog with Directional In-scatter](4400-height-based-fog-with-directional-in-scatter.md) by avoiding per-sample fog calculations; instead, it computes a single weighted average depth for the ray passing through the cloud and applies the fog blend only at that specific depth. When to choose it: for simple cloud rendering without per-sample overhead [G].

### [Height-based Fog with Directional In-scatter](4400-height-based-fog-with-directional-in-scatter.md)
This method simulates aerial perspective by adding a directional in-scatter term to a height-based fog model, making distant objects appear hazy and colored by the sky or sun while maintaining distance perception. When to choose it: when atmospheric haze and sun-colored distant objects are desired [G].

### [Linear Distance Fog](4409-linear-distance-fog.md)
Linear distance fog is a depth-cueing technique that attenuates surface brightness linearly with view distance, fading colors toward black with a brightness floor to simulate atmospheric density or limited visibility. Unlike [Exponential Fog (Beer-Lambert)](3968-exponential-fog-beer-lambert.md), which models physical light absorption via exponential decay, linear fog is a geometric approximation implemented with integer or fixed-point arithmetic for performance. When to choose it: for performance-critical applications where linear depth cueing suffices [G].

#### Exponential Distance Fog
This variant renders a water plane with distance-based exponential fog and sRGB gamma correction to blend the water surface into the scene [S8, unofficial]. It computes fog distance from clip-space depth and applies an exponential falloff to the alpha channel [S8, unofficial].
*   **Definition:** Renders a water plane with distance-based exponential fog and sRGB gamma correction to blend the water surface into the scene [S8, unofficial].
*   **Steps:**
    1.  Sample texture color: `vec3 tex_col = texture(u_texture_0, uv).rgb;` [S8, unofficial].
    2.  Expand gamma: `tex_col = pow(tex_col, 2.2);` [S8, unofficial].
    3.  Compute fog distance from clip-space depth: `float fog_dist = gl_FragCoord.z / gl_FragCoord.w;` [S8, unofficial].
    4.  Calculate alpha using exponential falloff: `float alpha = mix(0.5, 0.0, 1.0 - exp(-0.000002 * fog_dist * fog_dist));` [S8, unofficial].
    5.  Compress gamma: `tex_col = pow(tex_col, 1/2.2);` [S8, unofficial].
    6.  Output `vec4(tex_col, alpha)` [S8, unofficial].
*   **Formula:** $\alpha = \text{mix}(0.5, 0.0, 1.0 - e^{-k \cdot d^2})$, where $d$ is fog distance and $k = 0.000002$ [S8, unofficial].
*   **Parameters:** Gamma = `vec3(2.2)`, inv_gamma = `vec3(1/2.2)` for linear-to-sRGB and sRGB-to-linear conversion [S8, unofficial].
*   **Code:**
    ```glsl
    void main() {
        vec3 tex_col = texture(u_texture_0, uv).rgb;
        tex_col = pow(tex_col, gamma);
        float fog_dist = gl_FragCoord.z / gl_FragCoord.w;
        float alpha = mix(0.5, 0.0, 1.0 - exp(-0.000002 * fog_dist * fog_dist));
        tex_col = pow(tex_col, inv_gamma);
        fragColor = vec4(tex_col, alpha);
    }
    ```
    [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per pixel, as it involves a constant number of arithmetic operations (exponential, multiplication, addition) [G].
*   **Memory Complexity:** $O(1)$, requiring only scalar variables for distance and color [G].
*   **Performance:** Reduces draw distance and improves performance by coloring every pixel on screen based on its distance from the camera [S6, unofficial].
*   **Strengths:** Simple to implement, physically plausible falloff, effective for hiding clipping planes and tiling artifacts [S3, unofficial].
*   **Limitations:** Does not account for volumetric scattering (in-scatter), so it cannot simulate light scattering within the fog itself [S7, unofficial]. Density can vary with height in some implementations rather than assuming a strictly homogeneous medium [S5, unofficial].
*   **When to Use:** Real-time applications where performance is critical, or when a simple depth cue is needed [S6, unofficial].
*   **When Not to Use:** When realistic volumetric lighting or light scattering within the fog is required, as this method ignores in-scatter [S7, unofficial].

## Background
Exponential Fog is based on the Beer-Lambert law, which describes the attenuation of light as it passes through a medium [S1, S5, unofficial]. It is a classic technique in computer graphics, historically referenced by Blue Sky (though their implementation was surface-only up to second bounce) and used in the Houdini ray marcher (hosted by Caleb Howard) and Wren [S7, unofficial]. It is also featured in Inigo Quilez's raymarching tutorials [S5, unofficial]. The method is used in voxel engines and shader-based rendering to simulate atmospheric perspective [S1, S4, S6, unofficial].

## Sources
[S1] GitHub - razzle-reinizu/Voxel-World-Shader: A GLSL voxel-world shader ..., https://github.com/razzle-reinizu/Voxel-World-Shader, fetched 2026-10-25 (unofficial)
[S2] arguskern/lumina-graphics-lab, https://github.com/arguskern/lumina-graphics-lab, fetched 2026-10-26 (unofficial)
[S3] PIGJET/neon-raymarcher, https://github.com/PIGJET/neon-raymarcher, fetched 2026-10-27 (unofficial)
[S4] herbal1st/pyvorengi-sdk-demo, https://github.com/herbal1st/pyvorengi-sdk-demo, fetched 2026-10-27 (unofficial)
[S5] Painting with Math: A Gentle Study of Raymarching, https://blog.maximeheckel.com/posts/painting-with-math-a-gentle-study-of-raymarching/, fetched 2026-10-27 (unofficial)
[S6] Building beautiful worlds across platforms with PlayCanvas and the Magnopus Web Renderer; featuring volumetric lighting — Mag..., https://www.magnopus.com/blog/building-beautiful-worlds-across-platforms-with-playcanvas-and-the-magnopus-web-renderer-featuring-volumetric-lighting, fetched 2026-10-29 (unofficial)
[S7] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
[S8] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
