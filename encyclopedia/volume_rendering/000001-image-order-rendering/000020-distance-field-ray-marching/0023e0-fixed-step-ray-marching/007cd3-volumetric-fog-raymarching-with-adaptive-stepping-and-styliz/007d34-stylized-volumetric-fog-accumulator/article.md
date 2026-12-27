# Stylized Volumetric Fog Accumulator


## Overview
A fog rendering technique that uses a stylized accumulator to maintain even density distribution across the scene, avoiding density hotspots in the distance that occur with realistic accumulators when mapping fog below the camera [S1, unofficial]. It sets itself apart from standard volumetric approaches by prioritizing visual consistency over physical accuracy in density falloff, specifically addressing the issue where increasing particulate density to fill space below the camera creates unnatural bright spots far away [S1, unofficial].

## How it works
The method composites pre-calculated fog color and lighting with accumulated shadow and density data from the preceding raymarching pass [S1, unofficial].

**Inputs and Outputs:**
*   **Inputs:** `fogColor` (base fog color and alpha), `lightColor` (primary light source color), `accumulation` (total particulate density), `shadowAccumulation` (total shadow factor), `distanceMarched` (total ray distance), `dotRaySun` (dot product of ray and sun directions), `_ShadowStrength` (shadow intensity parameter), `_ShadowReverseStrength` (shadow distance falloff parameter) [S1, unofficial].
*   **Output:** `float4` representing the final fog color with alpha [S1, unofficial].

**Data Structures:** The accumulator operates on scalar values accumulated during the preceding raymarching step, requiring no complex data structures [S1, unofficial].

**Parameters:**
*   `_ShadowStrength`: Controls the strength of shadows on the fog. Higher values result in stronger and darker shadows [S1, unofficial].
*   `_ShadowReverseStrength`: Controls the reverse strength of shadows. Typically kept low to prevent shadows cast by objects into the fog from extending for very long distances, especially at low sun angles [S1, unofficial].

**Steps:**
1. Calculate `fogColor` and `lightColor` [S1, unofficial].
2. Perform raymarching and accumulate particulates and shadow [S1, unofficial].
3. Calculate `totalShadow` using the stylized accumulation formula [S1, unofficial].
4. Calculate `totalLighting` by multiplying `lightColor` by `totalShadow` [S1, unofficial].
5. Calculate `ambientLighting` as a fraction of `lightColor` (specifically 10%) [S1, unofficial].
6. Determine the final lighting by taking the maximum of `totalLighting` and `ambientLighting` [S1, unofficial].
7. Compute the final RGB color by multiplying `fogColor.rgb` by the final lighting, and the final Alpha by multiplying `fogColor.a` by the saturated `accumulation` [S1, unofficial].
8. Return the resulting `float4` [S1, unofficial].

**Formulas:**
$$ \text{totalShadow} = 1.0 - \left( \text{saturate}\left(\frac{\text{shadowAccumulation}}{\text{distanceMarched}}\right) \times \text{lerp}(\_ShadowStrength \times \_ShadowReverseStrength, \_ShadowStrength, \text{dotRaySun}) \right) $$

$$ \text{totalLighting} = \text{lightColor} \times \text{totalShadow} $$

$$ \text{ambientLighting} = \text{lightColor} \times 0.1 $$

$$ \text{finalLighting} = \max(\text{totalLighting}, \text{ambientLighting}) $$

$$ \text{result.rgb} = \text{fogColor.rgb} \times \text{finalLighting} $$

$$ \text{result.a} = \text{fogColor.a} \times \text{saturate}(\text{accumulation}) $$

Where:
*   $\text{saturate}(x) = \max(0.0, \min(1.0, x))$ [G]
*   $\text{lerp}(a, b, t) = a + t(b - a)$ [G]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def stylized_accumulator(fog_color, light_color, accumulation, shadow_accumulation, distance_marched, dot_ray_sun, shadow_strength, shadow_reverse_strength):
    # Clamp accumulation to [0, 1]
    sat_accumulation = max(0.0, min(1.0, accumulation))
    
    # Guard against division by zero
    if distance_marched == 0:
        normalized_shadow = 0.0
    else:
        normalized_shadow = shadow_accumulation / distance_marched
    
    # Saturate normalized shadow
    sat_normalized_shadow = max(0.0, min(1.0, normalized_shadow))
    
    # Calculate blended shadow strength: lerp(start, end, t)
    shadow_strength_blend = shadow_strength * shadow_reverse_strength + dot_ray_sun * (shadow_strength - (shadow_strength * shadow_reverse_strength))
    
    # Calculate total shadow factor
    total_shadow = 1.0 - (sat_normalized_shadow * shadow_strength_blend)
    
    # Calculate lighting components
    total_lighting = light_color * total_shadow
    ambient_lighting = light_color * 0.1
    
    # Use max to ensure ambient light is never darker than ambient baseline
    final_lighting = max(total_lighting, ambient_lighting)
    
    # Compose final color
    result_rgb = fog_color.rgb * final_lighting
    result_a = fog_color.a * sat_accumulation
    
    return result_rgb, result_a
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If `distanceMarched` is 0, the division in the shadow calculation must be guarded to prevent NaN or infinity results [G].
*   **Shadow Distance:** If `_ShadowReverseStrength` is too high, shadows cast by objects into the fog will extend for very long distances, particularly at low sun angles, creating visually incorrect results [S1, unofficial].
*   **Density Hotspots:** Using a realistic accumulator when mapping fog below the camera requires increasing particulate density, which develops density hotspots in the distance. The stylized accumulator avoids this by providing even density distribution [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per pixel, as it performs a fixed number of arithmetic operations after the raymarching pass is complete [G].
*   **Memory Complexity:** $O(1)$, requiring only scalar registers for intermediate calculations [G].
*   **Strengths:** Provides visually consistent fog density regardless of camera position relative to the volume, specifically preventing the "hotspot" artifacts common in physically based accumulators when the camera is inside or below the fog volume [S1, unofficial].
*   **Limitations:** It is not physically accurate; density does not decay naturally with distance in the same way as real-world scattering [S1, unofficial].
*   **When to use:** Real-time rendering where visual consistency and performance are prioritized over physical accuracy, particularly in scenes with large fog volumes where the camera may move within or below the fog layer [S1, unofficial].
*   **When not to use:** Physically based rendering pipelines requiring accurate light transport and density falloff [S1, unofficial].

## Background
The technique was described in a technical article on volumetric fog rendering [S1, unofficial]. It was developed as a solution to visual artifacts produced by standard accumulation methods when handling fog volumes that extend below the camera's view frustum [S1, unofficial]. The author notes that while physically accurate accumulation works for fog above the camera, it fails to produce the expected visual result for fog below, necessitating this stylized approach [S1, unofficial].

## Sources
[S1] Rendering Volumetric Fog Using Custom URP Render Pass · Vertex Fragment, https://www.vertexfragment.com/ramblings/urp-volumetric-fog/, fetched 2026-10-31 (unofficial)
