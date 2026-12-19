# Procedural Cirrus Cloud Rendering


## Overview
Procedural Cirrus Cloud Rendering is a technique for generating the appearance of high-altitude ice-crystal clouds using layered fractal Brownian motion (fbm) noise on a 2D plane projected from the view ray, modulated by wind direction and time to create strands, hooks, and fibres [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** View ray direction ($rayDir$), sun direction ($sunDir$), sun height ($sunHeight$), time ($time$), sky radiance scale ($SKY\_RADIANCE\_SCALE$), cloud plane scale ($CIRRUS\_SCALE$), and cloud brightness ($CIRRUS\_BRIGHTNESS$) [S1, unofficial].
*   **Outputs:** Cloud density and final linear radiance color [S1, unofficial].

**Data Structures**
No persistent data structures are required; the method is stateless and computed per ray [S1, unofficial].

**Parameters**
*   $CIRRUS\_HEIGHT = 0.15$ [S1, unofficial].
*   $CIRRUS\_WIND = (0.94, 0.34)$ [S1, unofficial].
*   $CIRRUS\_DRIFT = 0.02$ [S1, unofficial].
*   $CIRRUS\_COVERAGE = 0.45$ [S1, unofficial].
*   $CIRRUS\_MAX\_OPACITY = 0.85$ [S1, unofficial].
*   $CIRRUS\_SCALE$ and $CIRRUS\_BRIGHTNESS$ are used in the formulas but their values are not given in the sources [G].

**Algorithm Steps**
1.  **Ray Projection:** Project the view ray direction onto the cloud plane: $plane = rayDir.xz \times \frac{CIRRUS\_HEIGHT}{\max(rayDir.y, 0.02)} \times CIRRUS\_SCALE$ [S1, unofficial].
2.  **Wind Frame:** Compute wind-aligned coordinates: $across = (-CIRRUS\_WIND.y, CIRRUS\_WIND.x)$, $wind\_frame.x = dot(plane, CIRRUS\_WIND)$, $wind\_frame.y = dot(plane, across)$ [S1, unofficial].
3.  **Animation:** Drift the wind frame: $wind\_frame.x += time \times CIRRUS\_DRIFT$ [S1, unofficial].
4.  **Aliasing Control:** Calculate pixel width across the wind: $pixel\_across = fwidth(wind\_frame.y)$ [S1, unofficial].
5.  **Visibility:** Return zero density if $rayDir.y < 0.02$ [S1, unofficial].
6.  **Patches:** Generate base coverage: $patches = fbm(wind\_frame \times (0.25, 0.5), 4)$ [S1, unofficial].
7.  **Patch Smoothing:** $patches = smoothstep(0.55 - CIRRUS\_COVERAGE \times 0.3, 0.75 - CIRRUS\_COVERAGE \times 0.3, patches)$ [S1, unofficial].
8.  **Hooks:** $hooks = fbm(wind\_frame \times (0.6, 1.2) + (31.7, 5.3), 3)$ [S1, unofficial].
9.  **Strand Frame:** $strand\_frame = wind\_frame + (0.0, hooks \times 0.8)$ [S1, unofficial].
10. **Strands:** $strands = fbm(strand\_frame \times (0.8, 7.0) + (-12.1, 47.9), 4)$ [S1, unofficial].
11. **Strand Smoothing:** $strands = smoothstep(0.3, 0.85, strands)$ [S1, unofficial].
12. **Fibres:** $fibres = fbm(strand\_frame \times (1.5, 28.0) + (7.3, -21.4), 3)$ [S1, unofficial].
13. **Fibre Smoothing:** $fibres = smoothstep(0.25, 0.75, fibres)$ [S1, unofficial].
14. **Fibre Horizon Fade:** $fibres = mix(fibres, 0.5, smoothstep(0.15, 0.4, pixel\_across \times 28.0))$ [S1, unofficial].
15. **Density:** $density = patches \times strands \times mix(0.35, 1.0, fibres)$ [S1, unofficial].
16. **Fray:** $fray = fbm(strand\_frame \times (3.0, 16.0) + (-3.9, 13.1), 2)$ [S1, unofficial].
17. **Fray Horizon Fade:** $fray = mix(fray, 0.6, smoothstep(0.15, 0.4, pixel\_across \times 16.0))$ [S1, unofficial].
18. **Fray Application:** $density *= mix(fray \times fray \times 1.6, 1.0, smoothstep(0.1, 0.5, density))$ [S1, unofficial].
19. **Density Horizon Fade:** $density *= smoothstep(0.03, 0.22, rayDir.y)$ [S1, unofficial].
20. **Final Density:** $return density \times CIRRUS\_MAX\_OPACITY$ [S1, unofficial].
21. **Radiance Base:** $colour = vec3(1.0) \times CIRRUS\_BRIGHTNESS$ [S1, unofficial].
22. **Sun Scattering:** $colour += vec3(1.0, 0.97, 0.9) \times pow(sunDot, 8.0) \times 1.5 \times sunHeight$ [S1, unofficial].
23. **Sunset Factor:** $sunsetFactor = smoothstep(0.0, 0.2, sunHeight) \times (1.0 - smoothstep(0.2, 0.5, sunHeight))$ [S1, unofficial].
24. **Sunset Tint:** $colour = mix(colour, colour \times vec3(1.0, 0.75, 0.5), sunsetFactor \times 0.4)$ [S1, unofficial].
25. **Sky Scaling:** $return colour \times SKY\_RADIANCE\_SCALE$ [S1, unofficial].
26. **Integration:** In the main shader, compute $rayDir$ from fragment clip position, $sunDir$ and $time$ from push constants, base sky color from aerial and sun disc radiance, mix cloud radiance by density, and output linear radiance [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec2:
    def __init__(self, x, y): self.x, self.y = x, y
    def __mul__(self, s): return Vec2(self.x * s, self.y * s)
    def __add__(self, o): return Vec2(self.x + o.x, self.y + o.y)
    def dot(self, o): return self.x * o.x + self.y * o.y

class Vec3:
    def __init__(self, r, g, b): self.r, self.g, self.b = r, g, b
    def __mul__(self, s): return Vec3(self.r * s, self.g * s, self.b * s)
    def __add__(self, o): return Vec3(self.r + o.r, self.g + o.g, self.b + o.b)
    def dot(self, o): return self.r * o.r + self.g * o.g + self.b * o.b
    def mix(self, o, t): return Vec3(self.r + (o.r - self.r) * t, self.g + (o.g - self.g) * t, self.b + (o.b - self.b) * t)

def noise(p):
    # Standard 2D value noise for self-containment
    x, y = p.x, p.y
    n = int(x) + int(y) * 57
    n = (n << 13) ^ n
    return 1.0 - 2.0 * ((n * (n * n * 15731 + 789221) + 1376312589) & 0x7fffffff) / 1073741824.0

def fbm(p, octaves):
    value, amp, freq = 0.0, 0.5, 1.0
    for _ in range(octaves):
        value += amp * noise(p * freq)
        amp *= 0.5
        freq *= 2.0
    return value

def smoothstep(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)

def procedural_cirrus_cloud_rendering(rayDir, sunDir, sunHeight, time, SKY_RADIANCE_SCALE, CIRRUS_SCALE, CIRRUS_BRIGHTNESS, pixel_across):
    CIRRUS_HEIGHT, CIRRUS_WIND, CIRRUS_DRIFT = 0.15, Vec2(0.94, 0.34), 0.02
    CIRRUS_COVERAGE, CIRRUS_MAX_OPACITY = 0.45, 0.85

    plane = Vec2(rayDir.x, rayDir.z) * (CIRRUS_HEIGHT / max(rayDir.y, 0.02)) * CIRRUS_SCALE
    across = Vec2(-CIRRUS_WIND.y, CIRRUS_WIND.x)
    wind_frame = Vec2(plane.dot(CIRRUS_WIND), plane.dot(across))
    wind_frame.x += time * CIRRUS_DRIFT

    if rayDir.y < 0.02: return 0.0, Vec3(0.0, 0.0, 0.0)

    patches = smoothstep(0.55 - CIRRUS_COVERAGE * 0.3, 0.75 - CIRRUS_COVERAGE * 0.3, fbm(wind_frame * Vec2(0.25, 0.5), 4))
    hooks = fbm(wind_frame * Vec2(0.6, 1.2) + Vec2(31.7, 5.3), 3)
    strand_frame = Vec2(wind_frame.x, wind_frame.y + hooks * 0.8)

    strands = smoothstep(0.3, 0.85, fbm(strand_frame * Vec2(0.8, 7.0) + Vec2(-12.1, 47.9), 4))
    fibres = smoothstep(0.25, 0.75, fbm(strand_frame * Vec2(1.5, 28.0) + Vec2(7.3, -21.4), 3))
    fibres = fibres.mix(Vec3(0.5, 0.5, 0.5), smoothstep(0.15, 0.4, pixel_across * 28.0))

    density = patches * strands * mix(0.35, 1.0, fibres.r)
    fray = fbm(strand_frame * Vec2(3.0, 16.0) + Vec2(-3.9, 13.1), 2)
    fray = fray * (1.0 - smoothstep(0.15, 0.4, pixel_across * 16.0)) + 0.6 * smoothstep(0.15, 0.4, pixel_across * 16.0)
    density *= mix(fray * fray * 1.6, 1.0, smoothstep(0.1, 0.5, density))
    density *= smoothstep(0.03, 0.22, rayDir.y)
    final_density = density * CIRRUS_MAX_OPACITY

    colour = Vec3(1.0, 1.0, 1.0) * CIRRUS_BRIGHTNESS
    sunDot = Vec3(rayDir.x, rayDir.y, rayDir.z).dot(Vec3(sunDir.x, sunDir.y, sunDir.z)) / (math.sqrt(rayDir.x**2 + rayDir.y**2 + rayDir.z**2) * math.sqrt(sunDir.x**2 + sunDir.y**2 + sunDir.z**2))
    scatter = pow(sunDot, 8.0) * 1.5 * sunHeight
    colour = colour + Vec3(1.0, 0.97, 0.9) * scatter

    sunsetFactor = smoothstep(0.0, 0.2, sunHeight) * (1.0 - smoothstep(0.2, 0.5, sunHeight))
    tint = Vec3(1.0, 0.75, 0.5)
    colour = colour.mix(colour * tint, sunsetFactor * 0.4)
    cloud_radiance = colour * SKY_RADIANCE_SCALE

    return final_density, cloud_radiance
```

**Edge Cases and Pitfalls**
*   **Downward Rays:** Rays with $y < 0.02$ are treated as having zero density [S1, unofficial].
*   **Horizon Aliasing:** The `pixel_across` calculation controls aliasing near the horizon where the cloud plane is viewed at a grazing angle [S1, unofficial].
*   **Undefined Parameters:** $CIRRUS\_SCALE$ and $CIRRUS\_BRIGHTNESS$ are used in formulas but no values are provided in the sources [G].
*   **Derivatives:** The use of `fwidth` requires access to screen-space derivatives, which are typically available in fragment shaders but not in CPU-based ray tracers without additional logic [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per pixel, as it involves a fixed number of noise evaluations and arithmetic operations [G].
*   **Memory Complexity:** $O(1)$, as no volume data structures are stored [G].
*   **Strengths:** Extremely fast rendering; no memory bandwidth issues; easy to integrate into existing ray tracers; visually plausible for high-altitude clouds [G].
*   **Limitations:** No volumetric scattering (no self-shadowing, no subsurface scattering); limited to a single plane; aliasing can occur if not handled by the horizon fade; requires manual tuning of parameters for different scenes [G].
*   **When to Use:** Real-time rendering of high-altitude cirrus clouds; background sky elements; when performance is critical and volumetric accuracy is not required [G].
*   **When Not to Use:** Low-altitude clouds requiring volumetric effects; scenes with complex lighting interactions within the cloud; when physical accuracy is required [G].

## Background
The method is implemented in the VoxelPhase project [S1, unofficial]. It is designed for real-time graphics and integrates with a sky rendering pipeline that includes aerial radiance and sun disc radiance [S1, unofficial].

## Sources
[S1] migaelstrydom/VoxelPhase, https://github.com/migaelstrydom/VoxelPhase, fetched 2026-10-28 (unofficial)
