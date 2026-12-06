# Uniforms::Iteration


## Overview
`Uniforms::Iteration` updates rendering parameters based on the current iteration count, including resolution multipliers, pixel growth, step counts, and ambient occlusion settings [S1, unofficial]. It differs from core sampling logic by dynamically adjusting shader uniforms and debug visualization parameters rather than performing ray marching or accumulation [G].

## How it works
**Inputs and Outputs:**
- Input: Current iteration index $it$, camera dimensions $w$ and $h$, debug configuration object `debug`, and target `uniforms` structure [S1, unofficial].
- Output: Updated fields in `resolution_multipiers`, `camera`, `sphere_trace`, `shadows`, `user_itercount`, and `ambient_occolution` [S1, unofficial].

**Data Structures:**
The method assumes the following layout for the `debug` object [S1, unofficial]:
- `debug.functions`: callable functions parameterized by iteration $t$.
  - `resolution_multipier(t)`: returns a float multiplier.
  - `spheretrace_stepcount(t)`: returns an integer step count.
  - `shadow_stepcount(t)`: returns an integer step count.
  - `user_itercount(t)`: returns an integer count.
- `debug.ambient`: contains `start_iternum` (integer threshold) and `algorithm` (integer offset).
- `debug.view`: contains `fow_mult` (float multiplier).

**Numbered Steps:**
1. Update texture resolution: $resolution\_multipiers.texture = resolution\_multipiers.camera$ [S1, unofficial].
2. Calculate pixel growth: $m = debug.functions.resolution\_multipier(it)$, then $camera.pixel\_growth = \frac{1.41421356237}{\|glm::vec2(w \times m, h \times m)\|} \times 2.0$ [S1, unofficial].
3. Update camera resolution: $resolution\_multipiers.camera = glm::vec2(m)$ [S1, unofficial].
4. Update normalized size: $camera.normalized\_size = glm::vec2(w \times m, h \times m)$ [S1, unofficial].
5. Normalize and scale by FOV: $camera.normalized\_size = glm::normalize(camera.normalized\_size) \times debug.view.fow\_mult$ [S1, unofficial].
6. Set sphere trace step count: $sphere\_trace.stepcount = \lfloor debug.functions.spheretrace\_stepcount(it) \rfloor$ [S1, unofficial].
7. Set shadow step count: $shadows.stepcount = \lfloor debug.functions.shadow\_stepcount(it) \rfloor$ [S1, unofficial].
8. Set user iteration count: $user\_itercount = \lfloor debug.functions.user\_itercount(it) \rfloor$ [S1, unofficial].
9. Calculate AO iteration number: $ambient\_occolution.ao\_iternum = it - debug.ambient.start\_iternum$ [S1, unofficial].
10. Select AO algorithm: if $it \le debug.ambient.start\_iternum$ then $Uniforms::AMBIENT\_0$ else $Uniforms::AMBIENT\_0 + debug.ambient.algorithm$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

AMBIENT_0 = 0  # Base AO algorithm constant [G]

def uniforms_iteration_update(it, w, h, debug, uniforms):
    # Step 1: Update texture resolution
    uniforms.resolution_multipiers.texture = uniforms.resolution_multipiers.camera

    # Step 2: Calculate pixel growth
    m = debug.functions.resolution_multipier(it)
    scaled_w = w * m
    scaled_h = h * m
    vec_len = math.sqrt(scaled_w**2 + scaled_h**2)
    uniforms.camera.pixel_growth = (1.41421356237 / vec_len) * 2.0

    # Step 3: Update camera resolution
    uniforms.resolution_multipiers.camera = (m, m)

    # Step 4: Update normalized size
    uniforms.camera.normalized_size = (scaled_w, scaled_h)

    # Step 5: Normalize and scale by FOV
    norm_len = math.sqrt(uniforms.camera.normalized_size[0]**2 + uniforms.camera.normalized_size[1]**2)
    uniforms.camera.normalized_size = (
        uniforms.camera.normalized_size[0] / norm_len * debug.view.fow_mult,
        uniforms.camera.normalized_size[1] / norm_len * debug.view.fow_mult
    )

    # Step 6: Set sphere trace step count
    uniforms.sphere_trace.stepcount = int(debug.functions.spheretrace_stepcount(it))

    # Step 7: Set shadow step count
    uniforms.shadows.stepcount = int(debug.functions.shadow_stepcount(it))

    # Step 8: Set user iteration count
    uniforms.user_itercount = int(debug.functions.user_itercount(it))

    # Step 9: Calculate AO iteration number
    uniforms.ambient_occolution.ao_iternum = it - debug.ambient.start_iternum

    # Step 10: Select AO algorithm
    if it <= debug.ambient.start_iternum:
        uniforms.ambient_occolution.algorithm = AMBIENT_0
    else:
        uniforms.ambient_occolution.algorithm = AMBIENT_0 + debug.ambient.algorithm
```

**Parameters with typical values:**
Not given in the sources.

**Edge cases and pitfalls:**
Not given in the sources.

## Operating characteristics
Not given in the sources.

## Background
The method is implemented within the Interactive SDF Renderer project [S1, unofficial]. It enables real-time adjustment of rendering parameters during iterative sampling [G].

## Sources
[S1] Csabix/Interactive-SDF-Renderer, https://github.com/Csabix/Interactive-SDF-Renderer, fetched 2026-10-27 (unofficial)
