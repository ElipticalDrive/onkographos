# World-Lattice Sun Sampling
Also called: light-side sampling over a lattice
## Overview
World-Lattice Sun Sampling computes ambient room lighting by sampling a fixed world lattice of columns, ensuring that the lighting pattern does not resample or shift as the player walks, unlike viewer-centric sampling [S1, unofficial]. It builds on [Light Ray Sampling](4885-light-ray-sampling.md) to handle direct sunlight contributions [S1, unofficial].

## How it works
**Inputs:**
- `eye`: Player eye position ($Vec3$).
- `sun_true`: Normalized sun direction vector ($Vec3$).
- `sun_col`: Sun color vector ($Vec3$).
- `sun_ref`: Reference sun color for normalization ($Vec3$).
- `LATTICE`: Spacing of the fixed world lattice points in world units [S1, unofficial].
- `RANGE`: Maximum distance from the eye to consider a lattice column [S1, unofficial].
- `FADE`: Width of the fade-out zone at the edge of the RANGE [S1, unofficial].
- `SUN_REACH`: Maximum distance for the sun visibility check cast [S1, unofficial].
- `LIT_GAIN`: Constant gain multiplier applied to the final spherical harmonic coefficients [S1, unofficial].
- `PROBE_UP`: Height multiplier for the upward probe ray [S1, unofficial].

**Outputs:**
- `sh`: Spherical Harmonic coefficients ($Vec4$ array, typically 4 coefficients for 1st order) [S1, unofficial].
- `intensity`: Normalized lighting intensity ($float$) [S1, unofficial].

**Data Structures:**
- `sh`: Array of 4 floats representing SH coefficients $[c_0, c_1, c_2, c_3]$ [S1, unofficial].
- `hit`: Raycast result containing `center` ($Vec3$), `n` ($Vec3$, surface normal), and `id` ($Tuple$) [S1, unofficial]. Albedo is extracted from `hit.id.0` [S1, unofficial].

**Parameters:**
- `LATTICE`: Not given in the sources [S1, unofficial].
- `RANGE`: Not given in the sources [S1, unofficial].
- `FADE`: Not given in the sources [S1, unofficial].
- `SUN_REACH`: Not given in the sources [S1, unofficial].
- `LIT_GAIN`: Not given in the sources [S1, unofficial].
- `PROBE_UP`: Not given in the sources [S1, unofficial].

**Steps:**
1. Initialize `sh` to zero, `weight_all` to 0.0, and `lit_flux` to 0.0 [S1, unofficial].
2. Initialize counters `hits`, `faced`, `sunny`, and `seen` to 0 [S1, unofficial].
3. If `sun_col.max_element() <= 1e-5`, return zero SH and intensity 0.0 [S1, unofficial].
4. Calculate the center of the lattice cell containing the eye's X and Z coordinates: $cx = \text{round}(eye.x / LATTICE) \times LATTICE$ and $cz = \text{round}(eye.z / LATTICE) \times LATTICE$ [S1, unofficial].
5. Calculate the Y coordinate of the lattice cell top below or at the eye: $top = \text{floor}(eye.y / LATTICE) \times LATTICE$ [S1, unofficial]. This prevents the ray start from being inside a solid ceiling cell [S1, unofficial].
6. Calculate `steps`: $steps = \lfloor RANGE / LATTICE \rfloor$ [S1, unofficial].
7. Iterate `i` and `j` from `-steps` to `steps` inclusive [S1, unofficial].
8. Calculate world lattice point: $wx = cx + i \times LATTICE$ and $wz = cz + j \times LATTICE$ [S1, unofficial].
9. Cast a ray from $(wx + 0.5, top + 0.5, wz + 0.5)$ in direction $-Y$ with max distance $PROBE\_UP \times 2.0$ [S1, unofficial].
10. If no hit, continue to next lattice point [S1, unofficial].
11. Let `hit` be the result. Calculate $cos\_sun = hit.n \cdot sun\_true$ [S1, unofficial].
12. If $cos\_sun \le 0.0$, continue (surface not lit by sun) [S1, unofficial].
13. Calculate face position: $face\_pos = hit.center + hit.n \times 0.51$ [S1, unofficial].
14. Calculate vector to eye: $to\_eye = eye - face\_pos$ and $d = \|to\_eye\|$ [S1, unofficial].
15. If $d$ is not in range $[0.5, RANGE]$, continue [S1, unofficial].
16. Calculate fade factor: $fade = 1.0 - \text{smoothstep}(RANGE - FADE, RANGE, d)$ [S1, unofficial].
17. If $fade \le 0.001$, continue [S1, unofficial].
18. Increment `weight_all` by `fade` [S1, unofficial]. This normalizes the final SH to represent the average color of lit surfaces weighted by visibility [S1, unofficial].
19. Cast a ray from `face_pos` in direction `sun_dir` with max distance `SUN_REACH` [S1, unofficial].
20. If a hit occurs (sun blocked), continue [S1, unofficial].
21. Cast a ray from `face_pos` in direction $dir = to\_eye / d$ with max distance $d - 0.05$ [S1, unofficial].
22. If a hit occurs (surface occluded from eye), continue [S1, unofficial].
23. Increment `seen` [S1, unofficial].
24. Get albedo $a$ from `hit.id.0`, normalized to $[0,1]$ [S1, unofficial].
25. Calculate light contribution: $l = a \times sun\_col \times (cos\_sun \times fade)$ [S1, unofficial].
26. Update SH coefficients using $g = -dir$: $sh[0] += l \times 0.282095$, $sh[1] += l \times (0.488603 \times g.y)$, $sh[2] += l \times (0.488603 \times g.z)$, $sh[3] += l \times (0.488603 \times g.x)$ [S1, unofficial].
27. Increment `lit_flux` by $cos\_sun \times fade$ [S1, unofficial].
28. After loops, if `weight_all > 1e-4`, normalize SH: $sh[c] *= LIT\_GAIN / weight\_all$ for each $c \in sh$ [S1, unofficial].
29. Calculate intensity: $sun = sun\_col.max\_element() / sun\_ref.max(1e-3)$ and $intensity = \text{clamp}(lit\_flux / weight\_all \times sun, 0.0, 1.0)$ [S1, unofficial].
30. If `weight_all <= 1e-4`, set `intensity = 0.0` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def length(v): return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
def normalize(v):
    l = length(v)
    return (v[0]/l, v[1]/l, v[2]/l) if l > 0 else (0.0, 0.0, 0.0)
def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t*t*(3 - 2*t)
def clamp(v, lo, hi): return max(lo, min(hi, v))
def max_vec(v): return max(v[0], v[1], v[2])

def cast_ray(origin, direction, max_distance):
    # Standard voxel raycast implementation [G]
    # Returns hit object with .center, .normal, .albedo or None
    return None

def world_lattice_sun_sampling(eye, sun_true, sun_col, sun_ref, LATTICE, RANGE, FADE, SUN_REACH, LIT_GAIN, PROBE_UP):
    sh = [0.0, 0.0, 0.0, 0.0]
    weight_all = 0.0
    lit_flux = 0.0
    hits = 0
    faced = 0
    sunny = 0
    seen = 0

    if max_vec(sun_col) <= 1e-5:
        return sh, 0.0

    cx = round(eye[0] / LATTICE) * LATTICE
    cz = round(eye[2] / LATTICE) * LATTICE
    top = math.floor(eye[1] / LATTICE) * LATTICE
    steps = int(RANGE / LATTICE)

    for i in range(-steps, steps + 1):
        for j in range(-steps, steps + 1):
            wx = cx + i * LATTICE
            wz = cz + j * LATTICE
            ray_start = (wx + 0.5, top + 0.5, wz + 0.5)
            ray_dir = (0.0, -1.0, 0.0)
            max_dist = PROBE_UP * 2.0

            hit = cast_ray(ray_start, ray_dir, max_dist)
            if hit is None:
                continue
            hits += 1

            cos_sun = dot(hit.normal, sun_true)
            if cos_sun <= 0.0:
                continue
            faced += 1

            face_pos = (hit.center[0] + hit.normal[0] * 0.51,
                        hit.center[1] + hit.normal[1] * 0.51,
                        hit.center[2] + hit.normal[2] * 0.51)

            to_eye = (eye[0] - face_pos[0], eye[1] - face_pos[1], eye[2] - face_pos[2])
            d = length(to_eye)

            if d < 0.5 or d > RANGE:
                continue

            fade = 1.0 - smoothstep(RANGE - FADE, RANGE, d)
            if fade <= 0.001:
                continue

            weight_all += fade

            sun_hit = cast_ray(face_pos, sun_true, SUN_REACH)
            if sun_hit is not None:
                continue
            sunny += 1

            dir_to_eye = normalize(to_eye)
            eye_hit = cast_ray(face_pos, dir_to_eye, d - 0.05)
            if eye_hit is not None:
                continue
            seen += 1

            a = hit.albedo
            l = [a * sun_col[k] * (cos_sun * fade) for k in range(3)]

            g = [-dir_to_eye[k] for k in range(3)]
            sh[0] += l[0] * 0.282095
            sh[1] += l[1] * (0.488603 * g[1])
            sh[2] += l[2] * (0.488603 * g[2])
            sh[3] += l[0] * (0.488603 * g[0])

            lit_flux += cos_sun * fade

    intensity = 0.0
    if weight_all > 1e-4:
        for c in range(4):
            sh[c] *= LIT_GAIN / weight_all
        sun_norm = max_vec(sun_col) / max(sun_ref[0], max(sun_ref[1], sun_ref[2], 1e-3))
        intensity = clamp(lit_flux / weight_all * sun_norm, 0.0, 1.0)
    else:
        intensity = 0.0

    return sh, intensity
```

**Edge Cases and Pitfalls:**
- Probing straight down only finds floors/upward-facing surfaces [S1, unofficial].
- As sun gets low, beams hit walls, causing all lit columns to disappear abruptly [S1, unofficial].
- The fix is to drop the lattice along `-sun_dir` instead of `-Y` [S1, unofficial].
- Starting the ray exactly at a block corner causes it to cross three boundaries at once, resulting in a zero normal and discarding the column [S1, unofficial].
- Offset by 0.5 to cell center to avoid this [S1, unofficial].
- Using inverse-square falloff or view cosine causes the room brightness to change as the player walks closer to the light source [S1, unofficial].
- The method explicitly avoids these to keep lighting a property of the room [S1, unofficial].

## Subtopics

### [Room Light](19312-room-light.md)
Room Light estimates the colour of bounced light in a room by sampling what colour light lands on surfaces around the player, then skewing the ambient lighting by that answer. It differs from full bounce solvers or probe lattices by avoiding the cost of spatial variation machinery which produces blotches rather than light.

## Operating characteristics
- **Time Complexity:** $O(N^2)$ where $N$ is the number of lattice points along one axis (determined by `RANGE` and `LATTICE`) [G].
- **Memory Complexity:** $O(1)$ auxiliary space, excluding the SH coefficients [G].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Performance scales with the square of the `RANGE` and inversely with the square of `LATTICE` [G].
- **Strengths:** Viewer-independent lighting pattern; avoids popping artifacts associated with viewer-centric sampling; computationally cheaper than full bounce solvers [G].
- **Limitations:** Probing straight down fails for low sun angles; limited to direct sunlight contributions; requires careful tuning of `RANGE` and `FADE` to avoid abrupt changes [S1, unofficial].
- **When to use:** When a stable, room-specific ambient lighting contribution from the sun is needed without the cost of full global illumination [G].
- **When not to use:** When accurate indirect lighting or view-dependent effects are required [G].

## Background
Origin: Implemented in Wildforge, a voxel game written in Rust with a custom engine [S1, unofficial].
History and development: Part of the Wildforge project, which emphasizes physical simulation and ecological systems in a voxel world [S1, unofficial].
Where it is used: In Wildforge to provide ambient lighting that reflects the room's geometry and sun exposure without shifting as the player moves [S1, unofficial].

## Sources
[S1] A Minecraft-alpha-style voxel game written in Rust with a custom engine, https://github.com/dollspace-gay/Wildforge, fetched 2026-10-26 (unofficial)
