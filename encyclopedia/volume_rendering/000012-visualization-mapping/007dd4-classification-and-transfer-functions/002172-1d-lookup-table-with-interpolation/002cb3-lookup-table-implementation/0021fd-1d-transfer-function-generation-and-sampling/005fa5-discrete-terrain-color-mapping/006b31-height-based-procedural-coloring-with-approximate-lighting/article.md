# Height-Based Procedural Coloring with Approximate Lighting

Also called: Distance Threshold Shading, Heightmap Color Mapping

## Overview
This method applies discrete color bands based on vertex distance from a center point, normalized by a planet radius, and approximates directional lighting using distance differences [S1, unofficial]. It builds on [Discrete Terrain Color Mapping](17937-discrete-terrain-color-mapping.md) by replacing static palette indices with continuous distance-based interpolation and adding a simplified lighting model [G].

## How it works
**Inputs:**
- `IN.objPos.xyz`: Fragment position in world/object space [S1, unofficial].
- `_CentrePoint`: Vector defining the center of the volume (default `(0,0,0,0)`) [S1, unofficial].
- `_planetRadius`: Float defining the reference radius for normalization (default `0`) [S1, unofficial].
- `_Yellow`, `_Green`, `_White`, `_Black`: Color constants defining the terrain palette [S1, unofficial].
- Hardcoded light position: `L = (1000.0, 0.0, -1000.0)` [S1, unofficial].

**Outputs:**
- `o.Emission`: The final color with lighting approximation applied [S1, unofficial].

**Data Structures:**
- No complex data structures are required; the method relies on scalar distance calculations and conditional logic [G].

**Steps:**

1.  **Calculate Radial Distance:**
    Compute the Euclidean distance from the center point to the fragment position:
    $$ d_{\text{raw}} = \text{distance}(\text{_CentrePoint}, \text{IN.objPos.xyz}) $$
    [S1, unofficial]

2.  **Normalize Height:**
    Subtract the planet radius to get the normalized height relative to the surface:
    $$ h = d_{\text{raw}} - \text{_planetRadius} $$
    [S1, unofficial]

3.  **Apply Color Thresholds:**
    Determine the base color $c$ based on $h$ using specific thresholds and linear interpolation (lerp) [S1, unofficial]:
    - If $h < -0.1$: $c = \text{_Yellow}$
    - If $-0.1 \le h < 0.1$: $c = \text{lerp}(\text{_Yellow}, \text{_Green}, (h + 0.1) \times 5)$
    - If $0.1 \le h < 0.8$: $c = \text{_Green}$
    - If $0.8 \le h < 0.9$: $c = \text{lerp}(\text{_Green}, \text{_White}, (h - 0.8) \times 10)$
    - If $h \ge 0.9$: $c = \text{_White}$

4.  **Fade to Black:**
    Apply a global fade based on the normalized distance to blend into darkness at extreme distances:
    $$ c = \text{lerp}(\text{_Black}, c, \frac{h + 1}{2}) $$
    [S1, unofficial]

5.  **Compute Lighting Difference:**
    Calculate the distance from the center point and the fragment to the hardcoded light position $L$:
    $$ d_{\text{center}} = \text{distance}(\text{_CentrePoint}, L) $$
    $$ d_{\text{frag}} = \text{distance}(\text{IN.objPos.xyz}, L) $$
    $$ diff = d_{\text{center}} - d_{\text{frag}} $$
    [S1, unofficial]

6.  **Apply Emission Lighting:**
    Modulate the color $c$ based on $diff$ to simulate directional lighting [S1, unofficial]:
    - If $diff < -10$: $o.Emission = c.rgb$
    - If $diff > 10$: $o.Emission = c.rgb / 6$
    - If $-10 \le diff \le 10$: $o.Emission = \text{lerp}(c.rgb, c.rgb / 6, \frac{diff + 10}{20})$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def distance(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)

def lerp(a, b, t):
    return a + t * (b - a)

def height_based_coloring(obj_pos, centre_point, planet_radius, yellow, green, white, black, light_pos=(1000.0, 0.0, -1000.0)):
    # Step 1: Calculate radial distance
    raw_dist = distance(centre_point, obj_pos)
    
    # Step 2: Normalize height
    h = raw_dist - planet_radius
    
    # Step 3: Apply color thresholds
    if h < -0.1:
        c = yellow
    elif h < 0.1:
        t = (h + 0.1) * 5
        c = lerp(yellow, green, t)
    elif h < 0.8:
        c = green
    elif h < 0.9:
        t = (h - 0.8) * 10
        c = lerp(green, white, t)
    else:
        c = white
        
    # Step 4: Fade to black
    fade_factor = (h + 1) / 2
    c = lerp(black, c, fade_factor)
    
    # Step 5: Compute lighting difference
    centre_dist = distance(centre_point, light_pos)
    frag_dist = distance(obj_pos, light_pos)
    diff = centre_dist - frag_dist
    
    # Step 6: Apply emission lighting
    if diff < -10:
        emission = c.rgb
    elif diff > 10:
        emission = c.rgb / 6.0
    else:
        t = (diff + 10) / 20.0
        emission = lerp(c.rgb, c.rgb / 6.0, t)
        
    return emission
```
[G] The `distance(a, b)` function computes the Euclidean norm $\sqrt{(a_x-b_x)^2 + (a_y-b_y)^2 + (a_z-b_z)^2}$. The `lerp(a, b, t)` function computes $a + t(b-a)$.

## Subtopics

### Distance-Based Discrete Color Banding
Applies discrete color bands based on the distance from a center point to the object position using strict threshold comparisons without the intermediate interpolation or lighting model [S1, unofficial]. It uses a fixed center at `(0, 0, 1)` and thresholds at `1.25`, `1.3005`, `1.32`, `1.38`, and `1.5` to assign Blue, Cyan, Yellow, Green, and White respectively [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per fragment. The method involves a constant number of arithmetic operations, distance calculations, and conditional branches [G].
- **Memory Complexity:** $O(1)$. No additional data structures are allocated per fragment [G].
- **Strengths:** Computationally inexpensive; provides immediate visual feedback for spherical or planetary volumes; simple to implement in shaders [G].
- **Limitations:** The lighting model is an approximation based on distance differences rather than surface normals, which may not accurately represent shading on complex geometries. The hardcoded light position limits flexibility [S1, unofficial].
- **When to use:** Suitable for procedural planets, spheres, or any volume where height is defined radially from a center [G].
- **When not to use:** When accurate directional lighting based on surface normals is required, or when the light source position needs to be dynamic [G].

## Background
This method originates from the `proceduralplanet` project by paolorussian, which generates procedural planets using voxel-based terrain generation [S1, unofficial]. It is used to color the generated terrain based on altitude relative to the planet's radius, providing a visual distinction between ocean, land, and snow peaks, while approximating sunlight direction [S1, unofficial]. The shader declares a `_SunPosition` property but ignores it, hardcoding the light position to `(1000.0, 0.0, -1000.0)` instead [S1, unofficial].

## Sources
[S1] paolorussian/proceduralplanet, https://github.com/paolorussian/proceduralplanet, fetched 2026-10-26 (unofficial)
