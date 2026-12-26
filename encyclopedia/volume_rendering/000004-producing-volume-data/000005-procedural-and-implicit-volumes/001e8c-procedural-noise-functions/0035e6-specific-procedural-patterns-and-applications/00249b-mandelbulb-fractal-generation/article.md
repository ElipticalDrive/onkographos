# Mandelbulb Fractal Generation
Also called: Mandelbulb
## Overview
Generates a 3D fractal by iteratively applying a polar coordinate power transformation to a complex 3D point [S1, unofficial]. It differs from its siblings by using continuous polar power transformations rather than discrete arithmetic or sine-based mappings [S1, unofficial].
## How it works
**Inputs:** Point $p \in \mathbb{R}^3$, `max_iterations` (integer), `max_distance` (float), `power` (float) [S1, unofficial].
**Outputs:** Boolean indicating if the point is inside the fractal (draw voxel) or outside [S1, unofficial].

**Data Structures:**
- `point3d`: Struct with fields `x`, `y`, `z` of type `float` [G].
- `z`: Current iteration point, `point3d` [S1, unofficial].
- `p_in`: Initial point, `point3d` [S1, unofficial].
- `z_dist`: Squared distance of `z` from origin, `float` [S1, unofficial].

**Steps:**
1. Initialize `z = p_in` and `z_dist = length3d2(z)` [S1, unofficial].
2. Loop `i` from 0 to `max_iterations - 1` [S1, unofficial].
3. Convert `z` to spherical coordinates: $r = \sqrt{z\_dist}$, $\theta = \arccos(z.z / r)$, $\phi = \operatorname{atan2}(z.y, z.x)$ [S1, unofficial].
4. Apply power transformation: $r_{new} = r^{power}$, $\theta_{new} = \theta \times power$, $\phi_{new} = \phi \times power$ [S1, unofficial].
5. Convert back to Cartesian: $new\_p.x = \sin(\theta_{new}) \cos(\phi_{new}) r_{new}$, $new\_p.y = \sin(\phi_{new}) \sin(\theta_{new}) r_{new}$, $new\_p.z = \cos(\theta_{new}) r_{new}$ [S1, unofficial].
6. Update `z = new_p + p_in` and `z_dist = length3d2(z)` [S1, unofficial].
7. If `z_dist > max_distance`, break loop [S1, unofficial].
8. If loop completes all `max_iterations` without breaking, the point is inside [S1, unofficial].

**Parameters:**
- `power`: 8.0 [S1, unofficial].
- `max_iterations`: 5 [S1, unofficial].
- `max_distance`: 20 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def draw_mandelbulb(p_in, max_iterations=5, max_distance=20, power=8.0):
    z = p_in
    z_dist = z.x**2 + z.y**2 + z.z**2
    
    for i in range(max_iterations):
        r = z_dist**0.5
        if r == 0:
            break  # Guard against division by zero [G]
            
        theta = math.acos(z.z / r)
        phi = math.atan2(z.y, z.x)
        
        r_new = r**power
        theta_new = theta * power
        phi_new = phi * power
        
        new_p_x = math.sin(theta_new) * math.cos(phi_new) * r_new
        new_p_y = math.sin(phi_new) * math.sin(theta_new) * r_new
        new_p_z = math.cos(theta_new) * r_new
        
        z.x = new_p_x + p_in.x
        z.y = new_p_y + p_in.y
        z.z = new_p_z + p_in.z
        
        z_dist = z.x**2 + z.y**2 + z.z**2
        
        if z_dist > max_distance:
            break
            
    return i == max_iterations - 1
```
## Subtopics

### [Bristorbrot Fractal Generation](3328-bristorbrot-fractal-generation.md)
Bristorbrot is a 3D fractal generation method that produces a volumetric structure using a specific iterative polynomial mapping in Cartesian coordinates. It differs from the Mandelbulb by employing a distinct algebraic iteration rule that does not rely on polar coordinate power transformations.

### [Menger Sponge Fractal Generation](3550-menger-sponge-fractal-generation.md)
Generates a 3D voxel grid or Signed Distance Field (SDF) representing a Menger sponge by iteratively removing subcubes where two or more coordinates fall into the middle third of their respective axes. It differs from its parent Mandelbulb Fractal Generation by using discrete coordinate modulo arithmetic and box intersections rather than continuous polar power transformations.

### Quaternion Fractal Generation
A fractal distance function based on quaternion iteration, similar to Mandelbrot sets but in 3D [S2, unofficial].
**Steps:**
1. Initialize `v = vec4(p, 0.0)` and `d = vec4(1.0, 0.0, 0.0, 0.0)` [S2, unofficial].
2. Loop `n` from 1 to `ITERATIONS-1`:
    a. Update `d = 2.0 * vec4(v.x*d.x - dot(v.xzw, d.yzw), v.x*d.yzw + d.x*v.yzw + cross(v.yzw, d.yzw))` [S2, unofficial].
    b. Update `v = vec4(v.x*v.x - dot(v.yzw, v.yzw), vec3(2.0*v.x*v.yzw)) + c` [S2, unofficial].
    c. Check for divergence: if `dot(v, v) > 10.0`, break loop [S2, unofficial].
**Formula:** Final distance: `0.5 * r * log(r) / length(d)` where `r = length(v)` [S2, unofficial].
**Parameters:** `ITERATIONS`: 5 [S2, unofficial]. `c`: `vec4(0.18, 0.88, 0.24, 0.16)` [S2, unofficial].

## Operating characteristics
Not given in the sources.
## Background
Origin: The method originates from the `holographic_fractals` repository [S1, unofficial].
## Sources
[S1] jtomori/holographic_fractals, https://github.com/jtomori/holographic_fractals, fetched 2026-10-26 (unofficial)
[S2] nopjia/WebGL-RayMarch, https://github.com/nopjia/WebGL-RayMarch, fetched 2026-10-26 (unofficial)
