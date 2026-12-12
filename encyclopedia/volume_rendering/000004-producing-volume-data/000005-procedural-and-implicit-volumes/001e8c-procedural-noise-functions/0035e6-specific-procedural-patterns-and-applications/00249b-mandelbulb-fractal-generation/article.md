# Mandelbulb Fractal Generation

Also called: Mandelbulb

## Overview
Generates a 3D fractal volumetric structure by iteratively applying a polar coordinate power transformation to a 3D point [S1, unofficial]. It differs from its siblings, such as [Bristorbrot Fractal Generation](3328-bristorbrot-fractal-generation.md) and [Quaternion Fractal Generation](#quaternion-fractal-generation), by relying on explicit spherical coordinate manipulation rather than quaternion algebra or distinct Cartesian polynomial mappings [S1, unofficial].

## How it works
**Inputs:**
- `p`: The 3D point in space being evaluated (input coordinate).
- `max_iterations`: Integer limit for the iteration loop. Default: 5 [S1, unofficial].
- `max_distance`: Escape radius threshold. Default: 20 [S1, unofficial].
- `power`: The exponent for the polar transformation. Default: 8.0 [S1, unofficial].

**Outputs:**
- Boolean or density value indicating if the point `p` belongs to the fractal set, typically drawn if the loop completes without escaping [S1, unofficial].

**Data Structures:**
- `point3d`: A structure or vector containing `x`, `y`, `z` fields of type `float`.
- `z`: Current iteration point (`point3d`).
- `z_dist`: Squared distance of `z` from origin (`float`).

**Steps:**
1. Initialize `z = p_in` and `z_dist = length3d2(z)` [S1, unofficial].
2. Loop `i` from 0 to `max_iterations - 1`:
   a. Convert `z` to spherical coordinates $(r, \theta, \phi)$ [G].
   b. Apply power transformation: $r_{new} = r^{power}$, $\theta_{new} = \theta \times power$, $\phi_{new} = \phi \times power$ [S1, unofficial].
   c. Convert back to Cartesian coordinates to get `new_p`:
      - $new\_p.x = \sin(\theta_{new}) \cos(\phi_{new}) r_{new}$
      - $new\_p.y = \sin(\phi_{new}) \sin(\theta_{new}) r_{new}$
      - $new\_p.z = \cos(\theta_{new}) r_{new}$ [S1, unofficial].
   d. Update `z = new_p + p_in` [S1, unofficial].
   e. Update `z_dist = length3d2(z)` [S1, unofficial].
   f. If `z_dist > max_distance`, break loop [S1, unofficial].
3. If the loop completes all `max_iterations` without breaking, the point is part of the fractal [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mandelbulb_iter(p_in, max_iterations, max_distance, power):
    z = p_in
    z_dist = z.x**2 + z.y**2 + z.z**2
    
    for i in range(max_iterations):
        r = math.sqrt(z_dist)
        theta = math.atan2(math.sqrt(z.x**2 + z.y**2), z.z)
        phi = math.atan2(z.y, z.x)
        
        r_new = r**power
        theta_new = theta * power
        phi_new = phi * power
        
        sin_theta = math.sin(theta_new)
        cos_theta = math.cos(theta_new)
        sin_phi = math.sin(phi_new)
        cos_phi = math.cos(phi_new)
        
        new_p_x = sin_theta * cos_phi * r_new
        new_p_y = sin_phi * sin_theta * r_new
        new_p_z = cos_theta * r_new
        
        z.x = new_p_x + p_in.x
        z.y = new_p_y + p_in.y
        z.z = new_p_z + p_in.z
        
        z_dist = z.x**2 + z.y**2 + z.z**2
        if z_dist > max_distance:
            return False
            
    return True
```

**Edge Cases and Pitfalls:**
- **Precision:** Floating point precision may cause artifacts at high iteration counts or large distances [G].
- **Boundaries:** The escape radius `max_distance` must be sufficient to capture the fractal's extent for the given power [S1, unofficial].
- **Degenerate Input:** Points at the origin may behave differently depending on the power; standard initialization handles this via the loop logic [G].

## Subtopics

### Quaternion Fractal Generation
A fractal distance function based on quaternion iteration, similar to Mandelbrot sets but in 3D [S2, unofficial].
- **Definition:** Uses quaternion multiplication and derivative calculation for distance estimation [S2, unofficial].
- **Steps:**
  1. Initialize `v = vec4(p, 0.0)` and `d = vec4(1.0, 0.0, 0.0, 0.0)` [S2, unofficial].
  2. Loop `n` from 1 to `ITERATIONS-1`:
     - Update derivative: `d = 2.0 * vec4(v.x*d.x - dot(v.xzw, d.yzw), v.x*d.yzw + d.x*v.yzw + cross(v.yzw, d.yzw))` [S2, unofficial].
     - Update value: `v = vec4(v.x*v.x - dot(v.yzw, v.yzw), vec3(2.0*v.x*v.yzw)) + c` [S2, unofficial].
  3. Check divergence: if `dot(v, v) > 10.0`, break loop [S2, unofficial].
- **Formula:** Final distance: `0.5 * r * log(r) / length(d)` where `r = length(v)` [S2, unofficial].
- **Parameters:** `ITERATIONS`: 5 [S2, unofficial]. `c`: `vec4(0.18, 0.88, 0.24, 0.16)` [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N \cdot I)$, where $N$ is the number of voxels/pixels and $I$ is `max_iterations` [G].
- **Memory Complexity:** $O(1)$ auxiliary space per point evaluation [G].
- **Performance:** Depends heavily on `max_iterations` and `power` [S1, unofficial]. Higher powers converge faster but may require more precision [G].
- **Strengths:** Produces visually complex, organic 3D structures [G].
- **Limitations:** Not a true mathematical fractal in the same sense as the Mandelbrot set; distance estimation is not straightforward without quaternion methods [G].

## Background
Implemented in the `holographic_fractals` repository [S1, unofficial]. It extends the 2D Mandelbrot set into 3D using spherical coordinate transformations [S1, unofficial].

## Sources
[S1] jtomori/holographic_fractals, https://github.com/jtomori/holographic_fractals, fetched 2026-10-26 (unofficial)
[S2] nopjia/WebGL-RayMarch, https://github.com/nopjia/WebGL-RayMarch, fetched 2026-10-26 (unofficial)
