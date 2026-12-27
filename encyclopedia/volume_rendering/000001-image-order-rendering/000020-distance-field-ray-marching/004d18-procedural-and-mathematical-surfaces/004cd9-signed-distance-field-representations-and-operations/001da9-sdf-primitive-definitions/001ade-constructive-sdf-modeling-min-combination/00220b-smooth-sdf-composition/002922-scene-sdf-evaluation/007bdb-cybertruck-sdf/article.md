# Cybertruck SDF

Also called: Cybertruck, sdCar

## Overview
Computes the signed distance to a Cybertruck model using smooth boolean operations and planar clipping, combining a car body SDF and wheel SDFs with rotation and scaling [S1, unofficial]. It differs from generic primitive unions by explicitly modeling the vehicle's distinct geometric features (glass, shutters, fenders) and dynamic wheel rotation within a single procedural evaluation [S1, unofficial].

## How it works
**Inputs and outputs:**
- Input: Point $p$ in world space, `distToCamera`, `minDist` for early exit, `enableBoundingVolume`, `u_time`, and `scale` [S1, unofficial].
- Output: A scalar signed distance value [S1, unofficial].

**Data structures:**
- None. All computations are stateless and procedural [G].

**Formulas:**
The smooth minimum and smooth absolute value functions are defined as [S1, unofficial]:

$$
\text{smin}(a, b, k) = \text{mix}(b, a, h) - k \cdot h \cdot (1 - h)
$$

where $h = \text{clamp}(0.5 + 0.5 \cdot \frac{b - a}{k}, 0, 1)$ [S1, unofficial].

$$
\text{sabs}(x, k) = 
\begin{cases} 
\frac{0.5}{k}x^2 + \frac{k}{2} & \text{if } |x| < k \\
|x| & \text{otherwise}
\end{cases}
$$

**Parameters:**
- `scale`: Scaling factor for the model. Value: 0.7 [S1, unofficial].
- `u_time`: Time variable for wheel animation [S1, unofficial].

**Steps:**
1. **Bounding Volume Check (Optional):** If `enableBoundingVolume` is true, copy $p$ to $t$, set $t.y \leftarrow t.y - 0.32$, and compute $bv = \text{boxSDF}(t, \text{vec3}(0.7, 0.55, 1.7))$ [S1, unofficial]. If $bv > \text{minDist}$, return $bv$ early [S1, unofficial].
2. **Smooth Absolute Value:** Apply smooth absolute value to $p.x$: $p.x \leftarrow \text{sabs}(p.x, 0.5)$ [S1, unofficial].
3. **Planar Clipping:** Compute planar distances for front glass, top glass, back, sides, and bottom using dot products, combining with $\max$ and $\text{smin}$ [S1, unofficial].
4. **Material Assignment:** Assign material ID $\text{MAT\_GLASS}$ if inside glass volume conditions, $\text{MAT\_SHUTTERS}$ if bed shutter volume, or $\text{MAT\_FENDERS}$ if bumper/fender volume [S1, unofficial].
5. **Bumper and Lights:** Compute bumper and lights using $\text{smoothstep}$ and $\text{map01}$ functions, adding to distance $d$ [S1, unofficial].
6. **Coordinate Rotation:** Rotate $p.xz$ by $\pi$ radians (180 degrees) [S1, unofficial].
7. **Car Body SDF:** Calculate car SDF: $\text{car} = \text{sdCar}(p).x \times 0.8 \times \text{scale}$ [S1, unofficial].
8. **Wheel SDF Preparation:** Prepare wheel point $wp \leftarrow p - \text{vec3}(0, 0, 0.14)$, apply absolute value to $wp.xz$, and translate $wp \leftarrow wp - \text{vec3}(0.7383, 0.365, 1.5)$ [S1, unofficial].
9. **Wheel Rotation:** If $p.z > 0$ (front wheels), rotate $wp.xz$ by $\text{Rot}(0.3 \times \text{sign}(p.x))$ and $wp.yz$ by $\text{Rot}(3.0 \times -u\_time)$ [S1, unofficial]. Else (back wheels), rotate $wp.yz$ by $\text{Rot}(3.0 \times u\_time)$ [S1, unofficial].
10. **Wheel SDF Calculation:** Calculate wheel SDF: $\text{wheel} = \text{sdWheel}(wp, \text{distToCamera}).x \times \text{scale}$ [S1, unofficial].
11. **Final Distance:** Return $\min(\text{car}, \text{wheel})$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cybertruck_sdf(p, dist_to_camera, min_dist, enable_bounding_volume, u_time, scale=0.7):
    # Step 1: Bounding Volume Check
    if enable_bounding_volume:
        t = (p[0], p[1] - 0.32, p[2])
        bv = box_sdf(t, (0.7, 0.55, 1.7))
        if bv > min_dist:
            return bv

    # Step 2: Smooth absolute value on x
    p = (sabs(p[0], 0.5), p[1], p[2])

    # Steps 3-5: Planar clipping, material IDs, bumper/lights
    # (Implementation details for planar distances, material assignment, and bumper/lights
    #  are not provided in the sources. [Comment: Sources do not give implementation])

    # Step 6: Rotate p.xz by 180 degrees
    p = (-p[0], p[1], -p[2])

    # Step 7: Car Body SDF
    # sdCar implementation not provided in sources. [Comment: Sources do not give implementation]
    car = 0.0  # Placeholder: sdCar(p).x * 0.8 * scale

    # Step 8: Wheel SDF Preparation
    wp = (p[0], p[1], p[2])
    wp = (wp[0] - 0.0, wp[1] - 0.0, wp[2] - 0.14)
    wp = (abs(wp[0]), wp[1], abs(wp[2]))
    wp = (wp[0] - 0.7383, wp[1] - 0.365, wp[2] - 1.5)

    # Step 9: Wheel Rotation
    if p[2] > 0:
        # Front wheels: rotate xz and yz
        rot_xz = rotate_2d((wp[0], wp[2]), 0.3 * sign(p[0]))
        rot_yz = rotate_2d((wp[1], wp[2]), 3.0 * -u_time)
        wp = (rot_xz[0], rot_yz[0], rot_xz[1])
    else:
        # Back wheels: rotate yz only
        rot_yz = rotate_2d((wp[1], wp[2]), 3.0 * u_time)
        wp = (wp[0], rot_yz[0], rot_yz[1])

    # Step 10: Wheel SDF Calculation
    # sdWheel implementation not provided in sources. [Comment: Sources do not give implementation]
    wheel = 0.0  # Placeholder: sdWheel(wp, distToCamera).x * scale

    # Step 11: Final Distance
    return min(car, wheel)

def sabs(x, k):
    if abs(x) < k:
        return (0.5 / k) * x**2 + k * 0.5
    return abs(x)

def smin(a, b, k):
    h = clamp(0.5 + 0.5 * (b - a) / k, 0, 1)
    return mix(b, a, h) - k * h * (1 - h)

def box_sdf(p, ext):
    d = (abs(p[0]) - ext[0], abs(p[1]) - ext[1], abs(p[2]) - ext[2])
    return max(d[0], max(d[1], d[2]))

def rotate_2d(v, angle):
    c = math.cos(angle)
    s = math.sin(angle)
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)

def mix(a, b, t):
    return a + t * (b - a)

def clamp(x, mn, mx):
    return max(mn, min(mx, x))

def sign(x):
    return 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)
```

**Edge cases and pitfalls:**
- **Precision:** The smooth operations (`smin`, `sabs`) require careful handling of the parameter $k$ to avoid numerical instability at boundaries [S1, unofficial].
- **Boundaries:** The bounding volume check relies on `minDist` being correctly propagated from the ray marcher; if `minDist` is not initialized or is too large, the early exit may incorrectly discard valid intersections [G].
- **Symmetry:** The use of `abs(wp.xz)` assumes symmetry in the wheel placement logic, which simplifies the rotation logic but requires the underlying `sdWheel` to handle the local coordinate system correctly [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1, unofficial]
- **Memory Complexity:** Not given in the sources. [S1, unofficial]
- **Performance:** Not given in the sources. [S1, unofficial]
- **Strengths:** Not given in the sources. [S1, unofficial]
- **Limitations:** Not given in the sources. [S1, unofficial]
- **When to use:** Not given in the sources. [S1, unofficial]
- **When not to use:** Not given in the sources. [S1, unofficial]

## Background
The Cybertruck SDF is implemented in the "RayMarcher" project by Aoi-U [S1, unofficial]. It demonstrates the use of smooth boolean operations and procedural geometry to create complex, recognizable shapes within a ray marching framework [S1, unofficial]. The method builds on the principles of Scene SDF Evaluation by providing a specific, complex primitive for the union operation [S1, unofficial].

## Sources
[S1] Aoi-U/RayMarcher, https://github.com/Aoi-U/RayMarcher, fetched 2026-11-03 (unofficial)
