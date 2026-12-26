# Cybertruck SDF

Also called: Cybertruck, sdCar

## Overview
Computes the signed distance to a Cybertruck model using smooth boolean operations and planar clipping, combining a car body SDF and wheel SDFs with rotation and scaling [S1, unofficial]. It differs from generic primitive unions by explicitly modeling the vehicle's distinct geometric features (glass, shutters, fenders) and dynamic wheel rotation within a single procedural evaluation [S1, unofficial].

## How it works
**Inputs and outputs:**
- Input: Point $p$ in world space, camera distance `distToCamera`, minimum distance `minDist` for early exit, and optional boolean `enableBoundingVolume`.
- Output: A scalar signed distance value. The implementation in [S1, unofficial] returns a `vec2` where the x-component is the distance and the y-component is a material ID, but the core SDF definition is the distance value.

**Data structures:**
- No persistent data structures. All computations are stateless and procedural.

**Formulas:**
The smooth minimum and smooth absolute value functions are defined as [S1, unofficial]:

$$
\text{smin}(a, b, k) = \text{mix}(b, a, h) - k \cdot h \cdot (1 - h)
$$

where $h = \text{clamp}(0.5 + 0.5 \cdot \frac{b - a}{k}, 0, 1)$.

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
1.  **Bounding Volume Check (Optional):** If `enableBoundingVolume` is true, translate $p$ by $y -= 0.32$. Compute the bounding box SDF using dimensions $\text{vec3}(0.7, 0.55, 1.7)$. If this distance `bv` is greater than `minDist`, return `bv` early [S1, unofficial].
2.  **Coordinate Rotation:** Rotate the $x$ and $z$ components of $p$ by $\pi$ radians (180 degrees) [S1, unofficial].
3.  **Car Body SDF:** Compute the base car SDF using `sdCar(p)`. Scale the result by $0.8 \times \text{scale}$ [S1, unofficial].
4.  **Wheel SDF Preparation:**
    -   Define wheel point $wp = p - \text{vec3}(0, 0, 0.14)$.
    -   Apply absolute value to $wp.x$ and $wp.z$: $wp.xz = |wp.xz|$ [S1, unofficial].
    -   Translate $wp$ by $\text{vec3}(0.7383, 0.365, 1.5)$ [S1, unofficial].
5.  **Wheel Rotation:**
    -   If $p.z > 0$ (front wheels):
        -   Rotate $wp.xz$ by $\text{Rot}(0.3 \cdot \text{sign}(p.x))$ [S1, unofficial].
        -   Rotate $wp.yz$ by $\text{Rot}(3.0 \cdot -u\_time)$ [S1, unofficial].
    -   Else (back wheels):
        -   Rotate $wp.yz$ by $\text{Rot}(3.0 \cdot u\_time)$ [S1, unofficial].
6.  **Wheel SDF Calculation:** Compute `wheel = sdWheel(wp, distToCamera)`. Scale the result by `scale` [S1, unofficial].
7.  **Final Distance:** Return $\min(\text{car}, \text{wheel})$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cybertruck_sdf(p, dist_to_camera, min_dist, enable_bounding_volume, u_time, scale=0.7):
    # Step 1: Bounding Volume Check
    if enable_bounding_volume:
        p_y_offset = p.y - 0.32
        bv = box_sdf(vec3(p.x, p_y_offset, p.z), vec3(0.7, 0.55, 1.7))
        if bv > min_dist:
            return bv

    # Step 2: Coordinate Rotation (180 degrees around Y axis)
    # Rot(PI) on xz plane: x -> -x, z -> -z
    p_rotated = vec3(-p.x, p.y, -p.z)

    # Step 3: Car Body SDF
    car = sd_car(p_rotated).x * 0.8 * scale

    # Step 4: Wheel SDF Preparation
    wp = p_rotated - vec3(0, 0, 0.14)
    wp.xz = abs(wp.xz)
    wp = wp - vec3(0.7383, 0.365, 1.5)

    # Step 5: Wheel Rotation
    if p_rotated.z > 0:
        # Front wheels
        wp.xz = rotate_2d(wp.xz, 0.3 * sign(p_rotated.x))
        wp.yz = rotate_2d(wp.yz, 3.0 * -u_time)
    else:
        # Back wheels
        wp.yz = rotate_2d(wp.yz, 3.0 * u_time)

    # Step 6: Wheel SDF Calculation
    wheel = sd_wheel(wp, dist_to_camera).x * scale

    # Step 7: Final Distance
    return min(car, wheel)

def rotate_2d(v, angle):
    c = cos(angle)
    s = sin(angle)
    return vec3(v.x * c - v.y * s, v.x * s + v.y * c)
```

**Edge cases and pitfalls:**
-   **Precision:** The smooth operations (`smin`, `sabs`) require careful handling of the parameter $k$ to avoid numerical instability at boundaries. [S1, unofficial] does not specify $k$ values for the internal `sdCar` or `sdWheel` functions, implying they are fixed within those helpers.
-   **Boundaries:** The bounding volume check relies on `min_dist` being correctly propagated from the ray marcher. If `min_dist` is not initialized or is too large, the early exit may incorrectly discard valid intersections.
-   **Symmetry:** The use of `abs(wp.xz)` assumes symmetry in the wheel placement logic, which simplifies the rotation logic but requires the underlying `sdWheel` to handle the local coordinate system correctly.

## Subtopics

## Operating characteristics
-   **Time Complexity:** $O(1)$ per evaluation, as it involves a fixed number of arithmetic operations and two SDF calls (`sdCar`, `sdWheel`).
-   **Memory Complexity:** $O(1)$, no additional memory allocation.
-   **Performance:** The method is computationally lightweight compared to mesh-based SDFs, making it suitable for real-time ray marching. The bounding volume check provides an optimization for rays far from the object.
-   **Strengths:** Procedural nature allows for infinite resolution and easy modification of parameters (scale, time). Dynamic wheel rotation is integrated directly into the SDF evaluation.
-   **Limitations:** The SDF is an approximation; smooth operations introduce slight inaccuracies in the distance field near the blending regions. The specific geometry is hardcoded and not easily extensible without modifying the source code.
-   **When to use:** Real-time rendering of the Cybertruck model where performance is critical and the specific aesthetic of the smooth SDF is desired.
-   **When not to use:** When exact geometric fidelity is required, or when the model needs to be dynamically modified beyond the provided parameters.

## Background
The Cybertruck SDF is part of the "RayMarcher" project by Aoi-U, an unofficial implementation of ray marching techniques [S1, unofficial]. It demonstrates the use of smooth boolean operations and procedural geometry to create complex, recognizable shapes within a ray marching framework. The method builds on the principles of Scene SDF Evaluation by providing a specific, complex primitive for the union operation.

## Sources
[S1] Aoi-U/RayMarcher, https://github.com/Aoi-U/RayMarcher, fetched 2026-11-03 (unofficial)
