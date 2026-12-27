# Sphere Assisted Raymarching

Also called: Shape Assisted Raymarching, Shape Marching, Sphere Assisted

## Overview
Sphere Assisted Raymarching is a distance-field ray marching technique that stores the radius of the largest empty sphere centered at each voxel in a separate shape texture [S1, unofficial][S2, unofficial]. This allows rays to take large steps through empty space by using the stored radius as a lower bound for the step size, significantly reducing the number of voxel lookups compared to standard plane-based marching [S1, unofficial][S2, unofficial]. It reduces traversal steps in empty regions at the cost of higher preprocessing complexity and memory usage [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $p_0$, ray direction $d$ (normalized), maximum check distance $maxDistToCheck$, voxel grid size $voxelGridSize$ [S1, unofficial][S2, unofficial].
*   **Textures:**
    *   `voxels`: A 3D texture storing normalized float color values. The alpha channel indicates solidity [S1, unofficial].
    *   `shape`: A 3D texture storing integer values. The red channel stores the distance to the nearest solid voxel as a non-negative integer [S1, unofficial][S2, unofficial].
*   **Output:** A `vec4` color value if a solid voxel is hit, or `vec4(0)` if the ray exits the volume or exceeds $maxDistToCheck$ [S1, unofficial].

**Data Structures:**
The `shape` texture uses an integer format (e.g., `uint`) to store the sphere radius [S1, unofficial][S2, unofficial]. The value 255 is reserved to represent a solid voxel [S1, unofficial][S2, unofficial]. Empty voxels store the radius of the largest empty sphere centered at that voxel [S1, unofficial].

**Parameters:**
*   `255`: Constant representing a solid voxel in the shape texture [S1, unofficial][S2, unofficial].
*   `epsilon`: A small positive constant added to the step size to guarantee progress and avoid infinite loops due to precision errors [S1, unofficial].

**Algorithm Steps:**
1.  Initialize ray parameter $t = 0$ [S1, unofficial].
2.  Loop while $t \le maxDistToCheck$:
    a.  Calculate current position $p = p_0 + d \cdot t$ [S1, unofficial].
    b.  Convert to voxel coordinates $v = p / voxelGridSize$ and compute the fractional part $fv = v - \lfloor v \rfloor$ [S1, unofficial].
    c.  Sample the `shape` texture at $v$ to get `shapeValue` (integer) [S1, unofficial].
    d.  If `shapeValue` == 255:
        i.  Sample the `voxels` texture at $v$ [S1, unofficial].
        ii. Return the sampled color [S1, unofficial].
    e.  Calculate `deltas` to the next plane boundaries along the ray direction in parameter $t$ units:
        $$deltas_i = \begin{cases} \frac{step(0, d_i) - fv_i}{d_i} & \text{if } d_i \neq 0 \\ \infty & \text{if } d_i = 0 \end{cases}$$
        Where $step(0, d_i)$ is $1.0$ if $d_i \ge 0$ else $0.0$, and $fv_i$ is the fractional part of the voxel coordinate [S1, unofficial].
    f.  Calculate the minimum distance to the next voxel boundary:
        $$minDelta = \min(deltas)$$
    g.  Update $t$:
        $$t \leftarrow t + \max(minDelta + shapeValue, epsilon)$$
3.  Return `vec4(0)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sphere_assisted_raymarching(p0, d, maxDistToCheck, voxelGridSize, shape_texture, voxels_texture):
    t = 0.0
    epsilon = 1e-6  # [G] Small constant to prevent zero-step loops

    while t <= maxDistToCheck:
        p = [p0[i] + d[i] * t for i in range(3)]
        v = [p[i] / voxelGridSize for i in range(3)]
        fv = [v[i] - math.floor(v[i]) for i in range(3)]  # fract(v)

        shape_value = shape_texture.sample_level(v, 0).r

        if shape_value == 255:
            return voxels_texture.sample_level(v, 0)

        deltas = []
        for i in range(3):
            if d[i] == 0.0:
                deltas.append(float('inf'))
            else:
                step_val = 1.0 if d[i] >= 0.0 else 0.0
                deltas.append((step_val - fv[i]) / d[i])

        min_delta = min(deltas)
        t += max(min_delta + shape_value, epsilon)

    return [0.0, 0.0, 0.0, 0.0]
```

**Edge Cases and Pitfalls:**
*   **Preprocessing Cost:** Generating the shape data (distance field) has a significant upfront computational cost [S1, unofficial].
*   **Precision:** Using integer textures for shape data avoids precision issues with normalized floats for color, but limits the maximum representable distance to the texture's bit depth (e.g., 255 for 8-bit) [S1, unofficial][S2, unofficial].
*   **Boundary Conditions:** The `epsilon` is crucial to prevent the ray from getting stuck if `minDelta + shapeValue` evaluates to 0 due to floating-point inaccuracies [S1, unofficial].
*   **Zero Direction Components:** If any component of $d$ is exactly 0, the ray never crosses a grid plane in that axis; the algorithm must return $\infty$ for that axis to avoid division by zero [S1, unofficial].

## Subtopics

### [Cube Assisted Raymarching](4940-cube-assisted-raymarching.md)
Cube Assisted Raymarching is a distance-field ray marching technique that stores the size of the largest empty cube centered at each voxel instead of the largest empty sphere. It solves the problem of slow shape data generation in Sphere Assisted Raymarching by trading some step optimality for significantly faster preprocessing. While Sphere Assisted Raymarching provides optimal step sizes, Cube Assisted Raymarching is an order of magnitude faster to compute the shape data, making it suitable for larger voxel grids where preprocessing time is a bottleneck.

### [Sphere-based Empty Space Leaping](13590-sphere-based-empty-space-leaping.md)
A technique that places a sphere at every empty voxel position, where the sphere radius indicates the distance to the closest non-empty voxel, used for navigation inside hollow volumetric objects. It reduces a ray's space traversal to just a few hops until a boundary wall is reached. Unlike standard sphere tracing which uses the global maximum empty sphere radius, this method is view-sensitive and specifically optimized for hollow structures like those in virtual colonoscopy.

## Operating characteristics
*   **Time Complexity:** The ray marching loop itself is efficient in empty space, taking large steps [S1, unofficial]. However, the preprocessing cost to generate the shape texture is $O(n^2)$ for a simple implementation, where $n$ is the number of voxels [S1, unofficial].
*   **Memory Complexity:** Requires two 3D textures: one for color (`voxels`) and one for shape (`shape`) [S1, unofficial]. This increases memory usage compared to single-texture approaches [S1, unofficial].
*   **Performance:** Reduces the number of voxel lookups in empty space compared to plane marching [S1, unofficial]. However, it is not always a performance win due to the high preprocessing cost and memory bandwidth usage [S1, unofficial].
*   **Strengths:** Optimal step sizes in empty space, reducing traversal steps significantly for large empty volumes [S1, unofficial].
*   **Limitations:** High preprocessing time for shape data generation and higher memory footprint [S1, unofficial].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
Sphere Assisted Raymarching was introduced by Caleb Leak in his blog post "Raymarching Voxel Rendering" [S1, unofficial][S2, unofficial]. It addresses the inefficiency of small steps in empty space by leveraging distance field information [S1, unofficial][S2, unofficial]. The technique reduces voxel lookups compared to plane-based marching [S1, unofficial], and serves as the basis for the faster Cube Assisted Raymarching variant [S1, unofficial].

## Sources
[S1] Raymarching Voxel Rendering | Caleb Leak, https://calebleak.com/posts/raymarching-voxel-rendering/, fetched 2026-10-24 (unofficial)
[S2] Raymarching Voxel Rendering, https://medium.com/@calebleak/raymarching-voxel-rendering-58018201d9d6, fetched 2026-10-25 (unofficial)
