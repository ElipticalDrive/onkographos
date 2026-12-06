# Sphere Signed Distance Function

Also called: SDF Primitive: Sphere, SDF Sphere, SDF Sphere Primitive, Signed Distance Field (SDF) Sphere, Signed Distance Function (SDF) Sphere, Sphere SDF, Sphere SDF Primitive

## Overview
The Sphere Signed Distance Function (SDF) computes the exact Euclidean distance from a query point $\mathbf{p}$ to the surface of a sphere defined by a center $\mathbf{c}$ and radius $r$ [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S7, unofficial][S9, unofficial][S11, unofficial][S13, unofficial][S14, unofficial][S16, unofficial][S18, unofficial][S19, unofficial][S22, unofficial]. It returns a negative value if the point is inside the sphere, zero if it is on the surface, and a positive value if it is outside [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S7, unofficial][S9, unofficial][S11, unofficial][S13, unofficial][S14, unofficial][S16, unofficial][S18, unofficial][S19, unofficial][S22, unofficial]. This metric property provides a safe lower bound for the step size in sphere tracing, ensuring the ray does not overshoot the surface [G]. It is the fundamental 3D analog of the Circle SDF [G].

## How it works
**Inputs and Outputs**
*   **Input**: Query point $\mathbf{p} \in \mathbb{R}^3$ (typically in world space), Sphere center $\mathbf{c} \in \mathbb{R}^3$, Sphere radius $r \in \mathbb{R}^+$ [S3, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S10, unofficial][S18, unofficial].
*   **Output**: Signed distance $d \in \mathbb{R}$ [S1, unofficial][S3, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S7, unofficial][S9, unofficial][S11, unofficial][S13, unofficial][S14, unofficial][S16, unofficial][S18, unofficial][S19, unofficial][S22, unofficial].

**Data Structures**
The sphere is represented by its geometric parameters [S3, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S10, unofficial][S18, unofficial].
*   **Center**: $\mathbf{c} = (c_x, c_y, c_z)$ [S3, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S10, unofficial][S18, unofficial].
*   **Radius**: $r$ [S3, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S7, unofficial][S9, unofficial][S10, unofficial][S11, unofficial][S12, unofficial][S13, unofficial][S14, unofficial][S15, unofficial][S16, unofficial][S17, unofficial][S18, unofficial][S19, unofficial][S20][S21, unofficial][S22, unofficial].
*   **Transformation**: A $4 \times 4$ matrix $M$ may be stored to transform world-space points to local space [S8, unofficial]. One implementation stores the matrix in 64 bytes, the radius in 4 bytes, and 12 bytes of padding, totaling 80 bytes with 16-byte alignment [S8, unofficial].

**Formulas**
The signed distance $d(\mathbf{p})$ is calculated as:
$$ d(\mathbf{p}) = \|\mathbf{p} - \mathbf{c}\| - r $$
where $\|\cdot\|$ denotes the Euclidean norm (length) [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S7, unofficial][S9, unofficial][S11, unofficial][S12, unofficial][S13, unofficial][S14, unofficial][S16, unofficial][S18, unofficial][S19, unofficial][S22, unofficial].

If the sphere is defined in local space (centered at the origin) and the query point is in world space, the point must first be transformed into the sphere's local coordinate system using the inverse of the sphere's transformation matrix $M$:
$$ \mathbf{p}_{local} = M^{-1} \mathbf{p}_{world} $$
The SDF is then evaluated as $d(\mathbf{p}_{local}) = \|\mathbf{p}_{local}\| - r$ [S8, unofficial][S12, unofficial]. For non-uniform scaling, additional correction is required to maintain the exact distance property, but for uniform scaling and rotation, the standard formula holds [G].

**Gradient and Normal**
The surface normal $\mathbf{n}$ is the normalized gradient of the SDF:
$$ \mathbf{n} = \frac{\nabla d(\mathbf{p})}{\|\nabla d(\mathbf{p})\|} $$
Analytically, the gradient is:
$$ \nabla d(\mathbf{p}) = \frac{\mathbf{p} - \mathbf{c}}{\|\mathbf{p} - \mathbf{c}\|} $$
Thus, the normal is simply the normalized vector from the center to the point:
$$ \mathbf{n} = \frac{\mathbf{p} - \mathbf{c}}{\|\mathbf{p} - \mathbf{c}\|} $$
This is valid for $\mathbf{p} \neq \mathbf{c}$ [G]. At the center, the distance is $-r$ and the gradient is undefined [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sphere_sdf(p, center, radius):
    dx = p[0] - center[0]
    dy = p[1] - center[1]
    dz = p[2] - center[2]
    dist_to_center = math.sqrt(dx*dx + dy*dy + dz*dz)
    return dist_to_center - radius

def sphere_normal(p, center, radius):
    dx = p[0] - center[0]
    dy = p[1] - center[1]
    dz = p[2] - center[2]
    dist_to_center = math.sqrt(dx*dx + dy*dy + dz*dz)
    if dist_to_center < 1e-8:
        return (0.0, 0.0, 1.0)
    return (dx / dist_to_center, dy / dist_to_center, dz / dist_to_center)
```

**Parameters**
*   **Radius ($r$)**: A positive float representing the sphere's size [S3, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S7, unofficial][S9, unofficial][S10, unofficial][S11, unofficial][S12, unofficial][S13, unofficial][S14, unofficial][S15, unofficial][S16, unofficial][S17, unofficial][S18, unofficial][S19, unofficial][S20][S21, unofficial][S22, unofficial]. It can be learnable in neural implicit representations [S4, unofficial][S5, unofficial][S6, unofficial]. Default values in examples vary (e.g., 0.5 [S11, unofficial], 1.0 [S10, unofficial][S13, unofficial], 0.2 [S15, unofficial]).
*   **Center ($\mathbf{c}$)**: A 3D vector defining the sphere's position [S3, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S10, unofficial][S18, unofficial]. It can be learnable [S4, unofficial][S5, unofficial][S6, unofficial]. Default in examples is often the origin $(0, 0, 0)$ [S1, unofficial][S7, unofficial][S11, unofficial][S13, unofficial].

**Edge Cases and Pitfalls**
*   **Center Point**: The gradient is undefined at the center $\mathbf{p} = \mathbf{c}$ because the direction is ambiguous [G]. Implementations should handle this with a guard or arbitrary normal [G].
*   **Precision**: For points very close to the surface, floating-point precision may cause jitter in normal calculations. Using a small epsilon for normal estimation or clamping is common [S13, unofficial].
*   **Transformation**: When using transformation matrices, ensure the inverse is correctly applied. For non-uniform scaling, the standard SDF formula does not yield an exact distance field; it yields an approximation [G].

## Subtopics

### [Circle Signed Distance Function](2942-circle-signed-distance-function.md)
The Circle Signed Distance Function computes the signed distance from a 2D query point to the perimeter of a circle centered at the origin. It returns a negative value inside the circle, a positive value outside, and zero on the boundary. It serves as the 2D analog of the Sphere Signed Distance Function [G].

### Distance Estimator
A Distance Estimator computes the minimum distance from a query point to any object in a scene, returning that distance along with the color of the closest object [S22, unofficial]. It initializes the minimum distance to a `DRAW-DISTANCE` (e.g., 1000) and color to $[0, 0, 0]$ [S22, unofficial]. If the computed distance for an object is less than the current minimum, it updates the minimum distance and stores the object's color [S22, unofficial]. It returns the minimum distance and the associated color [S22, unofficial]. This avoids recomputing the color lookup for the endpoint later [S22, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per evaluation [G].
*   **Memory Complexity**: $O(1)$ to store the center and radius [S3, unofficial][S4, unofficial][S5, unofficial][S6, unofficial][S10, unofficial][S18, unofficial].
*   **Strengths**: Exact distance calculation, efficient evaluation, smooth gradient (except at center), easy to compose with other SDFs via CSG operations [G].
*   **Limitations**: Only represents spherical shapes. Non-uniform scaling breaks the exact distance property [G].
*   **When to use**: When a spherical shape is needed in ray marching or implicit surface rendering [G].
*   **When not to use**: When the shape is not spherical, or when non-uniform scaling is required and exact distance is critical (use Ellipsoid SDF instead) [G].

## Background
The Sphere SDF is a fundamental building block in Signed Distance Field rendering and ray marching [G]. It appears in numerous tutorials and implementations [S1, unofficial][S7, unofficial][S11, unofficial][S13, unofficial][S16, unofficial][S17, unofficial][S19, unofficial]. The sphere SDF is one of the simplest and most commonly used primitives in this field [G].

## Sources
[S1] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S2] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
[S3] Leesan-haruki/FunctionRenderer, https://github.com/Leesan-haruki/FunctionRenderer, fetched 2026-10-26 (unofficial)
[S4] omkarchittar/Neural_Radiance_Fields, https://github.com/omkarchittar/Neural_Radiance_Fields, fetched 2026-10-26 (unofficial)
[S5] samirangode/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/samirangode/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S6] Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S7] marklundin/glsl-sdf-primitives, https://github.com/marklundin/glsl-sdf-primitives, fetched 2026-10-26 (unofficial)
[S8] unfinishedprogram/ray-marcher, https://github.com/unfinishedprogram/ray-marcher, fetched 2026-10-26 (unofficial)
[S9] nschaievitch/sdf-editor, https://github.com/nschaievitch/sdf-editor, fetched 2026-10-26 (unofficial)
[S10] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
[S11] Spheretracing Basics | Ronja's tutorials, https://www.ronja-tutorials.com/post/043-spheretracing-basics/, fetched 2026-10-27 (unofficial)
[S12] holger-kibur/sdf, https://github.com/holger-kibur/sdf, fetched 2026-10-27 (unofficial)
[S13] markpmlim/RaymarchingAndSDF, https://github.com/markpmlim/RaymarchingAndSDF, fetched 2026-10-27 (unofficial)
[S14] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
[S15] zichenwang01/relaxed-boundary, https://github.com/zichenwang01/relaxed-boundary, fetched 2026-10-27 (unofficial)
[S16] Painting with Math: A Gentle Study of Raymarching, https://blog.maximeheckel.com/posts/painting-with-math-a-gentle-study-of-raymarching/, fetched 2026-10-27 (unofficial)
[S17] Ray Marching with Three.js Guide, https://www.scribd.com/document/882338593/Ray-Marching-in-Three-js, fetched 2026-10-28 (unofficial)
[S18] Volumetric Rendering: Signed Distance Functions - Alan Zucconi, https://www.alanzucconi.com/2016/07/01/signed-distance-functions/, fetched 2026-10-28 (unofficial)
[S19] Introduction to Raymarching Distance Functions, https://observablehq.com/@gre/introduction-to-raymarching-distance-functions, fetched 2026-10-29 (unofficial)
[S20] Sphere tracing: a geometric method for the antialiased ray tracing of implicit surfaces, http://graphics.cs.illinois.edu/sites/default/files/zeno.pdf, fetched 2026-10-29
[S21] http://ngildea.blogspot.com.br/2014/11/implementing-dual-contouring.html, http://ngildea.blogspot.com.br/2014/11/implementing-dual-contouring.html, fetched 2026-10-30 (unofficial)
[S22] Raymarching with Fennel and LÖVE · Andrey Listopadov, https://andreyor.st/posts/2020-10-15-raymarching-with-fennel-and-love/, fetched 2026-10-30 (unofficial)
