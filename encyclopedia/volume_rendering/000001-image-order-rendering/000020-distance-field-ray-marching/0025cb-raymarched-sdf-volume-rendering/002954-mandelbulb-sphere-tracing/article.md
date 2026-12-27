# Mandelbulb Sphere Tracing

Also called: Mandelbulb Fractal Rendering, Mandelbulb Ray Marching, Mandelbulb SDF Raymarching, Mandelbulb Tracing, mandelSphereTracing

## Overview
Mandelbulb Sphere Tracing is a volume rendering technique that displays a 2D projection of the Mandelbulb fractal by raymarching through 3D space using a specific Signed Distance Function (SDF) [S1, unofficial][S2, unofficial]. It differs from standard primitive sphere tracing by replacing simple geometric distance calculations with a computationally expensive iterative formula that approximates the fractal's boundary [S1, unofficial]. Unlike recursive polyhedral fractals such as the Menger sponge which have finite depth at reasonable zoom levels, the Mandelbulb possesses infinite self-similar detail [S2, unofficial]. This infinite detail requires adaptive iteration counts and causes increasing distance estimator inaccuracy and normal noise as the camera zooms in [S2, unofficial].

## How it works
**Inputs:**
*   Camera position $(O_x, O_y, O_z)$ and direction vectors (right, up, forward) [S1, unofficial].
*   Screen dimensions `screenWidth` and `screenHeight` (e.g., 600×600) used to compute ray counts `xrays` and `yrays` [S1, unofficial].
*   Fractal parameters: `power` (exponent, typically 8) [S2, unofficial], maximum march distance bound (2000) [S1, unofficial], hit threshold (0.01) [S1, unofficial].
*   Iteration count per raymarch step: approximately 10 [S2, unofficial].

**Outputs:**
*   Pixel color (RGB) based on surface hit, lighting, and shadows [S1, unofficial][S2, unofficial].
*   Background color if no hit [S2, unofficial].

**Data Structures:**
*   `minDistances[x][y][5]`: A 3D array storing per-pixel data where indices `[0]` holds distance, `[1]` holds a hit flag (0 for light, 1 for shadow), `[2]` holds red, `[3]` holds green, `[4]` holds blue, and `[5]` holds an auxiliary value for alternate rendering modes [S1, unofficial].

**Algorithm Steps:**
1.  Initialize the step position to the camera origin [S1, unofficial].
2.  Calculate the minimum distance using the Mandelbulb SDF at the current position [S1, unofficial].
3.  Loop while the minimum distance is greater than 0.01 and less than 2000 [S1, unofficial].
4.  Increment the iteration counter during each loop pass [S1, unofficial].
5.  At each raymarch step, run approximately 10 iterations of the Mandelbulb formula on the current ray position [S2, unofficial].
6.  Step the ray forward by the distance estimate [S2, unofficial].
7.  If the final minimum distance is less than or equal to 0.01, the ray hit the surface [S1, unofficial].
8.  Store the distance and iteration count upon a hit [S1, unofficial].
9.  If the loop exits because the distance estimate exceeds 2000, the ray missed the surface [S1, unofficial].
10. Store the distance as 10000 and the iteration count upon a miss [S1, unofficial].
11. Upon a hit, estimate surface normals by sampling the SDF at four nearby points to compute the gradient [S2, unofficial].
12. Apply standard lighting by calculating the dot product with the light direction, adding ambient lighting, and tracing soft shadows [S2, unofficial].

**Formulas:**

*   **Mandelbulb Iteration:**
    The core SDF calculation iterates the transformation:
    $$ \text{point} \rightarrow \text{spherical-power-8}(\text{point}) + c $$
    Points that stay bounded form the fractal surface [S2, unofficial]. The spherical power operation raises the radius $r$ to the `power` exponent and multiplies the angles $\theta$ and $\phi$ by the `power` [S2, unofficial]. Specifically, for a point $(x, y, z)$:
    1.  Convert to spherical coordinates: $r = \sqrt{x^2+y^2+z^2}$, $\theta = \arctan2(y, x)$, $\phi = \arccos(z/r)$ [G].
    2.  Apply power: $r' = r^{\text{power}}$, $\theta' = \theta \times \text{power}$, $\phi' = \phi \times \text{power}$ [S2, unofficial].
    3.  Convert back to Cartesian: $x' = r' \sin(\phi') \cos(\theta')$, $y' = r' \sin(\phi') \sin(\theta')$, $z' = r' \cos(\phi')$ [G].
    4.  Add constant $c$ (typically the original pixel coordinate or a fixed offset) [S2, unofficial].
    5.  Repeat for `num_iterations` (approximately 10) [S2, unofficial].

*   **Distance Estimator (Hubbard-Douady):**
    The distance estimate is derived from the iteration's escape behavior using the Hubbard-Douady distance estimator [S2, unofficial]. It is an approximate lower bound, not exact [S2, unofficial]. Accuracy degrades near the fractal boundary [S2, unofficial]. Exact formula not provided in the sources.

*   **Normal Estimation:**
    Surface normals are computed by sampling the SDF at four nearby points to approximate the gradient [S2, unofficial]. Small numerical errors in the approximate distance estimates are amplified during this subtraction, causing bumpy shading artifacts [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dist_mandelbulb(x, y, z, power=8, iterations=10):
    """Computes the approximate distance to the Mandelbulb fractal surface."""
    r = math.sqrt(x*x + y*y + z*z)
    if r == 0:
        return 0.0
    theta = math.atan2(y, x)
    phi = math.acos(z / r)
    dr = 1.0
    for _ in range(iterations):
        r = pow(r, power)
        theta *= power
        phi *= power
        dr *= power * r
        x = r * math.sin(phi) * math.cos(theta)
        y = r * math.sin(phi) * math.sin(theta)
        z = r * math.cos(phi)
    if dr == 0:
        return 2000.0
    # Hubbard-Douady estimator: approximate lower bound using escape radius and derivative tracker
    return (r * math.log(r)) / dr

def render_pixel(px, py, cam_pos, cam_dir, power=8, max_march=2000, hit_thresh=0.01):
    """Renders a single pixel of the Mandelbulb."""
    ray_pos = cam_pos
    ray_dir = cam_dir
    min_dist = max_march  # Fixed initialization to satisfy loop condition
    hit = False
    step_count = 0
    # Loop while minimum distance is greater than 0.01 and less than 2000
    while min_dist > hit_thresh and min_dist < max_march:
        dist = dist_mandelbulb(ray_pos.x, ray_pos.y, ray_pos.z, power)
        if dist < hit_thresh:
            hit = True
            min_dist = dist
            break
        if dist > max_march:
            min_dist = 10000.0
            break
        min_dist = dist
        step_count += 1
        # Step the ray forward by the distance estimate
        ray_pos = Vector3(ray_pos.x + ray_dir.x * dist, ray_pos.y + ray_dir.y * dist, ray_pos.z + ray_dir.z * dist)
    if hit:
        eps = 0.01
        # Estimate surface normals by sampling the SDF at nearby points to compute the gradient
        dx = dist_mandelbulb(ray_pos.x + eps, ray_pos.y, ray_pos.z, power) - dist_mandelbulb(ray_pos.x - eps, ray_pos.y, ray_pos.z, power)
        dy = dist_mandelbulb(ray_pos.x, ray_pos.y + eps, ray_pos.z, power) - dist_mandelbulb(ray_pos.x, ray_pos.y - eps, ray_pos.z, power)
        dz = dist_mandelbulb(ray_pos.x, ray_pos.y, ray_pos.z + eps, power) - dist_mandelbulb(ray_pos.x, ray_pos.y, ray_pos.z - eps, power)
        normal = normalize(Vector3(dx, dy, dz))
        light_dir = normalize(Vector3(0, 1, 0))
        diff = max(dot(normal, light_dir), 0.0)
        ambient = 0.2
        return (int((diff + ambient) * 255), int((diff + ambient) * 255), int((diff + ambient) * 255))
    else:
        return (0, 0, 0)

class Vector3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, o):
        return Vector3(self.x + o.x, self.y + o.y, self.z + o.z)
    def __mul__(self, s):
        return Vector3(self.x * s, self.y * s, self.z * s)

def normalize(v):
    m = math.sqrt(v.x**2 + v.y**2 + v.z**2)
    return Vector3(v.x / m, v.y / m, v.z / m) if m > 0 else Vector3(0, 0, 0)

def dot(a, b):
    return a.x * b.x + a.y * b.y + a.z * b.z
```

## Operating characteristics
*   **Time Complexity:** The Mandelbulb SDF call requires approximately 10 iterations of spherical power involving trigonometric functions plus a derivative tracker per raymarch step [S2, unofficial]. This is roughly 100 times the work of a simple sphere SDF [S2, unofficial]. Since the SDF is called dozens of times per pixel during raymarching, the total cost amounts to thousands of math operations per pixel per frame just for distance estimation [S2, unofficial].
*   **Memory Complexity:** Low, requiring storage only for the image buffer and camera state [G].
*   **Measured Performance:** Real-time rendering is possible on modern GPUs due to parallel pixel processing, but high-resolution or high-iteration renders are computationally expensive [S2, unofficial].
*   **Strengths:** The technique can render complex, organic, infinitely detailed fractal structures that are impossible to model with traditional polygon meshes [S2, unofficial].
*   **Limitations:** The Hubbard-Douady estimator is an approximate lower bound rather than an exact distance [S2, unofficial]. Its looseness forces smaller raymarch steps and increases GPU cost [S2, unofficial]. Normal estimation amplifies noise because it computes differences between approximate SDF samples [S2, unofficial]. As the camera zooms in, more iterations are required, the distance estimator becomes less accurate, and normal estimation gets noisier without any Level of Detail fallback [S2, unofficial].
*   **When to Use:** The method is appropriate when rendering 3D fractals or implicit surfaces with infinite detail [S2, unofficial].
*   **When Not to Use:** The method should be avoided when high precision is required at close zoom levels or when performance is critical for simple geometry [S2, unofficial].

## Background
The Mandelbulb is a 3D generalization of the 2D Mandelbrot set defined by iterating a spherical power operation [S2, unofficial]. It was popularized in the demoscene and by graphics engineers like Inigo Quilez [S2, unofficial]. The technique of rendering it via sphere tracing was implemented in projects such as `haydenparker3/3D-Sphere-Tracing` and `AJKKinney/Mandelbulb` [S1, unofficial][S2, unofficial]. The method relies on the Hubbard-Douady distance estimator, which provides an approximation suitable for fractals where exact distance calculation is intractable [S2, unofficial].

## Sources
[S1] haydenparker3/3D-Sphere-Tracing, https://github.com/haydenparker3/3D-Sphere-Tracing, fetched 2026-10-26 (unofficial)
[S2] AJKKinney/Mandelbulb, https://github.com/AJKKinney/Mandelbulb, fetched 2026-10-27 (unofficial)
