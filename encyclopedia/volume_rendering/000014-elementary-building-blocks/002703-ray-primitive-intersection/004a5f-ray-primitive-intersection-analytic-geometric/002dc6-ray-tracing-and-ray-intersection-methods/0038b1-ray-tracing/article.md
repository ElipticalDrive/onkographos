# Ray Tracing
Also called: Classic Ray Tracing, Classic Ray Tracing with Reflections and Refractions, Ray Casting / Ray Tracing, Whitted-style Ray Tracing, Whitted's Ray Tracing Extension, レイトレーシング

## Overview
Ray tracing is an image-order rendering algorithm that simulates light transport by recursively tracing rays from the camera into the scene to determine pixel colors, accounting for reflection, transmission, and shadows [S1][S3, S4, unofficial]. It is classified as a physically-based synthesis technique that captures shadows, reflection, refraction, and diffuse surface shading by placing an image plane in the scene and sending rays through each pixel [S4, unofficial]. What sets it apart from its sibling [Ray Casting](2213-trilinear-isosurface-intersection.md) is the recursive handling of secondary rays; while ray casting only uses primary rays to determine visibility and basic shading, ray tracing recursively follows primary and secondary rays to accumulate color and opacity, resulting in a more photo-realistic image [S2, S6, unofficial].

## How it works
**Inputs:**
*   Camera parameters (image plane dimensions, pixel resolution, field of view) [G].
*   Scene geometry (primitives, surfaces) [G].
*   Light sources (position, intensity, type) [G].
*   Material properties (reflectivity, refractivity, diffuse color, opacity) [G].

**Outputs:**
*   A 2D image where each pixel contains an accumulated color value [G].

**Data Structures:**
*   **Ray:** Defined by origin $O$ and direction $D$ [S1].
*   **Intersection:** Contains the hit point $P$, the surface normal $N$, the material at $P$, and the distance $t$ from $O$ [G].
*   **Scene Graph/Acceleration Structure:** (e.g., BVH, KD-Tree) to efficiently find the closest primitive intersected by a ray [G].

**Ray Equation:**
The path of a ray is defined by:
$$ R(t) = O + D \cdot t $$
where $O$ is the ray origin, $D$ is the normalized direction vector, and $t > 0$ is the distance along the ray [S1].

**Algorithm Steps:**
1.  **Primary Ray Generation:** For each pixel in the image plane, generate a primary ray $R_0$ originating from the camera eye position and passing through the center of the pixel [S3, S4, unofficial].
2.  **Intersection Test:** Find the intersection with the closest surface in the scene along $R_0$ [S3, unofficial]. This requires testing $R_0$ against all scene primitives and selecting the one with the smallest positive $t$ [S3, unofficial].
3.  **Shading Calculation:** If an intersection is found, compute the lighting at the intersection point [S3, unofficial]. This involves casting shadow rays from the intersection point toward each light source to determine if the point is blocked or lit [S4, S3, unofficial], and calculating direct illumination based on visibility and material properties [G].
4.  **Recursive Secondary Rays:** If the material is reflective or refractive, spawn secondary rays [S4, unofficial]. Reflection rays are generated based on the surface normal and incident direction, while refraction rays are generated based on Snell's law and the surface normal [G].
5.  **Accumulation:** Recursively trace the secondary rays to determine their contribution. The final color of the pixel is the sum of the direct lighting and the contributions from reflected and refracted rays, weighted by the material's reflectivity and transmissivity [S2, S4, unofficial].
6.  **Termination:** Recursion terminates when a ray misses all objects, hits a purely diffuse surface (in classic Whitted-style), or a maximum recursion depth is reached [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, other): return vec3(self.x+other.x, self.y+other.y, self.z+other.z)
    def __sub__(self, other): return vec3(self.x-other.x, self.y-other.y, self.z-other.z)
    def __mul__(self, s): return vec3(self.x*s, self.y*s, self.z*s)
    def dot(self, other): return self.x*other.x + self.y*other.y + self.z*other.z
    def length_sq(self): return self.dot(self)
    def length(self): return math.sqrt(self.length_sq())
    def normalize(self): l = self.length(); return vec3(self.x/l, self.y/l, self.z/l) if l > 0 else vec3(0,0,0)

BLACK = vec3(0, 0, 0)
BACKGROUND_COLOR = vec3(0.2, 0.3, 0.4)
EPSILON = 1e-4

class Ray:
    def __init__(self, origin, direction):
        self.O = origin
        self.D = direction.normalize()

class Intersection:
    def __init__(self, point, normal, material, t):
        self.point = point
        self.normal = normal
        self.material = material
        self.t = t

def trace_ray(ray, scene, depth, max_depth):
    if depth > max_depth:
        return BLACK
    hit = scene.find_closest_intersection(ray)
    if hit is None:
        return BACKGROUND_COLOR
    color = compute_direct_lighting(hit, scene)
    if hit.material.reflective > 0:
        reflect_dir = ray.D - 2 * ray.D.dot(hit.normal) * hit.normal
        reflect_ray = Ray(hit.point + hit.normal * EPSILON, reflect_dir)
        color = color + hit.material.reflective * trace_ray(reflect_ray, scene, depth + 1, max_depth)
    if hit.material.refractive > 0:
        eta = hit.material.ior
        cos_theta_i = min(ray.D.dot(-hit.normal), 1.0)
        sin_theta_i_sq = 1.0 - cos_theta_i**2
        if sin_theta_i_sq * eta**2 > 1.0:
            refract_dir = vec3(0,0,0)
        else:
            refract_dir = ray.D * eta + (eta * cos_theta_i - math.sqrt(1.0 - sin_theta_i_sq * eta**2)) * hit.normal
            refract_dir = refract_dir.normalize()
        refract_ray = Ray(hit.point - hit.normal * EPSILON, refract_dir)
        color = color + hit.material.refractive * trace_ray(refract_ray, scene, depth + 1, max_depth)
    return color

def compute_direct_lighting(hit, scene):
    color = BLACK
    for light in scene.lights:
        to_light = light.position - hit.point
        shadow_ray = Ray(hit.point + hit.normal * EPSILON, to_light)
        shadow_hit = scene.find_closest_intersection(shadow_ray)
        if shadow_hit is None or shadow_hit.t > to_light.length():
            light_dir = to_light.normalize()
            diffuse = max(0.0, hit.normal.dot(light_dir))
            color = color + light.intensity * hit.material.diffuse_color * diffuse
    return color
```

**Parameters:**
*   `max_depth`: Typical values range from 3 to 8 for classic ray tracing [G].
*   `EPSILON`: A small constant (e.g., $10^{-4}$) to prevent self-intersection artifacts when spawning secondary rays [G].

**Edge Cases and Pitfalls:**
*   **Self-Intersection:** When spawning secondary rays from an intersection point, numerical precision errors can cause the new ray to immediately intersect the same surface. An offset along the normal (EPSILON) is required [G].
*   **Recursion Depth:** Infinite recursion can occur with perfect mirrors or transparent objects. A maximum depth limit is necessary [G].
*   **Precision:** Direction vectors must be normalized before intersection tests to ensure correct $t$ scaling [G].

## Operating characteristics
*   **Time Complexity:** The algorithm processes one primary ray per pixel, with additional recursive rays for reflections and refractions [S3, S4, unofficial]. Historically considered too slow for interactive applications, but real-time frame rates on commodity PCs were achieved for polygonal scenes in the 2000s with hardware acceleration [S1].
*   **Memory Complexity:** Depends on the scene representation and acceleration structure. Recursion depth adds stack space proportional to `max_depth` [G].
*   **Measured Performance:** Modern GPU architectures (e.g., NVIDIA RTX) enable real-time ray tracing [S7, unofficial].
*   **Strengths:** Physically accurate reflections, refractions, and shadows. High image quality. Natural handling of complex light paths [S7, unofficial].
*   **Limitations:** High computational cost. Requires dedicated hardware for real-time processing [S7, unofficial].
*   **When to use:** Offline rendering, architectural visualization, scientific visualization where high quality is paramount [S7, unofficial].
*   **When not to use:** Real-time applications without hardware acceleration, or when only basic visibility is needed [S7, unofficial].

## Background
Ray tracing originated from 1960s research on visibility determination using ray casting [S7, unofficial]. A pivotal advancement occurred in 1980 when Turner Whitted at Bell Labs extended primary ray casting with recursive secondary rays for reflections, refractions, and shadows, demonstrating practical image generation with enhanced realism [S5][S7, unofficial]. This "Whitted-style" ray tracing defines the classic model that captures shadows, reflection, refraction, and diffuse surface shading [S4, unofficial]. In 1982, Scott D. Roth applied ray tracing to solid modeling systems using CSG [S5]. The technique was initially used in offline CG for films due to high computational costs but has seen significant progress with GPU hardware acceleration, enabling real-time applications [S7, unofficial].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] DTIC ADA259586: Scientific Visualization of Volumetric Radar Cross Section Data, https://archive.org/details/DTIC_ADA259586, fetched 2026-10-26 (unofficial)
[S3] Visualization and Data Analysis for High-Performance Computing, https://doi.org/10.2172/1329547, fetched 2026-10-26 (unofficial)
[S4] Massive Data Management for Distributed Volume Visualization, http://hdl.handle.net/1951/47671, fetched 2026-10-26 (unofficial)
[S5] ray casting, https://grokipedia.com/page/Ray_casting, fetched 2026-10-26
[S6] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S7] 3Dレンダリング方式についてchatGPTに聞いてみた｜ほねぷー, https://note.com/honepoo/n/nc610518091f7, fetched 2026-10-30 (unofficial)
