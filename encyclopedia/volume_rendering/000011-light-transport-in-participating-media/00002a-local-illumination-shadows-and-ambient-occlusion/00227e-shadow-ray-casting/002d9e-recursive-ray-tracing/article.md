# Recursive Ray Tracing

Also called: Higher-order Rays, Secondary Ray Shooting, Whitted shading, Whitted-style Ray Tracing

## Overview
Recursive Ray Tracing extends basic ray casting by handling diffuse, specular, and transmission (refraction) shading through the recursive tracing of rays upon intersection with objects [S2, unofficial]. It distinguishes itself from [Shadow Ray Casting](2796-shadow-ray-casting.md) by explicitly tracing reflected and refracted secondary (higher-order) rays rather than only testing visibility to light sources [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scene graph containing geometric primitives and materials; a camera ray (primary ray) defined by origin $\mathbf{o}$ and direction $\mathbf{d}$; a maximum recursion depth $D_{max}$; and a background color $\mathbf{C}_{bg}$ [G].
*   **Output:** A final color $\mathbf{C}_{final}$ for the pixel associated with the input ray [G].

**Data Structures:**
*   **Ray:** Defined by origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized) [G].
*   **Intersection:** Contains hit point $\mathbf{p}$, surface normal $\mathbf{n}$ (normalized), material properties, and distance $t$ from ray origin [G].
*   **Material:** Flags for `hasSpecular()`, `hasTransmission()`, and `isEmissive()`, plus reflectance coefficients and refraction ratio [G].

**Numbered Steps:**
1.  **Primary Intersection:** Trace the primary ray against the scene. If no intersection is found, return the background color [S2, unofficial].
2.  **Shadow Testing:** Shoot rays from the intersection point to all light sources to determine shadows by checking if another primitive is located between the light source and the object [S1, unofficial].
3.  **Local Illumination:** Calculate reflectance for diffuse shading using the normal, view direction, and incident light direction [S2, unofficial]. Compute the final color contribution by adding `lightSource->getIntensity() * reflectance * dot(normal, in_light_direction) * visibility_factor` to the accumulated color [S2, unofficial].
4.  **Recursive Reflection:** If the material has specular properties, compute the ideal reflection direction: `scale_factor = 2.0 * dot(normal, in_light_direction)`, `reflection = scale_factor * normal`, `ideal_reflection = reflection - in_light_direction` [S2, unofficial].
5.  **Recursive Refraction:** If the material has transmission properties, compute the transmissive refraction direction using Snell's law approximation, setting the refraction ratio to 0.75 [S2, unofficial].
6.  **Medium Boundary Handling:** Determine if the ray is entering or exiting the medium by checking `dot(view_direction, normal) < 0`; if inside the object, flip the normal and invert the refraction ratio (`refraction_ratio = 1.0 / refraction_ratio`) [S2, unofficial].
7.  **Total Internal Reflection:** Calculate the discriminant `k = 1.0 - refraction_ratio^2 * (1.0 - cos_angle^2)` where `cos_angle = dot(view_direction, normal)`; if `k < 0`, total internal reflection occurs and the specular reflection direction is computed instead [S2, unofficial].
8.  **Recursive Call:** Continue shooting rays recursively until no further objects are intersected or material properties do not request further rays [S1, unofficial].
9.  **Termination:** Recursion stops if a pre-defined level of recursion (depth) is reached, or if the contribution to the final pixel color is too small [S1, unofficial].

**Formulas:**
*   **Reflection Direction:** $\mathbf{r}_{ideal} = 2.0(\mathbf{n} \cdot \mathbf{l})\mathbf{n} - \mathbf{l}$, where $\mathbf{l} = -\mathbf{d}_{in}$ is the normalized incoming ray direction [S2, unofficial].
*   **Refraction Direction:** $\mathbf{t} = \eta \mathbf{d}_{in} + (\eta \cos_i - \sqrt{k})\mathbf{n}$, where $\cos_i = -\mathbf{d}_{in} \cdot \mathbf{n}$, $k = 1.0 - \eta^2(1.0 - \cos_i^2)$, and $\eta$ is the refraction ratio [S2, unofficial]. If $k < 0$, total internal reflection occurs and the reflection formula is used instead [S2, unofficial].
*   **Diffuse Contribution:** $L_{diffuse} = I_{light} \cdot R_{diffuse} \cdot \max(0, \mathbf{n} \cdot \mathbf{l}) \cdot T_{shadow}$ [S2, unofficial].

**Parameters:**
*   **Recursion Depth ($D_{max}$):** A pre-defined level limiting ray tracing, as contribution to final pixel color diminishes with each level [S1, unofficial].
*   **Refraction Ratio ($\eta$):** Set to 0.75 for transmission calculations [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Self-Intersection:** Rays must be offset from the intersection point along the new direction to avoid hitting the same surface again (shadow acne/self-intersection artifacts) [G].
*   **Total Internal Reflection:** Occurs when the discriminant $k < 0$ in Snell's law calculation; the ray must be reflected instead of refracted [S2, unofficial].
*   **Precision:** Floating-point errors in normal calculations or dot products can lead to incorrect entering/exiting detection [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

EPSILON = 1e-4

class Vector3D:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, v): return Vector3D(self.x+v.x, self.y+v.y, self.z+v.z)
    def __sub__(self, v): return Vector3D(self.x-v.x, self.y-v.y, self.z-v.z)
    def __mul__(self, s): return Vector3D(self.x*s, self.y*s, self.z*s)
    def __rmul__(self, s): return self.__mul__(s)
    def dot(self, v): return self.x*v.x + self.y*v.y + self.z*v.z
    def length(self): return math.sqrt(self.dot(self))
    def normalized(self):
        l = self.length()
        return Vector3D(self.x/l, self.y/l, self.z/l) if l > 1e-8 else Vector3D(0,0,0)

class Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction.normalized()
        self.max_t = float('inf')

class Intersection:
    def __init__(self, point, normal, material, t):
        self.point = point
        self.normal = normal
        self.material = material
        self.t = t

class Material:
    def __init__(self, diffuse_reflectance, specular_reflectance, transmission_reflectance, refraction_ratio, has_spec, has_trans, is_emissive):
        self.diffuse_reflectance = diffuse_reflectance
        self.specular_reflectance = specular_reflectance
        self.transmission_reflectance = transmission_reflectance
        self.refraction_ratio = refraction_ratio
        self.has_specular = has_spec
        self.has_transmission = has_trans
        self.is_emissive = is_emissive

class Scene:
    def get_closest_intersection(self, ray):
        # Returns Intersection or None
        pass
    def has_intersection(self, ray):
        # Returns True if ray hits any object within ray.max_t
        pass
    lights = [] # List of light objects with .position and .intensity

def trace_ray(ray: Ray, depth: int, max_depth: int, scene: Scene, bg_color: Vector3D) -> Vector3D:
    # Termination: depth limit
    if depth > max_depth:
        return Vector3D(0, 0, 0)

    # Primary Intersection
    intersection = scene.get_closest_intersection(ray)
    if intersection is None:
        return bg_color

    p, n, material = intersection.point, intersection.normal, intersection.material
    view_direction = ray.direction

    # Shadow Testing
    shadow_factor = 1.0
    for light in scene.lights:
        to_light = light.position - p
        shadow_ray = Ray(p + view_direction * EPSILON, to_light)
        shadow_ray.max_t = to_light.length()
        if scene.has_intersection(shadow_ray):
            shadow_factor = 0.0
            break

    # Local Illumination (Diffuse)
    diffuse_color = Vector3D(0, 0, 0)
    if not material.is_emissive:
        for light in scene.lights:
            to_light = light.position - p
            in_light_direction = to_light.normalized()
            visibility_factor = shadow_factor if to_light.length() < shadow_ray.max_t else 1.0
            diffuse_color = diffuse_color + (light.intensity * material.diffuse_reflectance * 
                                             max(0.0, n.dot(in_light_direction)) * visibility_factor)
    else:
        diffuse_color = Vector3D(1, 1, 1)

    # Recursive Reflection & Refraction
    recursive_color = Vector3D(0, 0, 0)

    if material.has_specular:
        in_light_direction = -view_direction.normalized()
        scale_factor = 2.0 * n.dot(in_light_direction)
        reflection = scale_factor * n
        ideal_reflection = reflection - in_light_direction
        ideal_reflection = ideal_reflection.normalized()
        offset_p = p + ideal_reflection * EPSILON
        recursive_color = recursive_color + material.specular_reflectance * trace_ray(Ray(offset_p, ideal_reflection), depth + 1, max_depth, scene, bg_color)

    if material.has_transmission:
        refraction_ratio = material.refraction_ratio
        cos_angle = view_direction.dot(n)
        entering = cos_angle > 0.0
        n_local = n
        eta_local = refraction_ratio
        if not entering:
            n_local = Vector3D(-n.x, -n.y, -n.z)
            eta_local = 1.0 / eta_local
            cos_angle = view_direction.dot(n_local)

        discriminant = 1.0 - eta_local * eta_local * (1.0 - (cos_angle * cos_angle))
        if discriminant >= 0.0:
            refract_term = math.sqrt(discriminant)
            first_term = eta_local * view_direction
            second_term = eta_local * cos_angle - refract_term
            transmissive_refraction = Vector3D(-first_term.x, -first_term.y, -first_term.z) + n_local * second_term
            transmissive_refraction = transmissive_refraction.normalized()
            offset_p = p + transmissive_refraction * EPSILON
            recursive_color = recursive_color + material.transmission_reflectance * trace_ray(Ray(offset_p, transmissive_refraction), depth + 1, max_depth, scene, bg_color)
        else:
            # Total internal reflection
            scale_factor = 2.0 * n_local.dot(view_direction)
            reflection = scale_factor * n_local
            transmissive_reflection = reflection - view_direction
            transmissive_reflection = transmissive_reflection.normalized()
            offset_p = p + transmissive_reflection * EPSILON
            recursive_color = recursive_color + material.specular_reflectance * trace_ray(Ray(offset_p, transmissive_reflection), depth + 1, max_depth, scene, bg_color)

    return diffuse_color + recursive_color
```

## Subtopics

### [Iterative Ray Tracing](7607-iterative-ray-tracing.md)
A GPU-friendly implementation that replaces function calls with an explicit loop to compute ray color, reducing register pressure and shader inlining overhead.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Produces realistic reflections, refractions, and soft shadows [S1, unofficial][S2, unofficial].
*   **Limitations:** Does not handle diffuse interreflection correctly without extensions [S1, unofficial].
*   **When to use:** Realistic rendering of scenes with glossy/specular surfaces and transparent objects [S2, unofficial].
*   **When not to use:** Not given in the sources. [G]

## Background
Not given in the sources. [G]

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
