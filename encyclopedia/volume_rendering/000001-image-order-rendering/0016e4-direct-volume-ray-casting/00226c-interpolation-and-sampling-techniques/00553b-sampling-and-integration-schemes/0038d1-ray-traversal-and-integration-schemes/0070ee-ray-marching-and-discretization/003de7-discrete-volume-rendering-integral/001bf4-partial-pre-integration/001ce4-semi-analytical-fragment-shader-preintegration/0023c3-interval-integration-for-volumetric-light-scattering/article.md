# Interval Integration for Volumetric Light Scattering

Also called: Analytic Interval Integration, Sum & Difference of Intervals

## Overview
Interval Integration computes in-scattered radiance by decomposing the integration path into intervals defined by the front and back faces of a light volume, allowing analytical evaluation for directional lights and numerical or lookup-based evaluation for point and spot lights [S1, unofficial]. It sets itself apart from its parent [Semi-Analytical Fragment Shader Preintegration](1379-semi-analytical-fragment-shader-preintegration.md) by explicitly using the geometric boundaries of the light volume (front/back faces) to define integration limits, rather than relying solely on local extrema of scalar polynomials [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin, ray direction, light volume geometry (front and back faces), light type (directional, omnidirectional, spot), shadow map, and medium properties (density, phase function) [S1, unofficial].
*   **Outputs:** In-scattered radiance $L_S$ for the pixel [S1, unofficial].

**Data Structures:**
*   **Light Volume Mesh:** Defined by front faces ($G_f$) and back faces ($G_b$) [S1, unofficial].
*   **Lookup Texture:** For omnidirectional lights, a 2D texture mapping $\cos^{-1}(v \cdot l)$ to precomputed differential values [S1, unofficial].

**Steps:**

1.  **Decompose Ray into Intervals:**
    Identify the intersection points of the view ray with the light volume [S1, unofficial]. The ray is divided into segments based on entering ($n \in G_f$) and exiting ($m \in G_b$) the volume [S1, unofficial].

2.  **Evaluate In-Scattered Radiance per Light Type:**
    The total in-scattered radiance $L_S$ is computed as the sum of contributions from lit intervals [S1, unofficial]:
    $$ L_S = \sum_{n \in G_f} L'_S(t_n) - \sum_{m \in G_b} L'_S(t_m) $$
    where $L'_S(t)$ is the indefinite integral of the scattering term evaluated at distance $t$ [S1, unofficial].

    *   **Directional Lights:**
        Assume constant direction and constant power (light distance >> medium depth) [S1, unofficial]. The integral simplifies to an analytic function evaluated in the pixel shader [S1, unofficial]:
        $$ L'_S(d) = L(d, l) \rho_m(x_l, \omega_x) \frac{1 - e^{-\tau_{ex} d}}{\tau_{ex}} $$
        where $d$ is the distance along the ray, $L$ is light intensity, $\rho_m$ is medium reflectance, and $\tau_{ex}$ is extinction coefficient [S1, unofficial].

    *   **Omnidirectional Lights:**
        Analytical solutions are too complex [S1, unofficial]. Create a lookup texture mapping $\cos^{-1}(v \cdot l)$ to 2D space [S1, unofficial]. Evaluate the differential and numerically integrate using a Compute Shader [S1, unofficial].

    *   **Spot Lights:**
        Perform cone intersection to clamp the interval [S1, unofficial]. For variable falloff, perform numerical integration using Newton-Cotes methods in the pixel shader [S1, unofficial]. For fixed or no falloff, use modified point light lookups or treat as point lights [S1, unofficial].

3.  **Apply Attenuation:**
    Ensure that the light reaching the camera is attenuated by the media [S2, unofficial].

4.  **Composite Results:**
    Additively blend the resolved/filtered output with the scene [S1, unofficial]. Use dual-source blending to attenuate based on medium and depth [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_interval_integration(ray_origin, ray_direction, light_volume_faces, light_type, shadow_map_data,
                                 extinction_coefficient, light_intensity, medium_reflectance,
                                 light_direction, spot_angle, light_falloff):
    # 1. Find intersections with light volume faces (front G_f and back G_b)
    intersections = []
    for face in light_volume_faces:
        t = ray_plane_intersect(ray_origin, ray_direction, face)
        if t > 1e-6:
            intersections.append(t)
    intersections.sort()

    # 2. Decompose into intervals and sum contributions
    total_radiance = 0.0
    for i in range(0, len(intersections) - 1, 2):
        t_start = intersections[i]
        t_end = intersections[i + 1]
        
        # Check visibility using shadow map [G]
        if is_occluded(ray_origin, ray_direction, t_start, t_end, shadow_map_data):
            continue

        if light_type == "directional":
            term_start = analytic_directional_integral(t_start, light_intensity, medium_reflectance, extinction_coefficient)
            term_end = analytic_directional_integral(t_end, light_intensity, medium_reflectance, extinction_coefficient)
            contribution = term_end - term_start
        elif light_type == "omnidirectional":
            cos_angle = math.acos(dot_product(ray_direction, normalize(light_direction)))
            lookup_val = sample_lookup_texture(cos_angle)
            contribution = numerical_integral_omni(t_start, t_end, lookup_val, extinction_coefficient)
        elif light_type == "spot":
            if check_cone_intersection(ray_origin, ray_direction, t_start, t_end, light_direction, spot_angle):
                contribution = newton_cotes_integration(t_start, t_end, light_falloff, extinction_coefficient)
            else:
                contribution = 0.0
        else:
            contribution = 0.0

        # Apply attenuation to light reaching the camera in the media [S2, unofficial]
        total_radiance += contribution * math.exp(-extinction_coefficient * (t_end - t_start))

    return total_radiance

def analytic_directional_integral(d, light_intensity, medium_reflectance, extinction_coefficient):
    # L'_S(d) = L(d, l) * rho_m * (1 - exp(-tau_ex * d)) / tau_ex [S1, unofficial]
    return light_intensity * medium_reflectance * (1.0 - math.exp(-extinction_coefficient * d)) / extinction_coefficient

def ray_plane_intersect(origin, direction, face):
    # [G] Standard ray-plane intersection: returns distance t along ray to plane defined by face normal and point
    normal = face.normal
    point = face.point
    denom = dot_product(normal, direction)
    if abs(denom) < 1e-8:
        return -1.0
    t = dot_product(normal, [point[i] - origin[i] for i in range(3)]) / denom
    return t

def is_occluded(origin, direction, t_start, t_end, shadow_map_data):
    # [G] Sources do not specify shadow map sampling logic; implement standard depth comparison
    return False

def normalize(v):
    length = math.sqrt(sum(x*x for x in v))
    return [x / length for x in v]

def dot_product(v1, v2):
    return sum(a*b for a,b in zip(v1, v2))

def sample_lookup_texture(cos_angle):
    # [G] Sources do not specify texture sampling logic; implement standard 2D texture lookup
    return 0.0

def numerical_integral_omni(t_start, t_end, lookup_val, extinction_coefficient):
    # [G] Sources do not specify numerical integration method; implement trapezoidal approximation
    mid = (t_start + t_end) / 2.0
    return lookup_val * (t_end - t_start) * math.exp(-extinction_coefficient * mid)

def check_cone_intersection(origin, direction, t_start, t_end, light_dir, angle):
    # [G] Sources do not specify cone intersection logic; implement standard ray-cone test
    return True

def newton_cotes_integration(t_start, t_end, light_falloff, extinction_coefficient):
    # [G] Sources do not specify Newton-Cotes implementation; implement standard weighted sum
    mid = (t_start + t_end) / 2.0
    return light_falloff * (t_end - t_start) * math.exp(-extinction_coefficient * mid)
```

**Edge Cases and Pitfalls:**
*   **Shadow Map Inconsistencies:** If only front faces are rendered to the shadow map, or if distant occluders are excluded, artifacts appear [S1, unofficial]. Ensure shadow map contents are consistent with scene geometry (e.g., render both front and back faces if needed) [S1, unofficial].
*   **Temporal AA Jitter:** Temporal AA jitter causes flickering in down-sampled buffers [S1, unofficial]. Add a separate TAA resolve to down-sampled buffers before compositing [S1, unofficial].
*   **High-Frequency Occluders:** Performance drops at low angles due to dense occluders [S1, unofficial]. Adjust tessellation factor based on view angle and pre-filter shadow maps [S1, unofficial].

## Subtopics

### Semi-analytical Inscattering for Point Lights
A method to compute the inscattering integral for a point light source by reducing the integral to a function of three variables ($h$, $S_c$, $S_o$) and using a 2D precomputed lookup table, avoiding the lack of a closed-form solution [S2, unofficial]. It precomputes the inscattering integral for different values of $h$ (distance from light to ray) and start distance $S_c$ (signed distance from light projected position to camera) to infinity, storing results in a two-dimensional lookup table [S2, unofficial]. The inscattering integral for a specific ray segment is computed as the integral from the camera towards infinity minus the integral from the object towards infinity, with attenuation applied to the light reaching the camera in the media [S2, unofficial]. The phase function $p(\theta)$ is assumed to be normalized to unity such that $\frac{1}{4\pi} \frac{dp(\theta)}{dw} = 1$ where integration is performed over the whole set of directions $w$ [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of intervals (intersections with light volume) and the complexity of the light type [S1, unofficial]. Directional lights are $O(1)$ per interval (analytic) [S1, unofficial]. Omnidirectional and spot lights require lookup or numerical integration, which is more expensive [S1, unofficial].
*   **Memory Complexity:** Requires storage for the light volume mesh, shadow maps, and lookup textures for omnidirectional/spot lights [S1, unofficial].
*   **Performance:** Fast enough for entire spec range and flexible enough for almost any engine [S1, unofficial]. Compatible with physically-based engines and available in DirectX 11 [S1, unofficial].
*   **Strengths:** Analytic solution for directional lights is efficient [S1, unofficial]. Handles complex light types via lookups and numerical integration [S1, unofficial].
*   **Limitations:** Shadow map inconsistencies can cause artifacts [S1, unofficial]. Temporal jitter requires additional resolve steps [S1, unofficial]. High-frequency occluders can cause performance drops [S1, unofficial].
*   **When to Use:** Real-time volumetric light scattering in games and interactive applications, particularly when directional lighting is dominant [S1, unofficial].

## Background
Originated from work on volumetric light scattering in real-time rendering, specifically integrated into the game *Fallout 4* [S1, unofficial]. It was developed to provide a fast, flexible, and physically-based solution for volumetric lighting in modern game engines [S1, unofficial].

## Sources
[S1] Volumetric Light Scattering in Fallout 4, https://www.scribd.com/document/748135006/Fast-Flexible-Physically-Based-Volumetric-Light-Scattering, fetched 2026-10-29 (unofficial)
[S2] High-Performance Light Scattering Rendering, https://www.scribd.com/document/748135031/822368Yusov-Egor-Practical-Implementation-of-Light, fetched 2026-10-29 (unofficial)
