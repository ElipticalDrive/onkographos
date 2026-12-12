# Single Scattering (Blinn Model)
Also called: Blinn 1982 Cloud Model, Blinn Particle Scattering Model, Blinn's Cloud Model

## Overview
The Single Scattering (Blinn Model) is a particle-based optical model for participating media that approximates light transport by assuming the medium consists of discrete particles where only one scattering event occurs per ray [S2, unofficial][S3]. It solves the problem of rendering volumetric effects like clouds and dust by computing a brightness value for each particle based on its illumination and viewing geometry, distinguishing itself from continuous density-based models by treating the medium as a collection of independent scatterers [S1, unofficial][S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume defined by a set of particles (or a uniform distribution of particles), a light source position and intensity, a camera position and viewing direction, and material parameters (albedo, phase function) [S2, unofficial][S3].
*   **Output:** The brightness $B$ for each particle, which determines the amount of light escaping in the view direction [S3].

**Data Structures:**
The model assumes a volume of width $T$ filled with particles [S1, unofficial]. Each particle is treated as a point scatterer [G]. The key data required per particle includes its position, a surface normal for the phase function, and a scattering probability $S$ [S3].

**Formulas:**
The brightness $B$ of a particle is computed as [S3]:
$$ B = w \mu \phi(a) S $$

Where:
*   $B$: Brightness determining the amount of light escaping in the view direction [S3].
*   $w$: Albedo, controlling the levels of scattering from each particle (typically chosen to be low) [S1, unofficial][S3]. It represents the proportion of reflected light corresponding to the amount of light hitting the particle [S1, unofficial].
*   $\mu$: The cosine of the angle between the surface normal and the observer vector [S3].
*   $\phi(a)$: The phase function, providing the proportion of reflected intensity based on the incidence angle $a$ [S2, unofficial][S3].
*   $a$: The angle between the observer direction and the light direction [S3].
*   $S$: The scattering probability [S3].

**Parameters:**
*   **Albedo ($w$):** The proportion of reflected light. In the original cloud model, this is kept low to simulate low-albedo media [S1, unofficial][S2, unofficial].
*   **Phase Function ($\phi$):** Depends on the phase angle $a$ [S1, unofficial]. It determines the brightness of a particle depending on the viewing angle relative to the light [S1, unofficial]. Common implementations use Mie phase functions for clouds [S2, unofficial].
*   **Scattering Probability ($S$):** A particle is only seen if there are no other particles in the line of sight of either the incoming or outgoing ray of light [S1, unofficial]. This requires a visibility check along the paths to the light and camera [G].
*   **Transparency:** The amount of light that penetrates the clouded volume without being reflected off any particles [S1, unofficial]. This represents the light visible through the image [S1, unofficial].

**Steps:**
1.  Define the volume (width $T$) and populate it with particles representing the medium [S1, unofficial].
2.  Cast rays from the camera into the volume [G].
3.  For each particle along a ray, check visibility: no other particles block the line of sight to the light source or the camera [S1, unofficial].
4.  Set scattering probability $S$ to 1 if visible, or 0 if occluded [S3].
5.  Calculate $\mu$ as the cosine of the angle between the particle's normal and the view vector [S3].
6.  Calculate $a$ as the angle between the view vector and the light vector [S3].
7.  Evaluate the phase function $\phi(a)$ [S2, unofficial].
8.  Compute brightness $B = w \mu \phi(a) S$ [S3].
9.  Accumulate brightness contributions along the ray, weighted by transparency (the amount of light penetrating the volume without reflection) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def normalize(v):
    length = math.sqrt(dot(v, v))
    return (v[0]/length, v[1]/length, v[2]/length)

def dist_point_to_segment(p, a, b):
    ab = (b[0]-a[0], b[1]-a[1], b[2]-a[2])
    ap = (p[0]-a[0], p[1]-a[1], p[2]-a[2])
    ab_len_sq = dot(ab, ab)
    if ab_len_sq == 0: return math.sqrt(dot(ap, ap))
    t = max(0.0, min(1.0, dot(ap, ab) / ab_len_sq))
    proj = (a[0]+t*ab[0], a[1]+t*ab[1], a[2]+t*ab[2])
    return math.sqrt(dot((p[0]-proj[0], p[1]-proj[1], p[2]-proj[2]), (p[0]-proj[0], p[1]-proj[1], p[2]-proj[2])))

def compute_brightness(particle, light_dir, view_dir, albedo, phase_function):
    mu = max(0.0, dot(particle['normal'], view_dir))
    cos_a = dot(light_dir, view_dir)
    a = math.acos(max(-1.0, min(1.0, cos_a)))
    phi = phase_function(a)
    return albedo * mu * phi

def render_blinn_cloud(particles, light_pos, camera_pos, width, height, albedo, phase_function, particle_radius=0.05):
    image = [[0.0] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            ray_dir = normalize((x - width/2, y - height/2, 1.0))
            total_brightness = 0.0
            for particle in particles:
                p_pos = particle['pos']
                to_light = normalize((light_pos[0]-p_pos[0], light_pos[1]-p_pos[1], light_pos[2]-p_pos[2]))
                to_camera = normalize((camera_pos[0]-p_pos[0], camera_pos[1]-p_pos[1], camera_pos[2]-p_pos[2]))
                S = 1.0
                for other in particles:
                    if other is particle: continue
                    if dist_point_to_segment(other['pos'], p_pos, light_pos) < particle_radius:
                        S = 0.0; break
                    if dist_point_to_segment(other['pos'], p_pos, camera_pos) < particle_radius:
                        S = 0.0; break
                B = compute_brightness(particle, to_light, to_camera, albedo, phase_function) * S
                total_brightness += B
            image[y][x] = total_brightness
    return image
```

**Edge Cases and Pitfalls:**
*   **Precision:** The model assumes particles are small and not individually seen [S1, unofficial].
*   **Boundaries:** The model works for layer-like clouds [S2, unofficial]. Max extended it to arbitrary shapes [S2, unofficial].
*   **Degenerate Input:** If the view vector is parallel to the light vector, $a = 0$ and $\phi(0)$ must be handled by the phase function implementation [G].

## Subtopics

### [Kajiya-Von Herren Ray Tracing Algorithm](6029-kajiya-von-herren-ray-tracing-algorithm.md)
The Kajiya-Von Herren algorithm is a two-step method for rendering participating media under the Single Scattering (Blinn Model) approximation. It decouples light transport from image synthesis by precomputing a brightness contribution field for each light source and summing these contributions during ray tracing. This separation allows illumination calculations to be performed once per frame or scene independently of the camera view, distinguishing it from per-pixel Monte Carlo approaches.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2, unofficial][S3].
*   **Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial][S3].
*   **Measured Performance:** Not given in the sources [S1, unofficial][S2, unofficial][S3].
*   **Scaling:** Not given in the sources [S1, unofficial][S2, unofficial][S3].
*   **Strengths:** Simple to implement; provides physically plausible results for low-albedo media like clouds and dust; early work that sparked volume rendering research [S1, unofficial].
*   **Limitations:** Limited to single scattering; assumes uniform particle distribution or specific particle models; not suitable for high-albedo media or multiple scattering events [S2, unofficial].
*   **When to use:** Rendering clouds, dust, and fog where single scattering is a sufficient approximation and computational resources are limited [G].
*   **When not to use:** Rendering dense media with significant multiple scattering, or when high accuracy for complex lighting is required [G].

## Background
The Single Scattering (Blinn Model) was published by James F. Blinn in 1982 [Bli82] for cloud simulation [S2, unofficial]. It is one of the earliest works in computer graphics proposing light interaction with matter such as clouds and dust [S3]. Blinn's model used a volume filled with particles representing a cloud, where brightness depended on the amount of light hitting the particles [S1, unofficial]. This work sparked a growth of ray tracing literature for volume rendering [S1, unofficial]. The model was later extended by Max to arbitrary shapes [S2, unofficial] and by others to include anisotropic scattering [S2, unofficial].

## Sources
[S1] An Overview of Rendering from Volume Data --- including Surface and Volume Rendering, https://core.ac.uk/download/63614.pdf, fetched 2026-10-30 (unofficial)
[S2] Représentation et algorithmes pour l'exploration interactive de volumes procéduraux étendus et détaillés, https://inria.hal.science/inria-00598406v1, fetched 2026-10-26 (unofficial)
[S3] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
