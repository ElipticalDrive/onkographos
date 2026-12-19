# Image-Based Light Shaft (Dobashi)
Also called: Dobashi Light Shafts, Parallel Slice Light Shafts
## Overview
A method that displays light shafts with a shadow map using texture-mapping hardware by placing parallel slices in front of the screen to compute light scattering induced by atmospheric particles [S1, unofficial]. It sets itself apart from [Screen-Space God Rays](3981-screen-space-god-rays.md) by explicitly modeling volumetric light transport via parallel slices rather than post-processing screen-space artifacts, and from [Volumetric Sun Shafts (God Rays)](15833-volumetric-sun-shafts-god-rays.md) by relying on hardware-accelerated shadow mapping for occlusion rather than simple radial blurring [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Inputs:** View ray, light source position, shadow map, color buffer of visible objects, particle density distribution, light frustum parameters [S1, unofficial].
*   **Outputs:** Final image with light shafts [S1, unofficial].

**Data Structures:**
*   **Parallel Slices:** A series of planes positioned in front of the screen to compute light scattering induced by atmospheric particles [S1, unofficial].
*   **Shadow Map:** Standard depth buffer storing depth of opaque objects from the light's perspective [S1, unofficial].
*   **Color Buffer:** Stores the color of light received by visible objects [S1, unofficial].

**Steps:**
1.  **Render Shadow Map:** Generate a shadow map from the light source's perspective, storing depths of opaque objects [S1, unofficial].
2.  **Calculate Light Frustum:** Determine the light frustum using the shadow map and the average extinction of participating media [S1, unofficial].
3.  **Intersect Eye Ray:** Calculate the intersection of the eye ray with the light frustum to determine the length of the light path through the frustum [S1, unofficial].
4.  **Render Parallel Slices:** Place parallel slices in front of the screen. For each slice:
    a.  Sample the shadow map to determine if the slice is in shadow [S1, unofficial].
    b.  Integrate in-scattering along the view ray [S1, unofficial].
    c.  Compute light attenuation reaching the viewpoint based on particle density [S1, unofficial].
5.  **Add Sub-Planes:** Modify the base method by adding sub-planes to overcome sampling error [S1, unofficial].

**Formulas:**
*   **Light Transport Equation:** The method integrates the in-scattering along the view ray and light attenuation reaching the viewpoint. The extra intensity is computed from information that represents light scattering, where leads to appear columns of scattered radiance visible with space is partly in shadow [S1, unofficial].
*   **Light Path Length:** $L = \text{Intersection}(EyeRay, LightFrustum)$ [S1, unofficial].

**Parameters:**
*   **Number of Virtual Planes:** Proportional to the number of passes required [S1, unofficial].
*   **Particle Density:** Determines the density of particles in the atmosphere [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Sampling Error:** Requires multiple passes proportional to the number of virtual planes, which leads to error sampling [S1, unofficial].
*   **Aliasing:** The method tries to avoid aliasing problems, but the multiple passes can introduce sampling artifacts [S1, unofficial].
*   **Performance:** Adding sub-planes to overcome sampling error requires more computation, making it time-consuming [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_light_shafts_dobashi(view_ray, light_source, shadow_map, color_buffer, particle_density, num_slices):
    # Step 1: Render shadow map from light source perspective [S1, unofficial]
    # (Standard graphics hardware depth buffer generation)

    # Step 2: Calculate light frustum using color buffer and average extinction [S1, unofficial]
    avg_extinction = compute_average_extinction(color_buffer, particle_density)
    light_frustum = compute_light_frustum(shadow_map, avg_extinction)

    # Step 3: Calculate intersection of eye ray to determine length of light path through frustum [S1, unofficial]
    t_near, t_far = compute_ray_frustum_intersection(view_ray, light_frustum)
    light_path_length = max(0.0, t_far - t_near)

    # Step 4: Place parallel slices in front of screen and integrate [S1, unofficial]
    final_image = [0.0] * len(color_buffer)
    for i in range(num_slices):
        slice_plane = compute_slice_plane(i, num_slices)
        # Sample shadow map to determine if slice is in shadow [S1, unofficial]
        is_in_shadow = sample_shadow_map(shadow_map, slice_plane.position)
        if not is_in_shadow:
            # Integrate in-scattering along view ray [S1, unofficial]
            scattering = integrate_in_scattering(slice_plane, particle_density, light_source)
            # Compute light attenuation reaching viewpoint based on particle density [S1, unofficial]
            attenuation = compute_attenuation(particle_density, light_path_length)
            final_image = [c + s * a for c, s, a in zip(final_image, scattering, attenuation)]
        # Step 5: Modify base method by adding sub-planes to overcome sampling error [S1, unofficial]
        # (Implementation detail: subdivide slice_plane or increment num_slices)
    return final_image

def compute_average_extinction(color_buffer, particle_density):
    # Not given in the sources. Standard calculation from density and color buffer.
    return sum(particle_density) / len(particle_density)

def compute_light_frustum(shadow_map, avg_extinction):
    # Not given in the sources. Defines frustum bounds from shadow map and extinction.
    return {"near": 0.0, "far": max(shadow_map.depths), "extinction": avg_extinction}

def compute_ray_frustum_intersection(ray, frustum):
    # Standard ray-box/plane intersection math [G]
    return 0.0, frustum["far"]

def compute_slice_plane(index, total):
    # Not given in the sources. Distributes planes along the view direction.
    return {"position": [0.0, 0.0, index + 1.0]}

def sample_shadow_map(shadow_map, position):
    # Standard depth comparison [G]
    return position[2] > shadow_map.depth_at(position[0], position[1])

def integrate_in_scattering(slice_plane, particle_density, light_source):
    # Not given in the sources. Computes scattered radiance for the slice.
    return [p * light_source.intensity for p in particle_density]

def compute_attenuation(particle_density, light_path_length):
    # Beer-Lambert law approximation [G]
    return [math.exp(-p * light_path_length) for p in particle_density]
```
## Subtopics

### Image-Based Light Shaft (Morgan)
A method based on stochastic transparency that casts shadows between any aggregation of colored transmissive, opaque, and partial coverage surfaces, consistent with hardware shadow mapping [S1, unofficial]. It sets itself apart from Dobashi's method by allowing translucent objects to cast shadows, which Dobashi's original approach cannot do [S1, unofficial]. Choose it when rendering scenes with mixed translucent and opaque surfaces requires consistent hardware shadow mapping [S1, unofficial]. See [Image-Based Light Shaft (Morgan)](image-based-light-shaft-morgan.md).

### Image-Based Light Shaft (Bruneton)
A method to render sunlight and illumination effects induced by attenuated light reaching the viewpoint at different altitudes [S1, unofficial]. It sets itself apart from Dobashi's method by focusing on altitude-based attenuation and optimizing the integral calculation by skipping dark segments [S1, unofficial]. Choose it for atmospheric rendering where computational cost of the light integral equation needs reduction [S1, unofficial]. See [Image-Based Light Shaft (Bruneton)](image-based-light-shaft-bruneton.md).

### Geometrically-Based Light Shaft (Wyman)
A method that restores intensity points in space as a texture put in an array, using shadow sampling to calculate intensity for interactive rate images [S1, unofficial]. It sets itself apart from Dobashi's method by using a geometric approach with intensity points in an array rather than parallel slices, and is optimized for interactive rates but sacrifices physical accuracy in multiple scattering [S1, unofficial]. Choose it for scenes with bounding box volumetric objects like mist where interactive rates are prioritized over multiple scattering accuracy [S1, unofficial]. See [Geometrically-Based Light Shaft (Wyman)](geometrically-based-light-shaft-wyman.md).

## Operating characteristics
*   **Time Complexity:** Proportional to the number of virtual planes (slices) [S1, unofficial]. Adding sub-planes increases computation time, making it time-consuming [S1, unofficial].
*   **Memory Complexity:** Depends on the number of slices and the resolution of the shadow map and color buffer [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Performance degrades linearly with the number of slices [S1, unofficial].
*   **Strengths:** Uses hardware-accelerated shadow mapping; physically based on light transport equation [S1, unofficial].
*   **Limitations:** Multiple passes lead to sampling errors and aliasing; time-consuming if sub-planes are added [S1, unofficial].
*   **When to use:** When physically accurate light shafts are needed and hardware shadow mapping is available [S1, unofficial].
*   **When not to use:** When performance is critical and sampling errors can be tolerated or mitigated by other means [S1, unofficial].
## Background
Dobashi proposed the method to display light shafts with a shadow map using texture-mapping hardware [S1, unofficial]. The method includes rendering light shafts by placing parallel slices in front of the screen to compute light scattering induced by atmospheric particles [S1, unofficial]. The principle fundamental of participating media to interact with light is based on rendering the light transport equation for generating effects of atmospheric phenomena such as light shaft [S1, unofficial]. Therefore, when light travels from the light source through space in variety directions hits particles of atmosphere, based on physical properties of particles yield effects such as scattering and absorption of light [S1, unofficial]. The integration of the in-scattering along the view ray and light attenuation that reaches to viewpoint will appear light volume according to the density of particles in atmosphere [S1, unofficial]. Moreover, the presence of objects inside the light volume leads to generate shadow with light shaft [S1, unofficial]. This method has been exploited graphics hardware rendering light shaft and shadow map [S1, unofficial]. However, this method tried avoiding aliasing problem, but it needs multiple passes for number virtual planes that must proportional to the number of passes which lead to error sampling [S1, unofficial]. Dobashi later modified the method by adding sub-planes to overcome the sampling error, but this method requires more computation which time-consuming [S1, unofficial]. Mitchell presented a method which based on work by Dobashi for simulating light shafts [S1, unofficial]. This method renders a traditional shadow map from opaque objects merely and then fills the scene with hundreds of translucent fog planes that receive the shadowing [S1, unofficial]. This provides convincing light shafts, which can have color if the light has a projective texture or fog planes have colored texture [S1, unofficial]. But this method, translucent objects cannot cast shadows [S1, unofficial]. Then Morgan proposed a method based on develop technique presented by stochastic transparency, for shadow cast between any aggregation of colored transmissive, opaque, and partial coverage surfaces which it consistent with hardware shadow mapping techniques [S1, unofficial]. This method used number infinity of surfaces that apply on GPUs and consoles [S1, unofficial]. However it use depth buffer to store a depth of opaque surfaces and use to blending RGB channels to emulate a depth test for translucent surfaces [S1, unofficial]. Gautron presented technique to use color buffer to light received by visible objects to calculate light frustum form shadow map and average extinction of participating media [S1, unofficial]. The intersection of an eye ray is calculated in order to determine length of the light path through frustum [S1, unofficial]. Bruneton proposed method to render sunlight and illumination effects induced of attenuated light until reach to viewpoint and at different altitude from level ground for atmosphere [S1, unofficial]. However, it based on compute the lit segments from view ray and ignore the dark parts through shadow test that reduce cost of integral equation of light [S1, unofficial].
## Sources
[S1] A Review On Light Shafts Rendering For Indoor Scenes, https://doi.org/10.5281/zenodo.1125510, fetched 2026-10-26 (unofficial)
