# Customized Cone Tracing

Also called: Voxel Cone Tracing with modifications [S1, unofficial]

## Overview
Customized Cone Tracing is a variant of Voxel Cone Tracing that modifies the standard occlusion, specular, and diffuse cone behaviors to achieve more aesthetically pleasing real-time global illumination results [S1, unofficial]. It addresses specific artifacts of standard cone tracing, such as overly dark corners from wide occlusion cones, unrealistic specular highlights from self-intersection on curved surfaces, and dim indirect diffuse lighting [S1, unofficial]. It builds on [Voxel Cone Tracing](4558-voxel-cone-tracing.md) by altering the accumulation and termination logic of the cone traces rather than changing the underlying voxel data structure or sampling pattern [S1, unofficial].

## How it works
The method modifies the standard cone tracing algorithm through three distinct adjustments for occlusion, specular, and diffuse cones, followed by a final direct lighting computation [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Voxel data structure containing color and alpha (occlusion) values [S1, unofficial].
    *   Surface position, normal, and material properties (Phong shininess $\alpha$) [S1, unofficial].
    *   Light source direction $\vec{l}$ [S1, unofficial].
    *   Parameters: `max_dist` (maximum cone distance), `shadow_str` (occlusion strength), `p` (angular grace value), `q` (shininess_falloff) [S1, unofficial].
*   **Outputs:**
    *   Final pixel color combining direct lighting and indirect contributions [S1, unofficial].

### Data Structures
The voxel data is assumed to be accessible via a standard voxel cone tracing lookup [G]. The specific structure of the voxel sample is defined by the source as having an alpha channel `voxel.a` representing occlusion [S1, unofficial].

### Steps

#### 1. Occlusion Cone Tracing
Standard occlusion cones often produce overly dark corners because their wide aperture collides with neighboring geometry immediately [S1, unofficial]. To mitigate short-distance occlusion intensity, the sampled values are decreased proportional to the square root of the distance traveled, smoothed via Hermite interpolation [S1, unofficial].

For each step in the cone trace:
1.  Sample the voxel at the current position to get `voxel.a` (occlusion) [S1, unofficial].
2.  Calculate the normalized occlusion contribution `occ_r`:
    $$ occ_r = voxel.a \cdot \text{smoothstep}(0.0, \text{max\_dist}, \sqrt{\text{current\_dist}} \cdot \text{shadow\_str}) $$
    Where:
    *   `current_dist` is the distance traveled along the cone [S1, unofficial].
    *   `shadow_str` is a tunable occlusion strength parameter [S1, unofficial].
    *   `smoothstep` performs Hermite interpolation between 0.0 and `max_dist` [S1, unofficial].
3.  Update the accumulated occlusion `occ`:
    $$ occ = occ + (1 - occ) \cdot occ_r $$

#### 2. Specular Cone Tracing
Tracing a specular cone from a highly curved surface can cause it to collide with the opposite side of the same surface, leading to unrealistic grey highlights [S1, unofficial]. Instead of simply multiplying by occlusion (which removes highlights in dark areas) or ignoring it, a specialized BRDF dependent on the angle between the cone travel direction and the light source is used [S1, unofficial].

1.  Calculate the angle $\gamma$ between the cone travel direction $\vec{\omega}$ and the light source direction $\vec{l}$:
    $$ \gamma = \arccos(\vec{\omega} \cdot \vec{l}) $$
2.  Apply an angular grace value $p$ to allow leeway for specular reflection:
    $$ \gamma_n = \max(0, \gamma - p) $$
3.  Compute the specular BRDF factor $f_{spec}$:
    $$ f_{spec}(\vec{\omega}, \vec{\omega}_i, x) = \left(1 - \frac{\gamma_n}{\pi}\right)^q = \left(1 - \frac{\max(0, \arccos(\vec{\omega} \cdot \vec{l}) - p)}{\pi}\right)^q $$
    Where:
    *   $q$ is `shininess_falloff` [S1, unofficial].
    *   The BRDF does not depend on the viewing direction $\vec{\omega}_i$ because the cone travels in the direction of specular reflection [S1, unofficial].

#### 3. Diffuse Cone Tracing
Standard diffuse cones often result in very dim indirect light [S1, unofficial]. A crude optimization is applied to improve aesthetics [S1, unofficial]:
1.  During the cone trace, if the sampled volume occlusion value exceeds $1/100$ (0.01), immediately stop the trace [S1, unofficial].
2.  Return the color sampled at that point [S1, unofficial].

#### 4. Final Computation
The final color is computed by calculating Phong-based direct lighting and multiplying it by the occlusion yielded by tracing a shadow-cone towards the light source [S1, unofficial].

### Parameters and Typical Values
*   **$p$ (angular grace value):** Defined as a factor of Phong shininess $\alpha$:
    $$ p = \text{const.} \cdot \alpha $$
    The constant is $0.008 \cdot \pi$. This provides sensible results for shininess $\alpha$ in the range 0–256 [S1, unofficial].
*   **$q$ (shininess_falloff):** Included in `VoxSettings`. Sensible results arise for $p$ values between 0 and 20 [S1, unofficial].
*   **Occlusion Threshold:** $1/100$ for diffuse cone termination [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def smoothstep(edge0, edge1, x):
    """Standard Hermite interpolation [G]."""
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)

def customized_cone_trace(voxel_data, surface_pos, normal, light_dir, material, settings):
    """
    Performs customized cone tracing for indirect illumination.
    """
    # --- 1. Occlusion Cone Tracing ---
    occ = 0.0
    current_dist = 0.0
    step_size = settings.voxel_size
    ao_cone_dir = normal  # Standard AO cone direction [G]
    
    while current_dist < settings.max_dist:
        voxel_sample = voxel_data.sample(surface_pos + current_dist * ao_cone_dir)
        voxel_a = voxel_sample.a
        
        smoothed_factor = smoothstep(0.0, settings.max_dist, math.sqrt(current_dist) * settings.shadow_str)
        occ_r = voxel_a * smoothed_factor
        occ = occ + (1.0 - occ) * occ_r
        current_dist += step_size
        
    final_occlusion = occ

    # --- 2. Specular Cone Tracing ---
    reflection_dir = reflect(-light_dir, normal)
    specular_color = vec3(0.0)
    current_dist = 0.0
    
    while current_dist < settings.max_dist:
        voxel_sample = voxel_data.sample(surface_pos + current_dist * reflection_dir)
        voxel_color = voxel_sample.color
        
        gamma = math.acos(dot(reflection_dir, light_dir))
        p = 0.008 * math.pi * material.shininess_alpha
        gamma_n = max(0.0, gamma - p)
        
        q = settings.shininess_falloff
        spec_factor = pow(1.0 - gamma_n / math.pi, q)
        
        specular_color += voxel_color * spec_factor
        current_dist += step_size

    # --- 3. Diffuse Cone Tracing ---
    diffuse_color = vec3(0.0)
    # Five fixed directions: one aligned with normal, four distributed at perpendicular angles [G]
    diffuse_dirs = [normal, 
                    normalize(vec3(1, 0, 0)), 
                    normalize(vec3(0, 1, 0)), 
                    normalize(vec3(0, 0, 1)), 
                    normalize(vec3(1, 1, 1))]
    for cone_dir in diffuse_dirs:
        current_dist = 0.0
        while current_dist < settings.max_dist:
            voxel_sample = voxel_data.sample(surface_pos + current_dist * cone_dir)
            voxel_a = voxel_sample.a
            
            # Customized termination: stop if occlusion > 1/100
            if voxel_a > 0.01:
                diffuse_color += voxel_sample.color
                break
            
            diffuse_color += voxel_sample.color
            current_dist += step_size

    # --- 4. Final Computation ---
    direct_light = compute_phong_direct_lighting(surface_pos, normal, light_dir, material)
    final_color = direct_light * final_occlusion + diffuse_color + specular_color
    
    return final_color, final_occlusion
```

## Subtopics

### [Multi-Cone Shading](5176-multi-cone-shading.md)
Multi-Cone Shading samples voxel cone tracing in 5 different directions to approximate diffuse lighting from multiple angles, averaging the results. It builds on [Customized Cone Tracing](3447-customized-cone-tracing.md) by altering diffuse cone behaviors to improve indirect lighting quality. It distinguishes itself from its sibling [Two-Bounce Indirect Illumination](4558-two-bounce-indirect-illumination.md) by focusing on the angular distribution of the initial diffuse bounce rather than simulating secondary bounces, and from [Diffuse Cone Distribution](5677-diffuse-cone-distribution.md) by using a fixed, discrete set of five directions rather than a continuous distribution model [G].

### [Diffuse Cone Distribution](5677-diffuse-cone-distribution.md)
Diffuse Cone Distribution is a sampling pattern used in Voxel Cone Tracing to approximate indirect diffuse lighting for surface-based global illumination. It uses a fixed set of five cones: one aligned with the surface normal and four distributed at perpendicular angles, all sharing a $30^\circ$ aperture. It is distinguished from its siblings by its rigid geometric symmetry, contrasting with the random rotations of [Random Cone Rotation](5911-random-cone-rotation.md) and the multi-bounce logic of [Two-Bounce Indirect Illumination](4558-two-bounce-indirect-illumination.md).

### [Specular Cone Tracing](5678-specular-cone-tracing.md)
Specular Cone Tracing calculates indirect specular light using cone tracing. The cone diameter is dynamically scaled by the surface roughness parameter from Physically Based Rendering (PBR) materials. It differs from standard cone tracing by explicitly linking cone width to microfacet roughness, ensuring smooth surfaces use narrow cones for sharp reflections and rough surfaces use wide cones to emulate light spreading.

### [Ambient Occlusion via Cone Tracing](6042-ambient-occlusion-via-cone-tracing.md)
Ambient Occlusion (AO) dampens indirect lighting to provide soft shadows in concave spaces, creases, and corners where indirect light has difficulty reaching. This method approximates the AO integral by reusing the cones already traced for diffuse reflection, calculating an occlusion term $\delta$ that accumulates visibility losses along the cone path.

### [CVCT Cascade Light Sampling & Blending](13876-cvct-cascade-light-sampling-blending.md)
CVCT Cascade Light Sampling & Blending samples a 3D texture containing volume and light data across multiple resolution cascades, interpolating between adjacent cascades based on distance to maintain consistent sampling density. It solves the problem of fixed-resolution textures wasting memory or producing aliasing artifacts in real-time voxel cone tracing by providing smooth lighting transitions across varying distances from the light source. It sets itself apart from its siblings by explicitly interpolating between adjacent cascade levels based on distance, whereas [Two-Bounce Indirect Illumination](4558-two-bounce-indirect-illumination.md) focuses on bounce count and [Multi-Cone Shading](5176-multi-cone-shading.md) focuses on cone geometry aggregation.

### [Indirect Diffuse Light and Ambient Occlusion Calculation](22793-indirect-diffuse-light-and-ambient-occlusion-calculation.md)
This method calculates indirect diffuse lighting and ambient occlusion by tracing multiple cones from a surface point to cover the hemisphere above it. It approximates the geometry term of the rendering equation by sampling light stored in voxels and scaling the accumulated radiance. Unlike random Monte Carlo sampling, it uses a predetermined, fixed, and symmetrically spaced set of cones that almost entirely cover the hemisphere $\Omega$.

### Separate Diffuse/Reflection Bias
A parameter separation technique where the single cone tracing bias value is split into two independent parameters: `bias` for diffuse cones and `reflection_bias` for the single specular/reflection cone [S2, unofficial]. This allows independent tuning because reflections benefit from a smaller bias for sharp contact reflections, while diffuse GI benefits from a larger bias to reduce self-occlusion noise [S2, unofficial]. The `VoxelGIData` uniform struct byte layout is duplicated in 4 places (`gi.h`, `gi.glsl`, `scene_forward_clustered_inc.glsl`, `volumetric_fog_process.glsl`); all 4 must be updated in lockstep to keep the std140 layout identical, as a mismatch would silently corrupt every existing field [S2, unofficial]. Implemented in the RD (Forward+/Mobile) backend [S2, unofficial].

### Single-Pass Wall Cone Tracing
Reduces wall cone tracing from 11 to 6 cones per pixel by reusing the transmittance from the ambient occlusion (AO) cone as the initial transmittance for the light cones [S3, unofficial]. It traces 5 short occlusion cones (first metres of the light cones), uses `splitConeTrace` to return the transmittance reached at `aoDistance`, and uses this transmittance as the starting value for the 5 light cones [S3, unofficial].

### GigaVoxels Depth of Field
A Depth of Field simulation that modifies the rendering cone aperture to create a double cone [S4, unofficial]. Resolution levels selected depend on the size of the circle of confusion [S4, unofficial]. Unlike triangle-based scenes where DoF is expensive, in GigaVoxels, more blur results in faster rendering and less memory usage [S4, unofficial].

### Two-Bounce Indirect Illumination with VCT
A technique for two-bounce indirect illumination using deferred shading for surface points, performing gathering with several VCT passes for diffuse and specular components [S5, unofficial]. It uses Phong shading with five large cones for the diffuse component and a tight cone in the reflected direction with respect to the viewpoint to capture the specular component [S5, unofficial]. The aperture of the specular cone is determined by the specular exponent of the material, enabling glossy reflections [S5, unofficial]. For better pre-integration of voxel values, an anisotropic voxel representation is used when building or updating the octree [S5, unofficial].

### Weighted Visibility Ambient Occlusion
An ambient occlusion technique that weights occlusion by a distance-decay function and approximates the AO term by summing weighted visibility integrals over partitioned hemisphere cones [S5, unofficial]. The weight function is $f(r) = \frac{1}{1+\lambda r}$ (or $1/(1+\frac{1}{\rho}r)$) [S5, unofficial]. The weighted visibility integral $V$ is obtained by accumulating occlusion information accounting only for the weight $f(r)$ [S5, unofficial]. The update rule is $a_f(p+r\boldsymbol{u}) := f(r)a(p+r\boldsymbol{u}_v)$, where $\boldsymbol{u}$ is the vector, $a$ is occlusion, and $f(r)$ is the weight function [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of cones traced (typically 5-6 for diffuse, 1 for specular, 1 for AO) and the number of steps per cone [S1, unofficial]. The customized diffuse termination can reduce average steps if occlusion is high [S1, unofficial].
*   **Memory Complexity:** Same as standard Voxel Cone Tracing, dependent on the voxel octree size [S1, unofficial]. The separate bias parameters add negligible memory overhead (2 floats per probe/cascade) [S2, unofficial].
*   **Strengths:** Improved aesthetic quality over standard VCT; reduces dark corners (occlusion), removes unrealistic specular highlights (specular), and prevents dim indirect light (diffuse) [S1, unofficial].
*   **Limitations:** The diffuse termination threshold ($1/100$) is a heuristic that may clip valid light paths in some scenes [S1, unofficial]. The specular BRDF is view-independent, which may not match all physical expectations [S1, unofficial].
*   **When to use:** When standard VCT produces artifacts like overly dark corners or grey specular highlights on curved surfaces [S1, unofficial].
*   **When not to use:** When strict physical accuracy is required over aesthetic tuning, or when the specific heuristic parameters ($p$, $q$, threshold) are difficult to tune for a specific art style [S1, unofficial].

## Background
Customized Cone Tracing was developed as part of a thesis on real-time global illumination using OpenGL and Voxel Cone Tracing [S1, unofficial]. It emerged from a long process of experimentation to achieve aesthetically pleasing results by modifying the standard cone tracing algorithms established in prior work (specifically referencing section 4.3.2 of the source) [S1, unofficial]. The method addresses specific visual artifacts identified in standard implementations, such as the intensity of ambient occlusion in corners and the realism of specular highlights on curved geometry [S1, unofficial].

## Sources
[S1] Real-Time Global Illumination Using OpenGL And Voxel Cone Tracing, https://doi.org/10.48550/arxiv.2104.00618, fetched 2026-10-26 (unofficial)
[S2] Add anisotropic voxel mipmaps and separate diffuse/reflection bias to VoxelGI, https://github.com/NeoCry/godot_landscape/pull/12, fetched 2026-10-26 (unofficial)
[S3] voxel-gi-particles: ray-traced lightbox about twice as fast, same image, https://github.com/Siroko/kansei/pull/114, fetched 2026-10-26 (unofficial)
[S4] GigaVoxels, librairie et kit de développement sur GPU pour l'exploration temps-réel et visuellement réaliste d'immenses scènes détaillées à base de SVO, https://hal.science/hal-00766682v1, fetched 2026-10-26 (unofficial)
[S5] Implementations tasklist, https://github.com/wzchua/graphic/issues/1, fetched 2026-10-26 (unofficial)
