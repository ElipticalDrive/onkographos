# Whitted-Style Shading with Diffuse/Glossy Materials

Also called: Diffuse Reflection, Lambertian Shading with Shadow Rays, Lambertian reflection, Volume Shading with Shadow Rays, Whitted-Style Shading

## Overview
Whitted-Style Shading with Diffuse/Glossy Materials evaluates local illumination at a surface point by combining ambient lighting with direct illumination from light sources, using shadow rays to determine visibility [S2, unofficial]. It models surfaces where apparent brightness is independent of observer and light source positions (Lambertian) or rough specular highlights (Glossy) [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method takes a ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [S2, unofficial]. It requires scene geometry (objects with materials) and light sources [S2, unofficial][S3, unofficial]. Material properties include a diffuse coefficient (albedo $\rho$), a shininess exponent $\alpha$ for glossy components, and an ambient constant [S1, unofficial][S2, unofficial][S3, unofficial]. The output is the final color (diffuse reflectance or emissive radiance) at the intersection point [S2, unofficial].

**Data Structures:**
- **Ray:** Defined by origin $\mathbf{o}$, direction $\mathbf{d}$, minimum distance `minT`, maximum distance `maxT`, and recursion `depth` [S2, unofficial].
- **Intersection:** Contains hit position $\mathbf{p}$, surface normal $\mathbf{n}$, and material reference [S2, unofficial].
- **Light Source:** Defined by position $\mathbf{p}_L$ and emission intensity `light_emission` [S3, unofficial].

**Steps:**
1. **Intersection Test:** Trace the primary ray against the scene to find the closest intersection point $\mathbf{p}$ and normal $\mathbf{n}$ [S2, unofficial][S3, unofficial]. If no intersection is found, return the background color (e.g., $\{0.2, 0.6, 1.0\}$) [S3, unofficial].
2. **Coordinate Transformation:** Transform the local surface normal to world space using the object-to-world transformation matrix $\mathbf{M}$: $\mathbf{n}_{world} = \text{normalize}(\mathbf{M} \mathbf{n}_{local})$. Transform the hit position to world space: $\mathbf{p}_{world} = \mathbf{M} \mathbf{p}_{local}$ [S3, unofficial].
3. **Ambient Contribution:** Calculate the ambient term by multiplying a constant color by the material's diffuse coefficient: $C_{ambient} = C_{ambient\_const} \cdot \text{diffuse\_coeff}$ [S2, unofficial]. Some implementations use a small constant like $0.003 \times \text{albedo}$ instead [S3, unofficial].
4. **Direct Illumination Loop:** For each light source in the scene:
   a. **Light Direction:** Compute the vector from the surface point to the light: $\mathbf{L} = \mathbf{p}_L - \mathbf{p}_{world}$. Compute the inverse squared distance: $\text{inv\_dd} = 1 / \|\mathbf{L}\|^2$. Normalize the light direction: $\mathbf{l} = \mathbf{L} / \|\mathbf{L}\|$ [S3, unofficial].
   b. **Shadow Ray:** Construct a shadow ray from $\mathbf{p}_{world}$ towards $\mathbf{l}$ [S3, unofficial]. Offset the origin slightly along the normal to prevent self-intersection: $\mathbf{o}_{shadow} = \mathbf{p}_{world} + \epsilon \mathbf{n}_{world}$ where $\epsilon = 10^{-4}$ [S3, unofficial]. Set the shadow ray's `maxT` to the distance to the light source $\|\mathbf{L}\|$ [S2, unofficial].
   c. **Visibility Test:** Trace the shadow ray [S3, unofficial]. If it hits an object before `maxT`, the point is in shadow ($C_{direct} = 0$) [S3, unofficial]. Otherwise, calculate the diffuse radiance using the Lambertian model [S1, unofficial].
   d. **Glossy Reflection (Optional):** If the material has a glossy component, compute the reflection direction $\mathbf{R}$ and calculate the specular highlight contribution [S1, unofficial].
5. **Composite:** Sum the ambient, direct diffuse, and specular components to produce the final color [S3, unofficial].

**Formulas:**
- Lambertian Diffuse Radiance: $C_{direct} = \frac{\rho}{\pi} \cdot \text{light\_emission} \cdot \text{inv\_dd} \cdot \max(\mathbf{n}_{world} \cdot \mathbf{l}, 0)$, where $\rho$ is the material reflectance fraction (albedo), $\text{light\_emission}$ is the light intensity multiplier, $\text{inv\_dd}$ is the inverse squared distance, and $\mathbf{n}_{world} \cdot \mathbf{l}$ is the cosine of the incident angle [S1, unofficial][S3, unofficial].
- Glossy Specular Contribution: $C_{specular} = \text{light\_emission} \cdot \text{inv\_dd} \cdot \max(\mathbf{R} \cdot \mathbf{v}, 0)^\alpha$, where $\mathbf{R}$ is the perfect mirror reflection vector, $\mathbf{v}$ is the normalized view direction (from surface to camera), and $\alpha$ is the shininess exponent controlling the highlight narrowness [S1, unofficial].

**Parameters:**
- `ambient_constant`: Typical value $(0.25, 0.25, 0.25)$ [S2, unofficial]. Some implementations use $0.003 \times \text{albedo}$ [S3, unofficial].
- `light_position`: Typical value $(-3.0, 2.0, 5.0)$ [S3, unofficial].
- `light_emission`: Typical value $20.0$ [S3, unofficial].
- `albedo`: Surface reflectance color, typical value $(1.0, 1.0, 1.0)$ [S3, unofficial].
- `shininess` ($\alpha$): Controls glossiness sharpness; higher values yield narrower, sharper highlights [S1, unofficial].

**Edge Cases and Pitfalls:**
- Self-intersection artifacts (shadow acne) are prevented by offsetting the shadow ray origin by $\epsilon = 10^{-4}$ along the surface normal [S3, unofficial].
- The inverse squared distance term $\text{inv\_dd}$ must be computed before normalizing the light direction to avoid division by zero or incorrect falloff [S3, unofficial].
- For rough surfaces, stochastic shading variants require significantly more samples (e.g., $N > 1000$) to reduce variance and noise [S8, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def normalize(v):
    length = math.sqrt(dot(v, v))
    return (v[0]/length, v[1]/length, v[2]/length)

def reflect(incident, normal):
    # incident is direction from surface to light/camera
    # normal is surface normal
    return (incident[0] - 2 * dot(incident, normal) * normal[0],
            incident[1] - 2 * dot(incident, normal) * normal[1],
            incident[2] - 2 * dot(incident, normal) * normal[2])

class Ray:
    def __init__(self, origin, direction, max_t):
        self.origin = origin
        self.direction = direction
        self.max_t = max_t

def whitted_shading(ray_o, ray_d, scene):
    # 1. Find intersection
    hit = scene.get_closest_intersection(ray_o, ray_d)
    
    # 2. Handle miss
    if not hit.valid:
        return scene.background_color
    
    # 3. Transform to world space
    p_world = scene.object_to_world * hit.p
    n_world = normalize(scene.object_to_world_mat3 * hit.ng)
    v_world = normalize((-ray_d[0], -ray_d[1], -ray_d[2])) # View direction
    
    # 4. Ambient term
    ambient = scene.ambient_constant * hit.material.diffuse_coeff
    
    # 5. Direct lighting
    direct_light = (0.0, 0.0, 0.0)
    specular_light = (0.0, 0.0, 0.0)
    
    for light in scene.lights:
        # Light direction and distance
        L_vec = (light.position[0] - p_world[0], light.position[1] - p_world[1], light.position[2] - p_world[2])
        dist_sq = dot(L_vec, L_vec)
        inv_dist_sq = 1.0 / dist_sq
        l_dir = normalize(L_vec)
        
        # Shadow ray
        offset = (1e-4 * n_world[0], 1e-4 * n_world[1], 1e-4 * n_world[2])
        shadow_origin = (p_world[0] + offset[0], p_world[1] + offset[1], p_world[2] + offset[2])
        shadow_ray = Ray(shadow_origin, l_dir, math.sqrt(dist_sq))
        
        if not scene.trace_any(shadow_ray):
            # Diffuse component (Lambertian)
            cos_theta = max(dot(n_world, l_dir), 0.0)
            direct_light = (
                direct_light[0] + (hit.material.albedo[0] / math.pi) * light.emission * inv_dist_sq * cos_theta,
                direct_light[1] + (hit.material.albedo[1] / math.pi) * light.emission * inv_dist_sq * cos_theta,
                direct_light[2] + (hit.material.albedo[2] / math.pi) * light.emission * inv_dist_sq * cos_theta
            )
            
            # Glossy component (if applicable)
            if hit.material.has_glossy:
                R = reflect((-v_world[0], -v_world[1], -v_world[2]), n_world)
                cos_spec = max(dot(R, v_world), 0.0)
                specular_light = (
                    specular_light[0] + light.emission * inv_dist_sq * pow(cos_spec, hit.material.shininess),
                    specular_light[1] + light.emission * inv_dist_sq * pow(cos_spec, hit.material.shininess),
                    specular_light[2] + light.emission * inv_dist_sq * pow(cos_spec, hit.material.shininess)
                )
                
    return (ambient[0] + direct_light[0] + specular_light[0],
            ambient[1] + direct_light[1] + specular_light[1],
            ambient[2] + direct_light[2] + specular_light[2])
```

## Subtopics

### [Color Ramp Modulation](14791-color-ramp-modulation.md)
Modulates diffuse and specular colors using a color ramp texture based on light intensity values. It builds on [Whitted-Style Shading with Diffuse/Glossy Materials](4896-whitted-style-shading-with-diffuse-glossy-materials.md) [G].

### [Inter-reflection Modeling](15367-inter-reflection-modeling.md)
Approximates indirect illumination in inverse rendering by tracing a single ray from a surface point in its reflective direction to a secondary intersection point, computing the radiance at that point, and blending it into the primary point's output. Unlike methods such as IRON and WildLight that assume collocated camera and light sources, this approach accommodates variations in both incident and outgoing light directions, making it suitable for non-collocated capture setups.

### [Phong Shading with Reflections](21199-phong-shading-with-reflections.md)
Computes the color of a hit point by combining ambient lighting, diffuse lighting, specular highlights, and environment reflections. It extends basic Phong shading by blending the surface color with a reflection of the environment, allowing for glossy or mirror-like surfaces. It differs from [Color Ramp Modulation](14791-color-ramp-modulation.md) by using physically-based vector math for lighting rather than texture lookup modulation, and from [Inter-reflection Modeling](15367-inter-reflection-modeling.md) by only computing a single bounce of reflection rather than recursive global illumination.

### Direct Illumination with Shadow Rays
A simple shading model that returns either emissive radiance or diffuse reflectance based on the material properties of the intersected object [S2, unofficial]. It finds the closest intersection and, if the material is not emissive, returns its diffuse reflectance [S2, unofficial]. If no intersection is found, it returns the background color [S3, unofficial].

### Glossy Reflection
Models reflections on rough surfaces by distributing outgoing rays around the perfect mirror reflection direction, controlled by a shininess exponent [S1, unofficial]. It computes the dot product between the perfect reflection vector $\mathbf{R}$ and view direction $\mathbf{v}$, clamps it to $[0, \infty)$, and raises it to the power $\alpha$ (shininess) [S1, unofficial]. The formula is $L_r(\mathbf{v}) = L_{incident} \cdot \max(\mathbf{R} \cdot \mathbf{v}, 0)^\alpha$ [S1, unofficial].

### Ray Reflection Tracing
Traces reflected rays to simulate mirror-like reflections, limited to a maximum recursion depth [S4, unofficial]. It initializes a counter, marches along the reflected ray, and if an intersection is found, shades the hit point [S4, unofficial]. If no hit is found, it returns the background color [S3, unofficial]. The reflection direction is calculated as $\mathbf{rd} = -\text{normalize}(\text{reflect}(\mathbf{p}, \mathbf{n}))$ [S4, unofficial].

### Water Reflection
Water reflects the sky it is under, rather than a static authored color, making low sun angles optimal for lake visuals [S5, unofficial]. Swimming underwater limits sight distance to 34 meters and removes red light from the scene [S5, unofficial].

### Pre-computed Normal Shading
An alternative lighting mode using quantized, pre-computed normals stored in a second Mixture Graph, rather than computing normals on-the-fly from opacity gradients [S6].

### Phong Shading for Hybrid Surfaces
A technique for computing per-pixel normals for a hybrid surface consisting of an initial isosurface and a newly generated cut surface, using a Phong fragment shader to ensure illumination quality [S7, unofficial].

### Monte Carlo Shading
A shading technique for approximating the rendering equation via stochastic estimation, targeting mirror-like objects and higher frequency integrands at higher computational cost [S8, unofficial]. It importance samples the BRDF to obtain $N$ light directions and computes the BRDF value, representing incident lighting as a high-dynamic range image [S8, unofficial]. MC estimators can exhibit high variance and produce noisy pixel gradients at low sample counts [S8, unofficial]. For rougher surfaces, MC requires significantly more samples (e.g., $N > 1000$) [S8, unofficial]. MC is preferred for metallic surfaces ($\beta \to 0$) because reflected rays are concentrated, allowing efficient estimation with few samples [S8, unofficial].

### Lambertian Scattering
Simulates matte surfaces by scattering incident light in a random direction biased toward the surface normal, approximating Lambert's Cosine Law [S9, unofficial]. The base color is the albedo [S9, unofficial]. A pitfall is that if the random vector is exactly opposite to the normal, the sum equals zero, causing NaNs or infinite recursion; this is handled by resetting the direction to the normal [S9, unofficial].

### SH Glyph Shading and Shadowing
Computes base color by interpreting absolute entries of $\mathbf{p}/\|\mathbf{p}\|$ as sRGB triple [S10]. Uses a dielectric glTF BRDF with roughness 0.45 and constant ambient lighting [S10]. Self-shadowing is achieved by tracing secondary rays: hard shadows use a single deterministic ray, while soft shadows use Monte Carlo integration with 16 random shadow rays towards a spherical light, sampled proportional to the cosine term [S10].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Not given in the sources. [G]
- **Strengths:** Not given in the sources. [G]
- **Limitations:** Not given in the sources. [G]
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
The method is based on the rendering equation and Lambertian diffuse reflection models [S1, unofficial]. Variants for volumetric and hybrid surfaces appear in specific rendering frameworks [S2, unofficial][S3, unofficial][S7, unofficial].

## Sources
[S1] Real-Time Global Illumination Using OpenGL And Voxel Cone Tracing, https://doi.org/10.48550/arxiv.2104.00618, fetched 2026-10-26 (unofficial)
[S2] ainagutierrez01/Volumetric-Path-Tracing-, https://github.com/ainagutierrez01/Volumetric-Path-Tracing-, fetched 2026-10-26 (unofficial)
[S3] Mike-Leo-Smith/SolidVoxelization, https://github.com/Mike-Leo-Smith/SolidVoxelization, fetched 2026-10-27 (unofficial)
[S4] trimesh33/sdf, https://github.com/trimesh33/sdf, fetched 2026-10-27 (unofficial)
[S5] DanielWLiu07/voxel-engine, https://github.com/DanielWLiu07/voxel-engine, fetched 2026-10-26 (unofficial)
[S6] The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms, https://doi.org/10.1109/tvcg.2020.3030451, fetched 2026-10-26
[S7] MTCut: GPU-based Marching Tetra Cuts, https://doi.org/10.2312/localchapterevents/tpcg/tpcg07/037-044, fetched 2026-10-26 (unofficial)
[S8] DIB-R++: Learning to Predict Lighting and Material with a Hybrid Differentiable Renderer, https://doi.org/10.48550/arxiv.2111.00140, fetched 2026-10-26 (unofficial)
[S9] OWMarko/CPP_RayTracer_to_Medical_Application, https://github.com/OWMarko/CPP_RayTracer_to_Medical_Application, fetched 2026-10-26 (unofficial)
[S10] Ray Tracing Spherical Harmonics Glyphs, https://doi.org/10.2312/vmv.20231223, fetched 2026-11-02
