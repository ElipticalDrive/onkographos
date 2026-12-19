# Fresnel Reflection/Refraction

Also called: Fresnel Reflection, Schlick Fresnel, Schlick's Approximation

## Overview
Calculates the Fresnel reflectance for unpolarized light at an interface between two media with different indices of refraction [S2, unofficial]. It determines the ratio of reflected to refracted light based on the angle of incidence, enabling physically accurate specular highlights and transparent material shading [S1, unofficial].

## How it works
**Inputs:**
*   `incom`: Incoming light direction or view direction (normalized 3D vector) [S2, unofficial].
*   `normal`: Surface normal at the intersection point (normalized 3D vector) [S2, unofficial].
*   `index_internal`: Refractive index of the internal medium (scalar) [S2, unofficial].
*   `index_external`: Refractive index of the external medium (scalar) [S2, unofficial].

**Outputs:**
*   `reflectance`: Scalar value between 0.0 and 1.0 representing the fraction of light reflected [S2, unofficial].

**Data Structures:**
The calculation operates on 3D vectors and scalars [G].

**Steps:**
1.  Calculate the ratio of indices of refraction: $\eta = \text{index\_internal} / \text{index\_external}$ [S2, unofficial].
2.  Calculate the cosine of the angle of incidence: $\cos\theta_1 = \text{dot}(\text{incom}, \text{normal})$ [S2, unofficial].
3.  Calculate the squared cosine of the angle of refraction: $\cos^2\theta_2 = 1.0 - (\eta \cdot \eta) \cdot (1.0 - \cos\theta_1 \cdot \cos\theta_1)$ [S2, unofficial].
4.  Check for Total Internal Reflection (TIR): If $\cos^2\theta_2 < 0.0$, return 1.0 [S2, unofficial].
5.  Calculate $\cos\theta_2 = \sqrt{\cos^2\theta_2}$ [S2, unofficial].
6.  Calculate the Fresnel s-polarized reflectance term:
    $$ \text{fresnel\_rs} = \frac{\text{index\_internal} \cdot \cos\theta_1 - \text{index\_external} \cdot \cos\theta_2}{\text{index\_internal} \cdot \cos\theta_1 + \text{index\_external} \cdot \cos\theta_2} $$
7.  Calculate the Fresnel p-polarized reflectance term:
    $$ \text{fresnel\_rp} = \frac{\text{index\_internal} \cdot \cos\theta_2 - \text{index\_external} \cdot \cos\theta_1}{\text{index\_internal} \cdot \cos\theta_2 + \text{index\_external} \cdot \cos\theta_1} $$
8.  Return the average reflectance for unpolarized light:
    $$ \text{reflectance} = (\text{fresnel\_rs}^2 + \text{fresnel\_rp}^2) \cdot 0.5 $$

**Alternative (Schlick Approximation):**
For faster computation, the reflectance can be approximated as $R(\theta) = R_0 + (1 - R_0)(1 - \cos \theta)^5$, where $R_0 = \left(\frac{1 - n}{1 + n}\right)^2$ and $n$ is the refractive index [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fresnel_reflection(incom, normal, index_internal, index_external):
    # Step 1: Ratio of indices
    eta = index_internal / index_external
    
    # Step 2: Cosine of incidence angle
    cos_theta1 = dot(incom, normal)
    
    # Step 3: Squared cosine of refraction angle
    cos_theta2_sq = 1.0 - (eta * eta) * (1.0 - cos_theta1 * cos_theta1)
    
    # Step 4: Total Internal Reflection check
    if cos_theta2_sq < 0.0:
        return 1.0
    
    # Step 5: Square root
    cos_theta2 = sqrt(cos_theta2_sq)
    
    # Step 6: s-polarized reflectance
    numerator_s = index_internal * cos_theta1 - index_external * cos_theta2
    denominator_s = index_internal * cos_theta1 + index_external * cos_theta2
    fresnel_rs = numerator_s / denominator_s
    
    # Step 7: p-polarized reflectance
    numerator_p = index_internal * cos_theta2 - index_external * cos_theta1
    denominator_p = index_internal * cos_theta2 + index_external * cos_theta1
    fresnel_rp = numerator_p / denominator_p
    
    # Step 8: Average reflectance for unpolarized light
    reflectance = (fresnel_rs * fresnel_rs + fresnel_rp * fresnel_rp) * 0.5
    
    return reflectance
```

**Usage in Shading:**
In a fragment shader, the Fresnel factor $k_R$ is calculated using the view direction (`eye`) and surface normal [S2, unofficial]. The transmission factor is $k_T = 1.0 - k_R$ [S2, unofficial]. The final color combines reflected and refracted components: $\text{color} = k_R \cdot \text{reflectColor} + k_T \cdot \text{refractColor}$ [S2, unofficial]. The reflected ray direction is `normalize(reflect(eye, normal))` and the refracted ray direction is `normalize(refract(eye, normal, 1.0 / uniforms.IOR))` [S2, unofficial].

## Subtopics

### [Fresnel Glass Material](21285-fresnel-glass-material.md)
The Fresnel Glass Material is a shading model for transparent dielectric objects that simulates light bending (refraction) and partial reflection at boundaries like glass or water. It dynamically adjusts the ratio of refracted to reflected light based on the angle of incidence using the Fresnel equations. Unlike basic glass models that ignore angular dependence, this method produces characteristic darkening of glass sides at low-incidence viewing angles and more accurate caustics beneath the base.

### [Window Refraction and Fresnel Transmission](21372-window-refraction-and-fresnel-transmission.md)
This method models light transmission through a planar window (a medium with a refractive index between two parallel surfaces) in a ray-marching context. It calculates the refracted ray direction using Snell's law and applies Fresnel coefficients to determine the transmission loss, updating the ray's luminosity accordingly. It is distinct from simple transmission models by explicitly accounting for the angular dependence of reflectance at the interface boundaries.

### Complex-Indexed Fresnel Tint
An OpenPBR-style edge coloring technique for metals using complex-indexed Fresnel calculations, allowing for non-white edge highlights [S3, unofficial]. It uses an `edgeTint` parameter to control the color of the edge tint; a white value reproduces the Schlick approximation exactly [S3, unofficial]. It is critical to use complex-indexed Fresnel calculations rather than standard real-index Fresnel to correctly model metallic edge colors [S3, unofficial].

### Glass Block Transmission
Traces a ray through a homogeneous glass block, handling entry refraction, Beer-Lambert absorption, exit refraction, and total internal reflection (TIR) [S4, unofficial].
1.  Determine oriented normal: `orientedN = (dot(rayDir, entryNormal) < 0.0) ? entryNormal : -entryNormal` [S4, unofficial].
2.  Refract ray: `dir = refract(rayDir, orientedN, 1.0 / material.ior)` [S4, unofficial].
3.  Loop `i` from 0 to `u_max_trans_depth`: call `march_medium` to find exit [S4, unofficial].
4.  Apply absorption: `throughput *= exp(-(1.0 - material.albedo) * u_glass_density * exitDistance)` [S4, unofficial].
5.  If exiting to a different solid (`!exitToEmpty`), set `landed = true`, `landCell`, `landNormal`, and return true [S4, unofficial].
6.  Refract out: `outDir = refract(dir, -exitNormal, material.ior)` [S4, unofficial].
7.  If refraction succeeds, update `rayOrigin`, `rayDir`, and return true [S4, unofficial].
8.  If loop exhausts depth, return false [S4, unofficial].
Parameters include `u_glass_density`, a constant used in Beer-Lambert absorption exponent [S4, unofficial].

### Reflection Shading Pass
A rendering pass that re-uses the primary ray tracing algorithm (Steps 1, 2, 3) to shade reflective materials by tracing secondary rays from primary hit positions [S5, unofficial].
1.  Step 1: Read primary hit information (position, normal, etc.) previously computed in the same frame to initialize reflection rays, instead of using view information [S5, unofficial].
2.  Step 2: Perform ray traversal and intersection against the acceleration structure for the reflection rays [S5, unofficial].
3.  Step 3: Perform shading computations for the reflection rays [S5, unofficial].
4.  Modulate the final color values of the reflection pass with the original primary color values using an OpenGL blend operation [S5, unofficial].
5.  Optionally repeat the process iteratively for additional levels of reflections, though the implementation limits this to a single level for testing [S5, unofficial].
Parameters include Reflection Levels, with a typical value of 1 (limited for testing) [S5, unofficial]. A pitfall is performance degradation: each additional reflection ray performs the entire shading computation again and spawns additional shadow rays, doubling the number of rays and shading procedures per frame [S5, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The core Fresnel calculation is $O(1)$, involving a constant number of arithmetic operations [S2, unofficial]. When used in reflection passes, complexity depends on the number of recursive bounces [S5, unofficial]. For a single reflection pass, the cost is roughly double that of a single shading pass due to additional ray traversal and shading computations [S5, unofficial].

**Measured Performance:**
Performance with one level of reflection is interactive for scenes with less than 100K triangles [S5, unofficial]. Using optimized traversal and intersection routines for shadow rays significantly reduces the overall impact on rendering speed [S5, unofficial].

**Scaling:**
Performance degrades linearly with the number of reflection levels, as each level doubles the number of rays traced and shading procedures performed [S5, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Physically accurate representation of light behavior at interfaces; produces realistic specular highlights and transparent material effects; handles total internal reflection correctly [S2, unofficial].
*   **Limitations:** Computationally expensive for multiple reflection levels; requires accurate normal and index of refraction data; complex-indexed Fresnel calculations for metals add further complexity [S3, unofficial].

**When to Use:**
Use for rendering transparent materials (glass, water) and reflective surfaces (metals, polished dielectrics) where angular dependence of reflectance is visually significant [S1, unofficial].

**When Not to Use:**
Not given in the sources.

## Background
The method originates from the fundamental principles of optics, specifically the Fresnel equations, which describe the reflection and transmission of light at interfaces between different media [G]. In computer graphics, these equations are implemented directly to achieve realistic shading. The specific implementation details provided in the sources are derived from modern real-time rendering techniques, including WebGPU-based voxel cone tracing [S2, unofficial], advanced material models in photon engines [S3, unofficial], voxel glass block transmission [S4, unofficial], and GPU-accelerated ray tracing for dynamic scenes [S5, unofficial].

## Sources
[S1] Holodome/voxel-water, https://github.com/Holodome/voxel-water, fetched 2026-10-24 (unofficial)
[S2] HectorArellanoDev/WebGPUVoxelConeTracing, https://github.com/HectorArellanoDev/WebGPUVoxelConeTracing, fetched 2026-10-26 (unofficial)
[S3] Add volumetric rendering, advanced materials, and imager effects, https://github.com/MihrimatriX/photon-engine/pull/3, fetched 2026-10-28 (unofficial)
[S4] HollaFoil/Voxmat, https://github.com/HollaFoil/Voxmat, fetched 2026-10-28 (unofficial)
[S5] GPU-Accelerated Uniform Grid Construction for Ray ..., https://bib-di.inf.puc-rio.br/ftp/pub/docs/techreports/09_14_ivson.pdf, fetched 2026-10-25 (unofficial)
