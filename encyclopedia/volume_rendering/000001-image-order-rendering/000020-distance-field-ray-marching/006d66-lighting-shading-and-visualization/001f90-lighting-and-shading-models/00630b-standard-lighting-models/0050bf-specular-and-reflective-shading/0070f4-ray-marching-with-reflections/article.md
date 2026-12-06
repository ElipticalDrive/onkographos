# Ray Marching with Reflections

Also called: GLSL reflect function for raymarching, Metal Material Scattering, Ray Marching with Recursive Reflections, Reflection and Refraction in Raymarching, Spherical Marching with Reflections, raytraced reflections, renderReflection

## Overview
Ray Marching with Reflections extends distance-field ray marching by iteratively tracing rays after they intersect a surface, computing lighting at each bounce and attenuating the contribution based on material reflectivity [S7, unofficial]. It differs from standard ray marching, which terminates at the first surface hit, by continuing the ray path to simulate mirror-like or metallic surfaces [S1, unofficial][S6, unofficial]. Unlike [Screen-Space Reflections](9698-screen-space-reflections.md), which are limited to visible geometry and screen-space depth buffers, this method operates in full 3D space defined by the Signed Distance Function (SDF) [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Camera origin $\mathbf{r}_o$, view direction $\mathbf{r}_d$, SDF function $f(\mathbf{x})$, maximum reflection bounces $N_{max}$, reflectivity coefficient $c_{refl}$, and light sources [S5, unofficial][S7, unofficial].
*   **Output:** Final pixel color $\mathbf{C}_{out}$.

**Data Structures:**
*   **Ray:** Struct containing origin $\mathbf{o}$ (vec3) and direction $\mathbf{d}$ (vec3, normalized) [S5, unofficial].
*   **Hit Record:** Contains intersection distance $t$, hit point $\mathbf{p} = \mathbf{o} + t\mathbf{d}$, and surface normal $\mathbf{n}$ [S5, unofficial].

**Steps:**
1.  **Initialize:** Set accumulated color $\mathbf{C}_{acc} = \mathbf{0}$, transmission mask $\mathbf{M} = \mathbf{1}$, and current ray $\mathbf{r} = (\mathbf{r}_o, \mathbf{r}_d)$ [S5, unofficial].
2.  **Loop:** For bounce $i$ from $0$ to $N_{max}-1$:
    a.  **March:** Evaluate $f(\mathbf{x})$ along $\mathbf{r}$ to find the smallest $t > 0$ such that $f(\mathbf{o} + t\mathbf{d}) \approx 0$. If no intersection is found within the scene bounds, break [S5, unofficial].
    b.  **Compute Normal:** Calculate the surface normal $\mathbf{n}$ at hit point $\mathbf{p}$ using the SDF gradient:
        $$ \mathbf{n} = \frac{\nabla f(\mathbf{p})}{\|\nabla f(\mathbf{p})\|} $$
        where $\nabla f(\mathbf{p})$ is estimated via finite differences [G].
    c.  **Shade:** Compute the direct illumination $\mathbf{L}_{dir}$ at $\mathbf{p}$ using the shading model (diffuse/specular components based on $\mathbf{n}$, light directions, and view direction) [G].
    d.  **Accumulate:** Add the shaded color modulated by the transmission mask:
        $$ \mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + \mathbf{M} \odot \mathbf{L}_{dir} $$
    e.  **Update Mask:** Attenuate the mask for the next bounce:
        $$ \mathbf{M} \leftarrow \mathbf{M} \odot c_{refl} $$
        where $c_{refl}$ is a reflection coefficient multiplier (scalar) with a default value of 0.3 [S5, unofficial].
    f.  **Reflect:** Compute the new ray direction $\mathbf{d}_{new}$:
        $$ \mathbf{d}_{new} = \mathbf{d} - 2(\mathbf{d} \cdot \mathbf{n})\mathbf{n} $$
        [S3, unofficial].
    g.  **Offset Origin:** To prevent self-intersection (shadow acne), offset the new ray origin:
        $$ \mathbf{o}_{new} = \mathbf{p} + \epsilon \mathbf{n} $$
        where $\epsilon$ is a small epsilon (e.g., $0.001$ to $0.05$) [S5, unofficial][S7, unofficial].
    h.  **Update Ray:** $\mathbf{r} \leftarrow (\mathbf{o}_{new}, \mathbf{d}_{new})$ [S5, unofficial].
    i.  **Termination Check:** If $\|\mathbf{M}\| < \epsilon_{thresh}$ (e.g., $0.001$), break loop [S7, unofficial].
3.  **Background:** If the initial ray ($i=0$) misses the scene entirely, set $\mathbf{C}_{acc}$ to the background/sky color [S5, unofficial].
4.  **Post-Processing:** Apply tone mapping (e.g., Reinhard: $\mathbf{C}_{acc} / (\mathbf{C}_{acc} + \mathbf{1})$) and gamma correction ($\mathbf{C}_{out} = \mathbf{C}_{acc}^{1/\gamma}$) [S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_march_with_reflections(r_o, r_d, sdf_func, lights, max_bounces=3, c_refl=0.3, epsilon=0.001):
    accum = vec3(0.0)
    mask = vec3(1.0)
    current_ray = (r_o, r_d)
    
    for i in range(max_bounces):
        hit_dist = ray_march_step(current_ray, sdf_func)
        
        if hit_dist > 0.0:
            hit_point = current_ray[0] + hit_dist * current_ray[1]
            normal = normalize(sdf_gradient(hit_point))
            color = direct_illumination(hit_point, normal, current_ray[1], lights)
            accum = accum + mask * color
            mask = mask * c_refl
            
            if length(mask) < 0.001:
                break
                
            new_direction = reflect(current_ray[1], normal)
            new_origin = hit_point + epsilon * normal
            current_ray = (new_origin, new_direction)
        else:
            if i == 0:
                accum = background_color()
            break
            
    accum = accum / (accum + vec3(1.0))
    accum = pow(accum, vec3(1.0 / 1.1))
    return accum

def reflect(v, n):
    return v - 2.0 * dot(v, n) * n

def ray_march_step(ray, sdf_func):
    # Standard SDF ray marching loop to find smallest t > 0 where sdf_func(ray.origin + t * ray.direction) ≈ 0
    # Not given in the sources. [G]
    return 0.0

def sdf_gradient(p):
    # Finite difference approximation of ∇f(p)
    # Not given in the sources. [G]
    return vec3(0.0)

def direct_illumination(p, n, view_dir, lights):
    # Compute diffuse/specular lighting from lights using p, n, view_dir
    # Not given in the sources. [G]
    return vec3(0.0)

def background_color():
    return vec3(0.3, 0.2, 0.8)
```

**Edge Cases and Pitfalls:**
*   **Self-Intersection:** Casting a ray from the exact hit point causes the ray to immediately re-intersect the same surface. An offset along the normal is mandatory [S5, unofficial][S7, unofficial].
*   **Precision Errors:** If the reflected direction becomes near-zero (e.g., grazing angles or numerical noise), it should be clamped or reset to the normal [S1, unofficial].
*   **Infinite Recursion:** Without a max bounce count or transmittance threshold, reflective scenes can cause infinite loops or excessive computation [S7, unofficial].

## Subtopics

### [Ray Marching with Refraction and Beer's Law Absorption](1947-ray-marching-with-refraction-and-beer-s-law-absorption.md)
Extends ray marching to transparent dielectrics by handling refraction, total internal reflection (TIR), and exponential light absorption (Beer's Law) over multiple bounces. It distinguishes itself from [Approximate Refraction](3072-approximate-refraction.md) by explicitly computing refracted ray directions and handling TIR, and from [Cone Marching](3808-cone-marching.md) by using a single ray path rather than volumetric cone integration for absorption.

### [Nested Raymarching for Refraction](1957-nested-raymarching-for-refraction.md)
Models a glass-like surface by refracting the ray direction upon entering the object, marching inside the object, and refracting again upon exiting.

### [Approximate Refraction](3072-approximate-refraction.md)
A technique to make a fluid surface appear to refract objects behind it, which is faster and simpler to implement than ray tracing. Convex regions of the surface magnify the image behind them, concave regions shrink it, and flat regions allow rays to pass straight through.

### [Cone Marching](3808-cone-marching.md)
A GPU optimization technique for Signed Distance Field (SDF) ray marching that reduces redundant distance calculations by grouping rays into cones. It addresses the problem where adjacent rays in a pixel bundle march similar distances, causing repeated evaluations of the same scene geometry. Unlike standard ray marching which processes pixels independently, Cone Marching computes a coarse approximation of the intersection distance in a lower-resolution pass (or vertex shader) and feeds this starting distance to a fine per-pixel pass. This sets it apart from sibling methods like [Ray Marching with Reflections](1963-ray-marching-with-reflections.md) by specifically optimizing the traversal phase before shading, rather than optimizing the shading or reflection logic itself.

### [Refracted Ray Directions](3915-refracted-ray-directions.md)
Calculates the direction of a ray after it passes through a discrete interface between two media with different refractive indices, handling both entry and exit scenarios. It differs from [Nested Raymarching for Refraction](1957-nested-raymarching-for-refraction.md) and [Piecewise evaluation of Snell's law](16699-piecewise-evaluation-of-snell-s-law.md) by treating the medium as homogeneous within the object and applying refraction only at the boundary, rather than integrating a gradient or recursively marching through nested volumes.

### [Screen-Space Reflections](9698-screen-space-reflections.md)
Screen-Space Reflections (SSR) is a real-time global illumination method that traces rays in screen space against the depth buffer to achieve effects like reflections and color bleeding, which direct illumination cannot produce. It operates entirely within the 2D screen coordinate system using the existing depth buffer, distinguishing it from sibling methods that march through 3D volumes or scene graphs [G]. This approach is significantly cheaper than full ray tracing but is strictly limited to geometry currently visible on screen.

### [Flipped Reflection Ray Masking](12503-flipped-reflection-ray-masking.md)
Flipped Reflection Ray Masking is a regularization method for few-shot novel view synthesis that generates additional training rays from input viewing directions and estimated surface normals, casting them toward the identical target pixels as the original rays. It filters out ineffective rays based on the angle between the viewing direction and the normal to stabilize training and reduce floating artifacts.

### [Specular Radiance Calculation](22720-specular-radiance-calculation.md)
Calculates specular radiance that depends on camera position and surface reflection, computed in real-time rather than precomputed because it is view-dependent. It consists of indirect specular radiance via cone tracing and direct specular radiance.

### Raytracing Extension (Reflections)
Extending the raycasting process by continuing the ray path after intersection to realize reflections [S8, unofficial]. Raycasting throws rays into the scene, whereas Raytracing continues the interaction of rays with the scene (e.g., reflecting off surfaces like a silver wall) [S8, unofficial].

### Chromatic Dispersion Glass Rendering
Renders glass with Fresnel reflection and per-channel refraction for chromatic dispersion [S9, unofficial]. It applies Fresnel reflection plus per-channel refraction for chromatic dispersion (n = 1.48/1.50/1.52), falls back to the reflected ray on total-internal-reflection, applies distance-compounding tint, and gates the 3-trace dispersion path to grazing angles [S9, unofficial].

### Reflection Blending
Interpolates between specular lighting and environment reflection color based on a blend factor [S10, unofficial]. It gets the environment reflection color using an environment map and mixes specular light with the reflection color, resetting the specular sum and light Y to 1.0 after blending [S10, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot B)$, where $N$ is the number of SDF evaluations per ray march and $B$ is the number of reflection bounces [G]. Each bounce requires a full ray march to the next surface [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory per pixel, as the state is limited to the current ray and accumulated color [G].
*   **Performance:** Performance degrades linearly with the number of bounces and the complexity of the SDF. High reflectivity values increase the effective number of bounces before the mask threshold is reached [S7, unofficial].
*   **Strengths:** Produces physically plausible mirror-like reflections in implicit surfaces without requiring explicit geometry or screen-space limitations [S6, unofficial].
*   **Limitations:** Computationally expensive for deep reflection chains; prone to noise if not combined with path tracing techniques for stochastic sampling; limited by the accuracy of the SDF gradient for normal estimation [G].
*   **When to use:** Ideal for rendering metallic or mirror-like objects defined by SDFs where global illumination via reflections is desired [S6, unofficial].
*   **When not to use:** Not suitable for transparent/dielectric materials (use [Ray Marching with Refraction and Beer's Law Absorption](1947-ray-marching-with-refraction-and-beer-s-law-absorption.md)).

## Background
The method originates from the extension of raycasting to raytracing, where the interaction of rays with the scene is continued after intersection to realize reflections [S8, unofficial]. In the context of Signed Distance Fields (SDFs), it was popularized by tutorials on raymarching that introduced reflection types such as `MIRRORREFLECT` using the GLSL `reflect` function [S6, unofficial]. It builds on the standard SDF ray marching technique [S5, unofficial].

## Sources
[S1] TakTikFR/Volumetric-Path-Tracing, https://github.com/TakTikFR/Volumetric-Path-Tracing, fetched 2026-10-26 (unofficial)
[S2] hexhowells/GoTracer, https://github.com/hexhowells/GoTracer, fetched 2026-10-26 (unofficial)
[S3] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S4] jacklv123/Volumetric-photon-mapping, https://github.com/jacklv123/Volumetric-photon-mapping, fetched 2026-10-27 (unofficial)
[S5] An Introduction to Raymarching - Maxime Garcia, https://typhomnt.github.io/teaching/ray_tracing/raymarching_intro/, fetched 2026-10-27 (unofficial)
[S6] PDF COS 426 Final Project Writeup Raymarching with Signed Distance Fields, https://jbaum98.github.io/cos426_final_project/writeup.pdf, fetched 2026-10-27 (unofficial)
[S7] cahekp/Raymarching, https://github.com/cahekp/Raymarching, fetched 2026-10-27 (unofficial)
[S8] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S9] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
[S10] destroflyer/cubes, https://github.com/destroflyer/cubes, fetched 2026-10-26 (unofficial)
