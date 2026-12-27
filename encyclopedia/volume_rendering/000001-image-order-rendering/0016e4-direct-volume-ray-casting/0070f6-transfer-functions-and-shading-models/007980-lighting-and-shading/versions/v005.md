# Lighting and Shading

Also called: Illumination and Shading Models

## Overview
Lighting and Shading models modulate the base color $\mathbf{c}_i$ derived from the transfer function using a lighting term $L(\mathbf{p}_i)$ computed from local gradients or pre-computed illumination caches to provide realistic depth cues and highlight occluded regions [G]. Unlike [Direct Volume Rendering with Phong Shading](3686-direct-volume-rendering-with-phong-shading.md) which modulates color based on surface normals, [Doppler Volume Rendering](3536-doppler-volume-rendering.md) modulates spectral content based on relative motion velocity, and [Extinction-based Shading and Illumination](9147-extinction-based-shading-and-illumination.md) uses global illumination caches.

## Shared principles
All methods in this family operate on the scalar field $V(\mathbf{p})$ sampled at positions $\mathbf{p}$ along the ray [G]. The core mechanism involves two distinct stages applied to each sample point before compositing:

1.  **Classification (Transfer Function):** A transfer function $T$ maps the scalar value $V(\mathbf{p}_i)$ (and optionally gradient information) to a color vector $\mathbf{c}_i \in [0,1]^3$ and an opacity scalar $\alpha_i \in [0,1]$ [G].
    $$ T: V \rightarrow (\mathbf{c}, \alpha) $$
    These values are subsequently used in the front-to-back compositing equation defined in [Direct volume ray casting](19-direct-volume-ray-casting.md) [G]. Transfer functions are typically parameterized by control points $(V_k, \mathbf{c}_k, \alpha_k)$ with interpolation between points [G]. The opacity $\alpha$ is derived solely from the opacity transfer function and is generally not modified by the shading model, preserving the physical interpretation of density [G].

2.  **Shading (Illumination):** A shading model modulates the base color $\mathbf{c}_i$ derived from the transfer function using a lighting term $L(\mathbf{p}_i)$ computed from local gradients or pre-computed illumination caches [G]. The shading model affects only the color channel; the opacity $\alpha_i$ remains unchanged [G].
    
    The lighting term is typically computed using a Phong illumination model or a simplified intensity model [G]. This requires estimating the surface normal $\mathbf{n}_i$ at the sample point, usually by normalizing the gradient of the scalar field $\nabla V(\mathbf{p}_i)$ [G]:
    $$ \mathbf{n}_i = \frac{\nabla V(\mathbf{p}_i)}{\|\nabla V(\mathbf{p}_i)\|} $$
    
    The gradient $\nabla V(\mathbf{p}_i)$ is estimated using finite differences [G]:
    $$ \nabla V(\mathbf{p}_i) \approx \left( \frac{V(\mathbf{p}_i + \Delta x) - V(\mathbf{p}_i - \Delta x)}{2\Delta x}, \frac{V(\mathbf{p}_i + \Delta y) - V(\mathbf{p}_i - \Delta y)}{2\Delta y}, \frac{V(\mathbf{p}_i + \Delta z) - V(\mathbf{p}_i - \Delta z)}{2\Delta z} \right) $$
    
    The Phong lighting term combines ambient, diffuse, and specular components [G]:
    $$ L(\mathbf{p}_i) = k_a + k_d (\mathbf{n}_i \cdot \mathbf{l}) + k_s (\mathbf{r}_i \cdot \mathbf{v})^n $$
    
    Where:
    *   $k_a, k_d, k_s$: Ambient, diffuse, and specular coefficients [G].
    *   $\mathbf{l}$: Unit vector from $\mathbf{p}_i$ to the light source [G].
    *   $\mathbf{v}$: Unit view vector from $\mathbf{p}_i$ to the camera [G].
    *   $\mathbf{r}_i$: Reflection vector of $\mathbf{l}$ about $\mathbf{n}_i$, calculated as $\mathbf{r}_i = 2(\mathbf{n}_i \cdot \mathbf{l})\mathbf{n}_i - \mathbf{l}$ [G].
    *   $n$: Shininess exponent [G].
    
    The shaded sample color $\mathbf{c}_{shaded, i}$ is computed as:
    $$ \mathbf{c}_{shaded, i} = \mathbf{c}_i \cdot L(\mathbf{p}_i) $$
    
    This shaded color is then accumulated using the front-to-back alpha compositing equation defined in the parent [19-direct-volume-ray-casting.md] [G].

## Subtopics

### [Direct Volume Rendering with Phong Shading](3686-direct-volume-rendering-with-phong-shading.md)
Direct Volume Rendering with Phong Shading is a ray-casting technique that projects 3D scalar volume data onto a 2D image plane by combining user-defined opacity transfer functions with Phong illumination models. It solves the problem of visualizing shapeless data (e.g., gases, fluids, medical scans) by providing realistic depth cues and highlighting occluded regions, which is superior to cel shading or unshaded rendering for interpreting internal structures. Unlike isosurface rendering, it displays the entire scalar field without slicing, using opacity to reveal internal details.

### [Doppler Volume Rendering](3536-doppler-volume-rendering.md)
Doppler Volume Rendering is a spectral volume rendering technique that accounts for the Doppler effect of light in an emission–absorption model, where volumetric matter moves according to a 3D velocity field and emits/attenuates light at wavelengths subject to Doppler shifts. It employs a novel piecewise linear spectral representation to achieve accurate rendering at interactive frame rates, overcoming the energy conservation inaccuracies and information loss associated with traditional point-sampled spectral representations. Unlike [Direct Volume Rendering with Phong Shading](3686-direct-volume-rendering-with-phong-shading.md) which modulates color based on surface normals, this method modulates the spectral content of light based on relative motion velocity.

### [Next Event Estimation for Emissive Volumes](3557-next-event-estimation-for-emissive-volumes.md)
Next Event Estimation (NEE) for Emissive Volumes is a path tracing technique that directly samples light sources, including emissive volumes, to estimate direct lighting contributions and reduce noise. It differs from deterministic shading models like [Direct Volume Rendering with Phong Shading](3686-direct-volume-rendering-with-phong-shading.md) by using stochastic light sampling and Multiple Importance Sampling (MIS) to handle the conversion between solid angle and volume probability density functions.

### [Extinction-based Shading and Illumination](9147-extinction-based-shading-and-illumination.md)
Extinction-based Shading and Illumination is a GPU-accelerated technique that computes global illumination effects—specifically ambient occlusion, color bleeding, and directional soft shadows—by aggregating exponential extinction coefficients using 3D Summed Area Tables (SATs). Unlike traditional ray-casting shading which estimates occlusion via expensive shadow ray sampling, this method approximates spherical and conical neighborhoods with axis-aligned cuboids to enable constant-time aggregation. It is distinguished from sibling methods like [Direct Volume Rendering with Phong Shading](3686-direct-volume-rendering-with-phong-shading.md) by replacing local gradient-based shading with pre-computed, TF-dependent illumination caches, and from [Image Plane Sweep Volume Illumination](10705-image-plane-sweep-volume-illumination.md) by operating in volume space rather than image space.

### [Extinction-based Shadow and Scattering Approximation](9149-extinction-based-shadow-and-scattering-approximation.md)
A technique to approximate directional shadows and light scattering by computing the extinction of light intensity for voxels using a 3D Summed Area Table (SAT), avoiding the propagation of illumination from outside the volume. It differs from half-angle slicing methods by handling any type and multiple light sources, and from propagation methods by computing voxel extinction directly.

### [Image Plane Sweep Volume Illumination](10705-image-plane-sweep-volume-illumination.md)
Image Plane Sweep Volume Illumination is a GPU-based volume ray-casting technique that reduces illumination computation complexity by exploiting the plane sweep paradigm. It enables interactive frame rates for advanced effects such as scattering and shadowing by computing illumination in image space along projected light directions before casting viewing rays. It differs from standard ray casting by processing screen-space lines sequentially rather than casting rays directly from the viewpoint.

### [Kaufman's Shaded Volume Rendering](11206-kaufman-s-shaded-volume-rendering.md)
Kaufman's Shaded Volume Rendering is a direct volume ray casting method designed to produce informative, rather than physically accurate, representations of volumetric data for scientific interpretation. It distinguishes itself by allowing users to manually modify shading parameters to highlight specific features, using a simplified shading equation that modulates color based on local gradients and solid textures. Unlike methods aiming for photorealism, this approach prioritizes feature visibility through user-controllable ambient and diffuse coefficients.

### [Color Bleeding via SH Projection](12232-color-bleeding-via-sh-projection.md)
This method computes indirect illumination (color bleeding) in direct volume rendering by projecting the accumulated radiance from random rays onto Spherical Harmonics (SH) basis functions. It differs from prior approaches like Ritschel [Rit07] by evaluating the full front-to-back volume rendering integral to capture chromaticity effects, rather than considering only absorption.

### [On-the-fly pre-shading](13604-on-the-fly-pre-shading.md)
On-the-fly pre-shading is a fast technique that pre-shades a volume on the fly and then slices and composites an RGB volume to obtain an image with shading effects. It is distinguished from sibling methods like [Direct Volume Rendering with Phong Shading](3686-direct-volume-rendering-with-phong-shading.md) by performing shading calculations during the texture generation phase rather than per-sample during ray casting, allowing for efficient hardware-accelerated slicing and compositing of the resulting shaded RGB volume [G].

#### Interactive Directional Ambient Occlusion and Shadow for Volume Ray Casting
- **Definition:** A strategy to compute directional ambient occlusion and shadows for volume ray casting of structured datasets by evaluating Gaussian integrals at discrete samples along the cone axis [S1].
- **Steps:** Given the extinction coefficient data volume, create one extra volume computing representative amplitudes of Gaussian functions [S1]. Use mipmapping to effectively evaluate Gaussian integrals with different sizes placed along the cone axis, adapting a circle packing approach [S1]. Use the computed occlusion to add directional ambient occlusion effects and generate shadows [S1].
- **Parameters:** Ray tracing implementation uses GLSL compute shader [S1].
- **Comparison:** Delivers a better balance between quality results and performance compared to previous specialized procedures, combining directional ambient occlusion and shadow generation under the same framework [S1].

#### One-pass shaded volume rendering
- **Definition:** A one-pass approach employing 3D texture hardware interpolation together with software shading and classification [S2, unofficial].

#### Lighting Calculation
- **Definition:** A lighting technique that calculates illumination for volume data using two types of light sources: floodlights (directional, uniform) and point lights (omnidirectional from a specific location) [S3, unofficial].
- **Steps:** Floodlight Calculation: For each point in the volume, march in the direction of the light. Track remaining light intensity. If an illuminated area is hit, reduce intensity based on opacity [S3, unofficial]. Stop when light intensity reaches zero. Point Light Calculation: For each point in the volume, march towards the point light source [S3, unofficial]. Check for occlusions along the path to determine if the point is illuminated [S3, unofficial].
- **Layout:** Light Shader: Contains intensity calculators for floodlights and point lights. Takes light parameters (direction for flood, position for point) as input [S3, unofficial].
- **Usage:** Implemented in the 'vrc light shader' or 'lighting texture' creation step of the library [S3, unofficial].

#### Composite with shading
- **Definition:** A rendering technique that displays the volume as a shaded surface. This is the default technique [S4].

## Background
The use of shading in volume rendering originated with Kaufman's work, which prioritized feature visibility through user-controllable parameters over physical accuracy [G]. The introduction of advanced PC graphics hardware made texture-mapped volume rendering accessible, leading to one-pass approaches using 3D texture hardware interpolation [S2, unofficial]. More recent developments include GPU-accelerated techniques for directional ambient occlusion and shadows using Gaussian integrals [S1].

## Sources
[S1] A Comparison between GPU-based Volume Ray Casting Implementations: Fragment Shader, Compute Shader, OpenCL and CUDA, https://www.researchgate.net/publication/321454253_A_Comparison_between_GPU-based_Volume_Ray_Casting_Implementations_Fragment_Shader_Compute_Shader_OpenCL_and_CUDA, fetched 2026-10-26
[S2] Overview of Volume Rendering, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S3] WebGL for Numerical PDEs (Session 11): Volume Ray Casting, https://www.youtube.com/watch?v=X095f9QzSBo, fetched 2026-10-27 (unofficial)
[S4] Volume rendering — 3D Slicer documentation, https://slicer.readthedocs.io/en/5.0/user_guide/modules/volumerendering.html, fetched 2026-10-27
