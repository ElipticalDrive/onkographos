# Lighting and Shading

Also called: Illumination and Shading Models

## Overview
Lighting and Shading techniques modulate the base color derived from transfer functions using illumination terms to enhance visual shape perception and depth cues in volumetric data [G]. Unlike standard direct volume ray casting which maps scalar values directly to RGB colors, these methods compute lighting cues from local gradients or pre-computed caches to highlight occluded regions and surface-like structures [G]. This family builds on [Transfer Functions and Shading Models](18779-transfer-functions-and-shading-models.md) by strictly separating the classification stage from the shading stage, ensuring opacity remains physically tied to density while color is modulated by lighting [G].

## Shared principles
All methods in this family operate on the scalar field $V(\mathbf{p})$ sampled at positions $\mathbf{p}$ along the ray. The core mechanism involves two distinct stages applied to each sample point before compositing:

1.  **Classification (Transfer Function):** A transfer function $T$ maps the scalar value $V(\mathbf{p}_i)$ to a color vector $\mathbf{c}_i \in [0,1]^3$ and an opacity scalar $\alpha_i \in [0,1]$ [G].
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

### [Doppler Volume Rendering](3536-doppler-volume-rendering.md)
A spectral volume rendering technique that accounts for the Doppler effect of light in an emission-absorption model using a piecewise linear spectral representation. It sets itself apart by operating in the spectral domain rather than RGB, allowing accurate visualization of non-thermal and thermal radiation with wavelength shifts due to motion. Choose it when visualizing moving volumetric matter with spectral emission properties.

### [Next Event Estimation for Emissive Volumes](3557-next-event-estimation-for-emissive-volumes.md)
A direct lighting estimation technique for path tracing within participating media that explicitly samples light sources and evaluates emission along the ray segment. It sets itself apart by correctly handling PDF conversions and geometric attenuation for volumetric light sources, avoiding naive solid-angle approximations. Choose it for physically accurate path tracing of emissive media.

### [Direct Volume Rendering with Phong Shading](3686-direct-volume-rendering-with-phong-shading.md)
A technique projecting 3D scalar data onto a 2D image plane using opacity functions and Phong illumination to provide realistic depth perception. It sets itself apart from Cel shading by highlighting occluded regions and internal structures through specular and diffuse cues. Choose it for standard direct volume rendering requiring depth cues.

### [Extinction-based Shading and Illumination](9147-extinction-based-shading-and-illumination.md)
A GPU-accelerated technique computing ambient occlusion, color bleeding, and directional soft shadows by aggregating exponential extinction coefficients using a 3D Summed Area Table (SAT). It sets itself apart by providing global illumination effects via axis-aligned cuboid shell approximations in constant time. Choose it for real-time global illumination effects in direct volume ray casting.

### [Extinction-based Shadow and Scattering Approximation](9149-extinction-based-shadow-and-scattering-approximation.md)
A technique approximating directional shadows and light scattering by computing voxel extinction using a 3D SAT, avoiding external illumination propagation. It sets itself apart from half-angle slicing by handling any light type and multiple sources. Choose it for efficient shadow and scattering approximation in structured datasets.

### [Image Plane Sweep Volume Illumination](10705-image-plane-sweep-volume-illumination.md)
A GPU-based technique reducing illumination complexity by exploiting the plane sweep paradigm to compute screen-space line illumination first. It sets itself apart by casting viewing rays line-by-line after precomputing illumination, supporting scattering and shadowing at interactive frame rates. Choose it for performance-critical applications requiring combined scattering and shadowing.

### [Kaufman's Shaded Volume Rendering](11206-kaufman-s-shaded-volume-rendering.md)
A direct volume ray casting technique designed to produce informative, rather than physically accurate, representations using a simplified intensity model with solid texture maps. It sets itself apart by decoupling shading from physical realism to allow user-defined feature highlighting. Choose it for scientific visualization where interpretability outweighs physical accuracy.

### [Color Bleeding via SH Projection](12232-color-bleeding-via-sh-projection.md)
A method computing indirect illumination by projecting accumulated radiance along random rays onto Spherical Harmonics (SH) basis functions. It sets itself apart by evaluating the full volume rendering integral to capture chromaticity effects ignored by simpler models. Choose it when accurate color bleeding and chromaticity are required.

### [On-the-fly pre-shading](13604-on-the-fly-pre-shading.md)
A fast technique that pre-shades a volume dynamically during slicing and composites an RGB volume to obtain shaded results. It sets itself apart by deferring shading accumulation into a pre-shaded RGB texture space before compositing. Choose it for real-time applications requiring fast shaded volume rendering without complex caching.

## Background
The integration of shading into volume rendering evolved from early direct volume ray casting techniques that lacked depth cues [G]. Dachille et al. introduced a one-pass approach employing 3D texture hardware interpolation with software shading to improve rendering performance [S2, unofficial]. Subsequent developments focused on efficient global illumination approximations, such as Campagnolo and Celes' 2019 method for interactive directional ambient occlusion and shadows using Gaussian integrals and mipmapping [S1]. Modern implementations often provide shading as a default composite technique, as seen in standard visualization toolkits like 3D Slicer [S4]. Lighting calculations are frequently implemented via dedicated shaders handling floodlights and point lights, projecting illumination into coordinate textures for real-time rendering [S3, unofficial].

## Sources

[S1] (PDF) A Comparison between GPU-based Volume Ray Casting ..., https://www.researchgate.net/publication/321454253_A_Comparison_between_GPU-based_Volume_Ray_Casting_Implementations_Fragment_Shader_Compute_Shader_OpenCL_and_CUDA, fetched 2026-10-26
[S2] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S3] WebGL for Numerical PDEs (Session 11): Volume Ray Casting, https://www.youtube.com/watch?v=X095f9QzSBo, fetched 2026-10-27 (unofficial)
[S4] Volume rendering — 3D Slicer  documentation, https://slicer.readthedocs.io/en/5.0/user_guide/modules/volumerendering.html, fetched 2026-10-27
