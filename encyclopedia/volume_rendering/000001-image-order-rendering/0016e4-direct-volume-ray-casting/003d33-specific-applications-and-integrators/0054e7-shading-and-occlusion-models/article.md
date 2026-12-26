# Shading and Occlusion Models
## Overview
Shading and Occlusion Models extend Direct Volume Ray Casting [19-direct-volume-ray-casting.md] by modifying the compositing step to incorporate lighting effects, shadows, and depth cues that are absent in standard front-to-back accumulation [G]. While standard DVR simulates light transport via local or single-ray integration, this family addresses visual ambiguity and lack of depth perception in volumetric data by simulating global illumination, directional occlusion, or directional filtering [G]. The methods diverge in their approach to calculating occlusion: some use Monte Carlo path tracing for physical accuracy [9473-cinematic-rendering.md], others use slice-based cone approximations [10970-directional-occlusion-shading.md], and others use image-space depth queries [15205-ismos.md] or precomputed radiance transfer [19776-prt-based-volume-rendering-approximation.md] [G].

## Shared principles
The methods in this family share the foundational mechanism of Direct Volume Ray Casting [19-direct-volume-ray-casting.md], specifically the ray definition, sampling, and interpolation steps [G]. They diverge primarily in the **Compositing (Integration)** step (Step 4 of the parent's Shared principles) [G]. While standard DVR uses the front-to-back accumulation equation to simulate light transport, specific applications modify this accumulation to incorporate shading and occlusion [G], or handle specific material definitions and coordinate transformations [G].

## Subtopics

### [Cinematic Rendering](9473-cinematic-rendering.md)
Physically based, real-time volume rendering that generates photorealistic 3D images from volumetric medical data by simulating the complex interaction of visible photons with human anatomy. Unlike standard DVR, it solves the multi-dimensional rendering equation using Monte Carlo path tracing to integrate light scattered from all possible directions, accounting for global illumination effects such as soft shadows, ambient occlusion, subsurface scattering, and refraction. It is primarily used for medical education, surgical planning, and patient communication.

### [Directional Occlusion Shading](10970-directional-occlusion-shading.md)
A slice-based technique that integrates soft shadowing effects and first-order scattering into direct volume rendering by exploiting a backward-peaked cone phase function. It provides perceptual depth cues similar to ambient occlusion for both solid and transparent surface-like features without requiring precomputation. Unlike standard ambient occlusion which considers the full sphere, DOS restricts occlusion calculation to a view-oriented cone, and unlike half-angle slicing, it does not adapt the slicing axis to the light position, binding the light source to the camera position.

### [Directional Filtering for Occlusion Reduction](14417-directional-filtering-for-occlusion-reduction.md)
A technique used in the volume rendering of Diffusion Tensor Imaging (DTI) data to mitigate visual clutter caused by overlapping fiber bundles. It solves the problem where standard opacity transfer functions fail to distinguish between specific fiber pathways, leading to occlusion of regions of interest by irrelevant background structures. Unlike sibling methods such as [Cinematic Rendering](9473-cinematic-rendering.md), [Directional Occlusion Shading](10970-directional-occlusion-shading.md), [ISMOS](15205-ismos.md), [Extinction-based Ambient Occlusion](16209-extinction-based-ambient-occlusion.md), and [PRT-based Volume Rendering Approximation](19776-prt-based-volume-rendering-approximation.md), this approach uses local directional tensor information rather than isosurfaces of anisotropy values to selectively fade specific fiber bundles while preserving surrounding context.

### [ISMOS](15205-ismos.md)
A unified image-space shading model for direct volume rendering that simulates various light sources, including hard shadows and ambient occlusion, while handling occlusion from both opaque and transparent media. It distinguishes itself from standard local illumination by providing depth cues through shadowing and from deep shadow maps by computing occlusion directly in image space using multidirectional sampling rather than projection. The method is decoupled from the primary ray-casting pass, allowing it to be applied as a post-processing or secondary pass to any rendering system.

### [Extinction-based Ambient Occlusion](16209-extinction-based-ambient-occlusion.md)
Approximates the attenuation of diffusely reflected ambient light through occlusion in a local neighborhood by summing extinction coefficients, avoiding the cost of shadow ray tracing. It sets itself apart from siblings like Cinematic Rendering [9473-cinematic-rendering.md] and PRT-based Volume Rendering Approximation [19776-prt-based-volume-rendering-approximation.md] by using a deterministic, local aggregate query on a Summed Area Table rather than stochastic path tracing or precomputed radiance transfer, offering a significant speedup with negligible quality loss.

### [PRT-based Volume Rendering Approximation](19776-prt-based-volume-rendering-approximation.md)
A method to approximate in-scattering in volume rendering using Precomputed Radiance Transfer (PRT) and Spherical Harmonics (SH) to replace expensive double integrals with dot products and cube map lookups. It diverges from standard Direct Volume Ray Casting by modifying the compositing step to account for in-scattering effects, which are otherwise computationally prohibitive due to the nested integrals of the radiative transfer equation. It is distinct from Cinematic Rendering [9473-cinematic-rendering.md] and Directional Occlusion Shading [10970-directional-occlusion-shading.md] by using a precomputed SH-based approximation rather than path tracing or directional filtering.

### Direct Volume Rendering with Soft Shadows and Ambient Occlusion
#### definition
A visualization technique for rendered tomograms that adapts standard ray marching to include soft shadows and local ambient occlusion [S1].

#### step
- Apply 3x3 Gaussian blur to the image [S1].
- Threshold intensity values below 1/81st of the maximum value [S1].
- Adjust the gamma value to 2.0 to shift mid-tones to brighter values [S1].

#### parameter
- Gaussian blur kernel size: 3x3 [S1].
- Threshold factor: 1/81 of max value [S1].
- Gamma value: 2.0 [S1].

## Background
The concept of shading in volume rendering has evolved from simple local lighting models to complex global illumination techniques [G]. Early adaptations focused on enhancing depth perception through ambient occlusion and shadowing [S1]. The specific technique of applying Gaussian blur and thresholding to error projections or tomographic visualizations was introduced to pronounce regions with high error values and structural features in electron microscopy tilt-series [S1]. Cinematic Rendering brings physically based path tracing to medical imaging, moving beyond the limitations of standard DVR [9473-cinematic-rendering.md] [G]. Directional Occlusion Shading and ISMOS provide efficient image-space alternatives to full path tracing for interactive applications [10970-directional-occlusion-shading.md][15205-ismos.md] [G].

## Sources
[S1] GPU Accelerated 3D Tomographic Reconstruction and Visualization From Noisy Electron Microscopy Tilt-Series., https://doi.org/10.1109/tvcg.2022.3230445, fetched 2026-10-28
