# Shading and Occlusion Models

Also called: Global Illumination in Volume Rendering, Occlusion Shading, Ambient Occlusion for Volumes

## Overview
Shading and Occlusion Models extend direct volume ray casting by simulating light interaction with volumetric media to enhance depth perception through shadowing and ambient occlusion [G]. Unlike standard direct volume rendering which relies on simple local lighting, these methods incorporate techniques ranging from image-space approximations to full Monte Carlo path tracing [G]. They address visual clutter and flat appearance by modulating opacity or computing occlusion factors, distinguishing themselves from siblings like [Directional Occlusion Shading](10970-directional-occlusion-shading.md) through varying degrees of physical accuracy and computational cost [G].

## Shared principles
The methods in this family build on the foundational mechanism of Direct Volume Ray Casting [19-direct-volume-ray-casting.md], including ray definition, sampling, interpolation, and transfer function mapping [G]. They diverge in the **Compositing (Integration)** step (Step 4 of the parent's Shared principles) [G]. While standard DVR uses the front-to-back accumulation equation, specific applications modify this accumulation to incorporate shading and occlusion:
*   **Summation:** Some modes simply sum interpolated scalar values, as in X-ray rendering [G].
*   **Path Tracing:** Others trace randomized photon paths to solve the multi-dimensional rendering equation, accounting for scattering and global illumination [G].
*   **Layered Compositing:** Some render distinct material styles into separate layers and composite them post-hoc [G].

## Subtopics

### [Cinematic Rendering](9473-cinematic-rendering.md)
Cinematic Rendering (CR) is a physically based, image-order volume rendering technique that generates photorealistic 3D images from volumetric medical data (CT or MRI) by simulating the complex interaction of visible photons with tissue. Unlike traditional Volume Rendering (VR), which uses local lighting models and single-ray ray casting, CR employs a global illumination model via Monte Carlo path tracing to integrate light scattered from all possible directions, accounting for effects such as subsurface scattering, soft shadows, ambient occlusion, and refraction. It solves the multi-dimensional, non-continuous rendering equation to provide enhanced depth and shape perception, distinguishing itself from siblings like [Directional Occlusion Shading](10970-directional-occlusion-shading.md) by simulating full light transport rather than approximating occlusion or filtering.

### [Directional Occlusion Shading](10970-directional-occlusion-shading.md)
Directional Occlusion Shading (DOS) is a slice-based shading technique for interactive direct volume rendering that simulates soft shadow effects similar to ambient occlusion without precomputation. It sets itself apart from its siblings by deriving occlusion from a backward-peaked cone phase function integrated along the view direction, allowing it to accentuate semi-transparent solid and surface-like features while remaining sensitive to clipping planes and transfer function changes. Unlike [Cinematic Rendering](9473-cinematic-rendering.md), DOS approximates in-scattered radiance using a cone-shaped phase function to model directional occlusion, allowing visualization of local and global structures interactively without precomputation.

### [Directional Filtering for Occlusion Reduction](14417-directional-filtering-for-occlusion-reduction.md)
Directional filtering for occlusion reduction is a technique in direct volume ray casting that modulates voxel opacity based on the alignment between local fiber direction (major eigenvector) and a user-defined direction vector, allowing selective fading of irrelevant fiber bundles while preserving context. It solves the occlusion problem in Diffusion Tensor Imaging (DTI) by using directional tensor information to select distinct bundles and hide others that occlude important parts, addressing the limitation that anisotropy measures do not provide information concerning fiber bundle boundaries.

### [ISMOS](15205-ismos.md)
ISMOS is a unified image-space shading model for direct volume rendering that simulates various light sources, including shadows and ambient occlusion, while handling opaque and transparent medium occlusion separately. It decouples the shading pass from the volume ray-casting pass, allowing it to be applied to any rendering system without preprocessing, and approximates hard shadows via image-space multidirectional occlusion rather than shadow map projection.

### [Extinction-based Ambient Occlusion](16209-extinction-based-ambient-occlusion.md)
Extinction-based Ambient Occlusion (AO) approximates the attenuation of diffusely reflected ambient light through local volume occlusion by summing extinction coefficients rather than tracing shadow rays. It differs from sibling methods like Cinematic Rendering by replacing expensive global illumination or dense shadow ray sampling with a fast, aggregate query over a local neighborhood using a Summed Area Table (SAT).

### [PRT-based Volume Rendering Approximation](19776-prt-based-volume-rendering-approximation.md)
PRT-based Volume Rendering Approximation is a method to approximate in-scattering in volume rendering using Precomputed Radiance Transfer (PRT) and Spherical Harmonics (SH) to replace expensive double integrals with dot products and cube map lookups. It simplifies the radiative transfer equation by assuming incoming light consists only of direct illumination attenuated by absorption and out-scattering, ignoring multi-bounce scattering. It sets itself apart from siblings like [Cinematic Rendering](9473-cinematic-rendering.md) and [Directional Occlusion Shading](10970-directional-occlusion-shading.md) by precomputing the angular transfer of light into SH coefficients stored in a Cube Map, allowing real-time approximation of in-scattering via linear algebra operations rather than iterative ray tracing or filtering.

### Direct Volume Rendering with Soft Shadows and Ambient Occlusion
A visualization technique for rendered tomograms that adapts standard ray marching to include soft shadows and local ambient occlusion [S1]. The pipeline applies a 3×3 Gaussian blur to the image, thresholds intensity values below 1/81st of the maximum value, and adjusts the gamma value to 2.0 to shift mid-tones to brighter values [S1]. Key parameters include a 3×3 Gaussian blur kernel, a threshold factor of 1/81 of the max value, and a gamma value of 2.0 [S1].

## Background
The concept of shading in volume rendering has evolved from simple local lighting models to complex global illumination techniques [G]. Cinematic Rendering was developed to provide photorealistic visualizations for medical imaging, moving beyond the abstract appearance of traditional VR [G]. Directional Occlusion Shading was introduced to provide interactive soft shadows in direct volume rendering without the computational cost of path tracing [G]. Extinction-based Ambient Occlusion offers a fast approximation for local occlusion effects [G]. The technique of applying Gaussian blur and thresholding for soft shadows in tomographic visualization was demonstrated in the context of electron microscopy tilt-series reconstruction [S1].

## Sources
[S1] GPU Accelerated 3D Tomographic Reconstruction and Visualization From Noisy Electron Microscopy Tilt-Series., https://doi.org/10.1109/tvcg.2022.3230445, fetched 2026-10-28
