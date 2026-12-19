# Spherical Harmonic Volumetric Visibility

Also called: SH Volumetric Visibility, Spherical Harmonic Lighting, Spherical Harmonics in Volume Rendering

## Overview
Spherical Harmonic Volumetric Visibility is a real-time direct volume rendering technique that encodes local and global volumetric visibility using spherical harmonic (SH) basis functions [S2, unofficial][S3, unofficial]. It solves the problem of efficiently computing dynamic lighting in participating media by decoupling visibility information from light source radiance, allowing light sources to be changed without expensive visibility updates [S3, unofficial]. It sets itself apart from its siblings, such as [Voxel Cone Tracing](4558-voxel-cone-tracing.md) which approximates scattering via geometric cones, and [Precomputed Radiance Transfer](13182-precomputed-radiance-transfer.md) which is typically limited to surfaces, by explicitly representing directional occlusion within the volume itself using frequency-domain basis functions [S1][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Volume density/scattering coefficient field $\sigma_s(x)$, light source radiance distribution $L(x_0, \vec{\omega}_i)$, viewing direction $\vec{\omega}_o$, and the position $x_0$ behind the medium [S3, unofficial].
*   **Outputs:** Radiance $L(x, \vec{\omega}_o)$ reaching the eye at each sample point along the ray [S3, unofficial].

**Data Structures:**
*   **Multiresolution Grid:** Stores SH coefficients for visibility [S1]. The grid allows sampling at different levels of detail (LOD), where the LOD decreases as the sampling distance from the voxel increases [S1].
*   **SH Coefficients:** For each voxel, a vector of coefficients representing the visibility function $V_R$ and potentially the light environment $L_a$ [S3, unofficial]. The maximum degree $n_l$ is typically truncated to 3 for interactive purposes, resulting in 16 coefficients per function [S3, unofficial].

**Method Steps:**

1.  **Preprocessing - Local Visibility Projection:**
    Compute local visibility over a small neighborhood by sending rays uniformly distributed on the sphere around each voxel [S1]. Project the resulting visibility values into the spherical harmonic basis [S3, unofficial].
    $$ V_{l,m}(x) = \int_{S^2} V(x, \vec{\omega}) Y_{l,m}(\vec{\omega}) d\vec{\omega} $$
    Where $V(x, \vec{\omega})$ is the binary or attenuated visibility in direction $\vec{\omega}$ [S3, unofficial].

2.  **Preprocessing - Global Visibility Integration:**
    Compute global visibility spherical harmonic expansions by integrating the stored local visibility [S3, unofficial]. This is performed via piecewise integration of the local visibility [S1]. The global visibility $V_R$ at a point $x_0$ in direction $\vec{\omega}_i$ is approximated as:
    $$ V_R(x_0, \vec{\omega}_i) \approx V(x_0, \vec{\omega}_i) = \tau(x_0, x_0 + R\vec{\omega}_i) $$
    Where $R$ is the distance from $x$ in direction $\vec{\omega}_i$, and $\tau$ is the transmittance [S3, unofficial].

3.  **Preprocessing - Light Environment Projection:**
    Project the lighting environment (directional lights, point lights, environment maps) into spherical harmonic space to obtain coefficients $L_{l,m}$ [S3, unofficial].

4.  **Rendering - Ray Casting:**
    For each pixel, cast a ray through the volume [S3, unofficial]. At each step $x$ along the ray, evaluate the in-scattered radiance [S3, unofficial]. The incident radiance $L_i$ is computed using the dot product of the light SH coefficients and the visibility SH coefficients [S3, unofficial]:
    $$ L_i(x_0, \vec{\omega}_o) = \frac{1}{4\pi} \sum_{l=0}^{n_l} \sum_{m=-l}^{l} L_{l,m} V_{l,m} $$
    The final radiance is accumulated using the volume rendering integral:
    $$ L(x, \vec{\omega}_o) = L(x_0, \vec{\omega}_o)\tau(x_0, x) + \int_{x_0}^{x} \tau(x_0, x') \sigma_s(x') L_i(x', \vec{\omega}_o) dx' $$
    The integral is evaluated numerically at each step along the ray [S3, unofficial].

5.  **Multiresolution Sampling:**
    When computing visibility contributions, sample the multiresolution data structure at different levels of detail [S1]. The level of detail decreases as the sampling proceeds further away from the voxel for which the coefficients are being computed [S1].

**Parameters:**
*   **SH Degree ($n_l$):** Maximum degree of the spherical harmonic expansion [S3, unofficial]. Typically $n_l \le 3$ for interactive performance, yielding 16 coefficients [S3, unofficial].
*   **Light Types:** Supports directional lights, point lights, and environment maps [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Isotropic Phase Function:** The method assumes an isotropic phase function to enable efficient rotation and integration in the SH basis [S3, unofficial]. Non-isotropic scattering requires modified projection approaches [S1].
*   **Transfer Function Changes:** Visibility must be recomputed when the transfer function or clip plane changes, which is computationally expensive [S1].
*   **Light Source Position:** Light sources are generally constrained to be outside the volume unless local visibility is used [S1].
*   **Storage:** High memory requirements as each SH coefficient for visibility must be stored for every voxel [S1].

## Subtopics

### [Real-Time Image-Based Volume Lighting](2202-real-time-image-based-volume-lighting.md)
A two-step GPU-friendly technique that splits the scattered radiance integral into volume-independent and volume-dependent factors to reduce SH triple product cost to a dot product. It encodes scattered radiance within the volume to handle self-shadowing, unlike surface-based irradiance encoding.

### [Spherical Harmonics Irradiance Encoding](4336-spherical-harmonics-irradiance-encoding.md)
Encodes full spherical irradiance information using SH basis functions to model how irradiance changes with surface normal. It is the generic method for directional surface lighting, whereas SH Volumetric Visibility encodes occlusion within the volume.

### [Spherical Harmonical Exponentiation](4345-spherical-harmonical-exponentiation.md)
Encodes directional volumetric visibility as a vector of SH coefficients to allow efficient combination of visibility contributions. It focuses on dynamic directional occlusion in the frequency domain.

### [Spherical Gaussian Visibility Approximation](16679-spherical-gaussian-visibility-approximation.md)
Approximates the integral of visibility multiplied by a Spherical Gaussian (SG) lobe. It uses SG basis functions instead of SH, preserving the lobe's center and allowing simple amplitude scaling for occlusion, which is better for narrow specular lobes.

## Operating characteristics
*   **Time Complexity:** Interactive rendering times are achieved [S1]. The rendering overhead is low, requiring only 1-4 extra texture lookups and scalar products per sample [S1]. The precomputation of visibility is expensive, especially when transfer functions change [S1].
*   **Memory Complexity:** High memory consumption due to the storage of SH coefficients for visibility in a 3D texture [S1]. An extra 3D texture is required for the visibility data, which can be of lower resolution than the volume data [S1].
*   **Performance:** Supports real-time dynamic lighting with directional, point, and environment map lights [S2, unofficial]. Accuracy is limited by the truncation of the SH series, restricting illumination to low-frequency effects [S1].
*   **Strengths:** Decouples visibility and radiance, allowing dynamic light changes without visibility recomputation [S3, unofficial]. Supports an arbitrary number of dynamic light sources [S1].
*   **Limitations:** Assumes single scattering and an isotropic phase function [S3, unofficial]. Visibility recomputation is costly when rendering parameters change [S1]. Light sources are typically constrained to be outside the volume [S1].

## Background
Spherical Harmonic Volumetric Visibility originated from the need to handle dynamic lighting in direct volume rendering (DVR) efficiently [S2, unofficial]. Kronander et al. developed the method to achieve real-time dynamic lighting by encoding local and global volumetric visibility using spherical harmonic basis functions stored in a multiresolution grid [S2, unofficial]. The technique builds on earlier work by Ritschel and Ljung, adapting SH projection for volume rendering and using sparse representations to reduce memory [S1]. It is used for real-time dynamic lighting in direct volume rendering [S2, unofficial].

## Sources
[S1] Interactive Volume Rendering with Volumetric Illumination, https://doi.org/10.2312/conf/eg2012/stars/053-074, fetched 2026-10-26
[S2] Advanced illumination and view-selection techniques for volume rendering and its application to medical imaging, http://hdl.handle.net/10803/371154, fetched 2026-10-27 (unofficial)
[S3] PDF A Comparison of Volumetric Illumination Methods by Considering their ..., https://ep.liu.se/ecp/094/005/ecp13094005.pdf, fetched 2026-10-28 (unofficial)
