# Illumination Caching
Also called: Sundén and Ropinski implementation, TBRayMarcher Illumination Cache, TBRayMarcher Plugin

## Overview
Illumination caching is a rendering technique that pre-computes the lighting distribution inside a volume and stores it in an illumination cache, drastically improving rendering performance by avoiding per-frame illumination calculations [S1, unofficial][S2]. It sets itself apart from its siblings by exploiting the assumption of isotropic light scattering to separate volume density evaluation from lighting computation, allowing for fast updates when only light positions change [S1, unofficial][S2]. Unlike [Radiance Caching (Jarosz et al.)](8493-radiance-caching-jarosz-et-al.md) which extrapolates radiance in the log-domain, or [Light Cache Rendering Pipeline](9159-light-cache-rendering-pipeline.md) which uses 3D Summed Area Tables, this specific implementation relies on direct pre-computation of isotropic lighting distributions [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset and a set of light sources (position, intensity, color) [S1, unofficial][S2].
*   **Output:** An illumination cache volume containing pre-computed lighting values, and a rendered image where the cache is sampled during ray marching [S1, unofficial][S2].

**Data Structures:**
*   **Illumination Cache:** A 3D texture storing lighting values [S1, unofficial]. The cache does not necessarily need to have the same extents as the volume dataset itself [S1, unofficial].
*   **Volume Texture:** The implementation uses "true" volume textures rather than pseudo-volume textures [S1, unofficial].

**Assumptions:**
*   The volume material scatters light isotropically (equally in all directions) [S1, unofficial]. This simplification allows the lighting distribution to be pre-computed once and reused [S1, unofficial].

**Steps:**
1.  **Pre-computation:** For each voxel in the illumination cache, compute the lighting contribution from all light sources assuming isotropic scattering [S1, unofficial][S2].
2.  **Storage:** Store the computed lighting values in the illumination cache volume [S1, unofficial][S2].
3.  **Rendering:** During ray marching, sample the illumination cache to retrieve pre-computed lighting values for the current ray step, rather than computing lighting on the fly [S1, unofficial][S2].

**Formulas:** Not given in the sources.

**Parameters:**
*   **Cache Extents:** The illumination cache does not necessarily need to have the same extents as the volume dataset itself [S1, unofficial].
*   **Backend:** The implementation reports working best using DirectX 11 as a rendering backend [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Chunking Artifacts:** When the volume dataset exceeds the maximum texture dimensions, it must be chunked into multiple volume textures [S1, unofficial]. This results in incorrect lighting at chunk borders because each chunk is lit separately as if others do not exist, making borders incorrectly bright [S1, unofficial].
*   **Texture Size Limits:** The maximum extents along each dimension for volume textures in DirectX 11 and DirectX 12 is 2048 voxels, requiring chunking for larger datasets [S1, unofficial].
*   **VRAM Fragmentation:** The implementation does not support DirectX 12 reserved resources, preventing the use of very large volume textures (up to 8 gigavoxels) that require fragmented VRAM management [S1, unofficial].
*   **Crashes:** Crashes may occur even below the 2048 voxel limit per dimension, potentially depending on available free memory and VRAM fragmentation [S1, unofficial].
*   **Backend Compatibility:** The plugin has reported issues with DirectX 12 and Vulkan is reported to not work at all [S1, unofficial].

## Subtopics

### [Radiance Caching (Jarosz et al.)](8493-radiance-caching-jarosz-et-al.md)
Radiance caching approximates radiance at a query point by extrapolating cached radiance values and their log-space translational gradients from nearby cache points. It sets itself apart from its siblings by operating in the log-domain to handle the exponential nature of light attenuation in participating media, using first-order translational gradients to predict radiance changes, whereas [Irradiance Caching](21389-irradiance-caching.md) typically operates on surface irradiance and [Second-Order Occlusion-Aware Volumetric Radiance Caching](19428-second-order-occlusion-aware-volumetric-radiance-caching.md) extends this by using second-order Hessian metrics to handle occlusion changes. Choose it when exponential light attenuation dominates and smooth gradients are sufficient.

### [Light Cache Rendering Pipeline](9159-light-cache-rendering-pipeline.md)
The Light Cache Rendering Pipeline pre-computes lighting distributions inside a volume and stores them in an illumination cache, drastically improving rendering performance. It sets itself apart from siblings like Radiance Caching by using aggregate queries on a 3D Summed Area Table (SAT) for speed, yielding results similar in quality to dense sampling but much faster. Choose it when light positions change frequently but volume density is static.

### [Indirect Illumination Modeling via Baking](14856-indirect-illumination-modeling-via-baking.md)
This method models indirect illumination in 3D Gaussian Splatting (3DGS) by precomputing occlusion information and storing it in Spherical Harmonics (SH) coefficients within 3D volumes. It sets itself apart from sibling methods like the Light Cache Rendering Pipeline by explicitly baking geometric occlusion into SH coefficients to approximate indirect lighting, inspired by real-time rendering techniques such as Irradiance Volumes and Light Probes. Choose it for 3DGS scenes requiring fast indirect lighting without ray traversal.

### [Irradiance Caching](21389-irradiance-caching.md)
Irradiance caching computes an expensive quantity (fluence rate $G$) exactly at a sparse set of points and interpolates the value everywhere else, reducing the number of exact evaluations required. It sets itself apart from its siblings by caching the scalar irradiance value itself rather than radiance or light paths, relying on the assumption that the quantity is smooth almost everywhere, varying sharply only near strong sources or across shadow edges. Choose it when the target quantity is smooth and sparse exact evaluations suffice.

### Global Illumination Caching
A technique that pre-computes global illumination for each voxel using path tracing and stores it in a volume, which is then used during ray marching for real-time rendering [S2]. It sets itself apart from local illumination caches by explicitly baking path-traced global illumination into the volume [S2]. Choose it when accurate global illumination is required and pre-computation time is acceptable.

## Operating characteristics
**Time and Memory Complexity:**
*   **Pre-computation:** Pre-computation requires an initial step to fill the illumination cache, which stores the pre-computed lighting distribution [S1, unofficial][S2].
*   **Rendering:** Rendering performance is drastically improved because illumination is retrieved from the cache rather than computed per frame [S1, unofficial][S2].
*   **Scaling:** Not given in the sources.

**Measured Performance:**
*   Evaluated on an NVIDIA RTX 3500 Ada GPU with a chunked Kolumbo dataset (5.9 billion voxels, chunked into nine sub-volumes of 512×935×1501 voxels) [S1, unofficial].
*   VRAM is the biggest limiting factor for performance [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Drastically improves rendering performance by avoiding per-frame illumination calculations [S1, unofficial][S2]. Works well for medical datasets [S1, unofficial].
*   **Limitations:** Chunking results in incorrect lighting at chunk borders [S1, unofficial]. Limited by DirectX 11/12 texture size limits (2048 voxels per dimension) [S1, unofficial]. Does not support DirectX 12 reserved resources [S1, unofficial]. Vulkan is not supported [S1, unofficial]. The plugin is maintained by a single person and may have regressions with engine updates [S1, unofficial].

**When to Use:**
*   Use when isotropic scattering is a valid assumption and pre-computation time is acceptable [S1, unofficial][S2].
*   Use when rendering performance is critical and light positions are static or change infrequently [S1, unofficial][S2].

**When Not to Use:**
*   Do not use when anisotropic scattering is required [S1, unofficial].
*   Do not use when the volume dataset is extremely large and cannot be chunked without visible artifacts [S1, unofficial].
*   Do not use if DirectX 12 reserved resources are needed for very large textures [S1, unofficial].

## Background
**Origin:**
*   The technique is based on an implementation by Sundén and Ropinski [S1, unofficial].
*   It is implemented as a plugin for the Unreal Engine called TBRayMarcher [S1, unofficial].

**History and Development:**
*   The technique was evaluated in the context of rendering large volume datasets in Unreal Engine 5 [S1, unofficial].
*   The plugin supports importing DICOM and MHD files [S1, unofficial].

**Where it is Used:**
*   Used in the Unreal Engine for volume rendering, particularly for medical datasets [S1, unofficial].
*   Evaluated in the ARENA2 visualization dome [S1, unofficial].

## Sources
[S1] Rendering Large Volume Datasets in Unreal Engine 5: A Survey, https://www.researchgate.net/publication/390671564_Rendering_Large_Volume_Datasets_in_Unreal_Engine_5_A_Survey, fetched 2026-10-28 (unofficial)
[S2] Combined volume and surface rendering with global illumination caching, https://doi.org/10.1007/s00371-023-02932-9, fetched 2026-10-26
