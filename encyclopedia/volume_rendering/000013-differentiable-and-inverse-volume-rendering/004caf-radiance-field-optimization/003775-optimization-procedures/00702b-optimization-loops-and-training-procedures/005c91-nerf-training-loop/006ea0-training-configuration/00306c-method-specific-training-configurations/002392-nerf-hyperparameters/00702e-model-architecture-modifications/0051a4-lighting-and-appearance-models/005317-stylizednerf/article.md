# StylizedNeRF
## Overview
StylizedNeRF is a method for non-photorealistic rendering that synthesizes 3D-consistent stylized images by jointly optimizing a 3D radiance field and a 2D stylization network [S1]. It solves the ambiguity of 2D style transfer in 3D space by employing a mutual learning strategy where learnable latent codes resolve inconsistencies, ensuring geometric consistency across views [S1]. It differs from sibling methods that focus on region-specific stylization or combined photorealistic/non-photorealistic editing by targeting global style transfer with explicit 3D consistency enforcement [S1].

## How it works
**Inputs and outputs:** The method takes multi-view images and a target style image as input, and outputs a stylized radiance field capable of rendering novel views [S1].

**Data structures:**
1. **Stylized NeRF:** A neural radiance field representing the scene geometry and appearance [S1].
2. **2D Stylization Network:** A network that maps rendered base images to stylized images [S1].
3. **Learnable Latent Codes:** Vectors used to condition the stylization process and resolve 2D-to-3D ambiguities [S1].

**Algorithm Steps:**
1. Render base images from the current NeRF estimate for training views [G].
2. Pass the base images through the 2D stylization network, conditioned on the target style and learnable latent codes, to produce stylized images [S1].
3. Compute a mutual learning objective that jointly updates the stylized NeRF and the 2D stylization network [S1].
4. Optimize the learnable latent codes to handle ambiguities in the 2D stylized results, ensuring the output maintains geometric consistency with the 3D scene [S1].

**Formulas:** Not given in the sources. [G]

**Parameters:** Loss weights and latent code dimensions are not given in the sources. [G]

**Edge cases and pitfalls:** Without learnable latent codes, the 2D stylization network may produce view-inconsistent results for the same 3D point [S1].

## Subtopics

### Phong Reflection Color Modeling
A variant that integrates a Phong reflection model into the NeRF optimization [S2]. It uses MLPs that take integrated average features as input to predict tint, roughness, modeled normal vectors, and diffuse/specular colors [S2]. The modeled normal vectors are trained with regularization losses from RefNeRF and optimized towards estimated normal vectors via an additional regularization loss weighted by point confidence [S2]. This redundant normal modeling drives the confidence of outlier points with abnormal normals to zero and uses estimated normal vectors to supervise and provide extra shape information for point features [S2].

### [Physical Imaging Model with Spherical Harmonics](16376-physical-imaging-model-with-spherical-harmonics.md)
Integrates a physically constrained imaging model into the NeRF optimization loop to decompose illumination into direct sunlight and ambient skylight using spherical harmonics. It differs from standard NeRF by explicitly separating albedo, surface normals, and lighting to provide auxiliary supervision, reducing lighting ambiguity and improving reconstruction fidelity in shadowed or radiometrically inconsistent regions. Choose when physically accurate lighting decomposition is required. [Physical Imaging Model with Spherical Harmonics](16376-physical-imaging-model-with-spherical-harmonics.md)

### [StyleRF-VolVis](16573-stylerf-volvis.md)
A framework for editing the style of a DVR scene represented by a NeRF without losing original geometry information. It supports both photorealistic and non-photorealistic editing in a single pipeline by separating content and appearance, allowing explicit assignment of different styles to different DVR regions via a Palette Color Network and an Unrestricted Color Network, while preserving view-dependent lighting. Choose when both photorealistic and non-photorealistic editing are needed in one framework. [StyleRF-VolVis](16573-stylerf-volvis.md)

### [Non-Photorealistic Style Editing](16597-non-photorealistic-style-editing.md)
A style transfer process for volume rendering that assigns specific styles to distinct regions of a scene using an unrestricted color network and Nearest Neighbor Feature Matching loss. Unlike StylizedNeRF which assigns one style to the whole scene, it allows explicit assignment of different styles to different DVR regions. Unlike StylizedNeRF and StyleNeRF which discard view directions to ensure consistency, it removes view direction input only in the Unrestricted Color Network optimization to preserve lighting while ensuring consistency. Choose when region-specific stylization is required. [Non-Photorealistic Style Editing](16597-non-photorealistic-style-editing.md)

### [StyleNeRF Architecture Configuration](16789-stylenerf-architecture-configuration.md)
Extends the original NeRF architecture by integrating a style-based generator to handle illumination changes and synthesize high-resolution images. It reuses the architecture and default parameters of StyleGAN2 for its mapping network and discriminator. Choose when high-resolution synthesis with StyleGAN2-style configuration is desired. [StyleNeRF Architecture Configuration](16789-stylenerf-architecture-configuration.md)

### [StyleNeRF Architecture](16796-stylenerf-architecture.md)
A generative radiance field model that synthesizes high-resolution, 3D-consistent images by integrating learned 3D features along camera rays. It differs from standard NeRF by replacing the deterministic coordinate-based MLP with a style-based synthesis network conditioned on latent codes, enabling high-fidelity appearance control similar to StyleGAN2. Unlike CoRF, which modifies the generator for motion control and removes upsampling blocks, it relies on fixed-resolution ray sampling and standard upsampling within the synthesis backbone. Choose when high-fidelity appearance control via style-based synthesis is needed. [StyleNeRF Architecture](16796-stylenerf-architecture.md)

### [Dual-Branch Hash Encoder NeRF for Stylization](20295-dual-branch-hash-encoder-nerf-for-stylization.md)
A method for multi-view image stylization of 3D scenes that uses a hash table-based position encoder split into content and style sub-branches, applying Adaptive Instance Normalization to position encoding features during inference to transfer style without retraining. It solves the problem of transferring style from a target scene/image to a content scene while preserving geometry, using an efficient hash encoder instead of a standard MLP. Unlike previous works where style targets are only images, it extends the style target to 3D scene image sets. Compared to using two independent Instant-NGP networks, the dual-branch approach with shared MLP RGB preserves geometry consistency better and avoids noise. Choose when efficient, retraining-free stylization from 3D scene sets is required. [Dual-Branch Hash Encoder NeRF for Stylization](20295-dual-branch-hash-encoder-nerf-for-stylization.md)

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Produces 3D-consistent stylized images and handles ambiguities of 2D stylized results via learnable latent codes [S1].
*   **Limitations:** Requires joint optimization of two networks, which may complicate training convergence [G].
*   **When to use:** When global style transfer with strict 3D geometric consistency is required [S1].
*   **When not to use:** When region-specific stylization is needed (use [Non-Photorealistic Style Editing](16597-non-photorealistic-style-editing.md)) or when photorealistic editing is also required (use [StyleRF-VolVis](16573-stylerf-volvis.md)) [S1].

## Background
StylizedNeRF is cited in surveys on 3D editing based on NeRF and 3DGS [S1]. It builds on the Shared principles of the parent family, specifically the joint optimization of 3D and 2D networks [G]. The method addresses the limitations of previous approaches by ensuring geometric consistency during stylization [S1].

## Sources
[S1] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S2] NeuralEditor: Editing Neural Radiance Fields via Manipulating Point Clouds, https://doi.org/10.1109/cvpr52729.2023.01197, fetched 2026-10-26
