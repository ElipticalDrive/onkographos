# UrbanGIRAFFE
## Overview
UrbanGIRAFFE generates high-resolution urban scene images by extending the GIRAFFE architecture with coarse panoptic priors [S1]. It addresses the challenge of maintaining 3D controllability while generating images exceeding 512×512 resolution under substantial camera viewpoint changes [S1]. It distinguishes itself from standard GIRAFFE by integrating semantic voxel grids and object layouts to enhance controllability for semantic layouts and large viewpoint shifts [S1].

## How it works
UrbanGIRAFFE builds on the StyleGAN2-based architecture of GIRAFFE [S1]. The method extends the base concept by incorporating coarse panoptic priors [S1].

**Inputs and Outputs:**
- **Inputs:** Latent variables for scene generation; coarse panoptic priors consisting of semantic voxel grids and object layouts [S1].
- **Outputs:** High-resolution images (exceeding 512×512) of urban scenes [S1].

**Data Structures:**
- **Semantic Voxel Grids:** A 3D grid representing semantic information of the scene [S1]. Exact layout, fields, sizes, and bit packing: Not given in the sources [S1].
- **Object Layouts:** Data structures defining the position and type of objects within the scene [S1]. Exact layout, fields, sizes, and bit packing: Not given in the sources [S1].

**Steps:**
1. Initialize the StyleGAN2-based generator architecture as used in GIRAFFE [S1].
2. Incorporate coarse panoptic priors into the generation process, defined as semantic voxel grids and object layouts [S1].
3. Use these priors to guide the generation of the image, enhancing controllability for substantial camera viewpoint changes and semantic layouts [S1].

**Formulas:** Not given in the sources [S1].

**Parameters:**
- Resolution: Exceeds 512×512 [S1].

**Edge Cases and Pitfalls:**
- Not given in the sources [S1].

## Subtopics

### [HiGS (Hierarchically Tiled Gaussian Splatting)](23059-higs-hierarchically-tiled-gaussian-splatting.md)
HiGS is a rendering architecture for 3D Gaussian Splatting that decouples spatial partitioning from rasterization granularity using a two-scale hierarchy. It sets itself apart from siblings in the Pyramid, LOD, Downsampling family by retaining standard exact-alpha compositing on commodity GPUs rather than relying on model compression or hardware-specific optimizations. Choose it when load-balanced rasterization across fixed-size Gaussian batches is required. See [HiGS (Hierarchically Tiled Gaussian Splatting)](23059-higs-hierarchically-tiled-gaussian-splatting.md).

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources [S1].
- **Measured Performance:** Not given in the sources [S1]. Hardware, resolution, and scene specifics: Not given in the sources [S1].
- **Scaling:** Not given in the sources [S1].
- **Strengths and Limitations:** Enhances controllability for substantial camera viewpoint changes and semantic layouts compared to standard GIRAFFE [S1].
- **When to use:** When high-resolution (512×512+) generation with strong semantic and viewpoint controllability is required [S1].
- **When not:** When 3D controllability is not the primary focus or when lower resolution is acceptable [G].

## Background
UrbanGIRAFFE was introduced in [261] (cited in [S1]). It follows the footsteps of FFE HD [255] and work by Chan et al. [19], which aimed to retain the 3D controllability of GIRAFFE while generating higher quality and resolution images using StyleGAN2 [95] [S1]. UrbanGIRAFFE specifically extends this by using coarse panoptic priors [S1]. Author, exact date, and specific usage locations: Not given in the sources [S1].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
