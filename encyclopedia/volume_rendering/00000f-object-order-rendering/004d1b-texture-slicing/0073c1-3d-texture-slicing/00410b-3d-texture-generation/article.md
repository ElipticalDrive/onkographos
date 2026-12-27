# 3D Texture Generation
## Overview
3D Texture Generation is the process of creating a volumetric texture representation from source data (such as scalar fields, polygonal meshes, or 2D exemplars) to enable efficient hardware-accelerated rendering via texture slicing [Parent](22846-3d-texture-slicing.md) [G]. It solves the problem of mapping discrete or geometric data into a format that graphics hardware can sample directly, avoiding the computational overhead of per-fragment ray-marching or dynamic coordinate calculation during view rotation [G]. It sets itself apart from sibling methods by focusing on the *creation* of the voxel data structure itself, whereas siblings like [3-Pass Texture Mapping](1354-3-pass-texture-mapping-with-compositing.md) focus on transforming existing data, and [Post-packing Optimisation](11679-post-packing-optimisation.md) focuses on memory layout efficiency [G].

## Shared principles
The 3D Texture Generation family shares the mechanism of populating a 3D texture object (or equivalent dense voxel grid) with data for hardware-accelerated sampling [G]. All methods rely on the mathematical foundations of [Texture slicing](25-texture-slicing.md) [G] to map source domains into normalized texture coordinates $(u, v, w) \in [0, 1]^3$ [G]. The generated textures are bound to the graphics pipeline and sampled using hardware interpolation during rendering [G]. Memory management is a shared concern, requiring strategies like packing, resolution reduction, or format selection to fit within `maxTextureDimension3D` limits [S2].

## Subtopics

### [AR mapping to 3D texture](884-ar-mapping-to-3d-texture.md)
AR mapping to 3D texture maps scalar field data directly into a 3D texture object to enable high-performance rendering via texture slicing. It solves the computational overhead of recalculating texture coordinates during view rotation by establishing a fixed linear mapping. It sets itself apart from [3-Pass Texture Mapping with Compositing](1354-3-pass-texture-mapping-with-compositing.md) by avoiding compositing passes in favor of direct texture lookup, and from [3D Texture Generation via Slicing](4891-3d-texture-generation-via-slicing.md) by relying on a static coordinate definition rather than dynamic slice generation. Choose when view rotation is frequent and coordinate recalculation is a bottleneck [G].

### [3-Pass Texture Mapping with Compositing](1354-3-pass-texture-mapping-with-compositing.md)
A technique for accelerating geometric transformations of volume data by reducing the image generation problem to the geometric transformation of two values per voxel (color and opacity) followed by compositing. It combines a 3-pass version of 2-pass texture mapping with compositing to speed up these transformations. It is distinguished from its sibling [3D Texture Generation](10399-3d-texture-generation.md) by explicitly decomposing the resampling into three orthogonal passes to reduce computational expense, rather than generating a full 3D texture in a single step. Choose when complex 3D transformations are required and orthogonal decomposition offers performance gains [G].

### [3D Texture Generation via Slicing](4891-3d-texture-generation-via-slicing.md)
This method generates a 3D voxel volume from a mesh by rendering front and back faces with distinct colors through a moving clip plane, then copying the result directly into a 3D texture. It differs from sibling methods by using hardware clip planes and face culling to automatically flood-fill the interior of the mesh, whereas [AR mapping to 3D texture](884-ar-mapping-to-3d-texture.md) maps external data, and [3-Pass Texture Mapping with Compositing](1354-3-pass-texture-mapping-with-compositing.md) composites existing textures rather than generating new voxel data from geometry. Choose when voxelizing polygonal meshes on the GPU is required [G].

### [Post-packing Optimisation](11679-post-packing-optimisation.md)
Post-packing Optimisation is a corrective stage applied after greedy packing to optimize inefficiently packed layouts by enforcing a global slice orientation, serving as a 'damage control' measure when initial greedy packing fails or increases memory requirements. It addresses the significant memory padding waste caused by mixed aspect ratios (tall vs. wide slices) in the final 3D texture. Unlike greedy packing, which degrades on sparse datasets, post-packing acts as a corrective measure that can reclaim initial overhead even when the primary algorithm fails, though it cannot always fully compensate for an inefficient initial layout on very large or sparse datasets. Choose when memory padding waste from mixed slice aspect ratios is degrading performance [G].

### [Texture Slicing Pipeline](13410-texture-slicing-pipeline.md)
The Texture Slicing Pipeline is a method for interactive direct volume rendering (DVR) that utilizes texture slicing to render large datasets with high frame rates, prioritizing user interaction speed over photorealistic accuracy. It distinguishes itself from general 3D texture generation methods by focusing on an end-to-end workflow for exploratory analysis, integrating data scaling, clipping, and transfer function tuning into a single interactive loop. Unlike static rendering pipelines, it emphasizes the iterative refinement of visual parameters to expose internal features of medical or scientific volumes. Choose when interactive exploration and rapid parameter tuning are prioritized over offline rendering quality [G].

### [Isotropic Texture Synthesis](13939-isotropic-texture-synthesis.md)
Isotropic texture synthesis generates a volumetric impression of materials with uniform internal structure, such as sponges or sausages, by synthesizing a 2D texture for arbitrary cross-sections. It differs from oriented or layered methods by assuming no dependency on position or orientation, allowing any slice through the volume to appear statistically similar. Unlike [3D Texture Generation via Slicing](4891-3d-texture-generation-via-slicing.md) which may attempt full 3D consistency, this method prioritizes visual fidelity of individual slices over global volumetric consistency. Choose when rendering materials that lack directional structure or when cross-sectional statistical similarity is sufficient [G].

### [Heuristic Billboard Texture Generation](20494-heuristic-billboard-texture-generation.md)
Heuristic Billboard Texture Generation is a method for creating view-dependent textures for volumetric cells (billboards) by selecting texels from input images based on a heuristic that compares cell and pixel transparencies, thereby avoiding the blurring associated with simple projection. It sets itself apart from its sibling [3D Texture Generation via Slicing](4891-3d-texture-generation-via-slicing.md) by explicitly optimizing texel selection per billboard using transparency metrics rather than uniform slicing, and from [AR mapping to 3D texture](884-ar-mapping-to-3d-texture.md) by relying on pre-computed cell transparencies and stencil-buffer tracking rather than direct ray-marching accumulation during texture creation. Choose when view-dependent billboard rendering requires transparency-aware texel selection to prevent blurring [G].

### [Model-based Solid Texture Synthesis](21039-model-based-solid-texture-synthesis.md)
Model-based Solid Texture Synthesis is an iterative optimization method that generates 3D solid textures from 2D exemplars, guided by model-based vector fields and material transition fields. It solves the problem of visualizing orientation, internal structure, and local properties of anatomical objects where imaging modalities like CT or MRI lack structural detail. It sets itself apart from siblings like [Isotropic Texture Synthesis](13939-isotropic-texture-synthesis.md) by enforcing progressive texture variation along specific anatomical axes (along, across, through) rather than uniform distribution, and from [3D Texture Generation via Slicing](4891-3d-texture-generation-via-slicing.md) by synthesizing textures "in-place" in world space using a dense voxel grid rather than mapping pre-computed 2D slices. Choose when anatomical or structural orientation must guide texture variation [G].

### Texture Import and Slicing (Unity)
- [S1] Import noiseShape.tga and noiseErosion.tga into Unity. Set Format to RGBA 32 Bit, disable alpha is transparency, disable generate mipmaps, disable sRGB, enable read-write, and set max size to 4096 (or higher via script) [S1].
- [S1] Split the 2D textures into 3D textures using the SplitSelectedTexture function (Tools/Textures/Split Texture2D To Texture3D Cube). This creates NoiseShape.asset and NoiseErosion.asset Texture3D assets [S1].
- [S1] noiseShape.tga has a width of 16384, which exceeds the default Unity max size. Use Tools/Textures/Set Max Size To 16384 to allow full-size import [S1].

### Context Volume Rendering
- [S2] Rendering large volumes by maintaining a full-resolution 3D texture for MPR views and a reduced-resolution 'context volume' for the 3D pane to save GPU memory [S2].
- [S2] Calculate context volume dimensions as half per axis (1/2 reduction) relative to the full-resolution volume [S2].
- [S2] `maxTextureDimension3D` runtime limit. Default WebGPU guarantee is 2048, but actual adapter limits may differ [S2]. Must compare each volume dimension against `device.limits.maxTextureDimension3D` [S2].
- [S2] Context volume still requires significant GPU memory (~1 GB for 1024×1024×4096). End-to-end renderability depends on runtime GPU memory, CPU cache capacity, and active MPR views [S2]. The column 'Renderable with context?' should be renamed to '3D texture payload fits' and made conditional [S2].
- [S2] If even the context volume exceeds limits, a second reduction level or bricking with a page table is required for out-of-core data [S2].
- [S2] Memory usage for 512×512×400: 210 MB full-res, 26 MB context. For 512×512×2000: 1.05 GB full-res, 131 MB context. For 1024×1024×2000: 4.2 GB full-res, 524 MB context. For 1024×1024×4096: 8.6 GB full-res, 1.05 GB context [S2].

### Texture Conversion
- [S3] Convert from existing texture by relying on coordinates of surface points projecting to samples [S3].
- [S3] For triangle meshes, track texture coordinates and fetch initial color from an existing atlas [S3].
- [S3] For volume textures, use 3D coordinates directly to obtain color at each sample [S3].
- [S3] Convert TileTree back to texture atlas similarly to the fast octree-atlas conversion described in [Lefebvre et al. 2005] [S3].

## Background
3D texture generation techniques have evolved from early software-based volume rendering to hardware-accelerated methods leveraging GPU texture units [G]. The introduction of 3D texture hardware in GPUs allowed for efficient sampling of volumetric data, shifting the bottleneck from data generation to memory management and packing [G]. Recent developments focus on handling large datasets through context volumes and out-of-core rendering strategies such as bricking with page tables when context volumes exceed hardware limits [S2].

## Sources
[S1] Noise Textures, https://github.com/TylerDodds/VolumetricCloudsTutorial/blob/master/Assets/VolumetricCloudsTutorial/CloudDensity/NoiseTextures/NoiseTextures.md, fetched 2026-10-29
[S2] docs(volume3d): analysis of the three Volume3D render paths and an improvement plan, https://github.com/cornerstonejs/cornerstone3D/pull/2853, fetched 2026-10-26
[S3] TileTrees, https://doi.org/10.1145/1230100.1230104, fetched 2026-10-26
