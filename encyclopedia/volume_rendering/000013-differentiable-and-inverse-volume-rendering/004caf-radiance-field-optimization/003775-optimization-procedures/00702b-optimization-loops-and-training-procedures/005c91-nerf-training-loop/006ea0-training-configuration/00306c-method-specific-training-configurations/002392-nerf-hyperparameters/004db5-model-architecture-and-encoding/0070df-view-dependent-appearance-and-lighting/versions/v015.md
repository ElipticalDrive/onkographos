# View-Dependent Appearance and Lighting


## Overview
This method family modifies the standard NeRF color prediction pipeline to handle view-dependent appearance and lighting conditions [G]. While canonical NeRFs bake illumination into view-dependent color predictions, this family enables inverse rendering, relighting, and robust novel view synthesis by either removing the view direction from color prediction to prevent spurious correlations [S1, unofficial] or explicitly modeling view-dependent effects (specularity, reflections) through architectural changes [G]. It differs from sibling methods like [UrbanIR](16200-urbanir.md) and [REF2-NeRF](18124-ref2-nerf.md) by providing the foundational architectural choices for decoupling lighting and appearance [G].

## Shared principles
Builds on [Model Architecture and Encoding](13550-model-architecture-and-encoding.md), which defines the canonical dual-branch MLP and hierarchical positional encoding [G]. The core mechanism across this family is the treatment of the viewing direction $\mathbf{d}$ in the color prediction branch: either concatenating it with latent features to model view-dependent effects, removing it to enforce view-independent color and explicit lighting [S1, unofficial], or fusing it only at the final layer to stabilize optimization [S2].

## Subtopics

### [UrbanIR](16200-urbanir.md)
UrbanIR is a method for inverse rendering of large-scale urban scenes from a single monocular video under single illumination, inferring shape, albedo, visibility, and sun/sky illumination to enable relighting and night simulation. It differs from standard NeRFs by learning intrinsic attributes independent of lighting, solving the problem where standard NeRFs bake shading and shadows into observed color, making them non-relightable. It is chosen for large-scale outdoor scenes without requiring LiDAR or multi-camera setups.

### [See-NeRF](18115-see-nerf.md)
See-NeRF is a unified sensor-physics grounded NeRF framework for sharp High Dynamic Range (HDR) novel view synthesis from single-exposure blurry Low Dynamic Range (LDR) images and corresponding event data. It solves the problem of recovering sharp 3D radiance from blurry inputs by explicitly modeling the physical imaging process of both RGB and event sensors, thereby bridging the sensor-physics mismatch that plagues methods like EvHDR-NeRF. It is chosen for HDR and deblurring tasks with event cameras.

### [REF2-NeRF](18124-ref2-nerf.md)
REF2-NeRF is a NeRF-based modeling method designed for scenes containing transparent objects, specifically glass cases, where multiple reflection and refraction effects occur. It solves the problem of accurately synthesizing new viewpoints and estimating refraction surfaces in such environments by modeling refraction and reflection using elements dependent and independent of the viewer's perspective. It is chosen for accurate synthesis of scenes with multiple glass surfaces and reciprocal reflections.

### [Unsupervised Decomposition and Enhancement in NeRF](18127-unsupervised-decomposition-and-enhancement-in-nerf.md)
This method decomposes the view-dependent color $\mathbf{c}$ in a Neural Radiance Field (NeRF) into a view-dependent lighting component $\mathbf{v}$ and a view-independent reciprocal color basis $\mathbf{r}$, then enhances $\mathbf{v}$ using a neural network without ground truth supervision. It solves the problem of color distortion and low brightness in low-light novel view synthesis by leveraging 3D geometry and priors to constrain the decomposition, unlike 2D Retinex methods that require ground truth. It is chosen for low-light artifact correction and color distortion removal.

### [SAMURAI](18647-samurai.md)
SAMURAI is a joint optimization framework that estimates 3D shape, Cook-Torrance BRDF material properties, per-image illumination, camera poses, and camera intrinsics from unconstrained in-the-wild image collections with varying backgrounds and illuminations. It distinguishes itself from sibling methods like [UrbanIR](16200-urbanir.md) and [See-NeRF](18115-see-nerf.md) by explicitly decoupling illumination and material via a BRDF parameterization and handling extreme pose uncertainty through camera multiplexing. It is chosen for inverse rendering with varying backgrounds and illuminations without inter-image correspondences.

### Late Viewing Direction Conditioning
A design choice to fuse the viewing direction only in the last layer of the color MLP [S2]. This prevents the optimization from bypassing the neural voxel to learn a direct mapping from viewing direction to output sample color, which leads to erroneous camera poses and geometry [S2]. It is chosen when jointly optimizing scene geometry and camera poses to stabilize training [S2].

### NeRFactor
A method that starts with a pre-trained NeRF model to recover a relightable model by simplifying the pre-trained NeRF’s volumetric geometry into a surface model [S3, unofficial]. It optimizes MLPs to represent light source visibility and surface normals at any point on the surface [S3, unofficial]. It is chosen for efficient relightable rendering where volumetric geometry is simplified into a single surface and light-source visibility at any point can be computed by a single MLP query [S3, unofficial].

## Background
The original NeRF paper suggested predicting colors with a view direction condition to model view-dependent effects [S1, unofficial]. This design was by default applied in most follow-up works (Chan et al., 2021; Niemeyer & Geiger, 2021b) [S1, unofficial]. However, it was later observed that this design gives the model additional freedom to capture spurious correlations and dataset bias, especially if only a single-view target is provided [S1, unofficial]. Consequently, methods like StyleNeRF remove the view direction in color prediction to improve synthesis consistency [S1, unofficial].

## Sources
[S1] StyleNeRF: A Style-based 3D-Aware Generator for High-resolution Image Synthesis, https://doi.org/10.48550/arxiv.2110.08985, fetched 2026-10-26 (unofficial)
[S2] Robust Dynamic Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00010, fetched 2026-10-26
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
